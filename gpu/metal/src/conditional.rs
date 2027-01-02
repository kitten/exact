//! One current-submission decision can omit a whole run of indirect retries.
//! Metal indirect arguments control draws inside a render pass. Even a zero
//! draw would otherwise load and store the depth attachment.
use super::*;
use std::ops::Range;

/// Execute these complete passes only if a GPU-produced u32 is nonzero.
/// The word is read just before the range, from one of its indirect buffers.
#[derive(Clone, Debug)]
pub struct IndirectPasses {
    /// Half-open command indices in the submitted frame.
    pub commands: Range<usize>,
    pub buffer: Handle<Buffer>,
    /// Byte offset of the condition, aligned to four bytes.
    pub offset: u64,
}

impl IndirectPasses {
    pub(super) fn validate_all(frame: &Frame, ranges: &[Self]) -> Result<(), Refusal> {
        use Command::*;
        // newCommandQueue permits 64 outstanding command buffers. Reserve
        // two per condition and one for the tail before committing any.
        if ranges.len() > 31 {
            return Err(Refusal {
                command_index: 0,
                reason: "group indirect passes into at most 31 ranges".into(),
            });
        }
        let mut end = 0;
        for range in ranges {
            let fail = |reason: &str| Refusal {
                command_index: range.commands.start as u32,
                reason: reason.into(),
            };
            let Some(body) = frame.commands.get(range.commands.clone()) else {
                return Err(fail("indirect pass range outside frame"));
            };
            if range.commands.start < end
                || !matches!(body.first(), Some(BeginComputePass(_) | BeginRenderPass(_)))
                || !matches!(body.last(), Some(EndRenderPass))
            {
                return Err(fail(
                    "use ordered, disjoint ranges of complete passes ending in a draw pass",
                ));
            }
            if frame.commands[end..range.commands.start]
                .iter()
                .any(|c| matches!(c, Present { .. }))
            {
                return Err(fail("present after all conditional passes"));
            }
            let mut found = false;
            for c in body {
                match c {
                    BeginRenderPass(p)
                        if p.colors.is_empty()
                            && matches!(
                                p.depth,
                                Some(DepthAttachment {
                                    load: DepthLoad::Load,
                                    store: Store::Store,
                                    ..
                                })
                            ) => {}
                    BeginComputePass(p) if p.writes.is_empty() => {}
                    DrawIndirect(h, _) | DrawIndexedIndirect(h, _) => found |= *h == range.buffer,
                    MultiDrawIndirectCount(_, _, h, ..)
                    | MultiDrawIndexedIndirectCount(_, _, h, ..) => found |= *h == range.buffer,
                    SetComputePipeline(_)
                    | SetComputeBindGroup(..)
                    | SetComputeBindGroupOffsets(..)
                    | DispatchWorkgroups(..)
                    | DispatchWorkgroupsIndirect(..)
                    | EndComputePass
                    | SetPipeline(_)
                    | SetBindGroup(..)
                    | SetBindGroupOffsets(..)
                    | SetVertexBuffer(..)
                    | SetIndexBuffer(..)
                    | SetViewport(_)
                    | SetScissor(_)
                    | SetBlendConstant(_)
                    | EndRenderPass => {}
                    _ => {
                        return Err(fail(
                            "conditional passes require buffer compute and indirect depth load/store draws",
                        ));
                    }
                }
            }
            if !found || !range.offset.is_multiple_of(4) {
                return Err(fail(
                    "use an aligned condition in a validated indirect buffer",
                ));
            }
            end = range.commands.end;
        }
        Ok(())
    }
}

pub(super) struct Part<'a> {
    pub commands: &'a [Command],
    pub conditional: bool,
}

struct Branch {
    prefix: Obj<dyn MTLCommandBuffer>,
    condition: Obj<dyn MTLBuffer>,
    body: Obj<dyn MTLCommandBuffer>,
    samples: Range<usize>,
    indexed_draws: u32,
    clamps: u32,
}

pub(super) struct Encoded {
    tail: Obj<dyn MTLCommandBuffer>,
    branches: Vec<Branch>,
}

impl MetalDevice {
    fn command_buffer(&mut self) -> Result<Obj<dyn MTLCommandBuffer>, String> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or("Metal command buffer allocation failed")?;
        self.count.command_buffers_created(1);
        Ok(cmd)
    }

    pub(super) fn encode_submission(
        &mut self,
        transfers: &mut Transfers,
        staged: &Map,
        cleanup: &ffi::Cleanup,
        frame: &Frame,
        placement: Option<&PlacementPlan>,
        ranges: &[IndirectPasses],
    ) -> Result<Encoded, String> {
        let mut cmd = self.command_buffer()?;
        // Automatic hazard tracking does not cover sparse mapping changes.
        if let Some(update) = self.flight.iter().rev().find(|f| f.atlas) {
            cmd.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.event), update.serial);
        }
        let mut branches = Vec::with_capacity(ranges.len());
        let mut start = 0;
        let part = |device: &mut Self,
                    transfers: &mut Transfers,
                    cmd: &_,
                    commands: &[Command],
                    conditional| {
            transfers.encode(
                device,
                staged,
                &ffi::EncoderScope { cmd, cleanup },
                frame,
                placement,
                Part {
                    commands,
                    conditional,
                },
            )
        };
        for range in ranges {
            part(
                self,
                transfers,
                &cmd,
                &frame.commands[start..range.commands.start],
                false,
            )?;
            let resources = Resources {
                live: &self.resources,
                staged,
            };
            let source = resources.buffer(range.buffer.index);
            if range
                .offset
                .checked_add(4)
                .is_none_or(|end| end > source.length() as u64)
            {
                return Err("indirect pass condition outside buffer".into());
            }
            let condition = transfer::shared(&self.raw, 4)?;
            self.count.allocations(1);
            let scope = ffi::EncoderScope { cmd: &cmd, cleanup };
            let blit = scope.open(
                cmd.blitCommandEncoder()
                    .ok_or("Metal condition copy failed")?,
            );
            self.count.encoders_opened(1);
            ffi::copy_buffer(&blit, source, range.offset as usize, &condition, 0, 4);
            blit.end();
            let body = self.command_buffer()?;
            let samples = transfers
                .timestamps
                .as_ref()
                .map_or(0, timestamps::Submission::len);
            let draws = transfers.indexed_indirect_draws;
            let clamps = transfers.clamp_dispatches;
            let discarded = self.discarded.clone();
            part(
                self,
                transfers,
                &body,
                &frame.commands[range.commands.clone()],
                true,
            )?;
            if self.discarded != discarded {
                return Err("define discarded attachments before conditional passes".into());
            }
            branches.push(Branch {
                prefix: cmd,
                indexed_draws: transfers.indexed_indirect_draws - draws,
                clamps: transfers.clamp_dispatches - clamps,
                condition,
                body,
                samples: samples
                    ..transfers
                        .timestamps
                        .as_ref()
                        .map_or(0, timestamps::Submission::len),
            });
            cmd = self.command_buffer()?;
            start = range.commands.end;
        }
        part(self, transfers, &cmd, &frame.commands[start..], false)?;
        Ok(Encoded {
            tail: cmd,
            branches,
        })
    }

    pub(super) fn commit_submission(
        &mut self,
        transfers: &mut Transfers,
        encoded: Encoded,
        serial: u64,
    ) -> Obj<dyn MTLCommandBuffer> {
        let Encoded { tail, branches } = encoded;
        tail.encodeSignalEvent_value(ProtocolObject::from_ref(&*self.event), serial);
        self.count.events_signaled(1);
        // All encoders, including optional ones, must succeed before the first commit.
        if let Some(auxiliary) = &transfers.auxiliary {
            auxiliary.commit();
            self.count.command_buffers_committed(1);
        }
        for branch in branches {
            branch.prefix.commit();
            self.count.command_buffers_committed(1);
            branch.prefix.waitUntilCompleted();
            let empty = branch.prefix.status() == MTLCommandBufferStatus::Completed
                && ffi::read_bytes(&branch.condition, 4).is_ok_and(|bytes| bytes == [0; 4]);
            transfers.prefixes.push(branch.prefix);
            if empty {
                transfers.indexed_indirect_draws -= branch.indexed_draws;
                transfers.clamp_dispatches -= branch.clamps;
                if let Some(ts) = &mut transfers.timestamps {
                    ts.skip(branch.samples);
                }
            } else {
                branch.body.commit();
                self.count.command_buffers_committed(1);
                transfers.prefixes.push(branch.body);
            }
        }
        tail.commit();
        self.count.command_buffers_committed(1);
        tail
    }
}
