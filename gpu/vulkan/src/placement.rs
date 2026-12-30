//! Explicit placement preserves image ownership barriers and buffer range
//! history. Only the native allocator can decide which images may share.
use super::*;

impl<M: Mode> GraphicsQueue<M> {
    pub(super) fn external_texture(&self, id: u32) -> bool {
        #[cfg(target_os = "android")]
        {
            self.layer_memory.contains_key(&id)
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = id;
            false
        }
    }

    /// Submit one frame with optional scratch storage reuse. A rejected plan
    /// returns synchronously, without submission. Poll for the normal device
    /// replies, including staging failures. Counts apply only on commit.
    pub fn submit_with_placement(
        &mut self,
        id: SubmissionId,
        frame: &Frame,
        hints: &[PlacementHint],
    ) -> Result<PlacementReport, Refusal> {
        let mut report = PlacementReport::default();
        if hints.is_empty() {
            self.submit(id, frame);
            return Ok(report);
        }
        let plan = PlacementPlan::checked(frame, hints, |i| self.external_texture(i))?;
        if let Err(refusal) = self.run(
            id,
            frame,
            None,
            Some((&plan, &mut report)),
            #[cfg(feature = "borrowed-presentation")]
            None,
        ) {
            self.reply(id, ReplyBody::Refused(refusal));
            return Ok(PlacementReport::default());
        }
        Ok(report)
    }
}

pub(super) fn count(plan: &PlacementPlan, report: &mut PlacementReport, staged: &Objects) {
    for (&(_, id), object) in staged {
        match object {
            Object::Texture(t) if plan.textures().root(id).is_some_and(|root| root != id) => {
                if t.raw.allocated().reused {
                    report.reused += 1;
                } else {
                    report.fallback += 1;
                }
            }
            Object::Buffer(_) if plan.previous_buffer(id).is_some() => report.reused += 1,
            _ => {}
        }
    }
}
