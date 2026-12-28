use super::*;

impl MetalDevice {
    /// Create a sampled RGBA8 atlas for normal views, uploads and destruction.
    /// Returns the sparse tile dimensions, or None for a zeroed dense texture.
    /// A zero budget explicitly selects dense storage.
    pub fn create_atlas(
        &mut self,
        handle: Handle<Texture>,
        size: Size,
        budget: usize,
    ) -> Result<Option<Size>, String> {
        self.create_atlas_texture(handle, atlas_texture(size), budget)
    }

    /// Sparse Depth32Float tile dimensions in texels, without allocating an atlas.
    /// Allocation can still fall back to dense storage for a particular size or budget.
    pub fn depth_atlas_tile_size(&self) -> Option<Size> {
        if self.lost {
            return None;
        }
        ffi::native("query depth atlas tile size", || {
            ffi::atlas_tile_size(&self.raw, Format::Depth32Float, self.zeros.length())
        })
        .ok()
        .flatten()
    }

    /// Like create_atlas, for a sampled Depth32Float render attachment.
    pub fn create_depth_atlas(
        &mut self,
        handle: Handle<Texture>,
        size: Size,
        budget: usize,
    ) -> Result<Option<Size>, String> {
        self.create_atlas_texture(handle, depth_atlas_texture(size), budget)
    }

    fn create_atlas_texture(
        &mut self,
        handle: Handle<Texture>,
        desc: TextureDesc,
        budget: usize,
    ) -> Result<Option<Size>, String> {
        let frame = Frame {
            commands: vec![Command::CreateTexture(handle, desc.clone())],
            bytes: vec![],
        };
        let (changes, ..) = self.check(&frame).map_err(|r| r.reason)?;
        let sparse = if budget == 0 {
            None
        } else {
            ffi::native("create sparse atlas", || {
                ffi::sparse_atlas(&self.raw, &desc, budget, self.zeros.length())
            })
            .ok()
            .flatten()
        };
        let texture = ffi::native("create atlas", || -> Result<_, String> {
            if let Some((raw, state)) = sparse {
                return Ok(TextureData {
                    layer_backed: false,
                    raw,
                    desc,
                    levels: 1,
                    sparse: Some(Box::new(state)),
                });
            }
            let raw = ffi::texture(&self.raw, &desc, 1).ok_or("dense atlas allocation failed")?;
            let t = TextureData {
                layer_backed: false,
                raw,
                desc,
                levels: 1,
                sparse: None,
            };
            let cmd = self
                .queue
                .commandBuffer()
                .ok_or("atlas command buffer unavailable")?;
            let blit = cmd.blitCommandEncoder().ok_or("atlas clear unavailable")?;
            transfer::clear_texture_mip(&blit, &self.zeros, &t, 0);
            blit.endEncoding();
            finish(&cmd)?;
            Ok(t)
        })??;
        let tile = texture.sparse.as_ref().map(|r| r.residency.tile_size());
        self.resources.insert(
            (Kind::Texture as u32, handle.index),
            Object::Texture(texture),
        );
        self.table.commit(changes);
        self.count.allocations(1);
        Ok(tile)
    }

    /// Replace the entire sparse working set. This maintenance operation waits
    /// for the queue. A successful return makes newly mapped tiles zero-filled.
    pub fn set_atlas_tiles(
        &mut self,
        handle: Handle<Texture>,
        tiles: &[AtlasTile],
    ) -> Result<(), String> {
        self.update_atlas_tiles(handle, AtlasUpdate::Replace(tiles))
    }

    /// Update residency synchronously. New tiles start at zero.
    pub fn update_atlas_tiles(
        &mut self,
        handle: Handle<Texture>,
        update: AtlasUpdate<'_>,
    ) -> Result<(), String> {
        if self.flight.len() >= 3 {
            self.wait_atlas(self.flight[0].serial)?;
        }
        self.enqueue_atlas_tiles(handle, update)?;
        // Even an unchanged working set can still be waiting for an earlier enqueue.
        let Some(flight) = self.flight.iter().rev().find(|f| f.atlas) else {
            return Ok(());
        };
        self.wait_atlas(flight.serial)
    }

    fn wait_atlas(&mut self, serial: u64) -> Result<(), String> {
        let result = ffi::native("wait for atlas", || {
            self.event.waitUntilSignaledValue_timeoutMS(serial, 10_000)
        });
        if !matches!(result, Ok(true)) {
            self.lose_device();
            return Err("Metal atlas update failed or timed out".into());
        }
        self.reap_atlas()
    }

    fn reap_atlas(&mut self) -> Result<(), String> {
        ffi::native("poll atlas", || self.reap(&mut None))??;
        if self.lost {
            return Err("device lost during atlas update".into());
        }
        Ok(())
    }

    /// Schedule mapping and zeroing before subsequent work on this device.
    /// Poll as for normal submissions. At the in-flight limit, retry after
    /// progress. A failed command buffer invalidates the device generation.
    pub fn enqueue_atlas_tiles(
        &mut self,
        handle: Handle<Texture>,
        update: AtlasUpdate<'_>,
    ) -> Result<(), String> {
        self.reap_atlas()?;
        if self.lost || handle.generation != self.generation() {
            return Err("atlas generation is no longer live".into());
        }
        let Some(Object::Texture(t)) = self
            .resources
            .get_mut(&(Kind::Texture as u32, handle.index))
        else {
            return Err("unknown atlas texture".into());
        };
        let current = t
            .sparse
            .as_mut()
            .map(|r| &mut r.residency)
            .ok_or("texture is not a sparse atlas")?;
        let Some(next) = current.plan(update)? else {
            return Ok(());
        };
        if self.flight.len() >= 3 {
            return Err("atlas queue full; poll and retry".into());
        }
        let serial = self
            .serial
            .checked_add(1)
            .ok_or("completion serial exhausted")?;
        let mut submitted = false;
        let result = ffi::native("update atlas", || -> Result<_, String> {
            let cmd = self
                .queue
                .commandBuffer()
                .ok_or("atlas command buffer unavailable")?;
            if self.serial != 0 {
                cmd.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.event), self.serial);
            }
            let remove = current.resident().difference(next.resident()).copied();
            let add = next.resident().difference(current.resident()).copied();
            for (mode, delta) in [
                (MTLSparseTextureMappingMode::Unmap, remove),
                (MTLSparseTextureMappingMode::Map, add.clone()),
            ] {
                if delta.clone().next().is_none() {
                    continue;
                }
                let encoder = cmd
                    .resourceStateCommandEncoder()
                    .ok_or("atlas mapping unavailable")?;
                ffi::map_tiles(&encoder, &t.raw, mode, delta);
                encoder.endEncoding();
            }
            if add.clone().next().is_some() {
                let blit = cmd.blitCommandEncoder().ok_or("atlas clear unavailable")?;
                for tile in add {
                    let rect = next.region(tile).unwrap();
                    let pitch = (rect.width as usize * 4).next_multiple_of(256);
                    ffi::TextureCopy {
                        buffer: &self.zeros,
                        offset: 0,
                        pitch,
                        texture: &t.raw,
                        rect,
                        layer: 0,
                        level: 0,
                    }
                    .encode(&blit, false);
                }
                blit.endEncoding();
            }
            cmd.encodeSignalEvent_value(ProtocolObject::from_ref(&*self.event), serial);
            submitted = true;
            cmd.commit();
            Ok(cmd)
        })
        .and_then(|r| r);
        match result {
            Ok(cmd) => {
                *current = next;
                self.serial = serial;
                self.count.command_buffers_created(1);
                self.count.events_signaled(1);
                self.flight.push_back(InFlight {
                    atlas: true,
                    serial,
                    submission: SubmissionId(0),
                    cmd,
                    transfers: self.transfers_pool.pop().unwrap_or_default(),
                });
                Ok(())
            }
            Err(reason) => {
                // A failed command buffer may have applied only part of the delta.
                if submitted {
                    self.lose_device();
                }
                Err(reason)
            }
        }
    }
}

fn finish(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
    cmd.commit();
    cmd.waitUntilCompleted();
    if cmd.status() == MTLCommandBufferStatus::Completed {
        Ok(())
    } else {
        Err("Metal atlas update failed".into())
    }
}
