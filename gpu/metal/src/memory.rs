//! What a device holds, by Metal's own accounting: each resource's
//! `allocatedSize` and the device's `currentAllocatedSize`.
use super::*;

/// Bytes a device holds, by kind. Pipelines, libraries, queues and events
/// have no size of their own; they are in `device` and in no other field.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalMemory {
    /// `currentAllocatedSize`: everything allocated on the device.
    pub device: u64,
    /// Live application textures (a view shares its texture's storage).
    pub textures: u64,
    /// Live application buffers.
    pub buffers: u64,
    /// Upload chunks the belt keeps idle for reuse.
    pub belt_idle: u64,
    /// Upload chunks and readback buffers submissions in flight hold.
    pub in_flight: u64,
    /// Destroyed objects awaiting the completion they wait on.
    pub retired: u64,
    /// Present snapshots of attached surfaces.
    pub snapshots: u64,
    /// The zero buffer textures are cleared from.
    pub zeros: u64,
}

pub(super) fn size<T: MTLResource + ?Sized>(r: &ProtocolObject<T>) -> u64
where
    ProtocolObject<T>: MTLResource,
{
    MTLResource::allocatedSize(r) as u64
}

#[cfg(debug_assertions)]
fn object(o: &Object) -> (u64, u64) {
    match o {
        Object::Buffer(b) => (0, size(&**b)),
        Object::Texture(t) => (size(&*t.raw), 0),
        _ => (0, 0),
    }
}

impl MetalDevice {
    /// Read what this device holds now (development builds).
    #[cfg(debug_assertions)]
    pub fn memory(&self) -> MetalMemory {
        let (mut textures, mut buffers) = (0, 0);
        for o in self.resources.values() {
            let (t, b) = object(o);
            textures += t;
            buffers += b;
        }
        MetalMemory {
            device: self.raw.currentAllocatedSize() as u64,
            textures,
            buffers,
            belt_idle: self.belt.idle_bytes() + self.indirect.idle_bytes(),
            in_flight: self.flight.iter().map(|f| f.transfers.held_bytes()).sum(),
            retired: self
                .retired
                .iter()
                .map(|(_, o)| object(o).0 + object(o).1)
                .sum(),
            snapshots: self
                .layers
                .values()
                .filter_map(|l| l.snapshot.as_deref())
                .map(size)
                .sum(),
            zeros: size(&*self.zeros),
        }
    }
}

impl MetalDevice {
    fn allocation(&self, object: &Object) -> Option<(Kind, NativeAllocation<usize>)> {
        let (kind, key, bytes, class) = match object {
            Object::Buffer(b) => (
                Kind::Buffer,
                Retained::as_ptr(b) as usize,
                size(&**b),
                MemoryClass::Shared,
            ),
            Object::Texture(t) => {
                let (bytes, class) = if t.layer_backed {
                    (0, MemoryClass::External)
                } else if let Some(atlas) = &t.sparse {
                    let clear = if std::ptr::eq(&*atlas.clear, &*self.zeros) {
                        0
                    } else {
                        size(&*atlas.clear)
                    };
                    (atlas.heap.size() as u64 + clear, MemoryClass::Sparse)
                } else if t.desc.usage.contains(TextureUsage::TRANSIENT) {
                    (0, MemoryClass::Transient)
                } else {
                    (size(&*t.raw), MemoryClass::Device)
                };
                // A placement slot retains one MTLTexture across all its occupants.
                (
                    Kind::Texture,
                    Retained::as_ptr(&t.raw) as usize,
                    bytes,
                    class,
                )
            }
            _ => return None,
        };
        Some((
            kind,
            NativeAllocation {
                key,
                bytes,
                class,
                offset: 0,
            },
        ))
    }

    /// Inspect native reservations without draining either command queue.
    pub fn allocation_snapshot(&self) -> Result<AllocationSnapshot, String> {
        if self.lost {
            return Err("device lost; fix: recover before inspecting allocations".into());
        }
        ffi::native("inspect allocations", || {
            let mut result = AllocationSnapshot {
                idle_staging_bytes: self.belt.idle_bytes(),
                in_flight_bytes: self.flight.iter().map(|f| f.transfers.held_bytes()).sum(),
                auxiliary_bytes: self.indirect.idle_bytes()
                    + size(&*self.zeros)
                    + self
                        .layers
                        .values()
                        .filter_map(|l| l.snapshot.as_deref())
                        .map(size)
                        .sum::<u64>(),
                device_bytes: Some(self.raw.currentAllocatedSize() as u64),
                ..Default::default()
            };
            result.record(
                &self.table,
                self.resources
                    .iter()
                    .filter_map(|(&(_, i), o)| self.allocation(o).map(|(k, a)| (k, i, a))),
                self.retired
                    .iter()
                    .filter_map(|(_, o)| self.allocation(o).map(|(_, a)| a)),
            )?;
            Ok(result)
        })?
    }

    /// Drop only completed upload pages, returning the released allocation bytes.
    /// Use at a loading boundary. Subsequent uploads may allocate new pages.
    pub fn trim_idle_staging(&mut self) -> u64 {
        let bytes = self.belt.idle_bytes();
        self.belt.trim_idle();
        bytes
    }
}

#[cfg(all(test, debug_assertions, any(target_os = "macos", target_env = "sim")))]
mod tests {
    use super::*;

    #[test]
    fn snapshot_does_not_reap_and_trim_only_releases_completed_chunks() {
        let mut d = MetalDevice::new(Capabilities::default()).unwrap();
        let buffer = Handle::new(5, 1);
        let texture = Handle::new(5, 1);
        let mut f = Frame {
            commands: vec![
                Command::CreateBuffer(
                    buffer,
                    BufferDesc {
                        size: 4,
                        usage: BufferUsage::COPY_DST,
                    },
                ),
                Command::CreateTexture(
                    texture,
                    atlas_texture(Size {
                        width: 8,
                        height: 8,
                    }),
                ),
                Command::CreateTextureView(Handle::new(5, 1), texture),
                Command::WriteBuffer {
                    buffer,
                    offset: 0,
                    bytes: ByteRange {
                        offset: 0,
                        length: 4,
                    },
                },
            ],
            bytes: vec![159; 4],
        };
        d.hold_completion_at(Some(0));
        d.submit(SubmissionId(1), &f);
        assert_eq!(d.poll()[0].body, ReplyBody::Committed);
        let snapshot = d.allocation_snapshot().unwrap();
        assert_eq!(
            snapshot
                .live
                .iter()
                .map(|r| (r.kind, r.index, r.logical_bytes))
                .collect::<Vec<_>>(),
            [(Kind::Buffer, 5, 4), (Kind::Texture, 5, 256)]
        );
        assert!(
            snapshot
                .live
                .iter()
                .all(|r| r.charged_bytes >= r.logical_bytes)
        );
        assert!(snapshot.in_flight_bytes > 0);
        assert_eq!(d.trim_idle_staging(), 0);
        f.commands = vec![Command::Destroy(Kind::Buffer, Handle::new(5, 1))];
        d.submit(SubmissionId(2), &f);
        assert_eq!(d.poll()[0].body, ReplyBody::Committed);
        let second = d.allocation_snapshot().unwrap();
        assert_eq!(second.live.len(), 1);
        assert_eq!(second.retired_bytes, snapshot.live[0].charged_bytes);
        d.hold_completion_at(None);
        assert!(d.event.waitUntilSignaledValue_timeoutMS(d.serial, 5000));
        assert!(d.poll().is_empty());
        let final_state = d.allocation_snapshot().unwrap();
        assert_eq!(final_state.retired_bytes, 0);
        assert_eq!(final_state.in_flight_bytes, 0);
        assert!(final_state.idle_staging_bytes > 0);
        assert_eq!(d.trim_idle_staging(), final_state.idle_staging_bytes);
        assert_eq!(d.trim_idle_staging(), 0);
    }
}
