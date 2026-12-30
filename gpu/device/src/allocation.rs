//! Optional native allocation accounting. No counters on the submit path.
use crate::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryClass {
    Device,
    Shared,
    Sparse,
    /// Memoryless or lazily committed storage. The charge is the reservation.
    Transient,
    /// Supplied by the host. Its allocation belongs to a different owner.
    External,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceAllocation {
    pub kind: Kind,
    pub index: u32,
    pub class: MemoryClass,
    /// Descriptor bytes, including all samples, layers and mip levels.
    pub logical_bytes: u64,
    /// Native reservation charged once across aliases, excluding external memory.
    pub charged_bytes: u64,
    /// Opaque snapshot-local identity. Never a native pointer or driver handle.
    pub backing: u64,
    pub offset: u64,
}

/// A point-in-time observation of a generation without polling or waiting.
/// Allocation sizes need not equal physical residency. Sample at each lifetime
/// boundary to compute a high water mark. Driver totals may include other owners.
#[derive(Default, Clone, Debug, Eq, PartialEq)]
pub struct AllocationSnapshot {
    pub generation: u32,
    pub live: Vec<ResourceAllocation>,
    pub idle_staging_bytes: u64,
    pub in_flight_bytes: u64,
    pub retired_bytes: u64,
    pub auxiliary_bytes: u64,
    pub device_bytes: Option<u64>,
}

/// One allocation or suballocation, keyed by a backend-private storage identity.
pub struct NativeAllocation<K> {
    pub key: K,
    pub offset: u64,
    pub bytes: u64,
    pub class: MemoryClass,
}

impl AllocationSnapshot {
    /// Native allocators give aliases the same range and never partially
    /// overlap two reservations. Charge live handles before retired aliases.
    pub fn record<K: Ord>(
        &mut self,
        table: &ResourceTable,
        live: impl Iterator<Item = (Kind, u32, NativeAllocation<K>)>,
        retired: impl Iterator<Item = NativeAllocation<K>>,
    ) -> Result<(), String> {
        let mut backings = BTreeMap::new();
        let mut ranges = BTreeMap::new();
        let mut charge = |a: NativeAllocation<K>| {
            let id = backings.len() as u64;
            let backing = *backings.entry(a.key).or_insert(id);
            let bytes = if a.class == MemoryClass::External {
                0
            } else if let Some(previous) = ranges.insert((backing, a.offset), a.bytes) {
                if previous != a.bytes {
                    return Err("inconsistent sizes for one native allocation".to_string());
                }
                0
            } else {
                a.bytes
            };
            Ok((backing, bytes))
        };
        let mut rows: Vec<_> = live.collect();
        rows.sort_unstable_by_key(|(k, i, _)| (*k as u32, *i));
        let mut result = Vec::with_capacity(rows.len());
        for (kind, index, a) in rows {
            let logical_bytes = table
                .logical_bytes(kind, index)
                .ok_or("allocation has no matching live buffer or texture descriptor")?;
            let (class, offset) = (a.class, a.offset);
            let (backing, charged_bytes) = charge(a)?;
            result.push(ResourceAllocation {
                kind,
                index,
                class,
                logical_bytes,
                charged_bytes,
                backing,
                offset,
            });
        }
        let mut bytes = 0u64;
        for allocation in retired {
            bytes = bytes
                .checked_add(charge(allocation)?.1)
                .ok_or("retired byte count overflow")?;
        }
        self.generation = table.generation;
        self.live = result;
        self.retired_bytes = bytes;
        Ok(())
    }
}

impl TextureDesc {
    pub(crate) fn logical_bytes(&self, levels: u32) -> Option<u64> {
        (0..levels).try_fold(0u64, |sum, mip| {
            let w = self.size.width.checked_shr(mip)?.max(1);
            let h = self.size.height.checked_shr(mip)?.max(1);
            let bytes = self
                .format
                .row_bytes(w)
                .checked_mul(u64::from(self.format.block_rows(h)))?
                .checked_mul(u64::from(self.array_layers()))?
                .checked_mul(u64::from(self.depth(mip)))?
                .checked_mul(match self.samples {
                    SampleCount::One => 1,
                    #[cfg(not(target_arch = "wasm32"))]
                    SampleCount::Two => 2,
                    SampleCount::Four => 4,
                })?;
            sum.checked_add(bytes)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptor_sizes_cover_small_mips_slices_and_samples() {
        let mut d = atlas_texture(Size {
            width: 7,
            height: 5,
        });
        d.format = Format::Bc7RgbaUnorm;
        d.layers = 2;
        assert_eq!(d.logical_bytes(3), Some(192));
        d.format = Format::R8Unorm;
        d.usage = TextureUsage::VOLUME;
        d.layers = 4;
        assert_eq!(d.logical_bytes(3), Some(153));
        d.layers = 0;
        d.usage = TextureUsage::RENDER_ATTACHMENT;
        d.samples = SampleCount::Four;
        assert_eq!(d.logical_bytes(1), Some(140));
        d.size = Size {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(d.logical_bytes(1), None);
    }

    #[test]
    fn live_aliases_outrank_retired_ranges_and_distinct_offsets_still_count() {
        let mut table = ResourceTable::new(3, Capabilities::default());
        let frame = Frame {
            bytes: vec![],
            commands: (0..2)
                .map(|id| {
                    Command::CreateBuffer(
                        Handle::new(id, 3),
                        BufferDesc {
                            size: 13,
                            usage: BufferUsage::STORAGE,
                        },
                    )
                })
                .collect(),
        };
        table.commit(validate(&frame, &table).unwrap());
        let allocation = |offset| NativeAllocation {
            key: 800,
            bytes: 64,
            offset,
            class: MemoryClass::Device,
        };
        let mut result = AllocationSnapshot::default();
        result
            .record(
                &table,
                (0..2)
                    .rev()
                    .map(|i| (Kind::Buffer, i, allocation(i as u64 * 64))),
                [allocation(0), allocation(128), allocation(128)].into_iter(),
            )
            .unwrap();
        assert_eq!(result.generation, 3);
        assert_eq!(result.retired_bytes, 64);
        assert_eq!(
            result
                .live
                .iter()
                .map(|a| (a.index, a.logical_bytes, a.charged_bytes, a.backing))
                .collect::<Vec<_>>(),
            [(0, 13, 64, 0), (1, 13, 64, 0)]
        );
        let prior = result.clone();
        assert!(
            result
                .record(
                    &table,
                    std::iter::empty(),
                    [
                        allocation(0),
                        NativeAllocation {
                            bytes: 1,
                            ..allocation(0)
                        }
                    ]
                    .into_iter()
                )
                .is_err()
        );
        assert_eq!(result, prior);
    }
}
