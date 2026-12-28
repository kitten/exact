//! Sparse depth needs a queue that can bind pages and defined reads from holes.
use ash::vk;
use exact_gpu_device::{AtlasResidency, AtlasTile, Size};
use std::collections::{BTreeMap, BTreeSet};

pub fn supported(
    features: &vk::PhysicalDeviceFeatures,
    properties: &vk::PhysicalDeviceSparseProperties,
    queue: vk::QueueFlags,
) -> bool {
    features.sparse_binding != 0
        && features.sparse_residency_image2_d != 0
        && properties.residency_non_resident_strict != 0
        && queue.contains(vk::QueueFlags::SPARSE_BINDING)
}

pub struct Pages {
    pub state: AtlasResidency,
    slots: BTreeMap<AtlasTile, usize>,
    stride: u64,
}

impl Pages {
    pub fn new(
        size: Size,
        budget: usize,
        stride: u64,
        requirements: &[vk::SparseImageMemoryRequirements],
    ) -> Option<Self> {
        // Separate metadata and opaque mip tails require additional bindings.
        let [req] = requirements else { return None };
        let props = req.format_properties;
        if props.aspect_mask != vk::ImageAspectFlags::DEPTH || req.image_mip_tail_first_lod == 0 {
            return None;
        }
        let tile = Size {
            width: props.image_granularity.width,
            height: props.image_granularity.height,
        };
        let state = AtlasResidency::new(size, tile, budget).ok()?;
        let count = u64::from(size.width.div_ceil(tile.width))
            * u64::from(size.height.div_ceil(tile.height));
        (count > budget as u64).then_some(Self {
            state,
            slots: BTreeMap::new(),
            stride,
        })
    }

    pub fn binds_except(&self, other: &Self) -> Vec<vk::SparseImageMemoryBind> {
        self.state
            .resident()
            .difference(other.state.resident())
            .map(|&tile| {
                let r = self.state.region(tile).unwrap();
                vk::SparseImageMemoryBind::default()
                    .subresource(
                        vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::DEPTH),
                    )
                    .offset(vk::Offset3D {
                        x: r.x as i32,
                        y: r.y as i32,
                        z: 0,
                    })
                    .extent(vk::Extent3D {
                        width: r.width,
                        height: r.height,
                        depth: 1,
                    })
                    .memory_offset(self.slots[&tile] as u64 * self.stride)
            })
            .collect()
    }

    pub fn replace(&self, tiles: &[AtlasTile]) -> Result<Self, String> {
        let state = self.state.with_tiles(tiles)?;
        let mut slots = self.slots.clone();
        slots.retain(|tile, _| state.resident().contains(tile));
        let used: BTreeSet<_> = slots.values().copied().collect();
        let free = (0..).filter(|i| !used.contains(i));
        for (&tile, slot) in state.resident().difference(self.state.resident()).zip(free) {
            slots.insert(tile, slot);
        }
        Ok(Self {
            state,
            slots,
            stride: self.stride,
        })
    }
}
