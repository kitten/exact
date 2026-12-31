//! On-demand Vulkan allocation bookkeeping. All byte charges are per
//! suballocation. The driver's total and the residency of lazy pages are unknown.
use super::*;
mod totals;

fn allocation(object: &Object) -> Option<(Kind, NativeAllocation<vk::DeviceMemory>)> {
    match object {
        Object::Buffer(b) => Some((Kind::Buffer, b.allocation())),
        Object::Texture(t) => Some((
            Kind::Texture,
            match &t.raw {
                resources::TextureImage::Allocated(i) => i.allocation(),
                resources::TextureImage::Transient(i) => i.allocation(),
            },
        )),
        _ => None,
    }
}

impl<M: Mode> GraphicsQueue<M> {
    /// Inspect native reservations without polling or waiting for the queue.
    pub fn allocation_snapshot(&self) -> Result<AllocationSnapshot, String> {
        if self.is_lost() {
            return Err("device lost; fix: recover before inspecting allocations".into());
        }
        let mut result = AllocationSnapshot {
            idle_staging_bytes: self.belt.idle_bytes(),
            in_flight_bytes: self.flight.iter().map(|f| f.transfers.held_bytes()).sum(),
            ..Default::default()
        };
        result.record(
            &self.table,
            self.objects
                .iter()
                .filter_map(|(&(_, index), o)| allocation(o).map(|(k, a)| (k, index, a))),
            self.retired
                .iter()
                .filter_map(|(_, o)| allocation(o).map(|(_, a)| a)),
        )?;
        let lazy: BTreeMap<_, _> = self
            .objects
            .values()
            .chain(self.retired.iter().map(|(_, o)| o))
            .filter_map(allocation)
            .filter(|(_, a)| a.class == MemoryClass::Transient)
            .map(|(_, a)| (a.key, a.bytes))
            .collect();
        let (allocated, reserved) = self.cx.pool_bytes();
        // Acceleration structures have dedicated device-address allocations outside both pools.
        let rays = self.rays.as_ref().map_or(0, |s| s.reserved);
        totals::totals(
            &mut result,
            allocated + rays,
            reserved + rays,
            lazy.values().sum(),
        )?;
        Ok(result)
    }

    /// Return completed staging ranges to the allocator, preserving transfers
    /// awaiting a fence and the queue's upload and readback policy.
    pub fn trim_idle_staging(&mut self) -> u64 {
        self.belt.trim_idle()
    }
}
