use ash::vk;
use std::collections::BTreeMap;

pub(crate) fn compute_family(families: &[vk::QueueFamilyProperties], graphics: u32) -> Option<u32> {
    let bits = families[graphics as usize].timestamp_valid_bits;
    families
        .iter()
        .enumerate()
        .filter(|(i, q)| {
            *i != graphics as usize
                && q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && q.timestamp_valid_bits >= bits
        })
        .min_by_key(|(_, q)| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|(i, _)| i as u32)
}

#[derive(Default)]
pub(crate) struct Access {
    buffers: BTreeMap<u32, bool>,
    images: BTreeMap<u32, bool>,
}

impl Access {
    pub(crate) fn buffer(&mut self, id: u32, write: bool) {
        *self.buffers.entry(id).or_default() |= write;
    }

    pub(crate) fn image(&mut self, id: u32, write: bool) {
        *self.images.entry(id).or_default() |= write;
    }

    pub(crate) fn conflicts(&self, other: &Self) -> bool {
        let hazard = |a: &BTreeMap<u32, bool>, b: &BTreeMap<u32, bool>| {
            a.iter()
                .any(|(id, write)| b.get(id).is_some_and(|w| *w || *write))
        };
        hazard(&self.images, &other.images) || hazard(&self.buffers, &other.buffers)
    }
}

// Each fork signals ready on graphics, then done on compute. Pool resets
// preserve the semaphore, so reserve a full new range after the last join.
pub(crate) fn next_base(base: u64, forks: u64) -> Option<u64> {
    let span = forks.checked_mul(2)?;
    let next = base.checked_add(span)?;
    next.checked_add(span)?;
    Some(next)
}
