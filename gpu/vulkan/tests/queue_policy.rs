#[path = "../src/queue_policy.rs"]
mod policy;
use ash::vk;
use policy::{Access, compute_family};

#[test]
fn async_family_prefers_compute_only_and_preserves_timestamp_precision() {
    let graphics = vk::QueueFamilyProperties::default()
        .queue_flags(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        .queue_count(2)
        .timestamp_valid_bits(48);
    let side = graphics.queue_flags(vk::QueueFlags::COMPUTE);
    assert_eq!(compute_family(&[graphics], 0), None);
    assert_eq!(
        compute_family(
            &[graphics, side.queue_count(0), side.timestamp_valid_bits(32)],
            0
        ),
        None
    );
    assert_eq!(compute_family(&[graphics, graphics, side], 0), Some(2));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_shared_reads_cross_a_fork() {
        for image in [false, true] {
            for write in [false, true] {
                for other in [false, true] {
                    let mut a = Access::default();
                    let mut b = Access::default();
                    let bind = if image { Access::image } else { Access::buffer };
                    bind(&mut a, 1, write);
                    bind(&mut a, 1, false);
                    bind(&mut b, 2, true);
                    assert!(!a.conflicts(&b));
                    bind(&mut b, 1, other);
                    assert_eq!(a.conflicts(&b), write || other);
                }
            }
        }
    }
}
