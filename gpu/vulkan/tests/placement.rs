#![cfg(any(target_os = "linux", target_os = "windows"))]
#[path = "../../device/tests/support/placement.rs"]
mod placement;
use exact_gpu_vulkan::VulkanDevice;

#[test]
#[ignore = "requires a Vulkan adapter"]
fn scratch_handoffs_observe_range_barriers_and_initialize_both_resources() {
    let device = VulkanDevice::new(Default::default()).unwrap();
    placement::check(
        device,
        VulkanDevice::submit_with_placement,
        VulkanDevice::allocation_snapshot,
        VulkanDevice::trim_idle_staging,
    );
}
