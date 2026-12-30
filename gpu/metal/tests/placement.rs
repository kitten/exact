#![cfg(target_os = "macos")]
#[path = "../../device/tests/support/placement.rs"]
mod placement;
use exact_gpu_metal::MetalDevice;

#[test]
fn scratch_handoffs_clear_in_command_order_with_async_enabled() {
    let mut device = MetalDevice::new(Default::default()).unwrap();
    device.set_async_compute(Some(|_| true));
    placement::check(
        device,
        MetalDevice::submit_with_placement,
        MetalDevice::allocation_snapshot,
        MetalDevice::trim_idle_staging,
    );
}
