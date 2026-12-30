use exact_gpu_device::AllocationSnapshot;

// Allocators include queue-owned suballocations, such as internal work
// buffers, that have no command handle. Free block space counts only in
// the reservation. Lazy attachments bypass both pools.
pub(super) fn totals(
    snapshot: &mut AllocationSnapshot,
    allocated: u64,
    reserved: u64,
    lazy: u64,
) -> Result<(), String> {
    let tracked = snapshot.live.iter().map(|r| r.charged_bytes).sum::<u64>()
        + snapshot.retired_bytes
        + snapshot.idle_staging_bytes
        + snapshot.in_flight_bytes;
    snapshot.auxiliary_bytes = (allocated + lazy)
        .checked_sub(tracked)
        .ok_or("Vulkan snapshot charges more than the allocator owns")?;
    snapshot.device_bytes = Some(reserved + lazy);
    Ok(())
}

#[test]
fn pool_slack_and_lazy_memory_are_charged_once() {
    let mut snapshot = AllocationSnapshot {
        retired_bytes: 256,
        idle_staging_bytes: 64,
        in_flight_bytes: 128,
        ..Default::default()
    };
    totals(&mut snapshot, 352, 1024, 128).unwrap();
    assert_eq!(snapshot.auxiliary_bytes, 32);
    assert_eq!(snapshot.device_bytes, Some(1152));
    assert!(totals(&mut snapshot, 319, 1024, 128).is_err());
}
