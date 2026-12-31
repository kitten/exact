use super::*;

#[test]
fn the_timestamp_pool_adapts_to_larger_frames() {
    let raw = MTLCreateSystemDefaultDevice().unwrap();
    if ffi::timestamp_counter_set(&raw).is_none() {
        return;
    }
    let mut pool = Timestamps::new(&raw).unwrap();
    // Return three small slots before requesting a frame beyond their capacity.
    let small = (0..3)
        .map(|_| pool.begin(&raw, 1).unwrap())
        .collect::<Vec<_>>();
    let no_pass = |_, _| panic!("no passes were encoded");
    for slot in small {
        pool.finish_into(&raw, slot, no_pass);
    }
    let large = pool.begin(&raw, 65).unwrap();
    let buffer = large.buffer.clone();
    let passes = large.passes.as_ptr();
    pool.finish_into(&raw, large, no_pass);
    let next = pool.begin(&raw, 65).unwrap();
    assert!(std::ptr::eq(&*buffer, &*next.buffer));
    assert_eq!(passes, next.passes.as_ptr());
}

#[test]
fn concurrent_interval_retires_each_tag_and_counts_time_once() {
    let tags = [2, 3, 4, 5, 6, 7, 8, 9, 10];
    for measured in [Some(73), None] {
        let mut replies = Vec::new();
        let mut emit = |pass, nanos| replies.push((pass, nanos));
        emit_interval(1, &tags, measured, &mut emit);
        emit_interval(11, &[], Some(19), &mut emit);
        assert_eq!(replies.len(), 11);
        assert_eq!(replies[0], (1, measured));
        for (i, &tag) in tags.iter().enumerate() {
            assert_eq!(replies[i + 1], (tag, measured.map(|_| 0)));
        }
        assert_eq!(replies[10], (11, Some(19)));
    }
}
