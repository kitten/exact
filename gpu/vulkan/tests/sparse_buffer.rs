// A single page interval is the common update.
#![allow(clippy::single_range_in_vec_init)]
#[path = "../src/buffer_pages.rs"]
mod buffer_pages;
use buffer_pages::{BufferPageUpdate::*, Pages};

#[test]
fn page_updates_preserve_slots_and_clear_only_new_bytes() {
    let empty = Pages::new(196_612, 65_536, 2).unwrap();
    let (first, clear) = empty.plan(Replace(&[1..3])).unwrap().unwrap();
    assert_eq!(clear, [65536..196608]);
    let initial = first.binds_except(&empty);
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].size, 131072);
    assert!(first.plan(Replace(&[1..3, 2..3])).unwrap().is_none());
    assert!(
        first
            .plan(Delta {
                remove: &[1..2],
                add: &[1..2]
            })
            .unwrap()
            .is_none()
    );
    assert!(first.plan(Replace(&[1..4])).is_err());
    assert!(
        first
            .plan(Delta {
                remove: &[4..5],
                add: &[]
            })
            .is_err()
    );
    let (next, clear) = first
        .plan(Delta {
            remove: &[1..2],
            add: &[3..4],
        })
        .unwrap()
        .unwrap();
    assert_eq!(clear, [196608..196612]);
    let old = first.binds_except(&next);
    let new = next.binds_except(&first);
    assert_eq!(old.len(), 1);
    assert_eq!(new.len(), 1);
    assert_eq!(old[0].resource_offset, 65536);
    assert_eq!(new[0].resource_offset, 196608);
    assert_eq!(new[0].size, 65536);
    assert_eq!(new[0].memory_offset, old[0].memory_offset);
    let (retired, clear) = next.plan(Replace(&[])).unwrap().unwrap();
    assert!(clear.is_empty());
    assert!(retired.plan(Replace(&[])).unwrap().is_none());
    assert!(Pages::new(65536, 65536, 1).is_none());
    assert!(Pages::new(65540, 65536, 0).is_none());
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
#[ignore = "requires a Vulkan adapter with strict sparse buffers"]
fn sparse_storage_retains_and_clears_pages_across_submissions() {
    use exact_gpu_device::*;
    use exact_gpu_vulkan::{
        BufferPageUpdate::{Delta, Replace},
        VulkanDevice,
    };
    use std::time::{Duration, Instant};

    let mut device = if std::env::var_os("EXACT_VULKAN_VALIDATION").is_some() {
        VulkanDevice::with_validation(Capabilities::default())
    } else {
        VulkanDevice::new(Capabilities::default())
    }
    .unwrap();
    let mut desc = BufferDesc {
        size: 1024 * 1024,
        usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    };
    let dense = Handle::new(1, 1);
    assert_eq!(
        device.create_sparse_buffer(dense, desc.clone(), 0).unwrap(),
        None
    );
    assert!(device.update_buffer_pages(dense, Replace(&[])).is_err());
    let stride = device
        .sparse_buffer_page_size(&desc)
        .unwrap()
        .expect("requires strict sparse buffers");
    desc.size = 2 * stride + 4;
    let h = Handle::new(2, 1);
    assert_eq!(
        device.create_sparse_buffer(h, desc, 2).unwrap(),
        Some(stride)
    );
    assert_eq!(
        device
            .enqueue_buffer_pages(h, Replace(&[0..1, 1..2]))
            .unwrap(),
        AtlasEnqueue::Queued
    );
    assert!(device.enqueue_buffer_pages(h, Replace(&[0..3])).is_err());
    let words = [0x11223344u32, 0xfedcba98, 0x12345678];
    let frame = Frame {
        commands: (0..3)
            .map(|i| Command::WriteBuffer {
                buffer: h,
                offset: u64::from(i) * stride,
                bytes: ByteRange {
                    offset: i * 4,
                    length: 4,
                },
            })
            .collect(),
        bytes: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    device.submit(SubmissionId(1), &frame);
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);

    let read = Frame {
        commands: (0u32..3)
            .map(|i| Command::ReadBuffer {
                buffer: h,
                offset: u64::from(i) * stride,
                size: 4,
                into: i.into(),
            })
            .collect(),
        bytes: vec![],
    };
    let check = |device: &mut VulkanDevice, id: u64, expected: [u32; 3]| {
        let id = SubmissionId(id);
        device.submit(id, &read);
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut seen = [false; 3];
        let mut committed = false;
        while !committed || !seen.iter().all(|s| *s) {
            for r in device.poll() {
                assert_eq!(r.submission, id);
                match r.body {
                    ReplyBody::Committed => committed = true,
                    ReplyBody::BufferReadback { id, bytes } => {
                        assert_eq!(bytes, expected[id as usize].to_le_bytes());
                        seen[id as usize] = true;
                    }
                    other => panic!("{other:?}"),
                }
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    };
    check(&mut device, 2, [words[0], words[1], 0]);
    device
        .enqueue_buffer_pages(
            h,
            Delta {
                remove: &[0..1],
                add: &[2..3],
            },
        )
        .unwrap();
    check(&mut device, 3, [0, words[1], 0]);
    for i in 0..8 {
        let a = 2 * (i % 2);
        device
            .enqueue_buffer_pages(h, Replace(&[a..a + 1, 1..2]))
            .unwrap();
    }
    device
        .update_buffer_pages(h, Replace(&[0..1, 1..2]))
        .unwrap();
    check(&mut device, 4, [0, words[1], 0]);
    device.enqueue_buffer_pages(h, Replace(&[])).unwrap();
    device.submit(
        SubmissionId(5),
        &Frame {
            commands: vec![Command::Destroy(Kind::Buffer, Handle::new(2, 1))],
            bytes: vec![],
        },
    );
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);
    assert!(device.enqueue_buffer_pages(h, Replace(&[])).is_err());
}
