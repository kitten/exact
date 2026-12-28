#![cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
use exact_gpu_device::*;
use exact_gpu_vulkan::VulkanDevice;

#[test]
#[ignore = "requires a Vulkan adapter"]
fn detached_upload_survives_interleaved_submissions_until_destroyed() {
    let mut device = VulkanDevice::new(Capabilities::default()).unwrap();
    let handle = Handle::new(1, 1);
    let mut setup = Frame {
        commands: vec![Command::CreateBuffer(
            handle,
            BufferDesc {
                size: 4,
                usage: BufferUsage::COPY_DST,
            },
        )],
        bytes: vec![],
    };
    device.submit(SubmissionId(1), &setup);
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);
    let upload = Frame {
        commands: vec![Command::WriteBuffer {
            buffer: handle,
            offset: 0,
            bytes: ByteRange {
                offset: 0,
                length: 4,
            },
        }],
        bytes: vec![42; 4],
    };
    let mut work = device.prepare_detached(&upload).unwrap();
    device.submit(SubmissionId(2), &upload);
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);
    #[cfg(debug_assertions)]
    device.reset_counters();
    work.replay(&mut device, SubmissionId(3));
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);
    #[cfg(debug_assertions)]
    assert_eq!(device.counters().validation_entries, 0);
    setup.commands[0] = Command::Destroy(Kind::Buffer, Handle::new(1, 1));
    device.submit(SubmissionId(4), &setup);
    assert_eq!(device.poll()[0].body, ReplyBody::Committed);
    work.replay(&mut device, SubmissionId(5));
    assert!(
        matches!(&device.poll()[0].body, ReplyBody::Refused(r) if r.reason.contains("unknown Buffer"))
    );
}
