//! One native fixture exercises both handoffs. Read back the predecessor
//! as well as the new resource to catch a clear issued in the wrong order.
use exact_gpu_device::*;
use std::time::{Duration, Instant};

pub fn check<D: Device>(
    mut device: D,
    submit: fn(&mut D, SubmissionId, &Frame, &[PlacementHint]) -> Result<PlacementReport, Refusal>,
    snapshot: fn(&D) -> Result<AllocationSnapshot, String>,
    trim: fn(&mut D) -> u64,
) {
    use Command::*;
    let b = |i| Handle::new(i, device.generation());
    let t = |i| Handle::new(i, device.generation());
    let data = ByteRange {
        offset: 0,
        length: 256,
    };
    let mut f = Frame {
        commands: vec![],
        bytes: vec![165; 256],
    };
    for i in 0..2 {
        f.commands.push(CreateTexture(
            t(i),
            atlas_texture(Size {
                width: 8,
                height: 8,
            }),
        ));
        f.commands.push(CreateBuffer(
            b(i),
            BufferDesc {
                size: 256,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            },
        ));
        if i == 0 {
            f.commands.push(WriteBuffer {
                buffer: b(i),
                offset: 0,
                bytes: data,
            });
            f.commands.push(WriteTexture(
                t(i),
                Rect {
                    x: 0,
                    y: 0,
                    width: 8,
                    height: 8,
                },
                data,
                32,
                0,
            ));
        }
        f.commands.extend([
            ReadBuffer {
                buffer: b(i),
                offset: 0,
                size: 256,
                into: u64::from(i) * 2,
            },
            ReadTexture {
                texture: t(i),
                into: u64::from(i) * 2 + 1,
            },
            Destroy(Kind::Buffer, Handle::new(i, device.generation())),
            Destroy(Kind::Texture, Handle::new(i, device.generation())),
        ]);
    }
    let mut hints = TexturePlacements::hints(&f);
    assert_eq!(hints, [PlacementHint::Texture(t(0), t(1))]);
    hints.push(PlacementHint::Buffer(b(0), b(1)));
    let invalid = PlacementHint::Buffer(b(1), b(0));
    assert!(submit(&mut device, SubmissionId(1), &f, &[invalid]).is_err());
    assert!(device.poll().is_empty());
    assert!(snapshot(&device).unwrap().live.is_empty());
    // Valid handoffs cannot make an invalid frame count as placed.
    f.commands
        .push(Destroy(Kind::Buffer, Handle::new(9, device.generation())));
    let refused = submit(&mut device, SubmissionId(2), &f, &hints).unwrap();
    assert_eq!(refused, PlacementReport::default());
    let replies = device.poll();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].submission, SubmissionId(2));
    assert!(matches!(replies[0].body, ReplyBody::Refused(_)));
    assert!(snapshot(&device).unwrap().live.is_empty());
    f.commands.pop();
    let report = submit(&mut device, SubmissionId(3), &f, &hints).unwrap();
    assert_eq!(report.reused + report.fallback, 2);
    assert!(report.reused >= 1);
    let mut received = [false; 4];
    let mut committed = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !committed || !received.iter().all(|yes| *yes) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for handoff readbacks {received:?}"
        );
        for reply in device.poll() {
            assert_eq!(reply.submission, SubmissionId(3));
            match reply.body {
                ReplyBody::Committed => {
                    assert!(!committed);
                    committed = true;
                }
                ReplyBody::Readback { id, bytes, .. } | ReplyBody::BufferReadback { id, bytes } => {
                    assert!(!std::mem::replace(&mut received[id as usize], true));
                    assert_eq!(
                        bytes,
                        vec![if id < 2 { 165 } else { 0 }; 256],
                        "readback {id}"
                    );
                }
                other => panic!("placement submission failed: {other:?}"),
            }
        }
        std::thread::yield_now();
    }
    let result = snapshot(&device).unwrap();
    assert!(result.live.is_empty());
    assert_eq!(result.retired_bytes, 0);
    assert!(result.idle_staging_bytes > 0);
    assert_eq!(trim(&mut device), result.idle_staging_bytes);
    assert_eq!(trim(&mut device), 0);
}
