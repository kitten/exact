#![cfg(not(target_arch = "wasm32"))]
use exact_gpu_device::*;

fn compute(pass: &u32, commands: &mut Vec<Command>) {
    commands.push(Command::BeginComputePass(ComputePassDesc {
        reads: vec![],
        writes: vec![],
        pass: *pass,
    }));
    commands.push(Command::EndComputePass);
}

#[test]
fn parallel_passes_preserve_serial_order_and_reject_cross_worker_state() {
    let input = [8, 2, 7, 1, 4];
    let serial = record_passes(&input, 1.try_into().unwrap(), compute).unwrap();
    let parallel = record_passes(&input, 3.try_into().unwrap(), compute).unwrap();
    assert_eq!(parallel, serial);
    validate(&parallel, &ResourceTable::new(1, Capabilities::default())).unwrap();
    for bad in [0, 1, 2] {
        let error = record_passes(&input, 2.try_into().unwrap(), |pass, commands| {
            compute(pass, commands);
            if *pass == 7 {
                match bad {
                    0 => commands.clear(),
                    1 => {
                        commands.pop();
                    }
                    _ => compute(pass, commands),
                }
            }
        })
        .unwrap_err();
        assert_eq!(error.command_index, 4);
    }
}

#[test]
fn one_batch_records_on_the_caller() {
    let caller = std::thread::current().id();
    for (passes, workers) in [(&[1, 2][..], 1), (&[1][..], 4), (&[][..], 4)] {
        let frame = record_passes(passes, workers.try_into().unwrap(), |pass, commands| {
            assert_eq!(std::thread::current().id(), caller);
            compute(pass, commands);
        })
        .unwrap();
        assert_eq!(frame.commands.len(), 2 * passes.len());
    }
}

#[test]
fn binding_borrows_recorded_commands_and_owned_templates_return_their_storage() {
    let mut device = Recorder::new(1, Capabilities::default());
    let frame = record_passes(&[1], 1.try_into().unwrap(), compute).unwrap();
    let commands = frame.commands.as_ptr();
    for id in [1, 2] {
        let mut bound = CommandTemplate::checked(&mut device, &frame, move |device, id, work| {
            assert_eq!(work.commands.as_ptr(), commands);
            device.submit(id, work);
        })
        .unwrap();
        bound.replay(SubmissionId(id));
        assert_eq!(bound.poll()[0].body, ReplyBody::Committed);
    }
    let owned = CommandTemplate::checked(&mut device, frame, Recorder::submit).unwrap();
    let mut work = owned.into_frame();
    assert_eq!(work.commands.as_ptr(), commands);
    work.commands
        .push(Command::Destroy(Kind::Buffer, Handle::new(1, 1)));
    let refusal = CommandTemplate::checked(&mut device, &work, Recorder::submit)
        .err()
        .unwrap();
    assert_eq!(refusal.command_index, 2);
}
