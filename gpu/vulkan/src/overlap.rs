//! Fork after the primary queue has prepared the dispatch's resources.
//! Keep layout transitions and clears on graphics. A pass with barriers
//! between dispatches stays there too.
use crate::*;

#[derive(Debug, PartialEq)]
pub(crate) struct Fork {
    pub start: usize,
    pub join: usize,
}

use crate::queue_policy::Access;
impl Access {
    fn pass(commands: &[Command], r: &Resources<'_>) -> (Self, usize, usize) {
        use Command::*;
        let mut a = Access::default();
        let image = |v: &Handle<TextureView>| r.view(v.index).texture_index;
        match &commands[0] {
            BeginComputePass(p) => {
                for v in &p.reads {
                    a.image(image(v), false);
                }
                for v in &p.writes {
                    a.image(image(v), true);
                }
            }
            BeginRenderPass(p) => {
                for v in &p.reads {
                    a.image(v.index, false);
                }
                for c in &p.colors {
                    a.image(image(&c.view), true);
                    if let Some(v) = &c.resolve {
                        a.image(image(v), true);
                    }
                }
                if let Some(d) = &p.depth {
                    a.image(image(&d.view), true);
                }
            }
            _ => unreachable!(),
        }
        let mut dispatches = 0;
        for (i, c) in commands.iter().enumerate().skip(1) {
            match c {
                EndComputePass | EndRenderPass => return (a, i + 1, dispatches),
                SetBindGroup(_, h)
                | SetBindGroupOffsets(_, h, _)
                | SetComputeBindGroup(_, h)
                | SetComputeBindGroupOffsets(_, h, _) => {
                    let g = r.group(h.index);
                    for (id, _, _, write) in g.buffer_ranges(g.offsets(c)) {
                        a.buffer(id, write);
                    }
                    for v in &g.images {
                        a.image(v.texture, v.storage);
                    }
                }
                DispatchWorkgroups(..) => dispatches += 1,
                DispatchWorkgroupsIndirect(h, _) => {
                    dispatches += 1;
                    a.buffer(h.index, false);
                }
                MultiDrawIndirectCount(h, _, n, ..)
                | MultiDrawIndexedIndirectCount(h, _, n, ..) => {
                    a.buffer(h.index, false);
                    a.buffer(n.index, false);
                }
                SetIndexBuffer(h, ..)
                | SetVertexBuffer(_, h, ..)
                | DrawIndirect(h, _)
                | DrawIndexedIndirect(h, _) => a.buffer(h.index, false),
                _ => {}
            }
        }
        unreachable!("validated pass")
    }
}

pub(crate) fn plan(
    frame: &Frame,
    r: &Resources<'_>,
    ids: &std::collections::BTreeSet<u32>,
) -> Vec<Fork> {
    use Command::*;
    let mut forks = vec![];
    let commands = &frame.commands;
    let mut i = 0;
    while let Some(c) = commands.get(i) {
        if matches!(c, Present { .. }) {
            break;
        }
        if let BeginComputePass(p) = c
            && ids.contains(&p.pass)
        {
            let (side, length, dispatches) = Access::pass(&commands[i..], r);
            let start = i;
            i += length;
            if dispatches != 1 {
                continue;
            }
            let mut join = i;
            // Destroy ends the proof for a physical slot. Stop at every
            // lifetime boundary and transfer, including implicit clears.
            while matches!(
                commands.get(join),
                Some(BeginComputePass(_) | BeginRenderPass(_))
            ) {
                let (next, length, _) = Access::pass(&commands[join..], r);
                if side.conflicts(&next) {
                    break;
                }
                join += length;
            }
            if join > i {
                forks.push(Fork { start, join });
                i = join;
            }
        } else {
            i += 1;
        }
    }
    forks
}
