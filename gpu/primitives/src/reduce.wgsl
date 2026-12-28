fn identity() -> u32 {
    return select(0u, 0xffffffffu, p.operation == 1u);
}

@compute @workgroup_size(128)
fn run(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    var value = identity();
    if i < p.length {
        if p.stage == 0u {
            value = field(i);
        } else {
            value = scratch[p.base + i];
        }
    }
    let result = reduce_block(lane, value);
    if lane == 0u {
        if p.length <= 128u {
            dst[p.output] = result;
        } else {
            scratch[p.parent + i / 128u] = result;
        }
    }
}
