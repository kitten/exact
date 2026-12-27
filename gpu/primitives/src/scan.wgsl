var<workgroup> sums: array<u32, 128>;

fn contribution(i: u32) -> u32 {
    if p.base != 0u { return scratch[p.base + i]; }
    let value = field(i);
    if p.operation == 2u { return u32(value != 0u); }
    return value;
}

fn scatter(i: u32) {
    let rank = scratch[i];
    if p.operation == 2u {
        if field(i) != 0u {
            for (var j = 0u; j < p.stride; j++) {
                dst[p.output + rank * p.stride + j] = src[p.start + i * p.stride + j];
            }
        }
    } else {
        dst[p.output + i] = rank + select(0u, field(i), p.operation == 1u);
    }
}

@compute @workgroup_size(128)
fn run(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    if p.stage == 1u {
        if i < p.length { scratch[p.base + i] += scratch[p.parent + i / 128u]; }
        return;
    }
    if p.stage == 2u {
        if i == 0u && p.operation == 2u { dst[p.argument] = scratch[p.total]; }
        if i < p.count { scatter(i); }
        return;
    }

    var value = 0u;
    if i < p.length { value = contribution(i); }
    sums[lane] = value;
    workgroupBarrier();
    for (var step = 1u; step < 128u; step *= 2u) {
        var addend = 0u;
        if lane >= step { addend = sums[lane - step]; }
        workgroupBarrier();
        sums[lane] += addend;
        workgroupBarrier();
    }
    if i < p.length { scratch[p.base + i] = sums[lane] - value; }
    if lane == 127u { scratch[p.parent + i / 128u] = sums[lane]; }
}
