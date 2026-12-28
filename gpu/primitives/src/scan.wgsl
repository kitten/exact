var<workgroup> sums: array<u32, 128>;

fn contribution(i: u32) -> u32 {
    if p.base != 0u { return scratch[p.base + i]; }
    if p.operation >= 3u { return u32(zero_bit(record_index(i))); }
    let value = field(i);
    if p.operation == 2u { return u32(value != 0u); }
    return value;
}

fn scatter(i: u32) {
    var rank = scratch[i];
    // In a single block the parent slot holds the total, not an offset.
    if p.length > 128u { rank += scratch[p.parent + i / 128u]; }
    if p.operation >= 3u {
        radix_scatter(i, rank);
    } else if p.operation == 2u {
        if field(i) != 0u { copy_record(i, rank); }
    } else {
        if p.operation == 1u { rank += field(i); }
        dst[p.output + i] = rank;
    }
}

@compute @workgroup_size(128)
fn run(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
       @builtin(local_invocation_index) lane: u32) {
    let group = id.y * grid.x + id.x;
    // Discard padding uniformly before barriers and before multiplying by 128.
    // Empty input still needs group zero to publish a count or identity.
    if group > (max(p.length, 1u) - 1u) / 128u { return; }
    let i = group * 128u + lane;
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
