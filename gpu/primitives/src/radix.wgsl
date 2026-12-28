// Ping-pong indices after the scan hierarchy. Only the final partition
// moves payload words, regardless of the record stride.
fn indices(parity: u32) -> u32 {
    return p.total + 1u + parity * p.count;
}

fn record_index(i: u32) -> u32 {
    if p.argument == 0u { return i; }
    return scratch[indices(p.argument & 1u) + i];
}

fn zero_bit(index: u32) -> bool {
    return ((field(index) >> p.argument) & 1u) == 0u;
}

fn copy_record(index: u32, rank: u32) {
    for (var j = 0u; j < p.stride; j++) {
        dst[p.output + rank * p.stride + j] = src[p.start + index * p.stride + j];
    }
}

fn radix_scatter(i: u32, zeros_before: u32, zero: bool, total: u32) {
    let index = record_index(i);
    let ones_before = i - zeros_before;
    let rank = select(total + ones_before, zeros_before, zero);
    if p.operation == 4u {
        copy_record(index, rank);
    } else {
        scratch[indices(1u - (p.argument & 1u)) + rank] = index;
    }
}
