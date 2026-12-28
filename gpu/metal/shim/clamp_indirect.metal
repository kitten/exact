#include <metal_stdlib>
using namespace metal;

struct IndirectArgs {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int baseVertex;
    uint firstInstance;
};

struct ClampParams {
    ulong srcOffset;
    uint dstIndex;
    uint maxIndices;
};

kernel void exact_clamp_indexed_indirect(
    device const uchar* src [[buffer(0)]],
    device IndirectArgs* dst [[buffer(1)]],
    constant ClampParams* batch [[buffer(2)]],
    uint lane [[thread_position_in_grid]]
) {
    ClampParams params = batch[lane];
    IndirectArgs a = *reinterpret_cast<device const IndirectArgs*>(src + params.srcOffset);
    ulong end = ulong(a.firstIndex) + ulong(a.indexCount);
    if (end > ulong(params.maxIndices)) {
        a.indexCount = 0u;
        a.instanceCount = 0u;
        a.firstIndex = 0u;
    }
    dst[params.dstIndex] = a;
}
