// Source of mesh.metallib, which the mesh tests embed. After an edit, rebuild it here:
//   xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=13.0 -c mesh.metal -o mesh.air
//   xcrun --sdk macosx metallib mesh.air -o mesh.metallib && rm mesh.air
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
};
using MeshOut = metal::mesh<VertexOut, void, 3, 1, topology::triangle>;

[[object]] void mesh_obj(constant uint* ind [[buffer(0)]], mesh_grid_properties props) {
    props.set_threadgroups_per_grid(uint3(ind[0] & 0u, 1, 1));
}

[[mesh]] void mesh_main(MeshOut out, constant uint* data [[buffer(0)]]) {
    out.set_primitive_count(0);
    (void)data;
}

[[fragment]] float4 mesh_frag() {
    return float4(1.0);
}
