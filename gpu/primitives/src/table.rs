//! Portable selection among sampled 2D array textures.
use exact_gpu_device::*;

/// N ordinary bindings, each holding one sampled 2D array. The same table
/// generates the shader declarations and the host layout. Each view counts
/// toward the device's sampled texture limit, even if a pass selects only one.
#[derive(Clone, Copy, Debug)]
pub struct TextureTable<const N: usize> {
    group: u32,
    slots: [u32; N],
}

impl<const N: usize> TextureTable<N> {
    /// Slots need not be consecutive. Order defines the indices in the shader.
    pub fn new(group: u32, slots: [u32; N]) -> Result<Self, &'static str> {
        if N == 0
            || slots
                .iter()
                .enumerate()
                .any(|(i, slot)| slots[..i].contains(slot))
        {
            return Err("supply one or more distinct texture binding numbers");
        }
        Ok(Self { group, slots })
    }

    pub fn group(&self) -> u32 {
        self.group
    }

    pub fn layout(&self, visibility: Stages) -> [BindingLayout; N] {
        self.slots.map(|binding| BindingLayout {
            binding,
            visibility,
            kind: BindingKind::TextureArray,
        })
    }

    pub fn bindings(&self, views: [Handle<TextureView>; N]) -> [Binding; N] {
        std::array::from_fn(|i| Binding {
            binding: self.slots[i],
            resource: BindingResource::Texture(views[i]),
        })
    }

    /// Emit exact_load_G_B and exact_sample_G_B where G is the group and
    /// B the first binding. The explicit mip level permits nonuniform indices.
    /// An index outside the table returns transparent black.
    #[cfg(not(exact_baked_shaders))]
    pub fn wgsl(&self) -> String {
        use std::fmt::Write;
        let mut src = String::new();
        let g = self.group;
        let first = self.slots[0];
        for b in self.slots {
            writeln!(
                src,
                "@group({g}) @binding({b}) var exact_map_{g}_{b}: texture_2d_array<f32>;"
            )
            .unwrap();
        }
        for (name, params, op, args) in [
            (
                "load",
                "xy: vec2i, layer: i32, mip: i32",
                "textureLoad",
                "xy, layer, mip",
            ),
            (
                "sample",
                "s: sampler, uv: vec2f, layer: i32, mip: f32",
                "textureSampleLevel",
                "s, uv, layer, mip",
            ),
        ] {
            writeln!(
                src,
                "fn exact_{name}_{g}_{first}(index: u32, {params}) -> vec4f {{\n  switch index {{"
            )
            .unwrap();
            for (i, b) in self.slots.iter().enumerate() {
                writeln!(
                    src,
                    "    case {i}u: {{ return {op}(exact_map_{g}_{b}, {args}); }}"
                )
                .unwrap();
            }
            src.push_str("    default: { return vec4f(0.0); }\n  }\n}\n");
        }
        src
    }
}
