#![cfg(not(exact_baked_shaders))]
use exact_gpu_bake::{SpirvValidator, bake_vulkan, translate_metal};
use exact_gpu_device::*;
use exact_gpu_primitives::TextureHeap;

fn source() -> String {
    TextureHeap::new(0, [7, 2]).unwrap().wgsl()
        + r#"
@group(0) @binding(1) var filtering: sampler;
@group(0) @binding(0) var<storage,read_write> result: array<u32>;
@compute @workgroup_size(10)
fn run(@builtin(local_invocation_index) i: u32) {
    let index = select(i, 0xffffffffu, i == 9u);
    let a = exact_heap_load_0_7(index, vec2i(0), 0, 0);
    let b = exact_heap_sample_0_7(index, filtering, vec2f(0.5), 0, 0.0);
    result[i] = u32(round(a.r * 255.0)) + 256u * u32(round(b.r * 255.0));
}"#
}

#[test]
fn heap_order_matches_host_and_shader() {
    assert!(TextureHeap::new(0, []).is_err());
    assert!(TextureHeap::new(0, [7, 2, 7]).is_err());
    let heap = TextureHeap::new(0, [7, 2]).unwrap();
    let views =
        std::array::from_fn(|i| std::array::from_fn(|j| Handle::new((4 * i + j) as u32, 1)));
    let entries = heap.bindings(views);
    let metal = translate_metal(&source(), &[]).unwrap();
    let layout = heap.layout(Stages::Compute);
    for (i, binding) in [7, 2].into_iter().enumerate() {
        assert_eq!(entries[i].binding, binding);
        assert_eq!(entries[i].resource, BindingResource::TextureHeap(views[i]));
        assert_eq!(layout[i].binding, binding);
        assert_eq!(layout[i].kind, BindingKind::TextureHeap);
        assert!(
            metal.reflection.entries[0]
                .bindings
                .iter()
                .any(|b| b.group == heap.group()
                    && b.binding == binding
                    && b.kind == layout[i].kind
                    && b.visibility == layout[i].visibility)
        );
        assert!(metal.stages[0].bindings.iter().any(|b| b.binding == binding
            && b.binding_array_size == Some(4)
            && b.buffer.is_some()));
    }
    let wrong_width = source().replace("texture_2d_array<f32>, 4>", "texture_2d_array<f32>, 8>");
    assert!(translate_metal(&wrong_width, &[]).is_err());
}

#[test]
#[ignore = "requires SPIRV-Tools 2025.1"]
fn vulkan_matches_metal() {
    let validator = SpirvValidator::open(
        std::env::var_os("EXACT_SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
    )
    .unwrap();
    let vk = bake_vulkan(&source(), &[&[]], &validator).unwrap();
    vk.verify().unwrap();
    assert_eq!(
        vk.reflection,
        translate_metal(&source(), &[]).unwrap().reflection
    );
}

#[test]
fn multiple_heaps_share_one_shader() {
    let mut shader = TextureHeap::new(0, [1]).unwrap().wgsl();
    TextureHeap::new(1, [1, 2])
        .unwrap()
        .append_wgsl(&mut shader);
    shader.push_str(
        r#"
@fragment fn draw() -> @location(0) vec4f {
    return exact_heap_load_0_1(0u, vec2i(0), 0, 0)
         + exact_heap_load_1_1(7u, vec2i(0), 0, 0);
}"#,
    );
    assert_eq!(
        translate_metal(&shader, &[]).unwrap().reflection.entries[0]
            .bindings
            .len(),
        3
    );
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "requires Vulkan and SPIRV-Tools 2025.1"
)]
fn lanes_load_and_sample_across_heaps() {
    use Command::*;
    use std::time::{Duration, Instant};
    let source = source();
    let table = TextureHeap::new(0, [7, 2]).unwrap();
    #[cfg(target_os = "macos")]
    let mut device = exact_gpu_metal::MetalDevice::new(Capabilities::default()).unwrap();
    #[cfg(not(target_os = "macos"))]
    let mut device = exact_gpu_vulkan::VulkanDevice::new(Capabilities::default()).unwrap();
    if !device.supports_texture_heap() {
        return;
    }
    #[cfg(target_os = "macos")]
    device
        .register_shaders(vec![
            exact_gpu_bake::bake_metal(
                &source,
                &[],
                exact_gpu_metal::target(),
                exact_gpu_manifest::MetalMathMode::DefaultFast,
            )
            .unwrap(),
        ])
        .unwrap();
    #[cfg(not(target_os = "macos"))]
    {
        let validator = SpirvValidator::open(
            std::env::var_os("EXACT_SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
        )
        .unwrap();
        let shader = bake_vulkan(&source, &[&[]], &validator).unwrap();
        // SAFETY: The pinned validator checked these exact words in bake_vulkan.
        unsafe { device.register_shaders(vec![shader]) }.unwrap();
    }
    let generation = device.generation();
    let h = Handle::new(0, generation);
    let mut frame = Frame {
        commands: vec![],
        bytes: b"run".to_vec(),
    };
    let views = std::array::from_fn(|i| {
        std::array::from_fn(|j| Handle::new((4 * i + j) as u32, generation))
    });
    for (i, view) in views.as_flattened().iter().enumerate() {
        let offset = frame.bytes.len() as u32;
        frame.bytes.extend([i as u8 + 1, 0, 0, 255]);
        let tex = Handle::new(i as u32, generation);
        frame.commands.extend([
            CreateTexture(
                tex,
                TextureDesc {
                    size: Size {
                        width: 1,
                        height: 1,
                    },
                    layers: 1,
                    samples: SampleCount::One,
                    format: Format::Rgba8Unorm,
                    usage: TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
                },
            ),
            WriteTexture(
                tex,
                Rect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                ByteRange { offset, length: 4 },
                4,
                0,
            ),
            CreateTextureView(*view, tex),
        ]);
    }
    let mut layouts = table.layout(Stages::Compute).to_vec();
    let mut entries = table.bindings(views).to_vec();
    layouts.push(BindingLayout {
        binding: 0,
        kind: BindingKind::StorageReadWrite,
        visibility: Stages::Compute,
    });
    entries.push(Binding {
        binding: 0,
        resource: BindingResource::Buffer(h, 0, 40),
    });
    let sampler = Handle::new(0, generation);
    frame.commands.push(CreateSampler(
        sampler,
        SamplerDesc {
            address: AddressMode::ClampToEdge,
            mag: Filter::Nearest,
            min: Filter::Nearest,
            mipmap: Filter::Nearest,
            compare: None,
        },
    ));
    layouts.push(BindingLayout {
        binding: 1,
        visibility: Stages::Compute,
        kind: BindingKind::Sampler,
    });
    entries.push(Binding {
        binding: 1,
        resource: BindingResource::Sampler(sampler),
    });
    let shader = Handle::new(0, generation);
    let layout = Handle::new(0, generation);
    let group = Handle::new(0, generation);
    let pipeline = Handle::new(0, generation);
    let pl = Handle::new(0, generation);
    frame.commands.extend([
        CreateBuffer(
            h,
            BufferDesc {
                size: 40,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            },
        ),
        CreateBakedShaderModule(
            shader,
            exact_gpu_bake::shader_key(&source).unwrap(),
            Capabilities::default(),
        ),
        CreateBindGroupLayout(layout, layouts),
        CreateBindGroup(group, layout, entries),
        CreatePipelineLayout(pl, vec![layout]),
        CreateComputePipeline(
            pipeline,
            ComputePipelineDesc {
                shader,
                layout: pl,
                entry: ByteRange {
                    offset: 0,
                    length: 3,
                },
            },
        ),
        BeginComputePass(ComputePassDesc {
            pass: 1,
            reads: views.as_flattened().to_vec(),
            writes: vec![],
        }),
        SetComputePipeline(pipeline),
        SetComputeBindGroup(0, group),
        DispatchWorkgroups(1, 1, 1),
        EndComputePass,
        ReadBuffer {
            buffer: h,
            offset: 0,
            size: 40,
            into: 0,
        },
    ]);
    device.submit(SubmissionId(1), &frame);

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        for reply in device.poll() {
            match reply.body {
                ReplyBody::Committed => (),
                ReplyBody::BufferReadback { bytes, .. } => {
                    let expected =
                        [1u32, 2, 3, 4, 5, 6, 7, 8, 0, 0].map(|v| (v * 257).to_le_bytes());
                    assert_eq!(bytes.as_slice(), expected.as_flattened());
                    return;
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(Instant::now() < deadline, "readback timed out");
        std::thread::yield_now();
    }
}
