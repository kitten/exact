use super::*;

#[path = "../metal_tool.rs"]
mod metal_tool;

const fn program() -> MeshProgram {
    MeshProgram {
        vertex: "portable",
        compute: Some(("produce", "produce_grid")),
        library: &[1],
        object: Some("object"),
        mesh: "mesh",
        fragment: None,
        object_buffers: &[MeshBuffer::Indirect { minimum: 16 }],
        mesh_buffers: &[MeshBuffer::Binding {
            group: 7,
            binding: 2,
            minimum: 8,
        }],
        fragment_buffers: &[],
        object_threads: 32,
        mesh_threads: 32,
        payload_bytes: 16,
        max_mesh_groups: 1,
        grid_offset: 16,
    }
}

#[test]
fn mesh_producer_validates_the_selected_workgroup_and_binding_size() {
    let variant = exact_gpu_bake::bake_metal(
        "@group(0) @binding(0) var<storage,read> data: array<u32, 16>;
         @compute @workgroup_size(1) fn produce() {}
         @compute @workgroup_size(1) fn produce_grid() { let x = data[0]; }
         @compute @workgroup_size(2) fn larger_grid() {}",
        &[],
        crate::target(),
        exact_gpu_manifest::MetalMathMode::Safe,
    )
    .unwrap();
    let key = variant.key;
    let shader = Handle::new(0, 1);
    let group = Handle::new(0, 1);
    let layout = Handle::new(0, 1);
    let frame = Frame {
        bytes: b"produce".to_vec(),
        commands: vec![
            Command::CreateBakedShaderModule(shader, key, Capabilities::default()),
            Command::CreateBindGroupLayout(
                group,
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Compute,
                    kind: BindingKind::StorageRead,
                }],
            ),
            Command::CreatePipelineLayout(layout, vec![group]),
            Command::CreateComputePipeline(
                Handle::new(0, 1),
                ComputePipelineDesc {
                    layout,
                    shader,
                    entry: ByteRange {
                        offset: 0,
                        length: 7,
                    },
                },
            ),
        ],
    };
    let mut device = MetalDevice::new(Capabilities::default()).unwrap();
    device.register_shaders(vec![variant]).unwrap();
    assert!(device.check(&frame).unwrap().2.is_empty());
    const MATCH: &[MeshProgram] = &[program()];
    const MISMATCH: &[MeshProgram] = &[MeshProgram {
        compute: Some(("produce", "larger_grid")),
        ..program()
    }];
    assert!(device.mesh_programs.set(key, key, MISMATCH));
    let refusal = device.check(&frame).expect_err("different workgroup");
    assert_eq!(refusal.command_index, 3);
    assert!(refusal.reason.contains("workgroup size differs"));
    assert!(device.mesh_programs.set(key, key, MATCH));
    assert_eq!(&*device.check(&frame).unwrap().2[&0], &[((0, 0), 64)]);
}

#[test]
fn mesh_lookup_scopes_the_draw_and_its_grid_producer_independently() {
    const FIRST: &[MeshProgram] = &[program()];
    const SECOND: &[MeshProgram] = &[MeshProgram {
        mesh: "mesh2",
        compute: Some(("produce", "produce_grid2")),
        ..program()
    }];
    let a = ShaderKey([1; 32]);
    let b = ShaderKey([2; 32]);
    let mut programs = Programs {
        legacy: FIRST,
        ..Programs::default()
    };
    assert!(programs.draw(b, b"portable").is_some());
    assert_eq!(programs.compute(a, b"produce"), b"produce_grid");
    assert!(programs.set(a, b, FIRST));
    assert!(programs.draw(b, b"portable").is_none());
    assert_eq!(programs.compute(a, b"produce"), b"produce");
    assert!(!programs.set(b, b, SECOND));
    assert!(programs.draw(b, b"portable").is_none());
    assert!(programs.set(b, a, SECOND));
    assert_eq!(programs.draw(a, b"portable").unwrap().mesh, "mesh");
    assert_eq!(programs.draw(b, b"portable").unwrap().mesh, "mesh2");
    assert_eq!(programs.compute(a, b"produce"), b"produce_grid2");
    assert_eq!(programs.compute(b, b"produce"), b"produce_grid");
    assert!(programs.set(b, a, &[]));
    assert_eq!(programs.compute(a, b"produce"), b"produce");
    assert_eq!(programs.compute(b, b"produce"), b"produce_grid");
}

#[test]
fn mesh_registration_rejects_ambiguous_entries_and_invalid_slots() {
    assert!(valid(&[program()]));
    assert!(valid(&[MeshProgram {
        compute: None,
        object: None,
        object_buffers: &[],
        payload_bytes: 0,
        fragment: Some("frag"),
        ..program()
    }]));
    assert!(!valid(&[program(), program()]));
    assert!(!valid(&[
        program(),
        MeshProgram {
            vertex: "other",
            ..program()
        }
    ]));
    assert!(!valid(&[MeshProgram {
        grid_offset: 3,
        ..program()
    }]));
    assert!(!valid(&[MeshProgram {
        object: None,
        ..program()
    }]));
    assert!(!valid(&[MeshProgram {
        mesh_buffers: &[MeshBuffer::Binding {
            group: 8,
            binding: 0,
            minimum: 4,
        }],
        ..program()
    }]));
    for invalid in [
        MeshProgram {
            vertex: "bad\0vs",
            ..program()
        },
        MeshProgram {
            mesh: "bad\0mesh",
            ..program()
        },
        MeshProgram {
            object: Some(""),
            ..program()
        },
        MeshProgram {
            object: Some("bad\0obj"),
            ..program()
        },
        MeshProgram {
            fragment: Some(""),
            ..program()
        },
        MeshProgram {
            fragment: Some("bad\0frag"),
            ..program()
        },
        MeshProgram {
            compute: Some(("", "produce_grid")),
            ..program()
        },
        MeshProgram {
            compute: Some(("produce", "")),
            ..program()
        },
        MeshProgram {
            compute: Some(("pro\0duce", "produce_grid")),
            ..program()
        },
        MeshProgram {
            compute: Some(("produce", "produce\0grid")),
            ..program()
        },
        MeshProgram {
            compute: Some(("produce", "produce")),
            ..program()
        },
    ] {
        assert!(!valid(&[invalid]));
    }
}

const MESH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct VertexOut { float4 position [[position]]; };
using MeshOut = metal::mesh<VertexOut, void, 3, 1, topology::triangle>;
[[object]] void mesh_obj(
    constant uint* ind [[buffer(0)]],
    mesh_grid_properties props) {
    props.set_threadgroups_per_grid(uint3(ind[0] & 0u, 1, 1));
}
[[mesh]] void mesh_main(
    MeshOut out,
    constant uint* data [[buffer(0)]]) {
    out.set_primitive_count(0);
    (void)data;
}
[[fragment]] float4 mesh_frag() {
    return float4(1.0);
}
"#;

const MESH_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> params: array<vec4f, 4>;
@vertex fn vs_mesh(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return params[i & 3u];
}
@vertex fn vs_portable(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return params[i & 3u];
}
@fragment fn fs() -> @location(0) vec4f {
    return vec4f(1.0);
}
"#;

fn mesh_library() -> &'static [u8] {
    static LIB: std::sync::OnceLock<&'static [u8]> = std::sync::OnceLock::new();
    LIB.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!(
            "exact-metal-mesh-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("mesh.metal");
        let air = dir.join("mesh.air");
        let lib = dir.join("mesh.metallib");
        std::fs::write(&src, MESH_MSL).unwrap();
        let run = |args: &[&str]| {
            metal_tool::run("macosx", args, |key| std::env::var_os(key)).unwrap();
        };
        run(&[
            "metal",
            "-std=metal3.0",
            "-mmacosx-version-min=13.0",
            "-c",
            src.to_str().unwrap(),
            "-o",
            air.to_str().unwrap(),
        ]);
        run(&[
            "metallib",
            air.to_str().unwrap(),
            "-o",
            lib.to_str().unwrap(),
        ]);
        let bytes = std::fs::read(&lib).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        bytes.leak()
    })
}

fn baked_mesh_variant() -> BakedMetalVariant {
    exact_gpu_bake::bake_metal(
        MESH_WGSL,
        &[],
        crate::target(),
        exact_gpu_manifest::MetalMathMode::Safe,
    )
    .unwrap()
}

fn h<T>(index: u32) -> Handle<T> {
    Handle::new(index, 1)
}

fn range(bytes: &mut Vec<u8>, text: &str) -> ByteRange {
    let offset = bytes.len() as u32;
    bytes.extend_from_slice(text.as_bytes());
    ByteRange {
        offset,
        length: text.len() as u32,
    }
}

fn render_pipeline_desc(
    bytes: &mut Vec<u8>,
    vertex: &str,
    fragment: &str,
    layout: Handle<PipelineLayout>,
    shader: Handle<ShaderModule>,
    depth: Option<DepthState>,
) -> PipelineDesc {
    PipelineDesc {
        layout,
        shader,
        vertex_entry: range(bytes, vertex),
        fragment_entry: Some(range(bytes, fragment)),
        vertices: vec![],
        targets: vec![ColorTarget {
            format: Format::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        }],
        depth,
        topology: Topology::TriangleList,
        strip_index: None,
        samples: SampleCount::One,
        cull: Cull::None,
        front: FrontFace::Ccw,
    }
}

fn pass_desc(
    pass: u32,
    color: Handle<TextureView>,
    depth: Option<Handle<TextureView>>,
) -> PassDesc {
    PassDesc {
        pass,
        colors: vec![ColorAttachment {
            view: color,
            resolve: None,
            load: ColorLoad::Clear([Scalar(0); 4]),
            store: Store::Discard,
        }],
        depth: depth.map(|view| DepthAttachment {
            view,
            load: DepthLoad::Clear(Scalar(0)),
            store: Store::Discard,
        }),
        reads: vec![],
    }
}

fn mesh_test_programs(
    grid_offset: u64,
    indirect_min: u64,
    binding_group: u32,
    binding_min: u64,
) -> &'static [MeshProgram] {
    Box::leak(Box::new([MeshProgram {
        vertex: "vs_mesh",
        compute: None,
        library: mesh_library(),
        object: Some("mesh_obj"),
        mesh: "mesh_main",
        fragment: Some("mesh_frag"),
        object_buffers: Box::leak(Box::new([MeshBuffer::Indirect {
            minimum: indirect_min,
        }])),
        mesh_buffers: Box::leak(Box::new([MeshBuffer::Binding {
            group: binding_group,
            binding: 0,
            minimum: binding_min,
        }])),
        fragment_buffers: &[],
        object_threads: 32,
        mesh_threads: 32,
        payload_bytes: 0,
        max_mesh_groups: 1,
        grid_offset,
    }]))
}

#[test]
fn mesh_preflight_rejects_invalid_draws_grids_and_buffers_before_staging_and_in_prepare() {
    use Command::*;
    let supported = MetalDevice::supported_capabilities().unwrap();
    let wanted = Capabilities::INDIRECT_FIRST_INSTANCE | Capabilities::MULTI_DRAW_INDIRECT_COUNT;
    let caps = Capabilities(supported.0 & wanted.0);
    assert!(caps.contains(Capabilities::INDIRECT_FIRST_INSTANCE));
    let variant = baked_mesh_variant();
    let key = variant.key;

    // Grid at offset + 16 (+ 12 bytes = 28), indirect buffer min 32 bytes,
    // extra mesh binding in group 1 binding 0 min 64 bytes.
    let programs = mesh_test_programs(16, 32, 1, 64);
    let overflow_programs = mesh_test_programs(u64::MAX - 3, 16, 0, 16);

    let make_device = |progs: &'static [MeshProgram]| {
        let mut device = MetalDevice::new(caps).unwrap();
        device.register_shaders(vec![variant.clone()]).unwrap();
        if !device.supports_mesh() {
            return None;
        }
        // SAFETY: compiled Metal 3 mesh test library with matching bindings.
        assert!(unsafe { device.set_mesh_programs_for_shader(key, key, progs) });
        Some(device)
    };

    let Some(mut device) = make_device(programs) else {
        return;
    };

    let build_setup = |bytes: &mut Vec<u8>| {
        let desc = render_pipeline_desc(bytes, "vs_mesh", "fs", h(0), h(0), None);
        vec![
            CreateBakedShaderModule(h(0), key, Capabilities::default()),
            CreateBindGroupLayout(
                h(0),
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Vertex,
                    kind: BindingKind::Uniform,
                }],
            ),
            CreateBindGroupLayout(
                h(1),
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Vertex,
                    kind: BindingKind::StorageRead,
                }],
            ),
            CreateBindGroupLayout(
                h(2),
                vec![BindingLayout {
                    binding: 1,
                    visibility: Stages::Vertex,
                    kind: BindingKind::StorageRead,
                }],
            ),
            CreateBindGroupLayout(
                h(3),
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Fragment,
                    kind: BindingKind::Sampler,
                }],
            ),
            CreatePipelineLayout(h(0), vec![h(0)]),
            CreateRenderPipeline(h(0), desc),
            CreateTexture(
                h(0),
                TextureDesc {
                    size: Size {
                        width: 4,
                        height: 4,
                    },
                    format: Format::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    samples: SampleCount::One,
                    layers: 0,
                },
            ),
            CreateTextureView(h(0), h(0)),
            CreateBuffer(
                h(0),
                BufferDesc {
                    size: 64,
                    usage: BufferUsage::UNIFORM | BufferUsage::STORAGE | BufferUsage::INDEX,
                },
            ),
            // 24 bytes: enough for DrawIndirect (16), too small for grid_offset 16 + 12 = 28.
            CreateBuffer(
                h(1),
                BufferDesc {
                    size: 24,
                    usage: BufferUsage::INDIRECT,
                },
            ),
            // 28 bytes: enough for grid_offset 16 + 12, too small for Indirect minimum 32.
            CreateBuffer(
                h(2),
                BufferDesc {
                    size: 28,
                    usage: BufferUsage::INDIRECT,
                },
            ),
            CreateBuffer(
                h(3),
                BufferDesc {
                    size: 32,
                    usage: BufferUsage::INDIRECT,
                },
            ),
            CreateBuffer(
                h(4),
                BufferDesc {
                    size: 4,
                    usage: BufferUsage::INDIRECT,
                },
            ),
            CreateSampler(
                h(0),
                SamplerDesc {
                    address: AddressMode::ClampToEdge,
                    min: Filter::Nearest,
                    mag: Filter::Nearest,
                    mipmap: Filter::Nearest,
                    compare: None,
                },
            ),
            CreateBindGroup(
                h(0),
                h(0),
                vec![Binding {
                    binding: 0,
                    resource: BindingResource::Buffer(h(0), 0, 64),
                }],
            ),
            CreateBindGroup(
                h(1),
                h(1),
                vec![Binding {
                    binding: 0,
                    resource: BindingResource::Buffer(h(0), 0, 64),
                }],
            ),
            CreateBindGroup(
                h(2),
                h(1),
                vec![Binding {
                    binding: 0,
                    resource: BindingResource::Buffer(h(0), 0, 32),
                }],
            ),
            CreateBindGroup(
                h(3),
                h(2),
                vec![Binding {
                    binding: 1,
                    resource: BindingResource::Buffer(h(0), 0, 64),
                }],
            ),
            CreateBindGroup(
                h(4),
                h(3),
                vec![Binding {
                    binding: 0,
                    resource: BindingResource::Sampler(h(0)),
                }],
            ),
        ]
    };

    let pass = |extra: Vec<Command>| {
        let mut cmds = vec![
            BeginRenderPass(pass_desc(0, h(0), None)),
            SetPipeline(h(0)),
            SetBindGroup(0, h(0)),
            SetBindGroup(1, h(1)),
        ];
        cmds.extend(extra);
        cmds.push(EndRenderPass);
        cmds
    };

    let mut invalid_passes: Vec<(&str, Vec<Command>, usize, &str)> = vec![
        (
            "direct Draw",
            pass(vec![Draw(
                Span { start: 0, end: 3 },
                Span { start: 0, end: 1 },
            )]),
            4,
            "mesh pipeline requires DrawIndirect",
        ),
        (
            "empty Draw",
            pass(vec![Draw(
                Span { start: 0, end: 0 },
                Span { start: 0, end: 0 },
            )]),
            4,
            "mesh pipeline requires DrawIndirect",
        ),
        (
            "DrawIndexed",
            pass(vec![
                SetIndexBuffer(h(0), IndexFormat::Uint16, 0, 16),
                DrawIndexed(Span { start: 0, end: 3 }, 0, Span { start: 0, end: 1 }),
            ]),
            5,
            "mesh pipeline requires DrawIndirect",
        ),
        (
            "empty DrawIndexed",
            pass(vec![
                SetIndexBuffer(h(0), IndexFormat::Uint16, 0, 16),
                DrawIndexed(Span { start: 0, end: 0 }, 0, Span { start: 0, end: 0 }),
            ]),
            5,
            "mesh pipeline requires DrawIndirect",
        ),
        (
            "DrawIndexedIndirect",
            pass(vec![
                SetIndexBuffer(h(0), IndexFormat::Uint16, 0, 16),
                DrawIndexedIndirect(h(3), 0),
            ]),
            5,
            "mesh pipeline requires DrawIndirect",
        ),
        (
            "grid offset + 12 exceeds buffer",
            pass(vec![DrawIndirect(h(1), 0)]),
            4,
            "mesh grid outside indirect buffer",
        ),
        (
            "draw offset + grid_offset + 12 exceeds buffer",
            pass(vec![DrawIndirect(h(3), 8)]),
            4,
            "mesh grid outside indirect buffer",
        ),
        (
            "second draw in pass has undersized indirect buffer",
            pass(vec![DrawIndirect(h(3), 0), DrawIndirect(h(2), 0)]),
            5,
            "mesh buffer truncated",
        ),
        (
            "indirect buffer smaller than MeshBuffer::Indirect minimum",
            pass(vec![DrawIndirect(h(2), 0)]),
            4,
            "mesh buffer truncated",
        ),
        (
            "unbound mesh buffer group",
            vec![
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
            ],
            3,
            "missing mesh buffer",
        ),
        (
            "mesh buffer group bound only in prior pass",
            vec![
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                SetBindGroup(1, h(1)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
                BeginRenderPass(pass_desc(1, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
            ],
            9,
            "missing mesh buffer",
        ),
        (
            "missing binding in mesh buffer group",
            vec![
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                SetBindGroup(1, h(3)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
            ],
            4,
            "missing mesh buffer",
        ),
        (
            "non-buffer resource at mesh binding",
            vec![
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                SetBindGroup(1, h(4)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
            ],
            4,
            "missing mesh buffer",
        ),
        (
            "undersized mesh buffer binding",
            vec![
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                SetBindGroup(1, h(2)),
                DrawIndirect(h(3), 0),
                EndRenderPass,
            ],
            4,
            "mesh binding truncated",
        ),
        (
            "bind group rebound to undersized buffer mid-pass",
            pass(vec![
                DrawIndirect(h(3), 0),
                SetBindGroup(1, h(2)),
                DrawIndirect(h(3), 0),
            ]),
            6,
            "mesh binding truncated",
        ),
    ];
    if caps.contains(Capabilities::MULTI_DRAW_INDIRECT_COUNT) {
        invalid_passes.push((
            "MultiDrawIndirectCount",
            pass(vec![MultiDrawIndirectCount(h(3), 0, h(4), 0, 1)]),
            4,
            "mesh pipeline requires DrawIndirect",
        ));
        invalid_passes.push((
            "MultiDrawIndexedIndirectCount",
            pass(vec![
                SetIndexBuffer(h(0), IndexFormat::Uint16, 0, 16),
                MultiDrawIndexedIndirectCount(h(3), 0, h(4), 0, 1),
            ]),
            5,
            "mesh pipeline requires DrawIndirect",
        ));
    }

    // 1. Newly created mesh pipeline + buffers in the same frame: rejected before staging.
    for (i, (label, cmds, draw_offset, expected)) in invalid_passes.iter().enumerate() {
        let mut bytes = Vec::new();
        let mut commands = build_setup(&mut bytes);
        let base = commands.len();
        commands.extend(cmds.iter().cloned());
        let frame = Frame { commands, bytes };
        #[cfg(debug_assertions)]
        device.reset_counters();
        device.submit(SubmissionId(i as u64 + 1), &frame);
        let replies = device.poll();
        let [
            Reply {
                body: ReplyBody::Refused(refusal),
                ..
            },
        ] = replies.as_slice()
        else {
            panic!("{label}: expected refusal, got {replies:?}");
        };
        assert_eq!(
            refusal.command_index,
            (base + draw_offset) as u32,
            "{label}: {refusal:?}"
        );
        assert_eq!(refusal.reason, *expected, "{label}: {refusal:?}");
        #[cfg(debug_assertions)]
        {
            assert_eq!(device.counters().allocations, 0, "{label}: staged buffers");
            assert_eq!(
                device.counters().pipelines_created,
                0,
                "{label}: staged pipelines"
            );
        }
    }

    // Overflowing offset + grid_offset and (offset + grid_offset) + 12 on a newly created mesh pipeline.
    {
        let overflow_device = make_device(overflow_programs).unwrap();
        for offset in [0u64, 4] {
            let mut bytes = Vec::new();
            let mut commands = build_setup(&mut bytes);
            let draw_index = commands.len() + 3;
            commands.extend([
                BeginRenderPass(pass_desc(0, h(0), None)),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(3), offset),
                EndRenderPass,
            ]);
            let refusal = overflow_device
                .check(&Frame { commands, bytes })
                .unwrap_err();
            assert_eq!(refusal.command_index, draw_index as u32);
            assert_eq!(refusal.reason, "mesh grid outside indirect buffer");
        }
    }

    // 2. Commit setup frame so pipeline and buffers live in device.resources.
    let mut setup_bytes = Vec::new();
    let setup_commands = build_setup(&mut setup_bytes);
    device.submit(
        SubmissionId(100),
        &Frame {
            commands: setup_commands,
            bytes: setup_bytes,
        },
    );
    let setup_replies = device.poll();
    assert!(
        setup_replies
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Committed)),
        "{setup_replies:?}"
    );
    assert!(
        !setup_replies
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Refused(_) | ReplyBody::Fault { .. })),
        "{setup_replies:?}"
    );

    // 3. Previously created mesh pipeline: rejected by both prepare and submit.
    for (i, (label, cmds, draw_offset, expected)) in invalid_passes.iter().enumerate() {
        let frame = Frame {
            commands: cmds.clone(),
            bytes: vec![],
        };
        let refusal = device.prepare(frame.clone()).err().unwrap_or_else(|| {
            panic!("{label}: prepare accepted invalid mesh frame");
        });
        assert_eq!(
            refusal.command_index, *draw_offset as u32,
            "{label}: {refusal:?}"
        );
        assert_eq!(refusal.reason, *expected, "{label}: {refusal:?}");

        device.submit(SubmissionId(200 + i as u64), &frame);
        let replies = device.poll();
        let [
            Reply {
                body: ReplyBody::Refused(refusal),
                ..
            },
        ] = replies.as_slice()
        else {
            panic!("{label}: expected refusal on submit, got {replies:?}");
        };
        assert_eq!(
            refusal.command_index, *draw_offset as u32,
            "{label}: {refusal:?}"
        );
        assert_eq!(refusal.reason, *expected, "{label}: {refusal:?}");
    }

    // 4. Clearing registration does not drop preflight checks for an already-created mesh pipeline.
    // SAFETY: removing registrations for this shader leaves existing pipelines unchanged.
    assert!(unsafe { device.set_mesh_programs_for_shader(key, key, &[]) });
    let refusal = device
        .prepare(Frame {
            commands: pass(vec![Draw(
                Span { start: 0, end: 3 },
                Span { start: 0, end: 1 },
            )]),
            bytes: vec![],
        })
        .err()
        .expect("previously created mesh pipeline still requires DrawIndirect");
    assert_eq!(refusal.command_index, 4);
    assert_eq!(refusal.reason, "mesh pipeline requires DrawIndirect");

    // 5. Valid prepared frame replays and commits cleanly.
    let valid_frame = Frame {
        commands: pass(vec![DrawIndirect(h(3), 0)]),
        bytes: vec![],
    };
    let mut prepared = device.prepare(valid_frame).unwrap();
    prepared.replay(SubmissionId(300));
    let replies = prepared.poll();
    assert!(
        replies
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Committed)),
        "{replies:?}"
    );
    assert!(
        !replies
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Refused(_) | ReplyBody::Fault { .. })),
        "{replies:?}"
    );
}

#[test]
fn mesh_pipeline_skips_counted_and_portable_functions_while_preserving_reflection_attachments_and_archive()
 {
    use Command::*;
    let supported = MetalDevice::supported_capabilities().unwrap();
    let wanted = Capabilities::INDIRECT_FIRST_INSTANCE | Capabilities::MULTI_DRAW_INDIRECT_COUNT;
    let caps = Capabilities(supported.0 & wanted.0);
    let variant = baked_mesh_variant();
    let key = variant.key;
    let programs = mesh_test_programs(16, 32, 0, 16);

    let mut device = MetalDevice::new(caps).unwrap();
    if !device.supports_mesh() {
        return;
    }
    device.register_shaders(vec![variant.clone()]).unwrap();
    // SAFETY: compiled Metal 3 mesh test library with matching bindings.
    assert!(unsafe { device.set_mesh_programs_for_shader(key, key, programs) });

    let metal3 = device.raw.supportsFamily(MTLGPUFamily::Metal3);
    if metal3 {
        assert!(!device.install_binary_archive(None).unwrap());
    }

    let mut bytes = Vec::new();
    let mesh_desc = render_pipeline_desc(
        &mut bytes,
        "vs_mesh",
        "fs",
        h(0),
        h(0),
        Some(DepthState {
            format: Format::Depth32Float,
            write: true,
            compare: Compare::Less,
            stencil: StencilState::default(),
            bias_constant: 0,
            bias_slope: Scalar(0),
        }),
    );
    let portable_desc = render_pipeline_desc(&mut bytes, "vs_portable", "fs", h(0), h(0), None);
    let setup = Frame {
        commands: vec![
            CreateBakedShaderModule(h(0), key, Capabilities::default()),
            CreateBindGroupLayout(
                h(0),
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Vertex,
                    kind: BindingKind::Uniform,
                }],
            ),
            CreateBindGroupLayout(
                h(1),
                vec![BindingLayout {
                    binding: 0,
                    visibility: Stages::Fragment,
                    kind: BindingKind::Uniform,
                }],
            ),
            CreatePipelineLayout(h(0), vec![h(0)]),
            CreatePipelineLayout(h(1), vec![h(1)]),
            CreateRenderPipeline(h(0), mesh_desc.clone()),
            CreateRenderPipeline(h(1), portable_desc.clone()),
            CreateTexture(
                h(0),
                TextureDesc {
                    size: Size {
                        width: 4,
                        height: 4,
                    },
                    format: Format::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    samples: SampleCount::One,
                    layers: 0,
                },
            ),
            CreateTextureView(h(0), h(0)),
            CreateTexture(
                h(1),
                TextureDesc {
                    size: Size {
                        width: 4,
                        height: 4,
                    },
                    format: Format::Bgra8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    samples: SampleCount::One,
                    layers: 0,
                },
            ),
            CreateTextureView(h(1), h(1)),
            CreateTexture(
                h(2),
                TextureDesc {
                    size: Size {
                        width: 4,
                        height: 4,
                    },
                    format: Format::Depth32Float,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    samples: SampleCount::Four,
                    layers: 0,
                },
            ),
            CreateTextureView(h(2), h(2)),
            CreateTexture(
                h(3),
                TextureDesc {
                    size: Size {
                        width: 4,
                        height: 4,
                    },
                    format: Format::Depth32Float,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    samples: SampleCount::One,
                    layers: 0,
                },
            ),
            CreateTextureView(h(3), h(3)),
            CreateBuffer(
                h(0),
                BufferDesc {
                    size: 64,
                    usage: BufferUsage::UNIFORM,
                },
            ),
            CreateBuffer(
                h(1),
                BufferDesc {
                    size: 32,
                    usage: BufferUsage::INDIRECT,
                },
            ),
            // 32-byte binding satisfies MeshBuffer::Binding (16), violates WGSL reflection (64).
            CreateBindGroup(
                h(0),
                h(0),
                vec![Binding {
                    binding: 0,
                    resource: BindingResource::Buffer(h(0), 0, 32),
                }],
            ),
        ],
        bytes: bytes.clone(),
    };
    device.submit(SubmissionId(1), &setup);
    let replies = device.poll();
    assert!(
        replies
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Committed)),
        "{replies:?}"
    );

    let Object::Pipeline(mesh_pipe) = &device.resources[&(Kind::RenderPipeline as u32, 0)] else {
        unreachable!()
    };
    let Object::Pipeline(portable_pipe) = &device.resources[&(Kind::RenderPipeline as u32, 1)]
    else {
        unreachable!()
    };
    assert!(mesh_pipe.mesh.is_some());
    assert!(mesh_pipe.counted.is_none());
    assert!(mesh_pipe.stages.is_empty());
    assert!(portable_pipe.mesh.is_none());
    assert_eq!(
        portable_pipe.counted.is_some(),
        caps.contains(Capabilities::MULTI_DRAW_INDIRECT_COUNT)
    );
    assert!(!portable_pipe.stages.is_empty());

    // Archive collected only the portable pipeline and still loads strictly alongside the mesh pipeline.
    if metal3 {
        let Some(archive::Archive::Collect(collection)) = &device.archive else {
            unreachable!()
        };
        assert_eq!(collection.descriptor_count(), 1);
        let mut warm = MetalDevice::new(caps).unwrap();
        warm.register_shaders(vec![variant.clone()]).unwrap();
        // SAFETY: compiled Metal 3 mesh test library with matching bindings.
        assert!(unsafe { warm.set_mesh_programs_for_shader(key, key, programs) });
        warm.archive = Some(
            collection
                .build_loaded(&warm.raw, MTLPipelineOption::FailOnBinaryArchiveMiss)
                .unwrap(),
        );
        warm.submit(SubmissionId(1), &setup);
        let warm_replies = warm.poll();
        assert!(
            warm_replies
                .iter()
                .any(|r| matches!(r.body, ReplyBody::Committed)),
            "{warm_replies:?}"
        );
        let unarchived_portable = PipelineDesc {
            targets: vec![ColorTarget {
                format: Format::Bgra8Unorm,
                blend: None,
                write_mask: 15,
            }],
            ..portable_desc.clone()
        };
        warm.submit(
            SubmissionId(2),
            &Frame {
                commands: vec![CreateRenderPipeline(h(9), unarchived_portable)],
                bytes: bytes.clone(),
            },
        );
        let miss = warm.poll();
        assert!(
            matches!(
                miss.as_slice(),
                [Reply {
                    body: ReplyBody::Refused(_),
                    ..
                }]
            ),
            "strict archive should reject unarchived portable pipeline, got {miss:?}"
        );
    }

    // Reflection is still enforced for selected mesh pipelines: layout mismatch and reflected minimum.
    let bad_layout = PipelineDesc {
        layout: h(1),
        ..mesh_desc.clone()
    };
    let refusal = device
        .check(&Frame {
            commands: vec![CreateRenderPipeline(h(2), bad_layout)],
            bytes: bytes.clone(),
        })
        .unwrap_err();
    assert!(
        refusal.reason.starts_with("baked shader binding"),
        "{refusal:?}"
    );

    let refusal = device
        .check(&Frame {
            commands: vec![
                BeginRenderPass(pass_desc(0, h(0), Some(h(3)))),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(1), 0),
                EndRenderPass,
            ],
            bytes: vec![],
        })
        .unwrap_err();
    assert!(
        refusal.reason.starts_with("shader binding too small"),
        "{refusal:?}"
    );

    // Attachment checks are still enforced for selected mesh pipelines.
    let refusal = device
        .check(&Frame {
            commands: vec![
                BeginRenderPass(pass_desc(0, h(1), Some(h(3)))),
                SetPipeline(h(0)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(1), 0),
                EndRenderPass,
            ],
            bytes: vec![],
        })
        .unwrap_err();
    assert!(
        refusal.reason.starts_with("pipeline attachment mismatch"),
        "{refusal:?}"
    );
    let depth_only_mesh = PipelineDesc {
        fragment_entry: None,
        targets: vec![],
        ..mesh_desc.clone()
    };
    let refusal = device
        .check(&Frame {
            commands: vec![
                CreateRenderPipeline(h(3), depth_only_mesh),
                BeginRenderPass(PassDesc {
                    pass: 0,
                    colors: vec![],
                    depth: Some(DepthAttachment {
                        view: h(2),
                        load: DepthLoad::Clear(Scalar(0)),
                        store: Store::Discard,
                    }),
                    reads: vec![],
                }),
                SetPipeline(h(3)),
                SetBindGroup(0, h(0)),
                DrawIndirect(h(1), 0),
                EndRenderPass,
            ],
            bytes: bytes.clone(),
        })
        .unwrap_err();
    assert!(
        refusal
            .reason
            .starts_with("pipeline depth attachment mismatch"),
        "{refusal:?}"
    );

    // Unused portable functions are not resolved when creating a selected mesh pipeline.
    let (stored_variant, _) = device
        .shaders
        .get_mut(&(key, vertex_layouts_digest(&[])))
        .unwrap();
    for stage in &mut stored_variant.stages {
        stage.entry_msl = "missing_portable_msl".into();
    }
    device.submit(
        SubmissionId(2),
        &Frame {
            commands: vec![CreateRenderPipeline(h(4), portable_desc)],
            bytes: bytes.clone(),
        },
    );
    let portable_refusal = device.poll();
    assert!(
        matches!(
            portable_refusal.as_slice(),
            [Reply {
                body: ReplyBody::Refused(Refusal { reason, .. }),
                ..
            }] if reason == "missing function in Metal library"
        ),
        "{portable_refusal:?}"
    );

    device.submit(
        SubmissionId(3),
        &Frame {
            commands: vec![CreateRenderPipeline(h(5), mesh_desc)],
            bytes,
        },
    );
    let mesh_ok = device.poll();
    assert!(
        mesh_ok
            .iter()
            .any(|r| matches!(r.body, ReplyBody::Committed)),
        "{mesh_ok:?}"
    );
}
