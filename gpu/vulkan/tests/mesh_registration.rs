//! Exercise mesh selection on hosts without a Vulkan loader.
#[path = "../src/mesh.rs"]
mod mesh;
use ash::vk;
use exact_gpu_device::{BindingKind, BindingLayout, ShaderKey, Stages};
use mesh::*;

// Only the SPIR-V header is checked at registration. The application validates
// the full module before supplying it to the unsafe native constructor.
const HEADER: &[u8] = &[3, 2, 35, 7, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
const STAGE: MeshStage = MeshStage {
    spirv: HEADER,
    local: [8, 4, 1],
    grid: [64, 2, 1],
};
const fn program() -> MeshProgram {
    MeshProgram {
        vertex: "surface",
        compute: Some(("cull", "mesh_cull")),
        task: None,
        mesh: STAGE,
        fragment: Some(HEADER),
        storage: None,
        grid_offset: 32,
        output_vertices: 32,
        output_primitives: 16,
        output_bytes: 512,
        payload_bytes: 0,
    }
}
fn supported(p: &MeshProgram, task: bool, indexing: bool) -> bool {
    let limits = vk::PhysicalDeviceLimits {
        max_bound_descriptor_sets: 4,
        max_descriptor_set_storage_buffers: 5,
        max_per_stage_descriptor_storage_buffers: 3,
        max_per_stage_resources: 3,
        min_storage_buffer_offset_alignment: 64,
        max_storage_buffer_range: 256,
        ..Default::default()
    };
    let props = vk::PhysicalDeviceMeshShaderPropertiesEXT {
        max_mesh_work_group_size: [32, 32, 1],
        max_mesh_work_group_invocations: 32,
        max_mesh_work_group_count: [64, 4, 1],
        max_mesh_work_group_total_count: 128,
        max_mesh_output_vertices: 32,
        max_mesh_output_primitives: 16,
        max_mesh_output_memory_size: 512,
        max_mesh_payload_and_output_memory_size: 576,
        max_task_payload_size: 64,
        max_task_work_group_size: [8, 4, 1],
        max_task_work_group_invocations: 32,
        max_task_work_group_count: [64, 2, 1],
        max_task_work_group_total_count: 128,
        ..Default::default()
    };
    let features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .mesh_shader(true)
        .task_shader(task);
    p.supported(&limits, &props, &features, indexing)
}
#[test]
fn mesh_only_needs_neither_task_nor_indexing() {
    let mut p = program();
    assert!(supported(&p, false, false));
    assert_eq!(p.grid(16, 60), Some(48));
    assert_eq!(p.grid(16, 59), None);
    assert_eq!(p.grid(u64::MAX - 3, u64::MAX), None);
    p.compute = Some(("cull", "mesh\0cull"));
    assert!(!supported(&p, false, false));
    p.compute = None;
    p.mesh.grid = [64, 3, 1];
    assert!(!supported(&p, false, false));
    p.mesh = MeshStage {
        local: [32, 2, 1],
        ..STAGE
    };
    assert!(!supported(&p, false, false));
    p.mesh = STAGE;
    p.fragment = Some(&HEADER[..19]);
    assert!(!supported(&p, true, true));
}
#[test]
fn task_requires_feature_grid_and_payload_capacity() {
    let mut p = program();
    p.payload_bytes = 64;
    assert!(!supported(&p, true, false));
    p.task = Some(STAGE);
    assert!(!supported(&p, false, false));
    assert!(supported(&p, true, false));
    p.payload_bytes = 65;
    assert!(!supported(&p, true, false));
    p.payload_bytes = 0;
    p.task.as_mut().unwrap().grid = [64, 2, 2];
    assert!(!supported(&p, true, false));
}
#[test]
fn storage_windows_respect_ranges_alignment_and_layout() {
    const FIRST: MeshWindow = MeshWindow {
        binding: 2,
        offset: 64,
        length: Some(128),
    };
    const LAST: MeshWindow = MeshWindow {
        binding: 2,
        offset: 192,
        length: None,
    };
    const ARRAY: MeshArray = MeshArray {
        binding: 4,
        windows: &[FIRST, LAST],
    };
    let storage = MeshStorage {
        group: 1,
        bindings: &[0, 2, 7],
        direct: &[7],
        array: Some(ARRAY),
    };
    let mut entries = [7, 2, 0].map(|binding| BindingLayout {
        binding,
        visibility: Stages::VertexFragment,
        kind: BindingKind::StorageRead,
    });
    assert!(storage.matches(&entries));
    entries[1].kind = BindingKind::Uniform;
    assert!(!storage.matches(&entries));
    assert!(storage.reads(2) && storage.reads(7) && !storage.reads(0));
    assert_eq!(FIRST.range(191), None);
    assert_eq!(FIRST.range(192), Some(128));
    assert_eq!(LAST.range(192), None);
    assert_eq!(LAST.range(224), Some(32));
    use exact_gpu_device::{Binding, BindingResource, Handle};
    let slice = |size| Binding {
        binding: 2,
        resource: BindingResource::Buffer(Handle::new(5, 1), 256, size),
    };
    assert_eq!(FIRST.resolve(&[slice(192)]), Ok((5, 320, 128)));
    assert_eq!(LAST.resolve(&[slice(224)]), Ok((5, 448, 32)));
    assert!(LAST.resolve(&[slice(192)]).is_err());
    assert!(FIRST.resolve(&[slice(191)]).is_err());
    assert!(FIRST.resolve(&[]).is_err());
    let mut p = program();
    p.storage = Some(storage);
    assert!(!supported(&p, false, false));
    assert!(supported(&p, false, true));
    for array in [
        MeshArray {
            binding: 7,
            ..ARRAY
        },
        MeshArray {
            binding: 4,
            windows: &[MeshWindow { offset: 4, ..FIRST }],
        },
        MeshArray {
            binding: 4,
            windows: &[FIRST, FIRST, LAST],
        },
    ] {
        p.storage = Some(MeshStorage {
            array: Some(array),
            ..storage
        });
        assert!(!supported(&p, false, true));
    }
}

#[test]
fn mesh_selection_scopes_draw_and_grid_entries_independently() {
    let mut selected = MeshPrograms::default();
    selected.register(CAMERA).unwrap();
    assert!(selected.draw(DRAW, "surface").is_some());
    assert!(selected.draw(GRID, "surface").is_none());
    assert!(selected.draw(OTHER, "surface").is_none());
    assert_eq!(
        selected.producer(GRID, b"cull"),
        Some(b"mesh_cull".as_slice())
    );
    assert_eq!(selected.producer(GRID, b"other"), None);
    assert_eq!(selected.producer(DRAW, b"cull"), None);
    assert_eq!(selected.producer(OTHER, b"cull"), None);

    let mut legacy = MeshPrograms::default();
    legacy.register(SHADOW).unwrap();
    assert!(legacy.draw(OTHER, "shadow").is_some());
    assert!(legacy.producer(OTHER, b"bin").is_some());
}

const DRAW: ShaderKey = ShaderKey([1; 32]);
const GRID: ShaderKey = ShaderKey([2; 32]);
const OTHER: ShaderKey = ShaderKey([3; 32]);
const CAMERA: MeshSelection = MeshSelection {
    keys: Some((DRAW, GRID)),
    program: &MeshProgram {
        grid_offset: 28,
        storage: Some(MeshStorage {
            group: 0,
            bindings: &[1],
            direct: &[1],
            array: None,
        }),
        ..program()
    },
};
const SHADOW: MeshSelection = MeshSelection {
    keys: None,
    program: &MeshProgram {
        vertex: "shadow",
        compute: Some(("bin", "mesh_bin")),
        task: Some(STAGE),
        storage: Some(MeshStorage {
            group: 1,
            bindings: &[2],
            direct: &[],
            array: Some(MeshArray {
                binding: 3,
                windows: &[MeshWindow {
                    binding: 2,
                    offset: 0,
                    length: None,
                }],
            }),
        }),
        ..program()
    },
};

#[test]
fn camera_and_shadow_select_independent_grids_producers_and_features() {
    for order in [[CAMERA, SHADOW], [SHADOW, CAMERA]] {
        let mut programs = MeshPrograms::default();
        for selection in order {
            programs.register(selection).unwrap();
        }
        let both = programs.supported(|p| supported(p, true, true));
        assert!(both.needs_task() && both.needs_indexing());
        assert_eq!(both.draw(DRAW, "surface").unwrap().grid(16, 56), Some(44));
        assert_eq!(both.draw(DRAW, "shadow").unwrap().grid(16, 56), None);
        assert_eq!(both.draw(OTHER, "shadow").unwrap().grid(16, 60), Some(48));
        assert!(both.draw(OTHER, "surface").is_none());
        assert!(both.draw(DRAW, "portable").is_none());
        assert_eq!(both.producer(GRID, b"cull"), Some(b"mesh_cull".as_slice()));
        assert_eq!(both.producer(GRID, b"bin"), Some(b"mesh_bin".as_slice()));

        let camera = programs.supported(|p| supported(p, false, true));
        assert!(!camera.is_empty() && !camera.needs_task() && !camera.needs_indexing());
        assert!(camera.draw(DRAW, "surface").is_some());
        assert!(camera.draw(DRAW, "shadow").is_none());
        assert!(camera.producer(GRID, b"bin").is_none());
        assert!(camera.producer(GRID, b"cull").is_some());
        assert!(programs.supported(|_| false).is_empty());
    }
}

#[test]
fn mesh_storage_counts_each_layout_once_and_checks_combined_limits() {
    let mut programs = MeshPrograms::default();
    programs.register(CAMERA).unwrap();
    programs.register(SHADOW).unwrap();
    programs
        .register(MeshSelection {
            keys: Some((OTHER, GRID)),
            ..CAMERA
        })
        .unwrap();
    let [a, b] = [1, 2].map(|binding| {
        [BindingLayout {
            binding,
            visibility: Stages::Vertex,
            kind: BindingKind::StorageRead,
        }]
    });
    let (first, task) = programs.storage(&a).unwrap();
    assert!(!task && first.reads(1) && first.array.is_none());
    let (second, task) = programs.storage(&b).unwrap();
    assert!(task && second.reads(2) && second.array.is_some());
    let mut limits = vk::PhysicalDeviceLimits {
        max_descriptor_set_storage_buffers: 3,
        max_per_stage_descriptor_storage_buffers: 2,
        max_per_stage_resources: 2,
        ..Default::default()
    };
    assert!(programs.check_layout(&[&a, &b], &limits).is_ok());
    assert!(programs.check_layout(&[&a, &a], &limits).is_err());
    limits.max_per_stage_descriptor_storage_buffers = 1;
    assert!(programs.check_layout(&[&a, &b], &limits).is_err());
    limits.max_per_stage_descriptor_storage_buffers = 2;
    limits.max_descriptor_set_storage_buffers = 2;
    assert!(programs.check_layout(&[&a, &b], &limits).is_err());
}

#[test]
fn overlapping_draws_and_conflicting_producers_or_layouts_are_refused() {
    let mut programs = MeshPrograms::default();
    programs.register(CAMERA).unwrap();
    assert!(
        programs
            .register(MeshSelection {
                keys: None,
                ..CAMERA
            })
            .is_err()
    );
    const VARIANT: MeshProgram = MeshProgram {
        vertex: "depth",
        compute: Some(("cull", "other_grid")),
        ..program()
    };
    assert!(
        programs
            .register(MeshSelection {
                program: &VARIANT,
                ..CAMERA
            })
            .is_err()
    );
    programs
        .register(MeshSelection {
            program: &VARIANT,
            keys: Some((DRAW, OTHER)),
        })
        .unwrap();
    assert_eq!(
        programs.producer(OTHER, b"cull"),
        Some(b"other_grid".as_slice())
    );
    assert_eq!(
        programs.producer(GRID, b"cull"),
        Some(b"mesh_cull".as_slice())
    );
    const CONFLICT: MeshProgram = MeshProgram {
        vertex: "opaque",
        storage: Some(MeshStorage {
            group: 1,
            bindings: &[1],
            direct: &[],
            array: None,
        }),
        ..program()
    };
    assert!(
        programs
            .register(MeshSelection {
                program: &CONFLICT,
                ..CAMERA
            })
            .is_err()
    );
}
