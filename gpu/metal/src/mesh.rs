//! Optional Metal object and mesh stages for indirect render pipelines.
#![allow(unsafe_code)]
use super::*;

/// Each entry binds one read-only buffer at its position in the stage list.
#[derive(Clone, Copy)]
pub enum MeshBuffer {
    Binding {
        group: u32,
        binding: u32,
        minimum: u64,
    },
    /// The draw's indirect buffer, bound from byte zero.
    Indirect { minimum: u64 },
}

/// A native replacement for a portable indirect draw. The render pass,
/// attachment formats, blending, depth and culling come from its pipeline.
pub struct MeshProgram {
    pub vertex: &'static str,
    /// Optional (portable, native) entry names for the grid producer.
    pub compute: Option<(&'static str, &'static str)>,
    pub library: &'static [u8],
    pub object: Option<&'static str>,
    pub mesh: &'static str,
    pub fragment: Option<&'static str>,
    pub object_buffers: &'static [MeshBuffer],
    pub mesh_buffers: &'static [MeshBuffer],
    pub fragment_buffers: &'static [MeshBuffer],
    pub object_threads: usize,
    pub mesh_threads: usize,
    pub payload_bytes: usize,
    pub max_mesh_groups: usize,
    /// Byte distance from the portable draw arguments to three u32 grid dimensions.
    pub grid_offset: u64,
}

#[derive(Clone, Default)]
pub(super) struct Programs {
    legacy: &'static [MeshProgram],
    scoped: BTreeMap<ShaderKey, (ShaderKey, &'static [MeshProgram])>,
}

impl Programs {
    #[cfg(target_os = "macos")]
    pub fn draw(&self, key: ShaderKey, vertex: &[u8]) -> Option<&'static MeshProgram> {
        self.scoped
            .get(&key)
            .map_or(self.legacy, |(_, programs)| *programs)
            .iter()
            .find(|p| p.vertex.as_bytes() == vertex)
    }

    pub fn compute<'a>(&self, key: ShaderKey, name: &'a [u8]) -> &'a [u8] {
        self.scoped
            .values()
            .filter(|(compute, _)| *compute == key)
            .flat_map(|(_, programs)| programs.iter())
            .chain(self.legacy)
            .filter_map(|p| p.compute)
            .find(|(entry, _)| entry.as_bytes() == name)
            .map_or(name, |(_, native)| native.as_bytes())
    }

    #[cfg(target_os = "macos")]
    fn set(
        &mut self,
        draw: ShaderKey,
        compute: ShaderKey,
        programs: &'static [MeshProgram],
    ) -> bool {
        // Two draws may share a producer only if they agree on its replacement.
        for (&key, &(producer, others)) in &self.scoped {
            if key != draw
                && producer == compute
                && programs
                    .iter()
                    .filter_map(|p| p.compute)
                    .any(|(entry, native)| {
                        others
                            .iter()
                            .filter_map(|p| p.compute)
                            .any(|(e, n)| e == entry && n != native)
                    })
            {
                return false;
            }
        }
        self.legacy = &[];
        if programs.is_empty() {
            self.scoped.remove(&draw);
        } else {
            self.scoped.insert(draw, (compute, programs));
        }
        true
    }
}

#[cfg(target_os = "macos")]
impl MetalDevice {
    fn supports_mesh(&self) -> bool {
        self.raw.supportsFamily(MTLGPUFamily::Apple7)
    }

    pub(super) fn restore_mesh_programs(&mut self, previous: &Self) -> Result<(), String> {
        let programs = &previous.mesh_programs;
        if (!programs.legacy.is_empty() || !programs.scoped.is_empty()) && !self.supports_mesh() {
            return Err("recovered Metal device does not support registered mesh programs".into());
        }
        self.mesh_programs = programs.clone();
        Ok(())
    }

    /// Replace all registrations with entry-name matches across every shader.
    /// Register before creating pipelines. Unsupported devices keep both
    /// the portable grid producer and its matching indirect draw.
    ///
    /// # Safety
    /// Supply trusted libraries and unique entry names. The native compute
    /// entry must share the portable layout and workgroup size. All submitted
    /// grids, shader accesses and buffer layouts must satisfy the registered functions.
    pub unsafe fn set_mesh_programs(&mut self, programs: &'static [MeshProgram]) -> bool {
        if self.lost || !self.supports_mesh() || !valid(programs) {
            return false;
        }
        self.mesh_programs = Programs {
            legacy: programs,
            ..Programs::default()
        };
        true
    }

    /// Replace the programs for one draw shader and its grid producer. The first
    /// keyed registration clears legacy matches. An empty slice removes this draw.
    /// Conflicting replacements for a shared producer leave the table unchanged.
    ///
    /// # Safety
    /// Follow the requirements of [Self::set_mesh_programs] for the two named
    /// shaders. Register before creating either pipeline.
    pub unsafe fn set_mesh_programs_for_shader(
        &mut self,
        draw_key: ShaderKey,
        compute_key: ShaderKey,
        programs: &'static [MeshProgram],
    ) -> bool {
        !self.lost
            && self.supports_mesh()
            && valid(programs)
            && self.mesh_programs.set(draw_key, compute_key, programs)
    }
}

#[cfg(target_os = "macos")]
fn valid(programs: &[MeshProgram]) -> bool {
    programs.iter().enumerate().all(|(i, p)| {
        !p.vertex.is_empty()
            && !p.library.is_empty()
            && !p.mesh.is_empty()
            && p.grid_offset.is_multiple_of(4)
            && (1..=1024).contains(&p.mesh_threads)
            && (1..=1024).contains(&p.object_threads)
            && p.max_mesh_groups > 0
            && (p.object.is_some() || (p.object_buffers.is_empty() && p.payload_bytes == 0))
            && (p.fragment.is_some() || p.fragment_buffers.is_empty())
            && [p.object_buffers, p.mesh_buffers, p.fragment_buffers]
                .iter()
                .all(|stage| {
                    stage.len() <= 31
                        && stage
                            .iter()
                            .all(|b| !matches!(b,MeshBuffer::Binding{group,..} if *group>=8))
                })
            && programs[..i].iter().all(|other| {
                other.vertex != p.vertex
                    && !matches!((p.compute,other.compute),(Some((a,_)),Some((b,_))) if a==b)
            })
    })
}

#[cfg(target_os = "macos")]
impl MeshProgram {
    pub(super) fn create(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        portable: &MTLRenderPipelineDescriptor,
        d: &PipelineDesc,
    ) -> Result<Obj<dyn MTLRenderPipelineState>, String> {
        let data = dispatch2::DispatchData::from_bytes(self.library);
        let lib = device
            .newLibraryWithData_error(&data)
            .map_err(|e| ffi::error_text(Some(&e)))?;
        let function = |name: &str| -> Result<_, String> {
            lib.newFunctionWithName(&*ffi::shader_name(name)?)
                .ok_or_else(|| format!("missing Metal function {name}"))
        };
        let desc = MTLMeshRenderPipelineDescriptor::new();
        let object = self.object.map(function).transpose()?;
        let mesh = function(self.mesh)?;
        let fragment = self.fragment.map(function).transpose()?;
        // SAFETY: registered functions come from the same trusted library.
        // The portable pipeline has already validated its attachment slots.
        unsafe {
            desc.setObjectFunction(object.as_deref());
            desc.setMeshFunction(Some(&mesh));
            desc.setFragmentFunction(fragment.as_deref());
            desc.setRasterSampleCount(samples(d.samples));
            for i in 0..d.targets.len() {
                let attachment = ffi::pipeline_color(portable, i)?;
                desc.colorAttachments()
                    .setObject_atIndexedSubscript(Some(&attachment), i);
            }
        }
        desc.setDepthAttachmentPixelFormat(portable.depthAttachmentPixelFormat());
        if object.is_some() {
            desc.setMaxTotalThreadsPerObjectThreadgroup(self.object_threads);
            desc.setPayloadMemoryLength(self.payload_bytes);
            desc.setMaxTotalThreadgroupsPerMeshGrid(self.max_mesh_groups);
        }
        desc.setMaxTotalThreadsPerMeshThreadgroup(self.mesh_threads);
        device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::empty(),
                None,
            )
            .map_err(|e| ffi::error_text(Some(&e)))
    }

    pub(super) fn encode(
        &self,
        enc: &Encoder,
        groups: &[Option<&[(u32, Bound)]>],
        indirect: &ProtocolObject<dyn MTLBuffer>,
        offset: u64,
    ) -> Result<(), String> {
        let grid = offset
            .checked_add(self.grid_offset)
            .filter(|&n| n <= (indirect.length() as u64).saturating_sub(12))
            .ok_or("mesh grid outside indirect buffer")?;
        for (stage, bindings) in [
            self.object_buffers,
            self.mesh_buffers,
            self.fragment_buffers,
        ]
        .into_iter()
        .enumerate()
        {
            for (slot, source) in bindings.iter().enumerate() {
                let (buffer, start, minimum) = match *source {
                    MeshBuffer::Indirect { minimum } => (indirect, 0, minimum),
                    MeshBuffer::Binding {
                        group,
                        binding,
                        minimum,
                    } => {
                        let Some((_, Bound::Buffer(b, start, len))) = groups[group as usize]
                            .and_then(|g| g.iter().find(|(key, _)| *key == binding))
                        else {
                            return Err("missing mesh buffer".into());
                        };
                        if *len < minimum {
                            return Err("mesh binding truncated".into());
                        }
                        (&**b, *start, minimum)
                    }
                };
                if start >= buffer.length() || minimum > (buffer.length() - start) as u64 {
                    return Err("mesh buffer truncated".into());
                }
                // SAFETY: registration bounds each slot and group. The draw
                // retains the buffers and the bound range was checked above.
                unsafe {
                    match stage {
                        0 => enc.setObjectBuffer_offset_atIndex(Some(buffer), start, slot),
                        1 => enc.setMeshBuffer_offset_atIndex(Some(buffer), start, slot),
                        _ => enc.setFragmentBuffer_offset_atIndex(Some(buffer), start, slot),
                    }
                }
            }
        }
        let threads = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        // SAFETY: the three grid words fit the live indirect buffer. The
        // registered producer guarantees valid group counts for this device.
        unsafe {
            enc.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(indirect,grid as usize,threads(self.object_threads),threads(self.mesh_threads));
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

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
                minimum: 4
            }],
            ..program()
        }]));
    }
}
