//! The presence of the device dispatch
//! table is the single source of truth for both binning and drawing.
use super::*;

/// Baked depth pipeline and its portable entry points. Binding 14 holds
/// eight 48-MiB windows over the stream and four geometry buffers.
pub struct PageMesh {
    pub vertex: &'static str,
    pub bin: &'static str,
    pub mesh_bin: &'static str,
    pub mesh: &'static [u8],
    pub fragment: &'static [u8],
}

impl crate::VulkanDevice {
    /// Open an offscreen queue with optional mesh shading.
    /// # Safety
    /// Supply validated SPIR-V matching the page descriptor layout and
    /// indirect grid of every frame submitted to this device.
    pub unsafe fn for_page_readback(
        requested: Capabilities,
        program: &'static PageMesh,
    ) -> std::result::Result<Self, String> {
        let mut adapter = VulkanAdapter::select(requested, None)?;
        Rc::get_mut(&mut adapter.instance)
            .expect("new instance")
            .program = Some(program);
        let mut device = adapter.open()?;
        device.belt = crate::Belt::readback();
        Ok(device)
    }
}

impl Context {
    pub(crate) fn page_program(&self) -> Option<&'static PageMesh> {
        self.page_mesh.as_ref().and(self.instance.program)
    }
}

pub(super) fn supported(instance: &Instance, a: &Adapter) -> bool {
    if instance.program.is_none()
        || a.profile.api_version < vk::API_VERSION_1_2
        || a.properties.limits.max_per_stage_descriptor_storage_buffers < 13
        || a.properties.limits.max_descriptor_set_storage_buffers < 19
    {
        return false;
    }
    // SAFETY: this physical device belongs to the instance. Only append
    // extension-specific structures after confirming the extension exists.
    unsafe {
        let Ok(list) = instance
            .raw
            .enumerate_device_extension_properties(a.physical)
        else {
            return false;
        };
        if !list
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(ext::mesh_shader::NAME))
        {
            return false;
        }
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut mesh)
            .push_next(&mut indexing);
        instance
            .raw
            .get_physical_device_features2(a.physical, &mut features);
        let mut limits = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
        instance
            .raw
            .get_physical_device_properties2(a.physical, &mut props);
        mesh.mesh_shader != 0
            && indexing.shader_storage_buffer_array_non_uniform_indexing != 0
            && limits.max_mesh_work_group_invocations >= 32
            && limits.max_mesh_work_group_size[0] >= 32
            && limits.max_mesh_work_group_count[0] >= 1024
            && limits.max_mesh_work_group_count[1] >= 384
            && limits.max_mesh_work_group_total_count >= 393216
            && limits.max_mesh_output_vertices >= 256
            && limits.max_mesh_output_primitives >= 192
            && limits.max_mesh_output_memory_size >= 16384
    }
}

pub(crate) const PAGE_GRID: std::ops::Range<u64> = 57408..57420;

impl Encoder {
    pub(crate) fn draw_pages(&self, buffer: &Buffer) {
        let api = self.cx.page_mesh.as_ref().expect("enabled mesh pipeline");
        // SAFETY: the virtual page queue holds a GPU-written three-word
        // grid at the start of expired scratch, synchronized as indirect.
        unsafe { api.cmd_draw_mesh_tasks_indirect(self.cmd, buffer.raw(), PAGE_GRID.start, 1, 12) };
    }
}

impl Context {
    pub(crate) fn page_modules(
        self: &Rc<Self>,
    ) -> std::result::Result<Vec<Owned<vk::ShaderModule>>, String> {
        let mut modules = Vec::new();
        let program = self.page_program().ok_or("missing page shaders")?;
        for bytes in [program.mesh, program.fragment] {
            let words: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            modules.push(
                self.shader(&vk::ShaderModuleCreateInfo::default().code(&words))
                    .map_err(|e| format!("VSM mesh shader creation failed: {e:?}"))?,
            );
        }
        Ok(modules)
    }

    pub(crate) fn page_banks(
        &self,
        set: vk::DescriptorSet,
        buffer: vk::Buffer,
        geometry: [vk::DescriptorBufferInfo; 4],
    ) {
        let banks: [_; 12] = std::array::from_fn(|i| {
            if i >= 8 {
                return geometry[i - 8];
            }
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(i as u64 * 50331648)
                .range(50331648)
        });
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(14)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&banks);
        // SAFETY: the new descriptor set is not in flight. All eight
        // windows fit the stream. The four geometry views reuse validated
        // buffer ranges from the same group.
        unsafe { self.raw.update_descriptor_sets(&[write], &[]) }
    }
}
