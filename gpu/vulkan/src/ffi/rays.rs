//! Immutable triangle scene. Only the once-per-scene builder uses host
//! inputs. Both levels and the build workspace live in device-local memory.
use super::*;
use exact_gpu_device::ShaderKey;
use std::collections::BTreeMap;
use vk::BufferUsageFlags as Usage;

pub(super) const EXTENSIONS: [&CStr; 3] = [
    khr::ray_query::NAME,
    khr::acceleration_structure::NAME,
    khr::deferred_host_operations::NAME,
];
impl VulkanAdapter {
    /// Opt in before device creation. Missing features retain the portable path.
    pub fn with_ray_queries(mut self) -> Self {
        let instance = &self.instance.raw;
        let p = self.adapter.physical;
        if self.adapter.profile.api_version < vk::API_VERSION_1_2 {
            return self;
        }
        // SAFETY: The adapter's physical handle belongs to this instance.
        unsafe {
            let Ok(extensions) = instance.enumerate_device_extension_properties(p) else {
                return self;
            };
            if !EXTENSIONS.iter().all(|name| {
                extensions
                    .iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == *name)
            }) {
                return self;
            }
            let mut address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            instance.get_physical_device_features2(
                p,
                &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut address)
                    .push_next(&mut accel)
                    .push_next(&mut query),
            );
            let formats =
                instance.get_physical_device_format_properties(p, vk::Format::R32G32B32_SFLOAT);
            self.adapter.rays = address.buffer_device_address != 0
                && accel.acceleration_structure != 0
                && query.ray_query != 0
                && formats
                    .buffer_features
                    .contains(vk::FormatFeatureFlags::ACCELERATION_STRUCTURE_VERTEX_BUFFER_KHR);
        }
        self
    }
}

pub(crate) struct Scene {
    pub reserved: u64,
    pub kernels: BTreeMap<(ShaderKey, Vec<u8>), Owned<vk::ShaderModule>>,
    pub set: vk::DescriptorSet,
    _pool: Owned<vk::DescriptorPool>,
    pub layout: Owned<vk::DescriptorSetLayout>,
    _top: Structure,
    _bottom: Structure,
}
struct Allocation {
    cx: Rc<Context>,
    memory: vk::DeviceMemory,
    size: u64,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: DeviceBuffer drops its buffer before this dedicated allocation.
        unsafe { self.cx.raw.free_memory(self.memory, None) }
    }
}
struct DeviceBuffer {
    buffer: Owned<vk::Buffer>,
    allocation: Allocation,
    address: u64,
}
struct Structure {
    api: khr::acceleration_structure::Device,
    raw: vk::AccelerationStructureKHR,
    _storage: DeviceBuffer,
}
impl Drop for Structure {
    fn drop(&mut self) {
        // SAFETY: Scene outlives every pipeline referring to the descriptor.
        unsafe { self.api.destroy_acceleration_structure(self.raw, None) }
    }
}

impl DeviceBuffer {
    fn new(cx: &Rc<Context>, size: u64, usage: Usage, upload: bool) -> Result<Self> {
        use vk::MemoryPropertyFlags as Props;
        let dev = &cx.raw;
        let info = cx.share_buffer(
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage | Usage::SHADER_DEVICE_ADDRESS),
        );
        // SAFETY: Dedicated memory matches the reported mask, size and alignment.
        unsafe {
            let buffer = Owned::new(dev.create_buffer(&info, None)?, cx);
            let req = dev.get_buffer_memory_requirements(buffer.raw);
            let mem = cx
                .instance
                .raw
                .get_physical_device_memory_properties(cx.physical);
            let flags = if upload {
                Props::HOST_COHERENT | Props::HOST_VISIBLE
            } else {
                Props::DEVICE_LOCAL
            };
            let index = (0..mem.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mem.memory_types[i as usize].property_flags.contains(flags)
                })
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let mut bda = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index)
                .push_next(&mut bda);
            let memory = dev.allocate_memory(&alloc, None)?;
            let allocation = Allocation {
                cx: cx.clone(),
                memory,
                size: req.size,
            };
            dev.bind_buffer_memory(buffer.raw, memory, 0)?;
            let address = dev.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer.raw),
            );
            Ok(Self {
                buffer,
                allocation,
                address,
            })
        }
    }
    fn input<T: Copy>(cx: &Rc<Context>, data: &[T]) -> Result<Self> {
        let size = std::mem::size_of_val(data);
        let result = Self::new(
            cx,
            size as u64,
            Usage::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;
        // SAFETY: The coherent mapping covers the entire initialized input.
        unsafe {
            let memory = result.allocation.memory;
            let ptr = cx
                .raw
                .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ptr.cast(), size);
            cx.raw.unmap_memory(memory);
        }
        Ok(result)
    }
}

fn build(
    cx: &Rc<Context>,
    geometry: vk::AccelerationStructureGeometryKHR<'_>,
    count: u32,
    ty: vk::AccelerationStructureTypeKHR,
) -> Result<(Structure, u64, u64)> {
    let dev = &cx.raw;
    let api = khr::acceleration_structure::Device::new(&cx.instance.raw, dev);
    let geometries = [geometry];
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .geometries(&geometries);
    // SAFETY: Both builders provide one valid geometry with count primitives.
    // The submission completes before any build input or scratch is released.
    unsafe {
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        cx.instance.raw.get_physical_device_properties2(
            cx.physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
        );
        if u64::from(count) > props.max_primitive_count {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let align = u64::from(props.min_acceleration_structure_scratch_offset_alignment);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        api.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[count],
            &mut sizes,
        );
        let size = sizes.acceleration_structure_size;
        let storage =
            DeviceBuffer::new(cx, size, Usage::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
        let scratch = DeviceBuffer::new(
            cx,
            sizes.build_scratch_size + align,
            Usage::STORAGE_BUFFER,
            false,
        )?;
        let raw = api.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(storage.buffer.raw)
                .size(size)
                .ty(ty),
            None,
        )?;
        let result = Structure {
            api,
            raw,
            _storage: storage,
        };
        let pool = Owned::new(
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(cx.family),
                None,
            )?,
            cx,
        );
        let cmd = dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool.raw)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        dev.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        let info = info
            .dst_acceleration_structure(raw)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.address.next_multiple_of(align),
            });
        result.api.cmd_build_acceleration_structures(
            cmd,
            &[info],
            &[&[vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)]],
        );
        let stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
        dev.cmd_pipeline_barrier(
            cmd,
            stage,
            stage | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR)],
            &[],
            &[],
        );
        dev.end_command_buffer(cmd)?;
        let commands = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        if let Some((queue, _)) = cx.compute {
            let ready = Owned::new(
                dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                cx,
            );
            let signals = [ready.raw];
            dev.queue_submit(
                cx.queue,
                &[submit.signal_semaphores(&signals)],
                vk::Fence::null(),
            )?;
            dev.queue_wait_idle(cx.queue)?;
            dev.queue_submit(
                queue,
                &[vk::SubmitInfo::default()
                    .wait_semaphores(&signals)
                    .wait_dst_stage_mask(&[vk::PipelineStageFlags::COMPUTE_SHADER])],
                vk::Fence::null(),
            )?;
            dev.queue_wait_idle(queue)?;
        } else {
            dev.queue_submit(cx.queue, &[submit], vk::Fence::null())?;
            dev.queue_wait_idle(cx.queue)?;
        }
        Ok((result, size, sizes.build_scratch_size))
    }
}

impl crate::VulkanDevice {
    pub fn supports_ray_queries(&self) -> bool {
        self.cx.rays
    }

    /// Install before creating pipelines. Returns BLAS, TLAS and peak scratch
    /// bytes followed by synchronous build time in ns.
    ///
    /// # Safety
    /// Supply trusted SPIR-V matching the portable compute contract plus
    /// one TLAS at set 1 binding 0. The dispatch and group 0 must be unchanged.
    pub unsafe fn install_static_rays(
        &mut self,
        triangles: &[[[f32; 3]; 3]],
        variants: &[(ShaderKey, &str, &[u8])],
    ) -> std::result::Result<[u64; 4], String> {
        if !self.supports_ray_queries()
            || self.rays.is_some()
            || triangles.is_empty()
            || triangles.len() > u32::MAX as usize / 3
            || variants.is_empty()
        {
            return Err("expected one nonempty ray scene on a supported device".into());
        }
        let (scene, stats) = install(&self.cx, triangles, variants)
            .map_err(|e| format!("static ray query scene: {e:?}"))?;
        self.rays = Some(Rc::new(scene));
        Ok(stats)
    }
}
fn install(
    cx: &Rc<Context>,
    triangles: &[[[f32; 3]; 3]],
    variants: &[(ShaderKey, &str, &[u8])],
) -> Result<(Scene, [u64; 4])> {
    let mut kernels = BTreeMap::new();
    for &(key, name, bytes) in variants {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        kernels.insert(
            (key, name.as_bytes().to_vec()),
            cx.shader(&vk::ShaderModuleCreateInfo::default().code(&words))?,
        );
    }
    let start = std::time::Instant::now();
    let vertices = DeviceBuffer::input(cx, triangles)?;
    let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_stride(12)
        .max_vertex(triangles.len() as u32 * 3 - 1)
        .index_type(vk::IndexType::NONE_KHR)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertices.address,
        });
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data });
    let (bottom, b, bs) = build(
        cx,
        geometry,
        triangles.len() as u32,
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    )?;
    // SAFETY: The BLAS and its address-capable storage live through the TLAS.
    let address = unsafe {
        bottom.api.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(bottom.raw),
        )
    };
    let instance = vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR {
            matrix: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        },
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 255),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: address,
        },
    };
    let instances = DeviceBuffer::input(cx, &[instance])?;
    let data = vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
        vk::DeviceOrHostAddressConstKHR {
            device_address: instances.address,
        },
    );
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data });
    let (top, t, ts) = build(cx, geom, 1, vk::AccelerationStructureTypeKHR::TOP_LEVEL)?;
    let stats = [b, t, bs.max(ts), start.elapsed().as_nanos() as u64];
    let ty = vk::DescriptorType::ACCELERATION_STRUCTURE_KHR;
    let binding = vk::DescriptorSetLayoutBinding::default()
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let layout =
        cx.set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&[binding]))?;
    let pool = cx.descriptor_pool(
        &vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&[vk::DescriptorPoolSize {
                ty,
                descriptor_count: 1,
            }]),
    )?;
    // SAFETY: The pool holds one matching descriptor and Scene retains both levels.
    let set = unsafe {
        let set = cx.raw.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool.raw)
                .set_layouts(&[layout.raw]),
        )?[0];
        let handles = [top.raw];
        let mut acceleration = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&handles);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .descriptor_type(ty)
            .descriptor_count(1)
            .push_next(&mut acceleration);
        cx.raw.update_descriptor_sets(&[write], &[]);
        set
    };
    let reserved = top._storage.allocation.size + bottom._storage.allocation.size;
    Ok((
        Scene {
            reserved,
            kernels,
            layout,
            _pool: pool,
            set,
            _top: top,
            _bottom: bottom,
        },
        stats,
    ))
}
