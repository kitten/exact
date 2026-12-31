//! One immutable scene for trusted compute variants. Slot 29 is reserved
//! for the instance structure. The portable stage still owns the other slots.
use super::*;
use objc2_foundation::NSArray;
use std::ptr::NonNull;

type Structure = Obj<dyn MTLAccelerationStructure>;
#[derive(Clone)]
pub(crate) struct Structures {
    top: Structure,
    bottom: Structure,
}
pub(crate) struct Scene {
    pub structures: Structures,
    pub kernels: BTreeMap<(ShaderKey, Vec<u8>), Obj<dyn MTLComputePipelineState>>,
}
impl Structures {
    pub fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        enc.useResource_usage(
            ProtocolObject::from_ref(&*self.bottom),
            MTLResourceUsage::Read,
        );
        // SAFETY: The verified slot is free and the pipeline retains both levels.
        unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&self.top), 29) }
    }
}

impl MetalDevice {
    pub fn supports_ray_queries(&self) -> bool {
        self.raw.supportsRaytracing()
    }

    /// Install before creating pipelines. Each binary must implement the named
    /// compute contract plus the TLAS. Returns BLAS, TLAS and peak scratch bytes, then synchronous build time in ns.
    ///
    /// # Safety
    /// Only supply trusted binaries matching the original bindings and dispatch.
    pub unsafe fn install_static_rays(
        &mut self,
        triangles: &[[[f32; 3]; 3]],
        variants: &[(ShaderKey, &str, &[u8])],
    ) -> Result<[u64; 4], String> {
        if self.rays.is_some()
            || !self.supports_ray_queries()
            || triangles.is_empty()
            || variants.is_empty()
        {
            return Err("expected one nonempty ray scene on a supported device".into());
        }
        native("static ray scene", || {
            let mut kernels = BTreeMap::new();
            for &(key, entry, bytes) in variants {
                let data = dispatch2::DispatchData::from_bytes(bytes);
                let library = self
                    .raw
                    .newLibraryWithData_error(&data)
                    .map_err(|e| error_text(Some(&e)))?;
                let function = stage_function(&library, entry, &PipelineConstants::default())?;
                kernels.insert(
                    (key, entry.as_bytes().to_vec()),
                    compute_pipeline(&self.raw, &function)?,
                );
            }
            let start = std::time::Instant::now();
            let vertices = self.ray_input(triangles.as_flattened().as_flattened())?;
            let geom = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            geom.setVertexBuffer(Some(&vertices));
            geom.setVertexStride(12);
            geom.setTriangleCount(triangles.len());
            geom.setOpaque(true);
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            desc.setGeometryDescriptors(Some(
                &NSArray::<MTLAccelerationStructureGeometryDescriptor>::from_slice(&[&geom]),
            ));
            let (bottom, b, bs) = self.build_structure(&desc)?;
            // MTLAccelerationStructureInstanceDescriptor, column-major packed 4x3.
            let mut instance = [0u32; 16];
            for i in [0, 4, 8] {
                instance[i] = 1f32.to_bits();
            }
            instance[13] = 255;
            let instances = self.ray_input(&instance)?;
            let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
            desc.setInstancedAccelerationStructures(Some(&NSArray::from_slice(&[&*bottom])));
            desc.setInstanceDescriptorBuffer(Some(&instances));
            desc.setInstanceCount(1);
            let (top, t, ts) = self.build_structure(&desc)?;
            self.rays = Some(Scene {
                structures: Structures { top, bottom },
                kernels,
            });
            Ok([b, t, bs.max(ts), start.elapsed().as_nanos() as u64])
        })?
    }
    fn ray_input<T: Copy>(&self, data: &[T]) -> Result<Obj<dyn MTLBuffer>, String> {
        // SAFETY: Called with initialized scalar slices. Metal copies exactly
        // this range before returning. No mapped scene memory survives the build.
        unsafe {
            self.raw.newBufferWithBytes_length_options(
                NonNull::from(data).cast(),
                std::mem::size_of_val(data),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| "ray input allocation failed".into())
    }
    fn build_structure(
        &self,
        desc: &MTLAccelerationStructureDescriptor,
    ) -> Result<(Structure, u64, u64), String> {
        let sizes = self.raw.accelerationStructureSizesWithDescriptor(desc);
        let result = self
            .raw
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
            .ok_or("acceleration structure allocation failed")?;
        let scratch = private_buffer(&self.raw, sizes.buildScratchBufferSize.max(1))?;
        let command = self
            .queue
            .commandBuffer()
            .ok_or("ray build command buffer")?;
        let enc = command
            .accelerationStructureCommandEncoder()
            .ok_or("ray build encoder")?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &result, desc, &scratch, 0,
        );
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err(error_text(command.error().as_deref()));
        }
        Ok((
            result,
            sizes.accelerationStructureSize as u64,
            sizes.buildScratchBufferSize as u64,
        ))
    }
}
