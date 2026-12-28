use super::*;
use crate::sparse::Pages;
use exact_gpu_device::TextureDesc;

impl Context {
    pub(crate) fn sparse_depth_image(
        self: &Rc<Self>,
        desc: &TextureDesc,
        budget: usize,
    ) -> std::result::Result<Option<Image>, Error> {
        if !self.sparse_depth || budget == 0 {
            return Ok(None);
        }
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(crate::resources::extent(desc.size))
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(crate::convert::texture_usage(desc, false));
        // SAFETY: Query the selected adapter with the exact sparse image flags and usage.
        let limits = unsafe {
            let formats = self
                .instance
                .raw
                .get_physical_device_sparse_image_format_properties(
                    self.physical,
                    info.format,
                    info.image_type,
                    info.samples,
                    info.usage,
                    info.tiling,
                );
            if !formats
                .iter()
                .any(|p| p.aspect_mask == vk::ImageAspectFlags::DEPTH)
            {
                return Ok(None);
            }
            self.instance
                .raw
                .get_physical_device_image_format_properties(
                    self.physical,
                    info.format,
                    info.image_type,
                    info.tiling,
                    info.usage,
                    info.flags,
                )
        };
        let limits = match limits {
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => return Ok(None),
            other => other?,
        };
        if info.extent.width > limits.max_extent.width
            || info.extent.height > limits.max_extent.height
            || !limits.sample_counts.contains(info.samples)
            || u64::from(desc.size.width) * u64::from(desc.size.height)
                > limits
                    .max_resource_size
                    .min(self.properties.limits.sparse_address_space_size)
                    / 4
        {
            return Ok(None);
        }
        // SAFETY: The enabled sparse features and image limits cover this descriptor.
        // Both queries use the new image before any memory is bound.
        let (handle, mut needs, requirements) = unsafe {
            let handle = Owned::new(self.raw.create_image(&info, None)?, self);
            let needs = self.raw.get_image_memory_requirements(handle.raw);
            let requirements = self.raw.get_image_sparse_memory_requirements(handle.raw);
            (handle, needs, requirements)
        };
        let Some(pages) = Pages::new(desc.size, budget, needs.alignment, &requirements) else {
            return Ok(None);
        };
        needs.size = needs
            .alignment
            .checked_mul(budget as u64)
            .ok_or_else(|| "sparse depth budget overflow".to_string())?;
        let memory = self.allocate(
            needs,
            MemoryLocation::GpuOnly,
            false,
            AllocationScheme::GpuAllocatorManaged,
        )?;
        Ok(Some(Image {
            handle,
            memory: Rc::new(memory),
            shareable: None,
            reused: false,
            pages: Some(Box::new(RefCell::new(pages))),
        }))
    }

    pub(crate) fn bind_depth_pages(&self, image: &Image, old: &Pages, next: &Pages) -> Result<()> {
        let allocation = image.memory.allocation.as_ref().unwrap();
        let until = std::time::Instant::now() + crate::present::BOUND;
        self.idle_until(until)?;
        // Finish removals before reusing their slots. Sparse binding has no implicit
        // ordering against other queue submissions, including other sparse binds.
        for (from, to, map) in [(old, next, false), (next, old, true)] {
            let mut binds = from.binds_except(to);
            if binds.is_empty() {
                continue;
            }
            // SAFETY: The image owns the aligned allocation. Each mapped block has
            // a distinct slot within budget and the queue is idle on entry.
            unsafe {
                if map {
                    for bind in &mut binds {
                        bind.memory = allocation.memory();
                        bind.memory_offset += allocation.offset();
                    }
                } else {
                    for bind in &mut binds {
                        bind.memory_offset = 0;
                    }
                }
                let images = [vk::SparseImageMemoryBindInfo::default()
                    .image(image.raw())
                    .binds(&binds)];
                let info = vk::BindSparseInfo::default().image_binds(&images);
                self.raw
                    .queue_bind_sparse(self.queue, &[info], vk::Fence::null())?;
            }
            self.idle_until(until)?;
        }
        Ok(())
    }
}
