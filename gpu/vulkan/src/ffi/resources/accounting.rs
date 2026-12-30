use super::*;
use exact_gpu_device::{MemoryClass, NativeAllocation};

impl Memory {
    fn describe(&self, sparse: bool) -> NativeAllocation<vk::DeviceMemory> {
        let allocation = self.allocation.as_ref().expect("live suballocation");
        let class = if sparse {
            MemoryClass::Sparse
        } else if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            MemoryClass::Shared
        } else {
            MemoryClass::Device
        };
        NativeAllocation {
            // SAFETY: Identity comparison only, while the allocation is borrowed.
            key: unsafe { allocation.memory() },
            offset: allocation.offset(),
            bytes: allocation.size(),
            class,
        }
    }
}

impl Buffer {
    pub fn allocation(&self) -> NativeAllocation<vk::DeviceMemory> {
        self.memory.describe(self.pages.is_some())
    }
}
impl Image {
    pub fn allocation(&self) -> NativeAllocation<vk::DeviceMemory> {
        match &self.backing {
            Backing::Own(memory) => memory.describe(self.pages.is_some()),
            #[cfg(target_os = "android")]
            Backing::Layer(_) => NativeAllocation {
                key: vk::DeviceMemory::null(),
                offset: 0,
                bytes: 0,
                class: MemoryClass::External,
            },
        }
    }
}
