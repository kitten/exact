//! Depth-only mesh draws over a paged geometry stream.
#![allow(unsafe_code)]
use super::*;
#[cfg(target_os = "macos")]
use objc2::runtime::AnyObject;
#[cfg(target_os = "macos")]
use std::ffi::c_void;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn exact_mesh_supported(device: *const c_void) -> bool;
    fn exact_mesh_create(
        device: *const c_void,
        bytes: *const u8,
        size: usize,
        object: *const std::ffi::c_char,
        mesh: *const std::ffi::c_char,
        fragment: *const std::ffi::c_char,
    ) -> *mut AnyObject;
    fn exact_mesh_draw(
        pipeline: *const AnyObject,
        encoder: *const c_void,
        buffers: *const *const c_void,
        offsets: *const usize,
        queue: *const c_void,
    ) -> bool;
}

#[cfg(target_os = "macos")]
pub(super) struct Mesh(Retained<AnyObject>);

/// Baked depth pipeline and its corresponding portable entry points.
/// The geometry stream uses 96 four-MiB pages followed by four geometry views.
pub struct PageMesh {
    pub vertex: &'static str,
    pub bin: &'static str,
    pub mesh_bin: &'static str,
    pub library: &'static [u8],
    pub object: &'static std::ffi::CStr,
    pub mesh: &'static std::ffi::CStr,
    pub fragment: &'static std::ffi::CStr,
}

impl MetalDevice {
    /// Enable the paged depth ABI before registering any pipelines.
    /// # Safety
    /// Supply a trusted library matching the page table, indirect grid and
    /// buffer lifetimes of every frame submitted to this device.
    #[cfg(target_os = "macos")]
    pub unsafe fn set_page_mesh(&mut self, program: &'static PageMesh) -> bool {
        // SAFETY: the retained device is live for the query.
        if unsafe { exact_mesh_supported(Retained::as_ptr(&self.raw).cast()) } {
            self.page_mesh = Some(program);
            true
        } else {
            false
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) fn create(
    device: &ProtocolObject<dyn MTLDevice>,
    program: &PageMesh,
) -> Result<Mesh, String> {
    let lib = program.library;
    // SAFETY: the library has static lifetime. Creation transfers one +1
    // reference to the wrapper, released with its slot's render pipeline.
    let result = unsafe {
        Retained::from_raw(exact_mesh_create(
            std::ptr::from_ref(device).cast(),
            lib.as_ptr(),
            lib.len(),
            program.object.as_ptr(),
            program.mesh.as_ptr(),
            program.fragment.as_ptr(),
        ))
    };
    let mesh = result.ok_or("VSM mesh pipeline creation failed")?;
    Ok(Mesh(mesh))
}

#[cfg(target_os = "macos")]
impl Mesh {
    pub(super) fn encode(
        &self,
        enc: &Encoder,
        group: &[(u32, Bound)],
        queue: &ProtocolObject<dyn MTLBuffer>,
    ) -> Result<(), String> {
        let mut buffers = [std::ptr::null(); 5];
        let mut offsets = [0; 5];
        for (i, ptr) in buffers.iter_mut().enumerate() {
            let Some((_, Bound::Buffer(buffer, offset, size))) =
                group.iter().find(|(slot, _)| *slot == i as u32 + 1)
            else {
                return Err("VSM mesh source missing".into());
            };
            if (i == 0 && *size != 402653184)
                || offset.saturating_add(*size as usize) > buffer.length()
            {
                return Err("VSM mesh source truncated".into());
            }
            *ptr = Retained::as_ptr(buffer).cast();
            offsets[i] = *offset;
        }
        if queue.length() < 57408 + 4148 * 4 {
            return Err("VSM mesh queue truncated".into());
        }
        // SAFETY: the encoder, source arrays and their five buffers stay
        // live throughout this call. The group retains all GPU resources.
        if !unsafe {
            exact_mesh_draw(
                Retained::as_ptr(&self.0),
                std::ptr::from_ref(enc).cast(),
                buffers.as_ptr(),
                offsets.as_ptr(),
                std::ptr::from_ref(queue).cast(),
            )
        } {
            return Err("VSM mesh argument table unavailable".into());
        }
        Ok(())
    }
}
