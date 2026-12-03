//! Pure Rust WebAssembly (wasm32-unknown-unknown + simd128) Core for Surveyor Engine
//!
//! Zero wasm-bindgen / wasm-pack bloat: exposes a lean, 16-byte-aligned `extern "C"` ABI
//! for zero-copy `GPUQueue.writeBuffer(..., wasm.memory.buffer, ptr, len)` uploads.

mod cad_f64;
mod laz_packer;
mod octree_pager;

use std::alloc::{alloc, dealloc, Layout};

pub use cad_f64::*;
pub use laz_packer::*;
pub use octree_pager::*;

const ABI_VERSION: u32 = 0x0004_0001;

#[no_mangle]
pub extern "C" fn wasm_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn wasm_has_simd128() -> u32 {
    #[cfg(target_feature = "simd128")]
    {
        1
    }
    #[cfg(not(target_feature = "simd128"))]
    {
        0
    }
}

/// Allocates 16-byte SIMD128-aligned memory inside WASM linear memory.
#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(size, 16) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Frees 16-byte-aligned memory previously returned by `wasm_alloc`.
#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, 16) {
        unsafe { dealloc(ptr, layout) };
    }
}
