//! Minimal zero-dependency WebAssembly C-ABI wrapper around `karikari-engine::TtsEngine`.
//!
//! Designed to compile to `wasm32-unknown-unknown` under `--profile wasm-release`
//! with zero external crate dependencies (`no wasm-bindgen` bloat).

use std::alloc::{Layout, alloc, dealloc};
use std::slice;

use karikari_engine::TtsEngine;

/// Allocates a byte buffer of `len` bytes in linear memory for host-to-WASM transfers.
#[unsafe(no_mangle)]
#[optimize(size)]
pub extern "C" fn kk_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return core::ptr::null_mut();
    };
    // SAFETY: `len > 0` and alignment is 1 (valid power of two).
    unsafe { alloc(layout) }
}

/// Releases a byte buffer previously allocated by [`kk_alloc`] or returned by synthesis calls.
///
/// # Safety
/// `ptr` must be null or a pointer returned by [`kk_alloc`] / [`kk_synthesize_text_wav`]
/// with the exact matching `len`.
#[unsafe(no_mangle)]
#[optimize(size)]
pub unsafe extern "C" fn kk_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        // SAFETY: Guaranteed by caller contract.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Initializes a [`TtsEngine`] from a `.kkts` model buffer. Returns null on parse error.
///
/// # Safety
/// `kkts_ptr..kkts_ptr + kkts_len` must be a valid readable byte range.
#[unsafe(no_mangle)]
#[optimize(size)]
pub unsafe extern "C" fn kk_engine_create(kkts_ptr: *const u8, kkts_len: usize) -> *mut TtsEngine {
    if kkts_ptr.is_null() || kkts_len == 0 {
        return core::ptr::null_mut();
    }
    // SAFETY: Guaranteed by caller contract; null and zero-len checked above.
    let bytes = unsafe { slice::from_raw_parts(kkts_ptr, kkts_len) };
    match TtsEngine::from_kkts_bytes(bytes) {
        Ok(engine) => Box::into_raw(Box::new(engine)),
        Err(_) => core::ptr::null_mut(),
    }
}

/// Destroys a [`TtsEngine`] created by [`kk_engine_create`].
///
/// # Safety
/// `engine` must be null or a valid pointer previously returned by [`kk_engine_create`]
/// and not yet destroyed.
#[unsafe(no_mangle)]
#[optimize(size)]
pub unsafe extern "C" fn kk_engine_destroy(engine: *mut TtsEngine) {
    if engine.is_null() {
        return;
    }
    // SAFETY: Guaranteed by caller contract.
    unsafe {
        drop(Box::from_raw(engine));
    }
}

/// Synthesizes UTF-8 Japanese text into a 24 kHz 16-bit PCM WAV buffer.
///
/// On success, writes the output byte length to `*out_len` and returns a pointer that the caller
/// must free with [`kk_free(ptr, len)`]. Returns null on error.
///
/// # Safety
/// - `engine` must be a valid non-null pointer from [`kk_engine_create`].
/// - `text_ptr..text_ptr + text_len` must be readable.
/// - `out_len` must be a valid writable pointer.
#[unsafe(no_mangle)]
#[optimize(size)]
pub unsafe extern "C" fn kk_synthesize_text_wav(
    engine: *const TtsEngine,
    text_ptr: *const u8,
    text_len: usize,
    voice_id: u32,
    speed: f32,
    seed: u64,
    out_len: *mut usize,
) -> *mut u8 {
    if engine.is_null() || text_ptr.is_null() || out_len.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Non-null pointers guaranteed valid by caller contract.
    let eng = unsafe { &*engine };
    // SAFETY: Readable slice guaranteed by caller contract.
    let text_bytes = unsafe { slice::from_raw_parts(text_ptr, text_len) };
    let Ok(text) = core::str::from_utf8(text_bytes) else {
        return core::ptr::null_mut();
    };
    let Ok((wav, _)) = eng.synthesize_text_wav(text, voice_id as usize, speed, seed) else {
        return core::ptr::null_mut();
    };
    let len = wav.len();
    let ptr = kk_alloc(len);
    if ptr.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `ptr` was just allocated for `len` bytes and does not overlap `wav`.
    unsafe {
        core::ptr::copy_nonoverlapping(wav.as_ptr(), ptr, len);
        *out_len = len;
    }
    ptr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_c_abi_rejects_null_and_invalid_buffers() {
        assert!(unsafe { kk_engine_create(core::ptr::null(), 0) }.is_null());
        let bad = [0u8; 32];
        assert!(unsafe { kk_engine_create(bad.as_ptr(), bad.len()) }.is_null());
        unsafe { kk_engine_destroy(core::ptr::null_mut()) };
        let p = kk_alloc(64);
        assert!(!p.is_null());
        unsafe { kk_free(p, 64) };
        unsafe { kk_free(core::ptr::null_mut(), 0) };
    }
}
