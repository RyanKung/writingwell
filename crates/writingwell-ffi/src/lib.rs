//! C ABI FFI boundary for `writingwell-core`.
//!
//! All exported functions catch panics at the boundary and return NULL on invalid
//! inputs or internal errors. Returned strings must be freed via [`ww_string_free`].

#![deny(missing_docs)]

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use writingwell_core::Engine;
use writingwell_core::format::{serialize_analysis, serialize_score, serialize_synonyms};
use writingwell_core::model::OutputFormat;

/// Opaque C handle wrapping [`writingwell_core::Engine`].
pub struct WwEngine {
    inner: Engine,
}

unsafe fn read_c_str<'a>(ptr_raw: *const c_char) -> Option<&'a str> {
    if ptr_raw.is_null() {
        return None;
    }
    // SAFETY: caller upholds C ABI contract that non-null pointers are NUL-terminated.
    unsafe { CStr::from_ptr(ptr_raw) }.to_str().ok()
}

fn into_c_string(text: String) -> *mut c_char {
    let sanitized = text.replace('\0', "");
    match CString::new(sanitized) {
        Ok(cstr) => cstr.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

fn parse_format_or_default(format_ptr: *const c_char) -> Option<OutputFormat> {
    if format_ptr.is_null() {
        return Some(OutputFormat::Sexp);
    }
    // SAFETY: non-null C string pointer per C ABI contract.
    let raw = unsafe { read_c_str(format_ptr) }?;
    OutputFormat::parse(raw).ok()
}

/// Create a new WritingWell engine with built-in dictionary and Prolog rules.
#[unsafe(no_mangle)]
pub extern "C" fn ww_engine_new() -> *mut WwEngine {
    match catch_unwind(|| {
        Box::into_raw(Box::new(WwEngine {
            inner: Engine::new(),
        }))
    }) {
        Ok(ptr) => ptr,
        Err(_) => ptr::null_mut(),
    }
}

/// Create a new WritingWell engine with optional extra Prolog rules.
///
/// # Safety
/// `extra_prolog_rules` must be either NULL or a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_engine_new_with_rules(
    extra_prolog_rules: *const c_char,
) -> *mut WwEngine {
    let result = catch_unwind(|| {
        let mut engine = Engine::new();
        if !extra_prolog_rules.is_null() {
            // SAFETY: caller guarantees valid NUL-terminated string.
            let rules = unsafe { read_c_str(extra_prolog_rules) }?;
            engine = engine.with_extra_prolog_rules(rules.to_owned());
        }
        Some(Box::into_raw(Box::new(WwEngine { inner: engine })))
    });
    match result {
        Ok(Some(ptr)) => ptr,
        _ => ptr::null_mut(),
    }
}

/// Free an engine handle previously returned by [`ww_engine_new`].
///
/// # Safety
/// `engine` must be NULL or a pointer previously returned by `ww_engine_new*`
/// and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_engine_free(engine: *mut WwEngine) {
    if !engine.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: pointer was created by `Box::into_raw` in `ww_engine_new*`.
            drop(unsafe { Box::from_raw(engine) });
        }));
    }
}

/// Run full multi-granularity analysis and return an S-exp or JSON string.
///
/// # Safety
/// `engine` must be a valid pointer from `ww_engine_new*`. `text` must be a valid
/// NUL-terminated UTF-8 string. `format` may be NULL or `"sexp"`/`"json"`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_analyze(
    engine: *const WwEngine,
    text: *const c_char,
    format: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return None;
        }
        // SAFETY: validated non-null handle and NUL-terminated UTF-8 pointers.
        let eng = unsafe { &*engine };
        let input = unsafe { read_c_str(text) }?;
        let fmt = parse_format_or_default(format)?;
        let report = eng.inner.analyze(input).ok()?;
        let rendered = serialize_analysis(&report, fmt).ok()?;
        Some(into_c_string(rendered))
    }));
    match result {
        Ok(Some(ptr)) => ptr,
        _ => ptr::null_mut(),
    }
}

/// Compute only the multi-dimensional writing score and CEFR estimate.
///
/// # Safety
/// `engine` must be a valid pointer from `ww_engine_new*`. `text` must be a valid
/// NUL-terminated UTF-8 string. `format` may be NULL or `"sexp"`/`"json"`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_score(
    engine: *const WwEngine,
    text: *const c_char,
    format: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return None;
        }
        // SAFETY: validated non-null handle and NUL-terminated UTF-8 pointers.
        let eng = unsafe { &*engine };
        let input = unsafe { read_c_str(text) }?;
        let fmt = parse_format_or_default(format)?;
        let score = eng.inner.score(input).ok()?;
        let rendered = serialize_score(&score, fmt).ok()?;
        Some(into_c_string(rendered))
    }));
    match result {
        Ok(Some(ptr)) => ptr,
        _ => ptr::null_mut(),
    }
}

/// Look up context-aware synonyms and glosses for `word` in `sentence`.
///
/// # Safety
/// `engine` must be a valid pointer from `ww_engine_new*`. `word` must be a valid
/// NUL-terminated UTF-8 string. `sentence` and `format` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_synonyms(
    engine: *const WwEngine,
    word: *const c_char,
    sentence: *const c_char,
    limit: usize,
    format: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return None;
        }
        // SAFETY: validated non-null handle and NUL-terminated UTF-8 pointers.
        let eng = unsafe { &*engine };
        let w = unsafe { read_c_str(word) }?;
        let sent = if sentence.is_null() {
            ""
        } else {
            unsafe { read_c_str(sentence) }?
        };
        let fmt = parse_format_or_default(format)?;
        let effective_limit = if limit == 0 { 6 } else { limit };
        let report = eng.inner.synonyms(w, sent, effective_limit);
        let rendered = serialize_synonyms(&report, fmt).ok()?;
        Some(into_c_string(rendered))
    }));
    match result {
        Ok(Some(ptr)) => ptr,
        _ => ptr::null_mut(),
    }
}

/// Export extracted Prolog facts and logic-gap rules as a standalone `.pl` string.
///
/// # Safety
/// `engine` must be a valid pointer from `ww_engine_new*`. `text` must be a valid
/// NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_export_prolog(
    engine: *const WwEngine,
    text: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return None;
        }
        // SAFETY: validated non-null handle and NUL-terminated UTF-8 pointer.
        let eng = unsafe { &*engine };
        let input = unsafe { read_c_str(text) }?;
        Some(into_c_string(eng.inner.export_prolog(input)))
    }));
    match result {
        Ok(Some(ptr)) => ptr,
        _ => ptr::null_mut(),
    }
}

/// Free a string previously returned by any `ww_*` function.
///
/// # Safety
/// `s` must be NULL or a pointer previously returned by a `ww_*` function
/// and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ww_string_free(s: *mut c_char) {
    if !s.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: pointer was produced by `CString::into_raw`.
            drop(unsafe { CString::from_raw(s) });
        }));
    }
}
