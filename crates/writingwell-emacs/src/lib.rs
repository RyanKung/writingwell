//! Native Emacs Dynamic Module for `writingwell-core`.
//!
//! Implements the GNU Emacs 25+ dynamic module C ABI directly without external
//! proc-macro dependencies. Loading this shared library via `(module-load ...)`
//! registers:
//! - `writingwell-native-analyze (text &optional format)`
//! - `writingwell-native-synonyms (word &optional sentence limit format)`
//! - `writingwell-native-score (text &optional format)`
//! - `writingwell-native-export-prolog (text)`
//!
//! Also provides the `writingwell-native` feature.

#![deny(missing_docs)]

use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::OnceLock;

use writingwell_core::Engine;
use writingwell_core::format::{serialize_analysis, serialize_score, serialize_synonyms};
use writingwell_core::model::OutputFormat;

/// Required GPL compatibility symbol for GNU Emacs dynamic modules.
#[unsafe(no_mangle)]
pub static plugin_is_GPL_compatible: c_int = 1;

static ENGINE: OnceLock<Engine> = OnceLock::new();

fn shared_engine() -> &'static Engine {
    ENGINE.get_or_init(Engine::new)
}

#[repr(C)]
struct EmacsValueTag {
    _private: [u8; 0],
}
type EmacsValue = *mut EmacsValueTag;

#[repr(C)]
struct EmacsRuntimePrivate {
    _private: [u8; 0],
}

#[repr(C)]
struct EmacsEnvPrivate {
    _private: [u8; 0],
}

type EmacsFunction = unsafe extern "C" fn(
    env: *mut EmacsEnv25,
    nargs: isize,
    args: *mut EmacsValue,
    data: *mut c_void,
) -> EmacsValue;

type EmacsFinalizer = unsafe extern "C" fn(data: *mut c_void);

#[repr(C)]
struct EmacsRuntime {
    size: isize,
    private_members: *mut EmacsRuntimePrivate,
    get_environment: unsafe extern "C" fn(runtime: *mut EmacsRuntime) -> *mut EmacsEnv25,
}

#[repr(C)]
struct EmacsEnv25 {
    size: isize,
    private_members: *mut EmacsEnvPrivate,
    make_global_ref: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> EmacsValue,
    free_global_ref: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue),
    non_local_exit_check: unsafe extern "C" fn(*mut EmacsEnv25) -> c_int,
    non_local_exit_clear: unsafe extern "C" fn(*mut EmacsEnv25),
    non_local_exit_get:
        unsafe extern "C" fn(*mut EmacsEnv25, *mut EmacsValue, *mut EmacsValue) -> c_int,
    non_local_exit_signal: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, EmacsValue),
    non_local_exit_throw: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, EmacsValue),
    make_function: unsafe extern "C" fn(
        *mut EmacsEnv25,
        isize,
        isize,
        EmacsFunction,
        *const c_char,
        *mut c_void,
    ) -> EmacsValue,
    funcall:
        unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, isize, *mut EmacsValue) -> EmacsValue,
    intern: unsafe extern "C" fn(*mut EmacsEnv25, *const c_char) -> EmacsValue,
    type_of: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> EmacsValue,
    is_not_nil: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> bool,
    eq: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, EmacsValue) -> bool,
    extract_integer: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> i64,
    make_integer: unsafe extern "C" fn(*mut EmacsEnv25, i64) -> EmacsValue,
    extract_float: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> f64,
    make_float: unsafe extern "C" fn(*mut EmacsEnv25, f64) -> EmacsValue,
    copy_string_contents:
        unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, *mut c_char, *mut isize) -> bool,
    make_string: unsafe extern "C" fn(*mut EmacsEnv25, *const c_char, isize) -> EmacsValue,
    make_user_ptr:
        unsafe extern "C" fn(*mut EmacsEnv25, Option<EmacsFinalizer>, *mut c_void) -> EmacsValue,
    get_user_ptr: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> *mut c_void,
    set_user_ptr: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, *mut c_void),
    get_user_finalizer: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> Option<EmacsFinalizer>,
    set_user_finalizer: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, Option<EmacsFinalizer>),
    vec_get: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, isize) -> EmacsValue,
    vec_set: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue, isize, EmacsValue),
    vec_size: unsafe extern "C" fn(*mut EmacsEnv25, EmacsValue) -> isize,
}

unsafe fn intern(env: *mut EmacsEnv25, name: &str) -> EmacsValue {
    let Ok(c_name) = CString::new(name) else {
        return ptr::null_mut();
    };
    unsafe { ((*env).intern)(env, c_name.as_ptr()) }
}

unsafe fn make_lisp_string(env: *mut EmacsEnv25, text: &str) -> EmacsValue {
    let bytes = text.as_bytes();
    let len = isize::try_from(bytes.len()).unwrap_or(0);
    unsafe { ((*env).make_string)(env, bytes.as_ptr().cast::<c_char>(), len) }
}

unsafe fn signal_error(env: *mut EmacsEnv25, message: &str) -> EmacsValue {
    unsafe {
        let err_sym = intern(env, "error");
        let list_sym = intern(env, "list");
        let msg_val = make_lisp_string(env, message);
        let mut list_args = [msg_val];
        let data = ((*env).funcall)(env, list_sym, 1, list_args.as_mut_ptr());
        ((*env).non_local_exit_signal)(env, err_sym, data);
        intern(env, "nil")
    }
}

unsafe fn extract_lisp_string(env: *mut EmacsEnv25, val: EmacsValue) -> Option<String> {
    let mut len: isize = 0;
    let ok = unsafe { ((*env).copy_string_contents)(env, val, ptr::null_mut(), &mut len) };
    if !ok || len <= 0 {
        return None;
    }
    let size = usize::try_from(len).ok()?;
    let mut buf = vec![0u8; size];
    let ok2 = unsafe {
        ((*env).copy_string_contents)(env, val, buf.as_mut_ptr().cast::<c_char>(), &mut len)
    };
    if !ok2 {
        return None;
    }
    if buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

unsafe fn arg_at(args: *mut EmacsValue, nargs: isize, index: isize) -> Option<EmacsValue> {
    if args.is_null() || index < 0 || index >= nargs {
        return None;
    }
    Some(unsafe { *args.offset(index) })
}

unsafe fn parse_optional_format(
    env: *mut EmacsEnv25,
    args: *mut EmacsValue,
    nargs: isize,
    index: isize,
) -> Result<OutputFormat, String> {
    let Some(val) = (unsafe { arg_at(args, nargs, index) }) else {
        return Ok(OutputFormat::Sexp);
    };
    if !unsafe { ((*env).is_not_nil)(env, val) } {
        return Ok(OutputFormat::Sexp);
    }
    let Some(raw) = (unsafe { extract_lisp_string(env, val) }) else {
        return Err("format argument must be a string (\"sexp\" or \"json\")".to_owned());
    };
    OutputFormat::parse(&raw).map_err(|e| e.to_string())
}

unsafe extern "C" fn fn_analyze(
    env: *mut EmacsEnv25,
    nargs: isize,
    args: *mut EmacsValue,
    _data: *mut c_void,
) -> EmacsValue {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let Some(text_val) = arg_at(args, nargs, 0) else {
            return signal_error(env, "missing TEXT argument");
        };
        let Some(text) = extract_lisp_string(env, text_val) else {
            return signal_error(env, "TEXT must be a UTF-8 string");
        };
        let fmt = match parse_optional_format(env, args, nargs, 1) {
            Ok(f) => f,
            Err(msg) => return signal_error(env, &msg),
        };
        match shared_engine()
            .analyze(&text)
            .and_then(|r| serialize_analysis(&r, fmt))
        {
            Ok(rendered) => make_lisp_string(env, &rendered),
            Err(err) => signal_error(env, &err.to_string()),
        }
    }));
    res.unwrap_or_else(|_| unsafe { signal_error(env, "writingwell-native internal error") })
}

unsafe extern "C" fn fn_score(
    env: *mut EmacsEnv25,
    nargs: isize,
    args: *mut EmacsValue,
    _data: *mut c_void,
) -> EmacsValue {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let Some(text_val) = arg_at(args, nargs, 0) else {
            return signal_error(env, "missing TEXT argument");
        };
        let Some(text) = extract_lisp_string(env, text_val) else {
            return signal_error(env, "TEXT must be a UTF-8 string");
        };
        let fmt = match parse_optional_format(env, args, nargs, 1) {
            Ok(f) => f,
            Err(msg) => return signal_error(env, &msg),
        };
        match shared_engine()
            .score(&text)
            .and_then(|s| serialize_score(&s, fmt))
        {
            Ok(rendered) => make_lisp_string(env, &rendered),
            Err(err) => signal_error(env, &err.to_string()),
        }
    }));
    res.unwrap_or_else(|_| unsafe { signal_error(env, "writingwell-native internal error") })
}

unsafe extern "C" fn fn_synonyms(
    env: *mut EmacsEnv25,
    nargs: isize,
    args: *mut EmacsValue,
    _data: *mut c_void,
) -> EmacsValue {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let Some(word_val) = arg_at(args, nargs, 0) else {
            return signal_error(env, "missing WORD argument");
        };
        let Some(word) = extract_lisp_string(env, word_val) else {
            return signal_error(env, "WORD must be a UTF-8 string");
        };
        let sentence = arg_at(args, nargs, 1)
            .filter(|&v| ((*env).is_not_nil)(env, v))
            .and_then(|v| extract_lisp_string(env, v))
            .unwrap_or_default();
        let limit = arg_at(args, nargs, 2)
            .filter(|&v| ((*env).is_not_nil)(env, v))
            .map(|v| ((*env).extract_integer)(env, v))
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(6);
        let fmt = match parse_optional_format(env, args, nargs, 3) {
            Ok(f) => f,
            Err(msg) => return signal_error(env, &msg),
        };
        let report = shared_engine().synonyms(&word, &sentence, limit);
        match serialize_synonyms(&report, fmt) {
            Ok(rendered) => make_lisp_string(env, &rendered),
            Err(err) => signal_error(env, &err.to_string()),
        }
    }));
    res.unwrap_or_else(|_| unsafe { signal_error(env, "writingwell-native internal error") })
}

unsafe extern "C" fn fn_export_prolog(
    env: *mut EmacsEnv25,
    nargs: isize,
    args: *mut EmacsValue,
    _data: *mut c_void,
) -> EmacsValue {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let Some(text_val) = arg_at(args, nargs, 0) else {
            return signal_error(env, "missing TEXT argument");
        };
        let Some(text) = extract_lisp_string(env, text_val) else {
            return signal_error(env, "TEXT must be a UTF-8 string");
        };
        let prolog = shared_engine().export_prolog(&text);
        make_lisp_string(env, &prolog)
    }));
    res.unwrap_or_else(|_| unsafe { signal_error(env, "writingwell-native internal error") })
}

unsafe fn bind_function(
    env: *mut EmacsEnv25,
    name: &str,
    min_arity: isize,
    max_arity: isize,
    func: EmacsFunction,
    doc: &str,
) -> bool {
    let Ok(c_doc) = CString::new(doc) else {
        return false;
    };
    unsafe {
        let sym = intern(env, name);
        let fset = intern(env, "fset");
        let fun = ((*env).make_function)(
            env,
            min_arity,
            max_arity,
            func,
            c_doc.as_ptr(),
            ptr::null_mut(),
        );
        let mut fset_args = [sym, fun];
        ((*env).funcall)(env, fset, 2, fset_args.as_mut_ptr());
        ((*env).non_local_exit_check)(env) == 0
    }
}

/// Entry point invoked by GNU Emacs when loading this dynamic module.
///
/// # Safety
/// `runtime` must be a valid `struct emacs_runtime *` passed by GNU Emacs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emacs_module_init(runtime: *mut c_void) -> c_int {
    if runtime.is_null() {
        return 1;
    }
    let runtime = runtime.cast::<EmacsRuntime>();
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        let env = ((*runtime).get_environment)(runtime);
        if env.is_null() {
            return 1;
        }
        let ok = bind_function(
            env,
            "writingwell-native-analyze",
            1,
            2,
            fn_analyze,
            "Analyze TEXT across lexical, grammar, syntax, discourse, Prolog logic, and score.\n\
             Optional FORMAT is \"sexp\" (default) or \"json\".",
        ) && bind_function(
            env,
            "writingwell-native-score",
            1,
            2,
            fn_score,
            "Compute multi-dimensional score and CEFR estimate for TEXT.\n\
             Optional FORMAT is \"sexp\" (default) or \"json\".",
        ) && bind_function(
            env,
            "writingwell-native-synonyms",
            1,
            4,
            fn_synonyms,
            "Look up context-aware synonyms for WORD in optional SENTENCE.\n\
             Optional LIMIT defaults to 6; FORMAT is \"sexp\" (default) or \"json\".",
        ) && bind_function(
            env,
            "writingwell-native-export-prolog",
            1,
            1,
            fn_export_prolog,
            "Export extracted Prolog discourse facts and logic-gap rules for TEXT.",
        );
        if !ok {
            return 1;
        }
        let provide = intern(env, "provide");
        let feat = intern(env, "writingwell-native");
        let mut provide_args = [feat];
        ((*env).funcall)(env, provide, 1, provide_args.as_mut_ptr());
        if ((*env).non_local_exit_check)(env) == 0 {
            0
        } else {
            1
        }
    }));
    result.unwrap_or(1)
}
