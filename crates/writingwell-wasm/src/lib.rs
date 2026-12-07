//! WebAssembly (`wasm-bindgen`) bindings for `writingwell-core`.
//!
//! Exposes both a stateful [`WritingWellEngine`] class (supporting custom Prolog
//! rules) and stateless top-level functions backed by a lazily initialized engine.
//! Every analysis endpoint supports `"sexp"` and `"json"` output formats.

#![deny(missing_docs)]

use std::sync::OnceLock;

use wasm_bindgen::prelude::*;
use writingwell_core::Engine;
use writingwell_core::format::{serialize_analysis, serialize_score, serialize_synonyms};
use writingwell_core::model::OutputFormat;

static DEFAULT_ENGINE: OnceLock<Engine> = OnceLock::new();

fn default_engine() -> &'static Engine {
    DEFAULT_ENGINE.get_or_init(Engine::new)
}

fn parse_format(format: Option<String>) -> Result<OutputFormat, JsValue> {
    match format {
        None => Ok(OutputFormat::Sexp),
        Some(raw) => OutputFormat::parse(&raw).map_err(|e| JsValue::from_str(&e.to_string())),
    }
}

/// Stateful WritingWell engine handle for JavaScript / TypeScript / WebAssembly callers.
#[wasm_bindgen]
pub struct WritingWellEngine {
    inner: Engine,
}

#[wasm_bindgen]
impl WritingWellEngine {
    /// Create a new engine with the built-in curated dictionary and Prolog rules.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Engine::new(),
        }
    }

    /// Create a new engine with additional custom Prolog rules appended to the built-in set.
    #[wasm_bindgen(js_name = withExtraPrologRules)]
    pub fn with_extra_prolog_rules(extra_rules: &str) -> Self {
        Self {
            inner: Engine::new().with_extra_prolog_rules(extra_rules.to_owned()),
        }
    }

    /// Run full multi-granularity analysis (lexical, grammar, syntax, discourse,
    /// Prolog logic gaps, and score). `format` is `"sexp"` (default) or `"json"`.
    pub fn analyze(&self, text: &str, format: Option<String>) -> Result<String, JsValue> {
        let fmt = parse_format(format)?;
        let report = self
            .inner
            .analyze(text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        serialize_analysis(&report, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Compute only the multi-dimensional score and CEFR estimate.
    /// `format` is `"sexp"` (default) or `"json"`.
    pub fn score(&self, text: &str, format: Option<String>) -> Result<String, JsValue> {
        let fmt = parse_format(format)?;
        let score = self
            .inner
            .score(text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        serialize_score(&score, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Look up context-aware synonyms for `word` within optional `sentence`.
    /// `limit` defaults to 6; `format` is `"sexp"` (default) or `"json"`.
    pub fn synonyms(
        &self,
        word: &str,
        sentence: Option<String>,
        limit: Option<usize>,
        format: Option<String>,
    ) -> Result<String, JsValue> {
        let fmt = parse_format(format)?;
        let sent = sentence.as_deref().unwrap_or("");
        let max_items = limit.filter(|&n| n > 0).unwrap_or(6);
        let report = self.inner.synonyms(word, sent, max_items);
        serialize_synonyms(&report, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Export extracted Prolog facts and logic-gap rules as a standalone `.pl` string.
    #[wasm_bindgen(js_name = exportProlog)]
    pub fn export_prolog(&self, text: &str) -> String {
        self.inner.export_prolog(text)
    }
}

impl Default for WritingWellEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Analyze `text` using the shared default engine. `format` is `"sexp"` or `"json"`.
#[wasm_bindgen]
pub fn analyze(text: &str, format: Option<String>) -> Result<String, JsValue> {
    let fmt = parse_format(format)?;
    let report = default_engine()
        .analyze(text)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    serialize_analysis(&report, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Score `text` using the shared default engine. `format` is `"sexp"` or `"json"`.
#[wasm_bindgen]
pub fn score(text: &str, format: Option<String>) -> Result<String, JsValue> {
    let fmt = parse_format(format)?;
    let report = default_engine()
        .score(text)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    serialize_score(&report, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Look up context-aware synonyms using the shared default engine.
#[wasm_bindgen]
pub fn synonyms(
    word: &str,
    sentence: Option<String>,
    limit: Option<usize>,
    format: Option<String>,
) -> Result<String, JsValue> {
    let fmt = parse_format(format)?;
    let sent = sentence.as_deref().unwrap_or("");
    let max_items = limit.filter(|&n| n > 0).unwrap_or(6);
    let report = default_engine().synonyms(word, sent, max_items);
    serialize_synonyms(&report, fmt).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Export Prolog facts and logic-gap rules using the shared default engine.
#[wasm_bindgen(js_name = exportProlog)]
pub fn export_prolog(text: &str) -> String {
    default_engine().export_prolog(text)
}
