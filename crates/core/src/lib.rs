//! `writingwell`: zero-LLM English writing analyzer.
//!
//! Provides lexical analysis, grammar checking, shallow syntax extraction,
//! paragraph discourse tracking, embedded Prolog logic-gap inference,
//! pure-Rust multi-task neural inference (`ml`), bounded continual learning
//! (`continual`, powered by `bclr`), multi-dimensional scoring, and
//! deterministic S-expression/JSON formatting.

#![deny(missing_docs)]

pub mod continual;
pub mod discourse;
pub mod error;
pub mod format;
pub mod grammar;
pub mod lexical;
pub mod ml;
pub mod model;
pub mod prolog;
pub mod scoring;
pub mod syntax;
pub mod thesaurus;
pub mod unify;

use std::path::Path;
use std::sync::Arc;

use bclr::{Effect, GateVerdict, OracleSource, RunId};
use harper_core::spell::MutableDictionary;
use harper_core::{Dialect, Document};

use crate::continual::{
    AdaptiveWritingModel, FrozenWritingBenchmark, WritingWellKey, WritingWellLabel,
};
use crate::discourse::analyze_discourse;
use crate::error::WritingWellError;
use crate::grammar::analyze_grammar;
use crate::lexical::{analyze_lexical, inspect_synonyms};
use crate::ml::{NliLabel, WritingWellMT, tokenize_words};
use crate::model::{
    AnalysisReport, IssueKind, LogicGap, LogicGapKind, ScoreReport, SynonymReport, WritingIssue,
};
use crate::prolog::{export_prolog_program, infer_logic_gaps};
use crate::scoring::compute_score;
use crate::syntax::analyze_syntax;

const ML_CONFUSABLE_THRESHOLD: f32 = 0.85;
const ML_NLI_CONTRADICTION_THRESHOLD: f32 = 0.85;

const CONFUSABLE_TOKENS: &[&str] = &[
    "there", "their", "they're", "affect", "effect", "its", "it's", "than", "then", "lose", "loose",
];

/// Thread-safe WritingWell engine holding the curated dictionary, optional
/// custom Prolog rules, and optional BCLR-backed multi-task neural model.
pub struct Engine {
    dictionary: Arc<MutableDictionary>,
    dialect: Dialect,
    extra_prolog_rules: Option<String>,
    adaptive_ml: Option<AdaptiveWritingModel>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Create a new engine with Harper's curated American English dictionary.
    pub fn new() -> Self {
        Self {
            dictionary: MutableDictionary::curated(),
            dialect: Dialect::American,
            extra_prolog_rules: None,
            adaptive_ml: None,
        }
    }

    /// Attach additional custom Prolog rules to be evaluated alongside the built-in rules.
    pub fn with_extra_prolog_rules(mut self, rules: String) -> Self {
        self.extra_prolog_rules = Some(rules);
        self
    }

    /// Attach a BCLR-backed [`AdaptiveWritingModel`] for neural disambiguation,
    /// contextual synonym reranking, NLI contradiction detection, and fast-path adaptation.
    pub fn with_adaptive_model(mut self, model: AdaptiveWritingModel) -> Self {
        self.adaptive_ml = Some(model);
        self
    }

    /// Load a `WritingWellMT` directory (`config.json` + `model.safetensors`) and attach
    /// it with default BCLR settings.
    pub fn with_ml_dir(
        self,
        dir: &Path,
        baseline_id: String,
        held_out: FrozenWritingBenchmark,
    ) -> Result<Self, WritingWellError> {
        let mt = WritingWellMT::from_dir(dir)?;
        let adaptive = AdaptiveWritingModel::with_defaults(baseline_id, mt, held_out)?;
        Ok(self.with_adaptive_model(adaptive))
    }

    /// Inspect the attached [`AdaptiveWritingModel`], if any.
    pub fn adaptive_model(&self) -> Option<&AdaptiveWritingModel> {
        self.adaptive_ml.as_ref()
    }

    /// Record a verified external-oracle correction through the embedded `bclr` runtime.
    pub fn record_correction(
        &mut self,
        key: WritingWellKey,
        label: WritingWellLabel,
        source: OracleSource,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let adaptive = self.adaptive_ml.as_mut().ok_or_else(|| {
            WritingWellError::ModelLoad("adaptive ML model is not attached to Engine".into())
        })?;
        adaptive.record_correction(key, label, source)
    }

    /// Suppress a false-positive diagnostic on `(context, token)` immediately via BCLR fast path.
    pub fn ignore_false_positive(
        &mut self,
        context: &str,
        token: &str,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.record_correction(
            WritingWellKey::GecSpan {
                context: context.to_string(),
                token: token.to_string(),
            },
            WritingWellLabel::IgnoreFalsePositive,
            OracleSource::UserCorrection,
        )
    }

    /// Notify BCLR that the host editor is idle to check whether slow-path consolidation should run.
    pub fn on_idle(
        &mut self,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let adaptive = self.adaptive_ml.as_mut().ok_or_else(|| {
            WritingWellError::ModelLoad("adaptive ML model is not attached to Engine".into())
        })?;
        adaptive.on_idle()
    }

    /// Report completion of a slow-path fresh-weight training run to BCLR.
    pub fn complete_training(
        &mut self,
        run_id: RunId,
        candidate_id: String,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let adaptive = self.adaptive_ml.as_mut().ok_or_else(|| {
            WritingWellError::ModelLoad("adaptive ML model is not attached to Engine".into())
        })?;
        adaptive.complete_training(run_id, candidate_id)
    }

    /// Report frozen benchmark gate verdict for `run_id` to BCLR.
    pub fn complete_benchmark(
        &mut self,
        run_id: RunId,
        verdict: GateVerdict,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let adaptive = self.adaptive_ml.as_mut().ok_or_else(|| {
            WritingWellError::ModelLoad("adaptive ML model is not attached to Engine".into())
        })?;
        adaptive.complete_benchmark(run_id, verdict)
    }

    /// Report online user acceptance or rejection/undo to BCLR's circuit breaker.
    pub fn record_online_feedback(
        &mut self,
        accepted: bool,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let adaptive = self.adaptive_ml.as_mut().ok_or_else(|| {
            WritingWellError::ModelLoad("adaptive ML model is not attached to Engine".into())
        })?;
        adaptive.record_online_feedback(accepted)
    }

    /// Run full multi-granularity analysis (lexical, grammar, syntax, discourse,
    /// Prolog logic gaps, optional ML + BCLR refinement, and scoring) on `text`.
    pub fn analyze(&self, text: &str) -> Result<AnalysisReport, WritingWellError> {
        let doc = Document::new_plain_english(text, self.dictionary.as_ref());
        let mut issues = analyze_grammar(&doc, Arc::clone(&self.dictionary), self.dialect);
        let syntax = analyze_syntax(text, self.dictionary.as_ref());
        let discourse = analyze_discourse(&syntax);
        let mut logic_gaps =
            infer_logic_gaps(&syntax, &discourse, self.extra_prolog_rules.as_deref())?;

        if let Some(adaptive) = &self.adaptive_ml {
            // 1. BCLR fast-path false-positive suppression.
            issues.retain(|issue| {
                if adaptive.is_suppressed_false_positive(text, &issue.span) {
                    return false;
                }
                !syntax
                    .sentences
                    .iter()
                    .any(|s| adaptive.is_suppressed_false_positive(&s.text, &issue.span))
            });

            // 2. ML + BCLR confusable-word contextual disambiguation.
            augment_confusable_issues(text, &syntax.sentences, adaptive, &mut issues);

            // 3. ML + BCLR semantic NLI contradiction detection feeding logic_gaps.
            augment_nli_contradictions(&syntax.sentences, adaptive, &mut logic_gaps);
        }

        let lexical = analyze_lexical(&doc, &issues);
        let score = compute_score(&lexical, &issues, &syntax, &discourse, &logic_gaps);

        Ok(AnalysisReport {
            lexical,
            issues,
            syntax,
            discourse,
            logic_gaps,
            score,
        })
    }

    /// Compute only the multi-dimensional writing score for `text`.
    pub fn score(&self, text: &str) -> Result<ScoreReport, WritingWellError> {
        Ok(self.analyze(text)?.score)
    }

    /// Look up context-aware synonyms and definition for `word` in `sentence`.
    ///
    /// When an [`AdaptiveWritingModel`] is attached, candidates are reranked by
    /// contextual cosine similarity using the shared Transformer encoder.
    pub fn synonyms(&self, word: &str, sentence: &str, limit: usize) -> SynonymReport {
        let mut report = inspect_synonyms(word, sentence, self.dictionary.as_ref(), limit);
        if let Some(adaptive) = &self.adaptive_ml
            && report.items.len() > 1
        {
            let target = word.trim().to_ascii_lowercase();
            let words = tokenize_words(sentence);
            if let Some(word_idx) = words.iter().position(|w| *w == target) {
                let candidates: Vec<(&str, &str)> = report
                    .items
                    .iter()
                    .map(|item| (item.word.as_str(), item.gloss.as_str()))
                    .collect();
                let ranked = adaptive
                    .model()
                    .rerank_synonyms(sentence, word_idx, &candidates);
                let mut reordered = Vec::with_capacity(report.items.len());
                for r in ranked {
                    if let Some(pos) = report.items.iter().position(|it| it.word == r.word) {
                        reordered.push(report.items.remove(pos));
                    }
                }
                reordered.extend(report.items);
                report.items = reordered;
            }
        }
        report
    }

    /// Export the extracted Prolog facts and logic-gap rules for `text`.
    pub fn export_prolog(&self, text: &str) -> String {
        let syntax = analyze_syntax(text, self.dictionary.as_ref());
        let discourse = analyze_discourse(&syntax);
        export_prolog_program(&syntax, &discourse, self.extra_prolog_rules.as_deref())
    }
}

fn augment_confusable_issues(
    full_text: &str,
    sentences: &[crate::model::SentenceSyntax],
    adaptive: &AdaptiveWritingModel,
    issues: &mut Vec<WritingIssue>,
) {
    let mut search_from = 0usize;
    for sentence in sentences {
        let Some(rel_byte) = full_text
            .get(search_from..)
            .and_then(|tail| tail.find(&sentence.text))
        else {
            continue;
        };
        let sent_byte_start = search_from.saturating_add(rel_byte);
        search_from = sent_byte_start.saturating_add(sentence.text.len());
        let sent_char_offset = full_text
            .get(..sent_byte_start)
            .map_or(0, |prefix| prefix.chars().count());

        let spans = tokenize_with_char_spans(&sentence.text);
        for (word_idx, (tok, start_char, end_char)) in spans.into_iter().enumerate() {
            if !CONFUSABLE_TOKENS.contains(&tok.as_str()) {
                continue;
            }
            let abs_start = sent_char_offset.saturating_add(start_char);
            let abs_end = sent_char_offset.saturating_add(end_char);
            let overlaps = issues
                .iter()
                .any(|existing| existing.start < abs_end && abs_start < existing.end);
            if overlaps {
                continue;
            }
            if let Some(pred) = adaptive.predict_confusable_adaptive(&sentence.text, word_idx)
                && pred.confidence >= ML_CONFUSABLE_THRESHOLD
                && pred.label != "NONE"
                && pred.label != tok
            {
                let span_text: String = sentence
                    .text
                    .chars()
                    .skip(start_char)
                    .take(end_char.saturating_sub(start_char))
                    .collect();
                if adaptive.is_suppressed_false_positive(full_text, &span_text)
                    || adaptive.is_suppressed_false_positive(&sentence.text, &span_text)
                {
                    continue;
                }
                let suggestion = preserve_initial_case(&span_text, &pred.label);
                issues.push(WritingIssue {
                    kind: IssueKind::Word,
                    category: "Confusable".to_string(),
                    start: abs_start,
                    end: abs_end,
                    span: span_text,
                    fixes: vec![suggestion.clone()],
                    message: format!("Contextual confusable check suggests `{suggestion}`."),
                });
            }
        }
    }
    issues.sort_by_key(|i| (i.start, i.end));
}

fn augment_nli_contradictions(
    sentences: &[crate::model::SentenceSyntax],
    adaptive: &AdaptiveWritingModel,
    logic_gaps: &mut Vec<LogicGap>,
) {
    for pair in sentences.windows(2) {
        let (Some(prev), Some(curr)) = (pair.first(), pair.get(1)) else {
            continue;
        };
        let already_flagged = logic_gaps
            .iter()
            .any(|g| g.kind == LogicGapKind::DirectContradiction && g.sentence_id == curr.id);
        if already_flagged {
            continue;
        }
        let pred = adaptive.predict_nli_adaptive(&prev.text, &curr.text);
        let contra_prob = pred.probs.get(1).copied().unwrap_or(0.0);
        if pred.label == NliLabel::Contradiction && contra_prob >= ML_NLI_CONTRADICTION_THRESHOLD {
            logic_gaps.push(LogicGap {
                sentence_id: curr.id.clone(),
                kind: LogicGapKind::DirectContradiction,
                reason: format!(
                    "Sentence `{}` semantically contradicts `{}` (NLI confidence {:.0}%).",
                    curr.id,
                    prev.id,
                    contra_prob * 100.0
                ),
            });
        }
    }
}

fn tokenize_with_char_spans(text: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut chars = text.chars().enumerate().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            let mut word = String::new();
            word.push(ch.to_ascii_lowercase());
            let mut end = idx.saturating_add(1);
            while let Some(&(next_idx, next_ch)) = chars.peek() {
                if next_ch.is_ascii_alphanumeric() {
                    word.push(next_ch.to_ascii_lowercase());
                    end = next_idx.saturating_add(1);
                    let _ = chars.next();
                } else {
                    break;
                }
            }
            if chars.peek().is_some_and(|&(_, c)| c == '\'') {
                let mut lookahead = chars.clone();
                let _ = lookahead.next();
                if lookahead
                    .peek()
                    .is_some_and(|&(_, c)| c.is_ascii_alphabetic())
                {
                    let _ = chars.next();
                    word.push('\'');
                    end = end.saturating_add(1);
                    while let Some(&(next_idx, next_ch)) = chars.peek() {
                        if next_ch.is_ascii_alphabetic() {
                            word.push(next_ch.to_ascii_lowercase());
                            end = next_idx.saturating_add(1);
                            let _ = chars.next();
                        } else {
                            break;
                        }
                    }
                }
            }
            out.push((word, idx, end));
        } else {
            out.push((ch.to_lowercase().to_string(), idx, idx.saturating_add(1)));
        }
    }
    out
}

fn preserve_initial_case(original: &str, replacement: &str) -> String {
    if original.chars().next().is_some_and(char::is_uppercase) {
        let mut chars = replacement.chars();
        if let Some(first) = chars.next() {
            let mut s = first.to_uppercase().to_string();
            s.push_str(chars.as_str());
            return s;
        }
    }
    replacement.to_string()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::format::{format_analysis_sexp, format_synonyms_sexp};
    use crate::model::{IssueKind, LogicGapKind};

    #[test]
    fn spelling_error_produces_word_issue_and_fix() -> Result<(), WritingWellError> {
        let engine = Engine::new();
        let report = engine.analyze("The systm reduces latency quickly.")?;
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.kind == IssueKind::Word && i.span == "systm"),
            "expected spelling issue for 'systm', got {:?}",
            report.issues
        );
        Ok(())
    }

    #[test]
    fn prolog_detects_unsupported_conclusion_and_dangling_reference() -> Result<(), WritingWellError>
    {
        let engine = Engine::new();
        let text = "This proves our point. Caching reduces latency. Therefore, bicycles are blue.";
        let report = engine.analyze(text)?;
        assert!(
            report
                .logic_gaps
                .iter()
                .any(|g| g.kind == LogicGapKind::DanglingReference && g.sentence_id == "s1"),
            "expected dangling_reference on s1, got {:?}",
            report.logic_gaps
        );
        assert!(
            report
                .logic_gaps
                .iter()
                .any(|g| g.kind == LogicGapKind::UnsupportedConclusion && g.sentence_id == "s3"),
            "expected unsupported_conclusion on s3, got {:?}",
            report.logic_gaps
        );
        Ok(())
    }

    #[test]
    fn prolog_detects_direct_contradiction() -> Result<(), WritingWellError> {
        let engine = Engine::new();
        let text = "Caching reduces latency. Caching does not reduce latency.";
        let report = engine.analyze(text)?;
        assert!(
            report
                .logic_gaps
                .iter()
                .any(|g| g.kind == LogicGapKind::DirectContradiction),
            "expected direct_contradiction, got {:?}",
            report.logic_gaps
        );
        Ok(())
    }

    #[test]
    fn synonym_lookup_returns_context_items_and_valid_sexp() {
        let engine = Engine::new();
        let syn = engine.synonyms("improve", "We can improve latency with caching.", 5);
        assert!(!syn.items.is_empty());
        let sexp = format_synonyms_sexp(&syn);
        assert!(sexp.starts_with("(synonyms :word \"improve\""));
    }

    #[test]
    fn coherent_academic_paragraph_scores_higher_than_broken_text() -> Result<(), WritingWellError>
    {
        let engine = Engine::new();
        let good = "Caching reduces network latency significantly. \
                    Because caching avoids redundant queries, this mechanism improves throughput.";
        let bad = "This is bad. The systm hav an applez. Therefore, bananas fly.";
        let good_report = engine.analyze(good)?;
        let bad_report = engine.analyze(bad)?;
        assert!(
            good_report.score.overall > bad_report.score.overall,
            "expected good ({}) > bad ({})",
            good_report.score.overall,
            bad_report.score.overall
        );
        let sexp = format_analysis_sexp(&bad_report);
        assert!(sexp.starts_with("(analysis "));
        Ok(())
    }

    #[test]
    fn analysis_and_synonyms_support_both_sexp_and_json_formats() -> Result<(), WritingWellError> {
        use crate::format::{serialize_analysis, serialize_score, serialize_synonyms};
        use crate::model::OutputFormat;

        let engine = Engine::new();
        let report = engine.analyze("The systm reduces latency. Therefore, bicycles are blue.")?;

        let sexp = serialize_analysis(&report, OutputFormat::Sexp)?;
        assert!(sexp.contains("(lexical "));
        assert!(sexp.contains("(syntax-stats "));
        assert!(sexp.contains("(discourse "));
        assert!(sexp.contains("(logic-gap "));
        assert!(sexp.contains("(score "));

        let json = serialize_analysis(&report, OutputFormat::Json)?;
        let parsed: serde_json::Value = serde_json::from_str(&json)
            .map_err(|e| WritingWellError::Serialization(e.to_string()))?;
        assert!(parsed.get("lexical").is_some());
        assert!(parsed.get("issues").is_some());
        assert!(parsed.get("syntax").is_some());
        assert!(parsed.get("discourse").is_some());
        assert!(parsed.get("logic_gaps").is_some());
        assert!(parsed.get("score").is_some());

        let score_json = serialize_score(&report.score, OutputFormat::Json)?;
        assert!(score_json.contains("\"overall\""));
        let syn = engine.synonyms("improve", "We improve speed.", 4);
        let syn_json = serialize_synonyms(&syn, OutputFormat::Json)?;
        assert!(syn_json.contains("\"items\""));
        Ok(())
    }

    #[test]
    fn engine_with_bclr_suppresses_false_positive_and_detects_nli_contradiction()
    -> Result<(), WritingWellError> {
        let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/multitask-v1");
        if !model_dir.join("model.safetensors").exists() {
            return Ok(());
        }

        let mut engine = Engine::new().with_ml_dir(
            &model_dir,
            "multitask-v1".to_string(),
            FrozenWritingBenchmark::new(),
        )?;

        // 1. Semantic NLI contradiction missed by pure lexical polarity matching.
        let report = engine.analyze(
            "The engine is completely deterministic. The engine produces random outputs.",
        )?;
        assert!(
            report
                .logic_gaps
                .iter()
                .any(|g| g.kind == LogicGapKind::DirectContradiction && g.sentence_id == "s2"),
            "expected ML NLI contradiction on s2, got {:?}",
            report.logic_gaps
        );

        // 2. BCLR fast-path false-positive suppression takes effect immediately.
        let text = "The systm reduces latency quickly.";
        assert!(
            engine
                .analyze(text)?
                .issues
                .iter()
                .any(|i| i.span == "systm")
        );
        let _ = engine.ignore_false_positive(text, "systm")?;
        assert!(
            !engine
                .analyze(text)?
                .issues
                .iter()
                .any(|i| i.span == "systm")
        );

        // 3. Contextual synonym reranking runs cleanly through Engine::synonyms.
        let syn = engine.synonyms("improve", "We can improve latency with caching.", 5);
        assert!(!syn.items.is_empty());
        Ok(())
    }
}
