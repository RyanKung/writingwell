//! `writingwell-core`: zero-LLM English writing analyzer.
//!
//! Provides lexical analysis, grammar checking, shallow syntax extraction,
//! paragraph discourse tracking, embedded Prolog logic-gap inference,
//! multi-dimensional scoring, and deterministic S-expression/JSON formatting.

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

use std::sync::Arc;

use harper_core::spell::FstDictionary;
use harper_core::{Dialect, Document};

use crate::discourse::analyze_discourse;
use crate::error::WritingWellError;
use crate::grammar::analyze_grammar;
use crate::lexical::{analyze_lexical, inspect_synonyms};
use crate::model::{AnalysisReport, ScoreReport, SynonymReport};
use crate::prolog::{export_prolog_program, infer_logic_gaps};
use crate::scoring::compute_score;
use crate::syntax::analyze_syntax;

/// Thread-safe WritingWell engine holding the curated dictionary and optional
/// user-supplied Prolog rules.
pub struct Engine {
    dictionary: Arc<FstDictionary>,
    dialect: Dialect,
    extra_prolog_rules: Option<String>,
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
            dictionary: FstDictionary::curated(),
            dialect: Dialect::American,
            extra_prolog_rules: None,
        }
    }

    /// Attach additional custom Prolog rules to be evaluated alongside the built-in rules.
    pub fn with_extra_prolog_rules(mut self, rules: String) -> Self {
        self.extra_prolog_rules = Some(rules);
        self
    }

    /// Run full multi-granularity analysis (lexical, grammar, syntax, discourse,
    /// Prolog logic gaps, and scoring) on `text`.
    pub fn analyze(&self, text: &str) -> Result<AnalysisReport, WritingWellError> {
        let doc = Document::new_plain_english(text, self.dictionary.as_ref());
        let issues = analyze_grammar(&doc, Arc::clone(&self.dictionary), self.dialect);
        let lexical = analyze_lexical(&doc, &issues);
        let syntax = analyze_syntax(text, self.dictionary.as_ref());
        let discourse = analyze_discourse(&syntax);
        let logic_gaps = infer_logic_gaps(&syntax, &discourse, self.extra_prolog_rules.as_deref())?;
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
    pub fn synonyms(&self, word: &str, sentence: &str, limit: usize) -> SynonymReport {
        inspect_synonyms(word, sentence, self.dictionary.as_ref(), limit)
    }

    /// Export the extracted Prolog facts and logic-gap rules for `text`.
    pub fn export_prolog(&self, text: &str) -> String {
        let syntax = analyze_syntax(text, self.dictionary.as_ref());
        let discourse = analyze_discourse(&syntax);
        export_prolog_program(&syntax, &discourse, self.extra_prolog_rules.as_deref())
    }
}

#[cfg(test)]
mod tests {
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
}
