//! Deterministic S-expression and JSON serializers for FFI and Emacs consumers.

use crate::error::WritingWellError;
use crate::model::{
    AnalysisReport, IssueKind, OutputFormat, ScoreReport, SynonymReport, WritingIssue,
};

/// Escape a string for safe embedding inside a Lisp double-quoted string literal.
fn escape_lisp_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn format_issue_sexp(issue: &WritingIssue) -> String {
    match issue.kind {
        IssueKind::Word => {
            let fixes: Vec<String> = issue.fixes.iter().map(|f| escape_lisp_string(f)).collect();
            format!(
                "(word :span {} :start {} :end {} :fix ({}) :gloss {})",
                escape_lisp_string(&issue.span),
                issue.start,
                issue.end,
                fixes.join(" "),
                escape_lisp_string(&issue.message)
            )
        }
        IssueKind::Syntax => {
            let fix = issue.fixes.first().map(String::as_str).unwrap_or("");
            format!(
                "(syntax :span {} :start {} :end {} :fix {} :note {})",
                escape_lisp_string(&issue.span),
                issue.start,
                issue.end,
                escape_lisp_string(fix),
                escape_lisp_string(&issue.message)
            )
        }
    }
}

/// Format a [`ScoreReport`] as a deterministic S-expression.
pub fn format_score_sexp(score: &ScoreReport) -> String {
    format!(
        "(score :overall {:.1} :lexical {:.1} :grammar {:.1} :syntax {:.1} :logic {:.1} :cefr {})",
        score.overall,
        score.lexical,
        score.grammar,
        score.syntax,
        score.logic,
        escape_lisp_string(score.cefr.as_str())
    )
}

/// Format lexical, syntax, and discourse summary forms for S-expression output.
fn format_metrics_sexp(report: &AnalysisReport) -> Vec<String> {
    let overused: Vec<String> = report
        .lexical
        .overused_words
        .iter()
        .map(|w| escape_lisp_string(w))
        .collect();
    vec![
        format!(
            "(lexical :words {} :unique {} :ttr {:.3} :advanced {:.3} :errors {} :overused ({}))",
            report.lexical.word_count,
            report.lexical.unique_words,
            report.lexical.type_token_ratio,
            report.lexical.advanced_ratio,
            report.lexical.lexical_error_count,
            overused.join(" ")
        ),
        format!(
            "(syntax-stats :sentences {} :avg-len {:.1} :std-len {:.1} :passive {:.3} :clause-depth {:.2} :fk-grade {:.1})",
            report.syntax.sentences.len(),
            report.syntax.avg_sentence_length,
            report.syntax.sentence_length_std,
            report.syntax.passive_ratio,
            report.syntax.avg_clause_depth,
            report.syntax.flesch_kincaid_grade
        ),
        format!(
            "(discourse :paragraphs {} :connectors {} :anaphora {} :cohesion {:.3})",
            report.discourse.paragraph_count,
            report.discourse.connectors.len(),
            report.discourse.anaphora.len(),
            report.discourse.cohesion_ratio
        ),
    ]
}

/// Format a full [`AnalysisReport`] as a deterministic S-expression compatible
/// with `lispm-writtingwell` (including lexical, syntax, discourse, logic-gap,
/// and score forms).
pub fn format_analysis_sexp(report: &AnalysisReport) -> String {
    let mut parts = Vec::new();
    for issue in &report.issues {
        parts.push(format_issue_sexp(issue));
    }
    for gap in &report.logic_gaps {
        parts.push(format!(
            "(logic-gap :sentence {} :kind {} :reason {})",
            escape_lisp_string(&gap.sentence_id),
            gap.kind.as_symbol(),
            escape_lisp_string(&gap.reason)
        ));
    }
    parts.extend(format_metrics_sexp(report));
    parts.push(format_score_sexp(&report.score));

    if report.issues.is_empty() && report.logic_gaps.is_empty() {
        format!("(ok {})", parts.join(" "))
    } else {
        format!("(analysis {})", parts.join(" "))
    }
}

/// Format a [`SynonymReport`] as a deterministic S-expression compatible with
/// `lispm-writtingwell`.
pub fn format_synonyms_sexp(report: &SynonymReport) -> String {
    let items: Vec<String> = report
        .items
        .iter()
        .map(|entry| {
            format!(
                "({} {})",
                escape_lisp_string(&entry.word),
                escape_lisp_string(&entry.gloss)
            )
        })
        .collect();
    format!(
        "(synonyms :word {} :pos {} :items ({}))",
        escape_lisp_string(&report.word),
        report.pos.as_symbol(),
        items.join(" ")
    )
}

/// Serialize an [`AnalysisReport`] in the requested [`OutputFormat`].
pub fn serialize_analysis(
    report: &AnalysisReport,
    format: OutputFormat,
) -> Result<String, WritingWellError> {
    match format {
        OutputFormat::Sexp => Ok(format_analysis_sexp(report)),
        OutputFormat::Json => serde_json::to_string(report)
            .map_err(|err| WritingWellError::Serialization(err.to_string())),
    }
}

/// Serialize a [`SynonymReport`] in the requested [`OutputFormat`].
pub fn serialize_synonyms(
    report: &SynonymReport,
    format: OutputFormat,
) -> Result<String, WritingWellError> {
    match format {
        OutputFormat::Sexp => Ok(format_synonyms_sexp(report)),
        OutputFormat::Json => serde_json::to_string(report)
            .map_err(|err| WritingWellError::Serialization(err.to_string())),
    }
}

/// Serialize a [`ScoreReport`] in the requested [`OutputFormat`].
pub fn serialize_score(
    score: &ScoreReport,
    format: OutputFormat,
) -> Result<String, WritingWellError> {
    match format {
        OutputFormat::Sexp => Ok(format_score_sexp(score)),
        OutputFormat::Json => serde_json::to_string(score)
            .map_err(|err| WritingWellError::Serialization(err.to_string())),
    }
}
