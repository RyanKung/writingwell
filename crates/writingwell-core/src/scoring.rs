//! Multi-dimensional deterministic writing scorer and CEFR band estimator.

use crate::model::{
    CefrLevel, DiscourseReport, IssueKind, LexicalReport, LogicGap, ScoreReport, SyntaxReport,
    WritingIssue,
};

fn round_one_decimal(value: f64) -> f64 {
    (value.clamp(0.0, 100.0) * 10.0).round() / 10.0
}

/// Compute a 0..100 lexical score from vocabulary diversity, advanced word ratio,
/// spelling accuracy, and repetition.
fn score_lexical(lexical: &LexicalReport) -> f64 {
    if lexical.word_count == 0 {
        return 0.0;
    }
    let error_rate = lexical.lexical_error_count as f64 / lexical.word_count as f64;
    let error_penalty = (error_rate * 220.0).min(45.0);
    let overuse_penalty = (lexical.overused_words.len() as f64 * 4.0).min(20.0);
    let diversity_bonus = ((lexical.type_token_ratio - 0.55) * 45.0).clamp(-20.0, 15.0);
    let advanced_bonus = (lexical.advanced_ratio * 35.0).min(22.0);

    (68.0 + diversity_bonus + advanced_bonus - error_penalty - overuse_penalty).clamp(0.0, 100.0)
}

/// Compute a 0..100 grammar score from grammar issue density per 100 words.
fn score_grammar(word_count: usize, issues: &[WritingIssue]) -> f64 {
    if word_count == 0 {
        return 0.0;
    }
    let grammar_errors = issues
        .iter()
        .filter(|issue| issue.kind == IssueKind::Syntax)
        .count();
    let per_hundred = (grammar_errors as f64 / word_count as f64) * 100.0;
    (100.0 - per_hundred * 6.5).clamp(0.0, 100.0)
}

/// Compute a 0..100 syntax score from sentence length rhythm, clause depth, and passive ratio.
fn score_syntax(syntax: &SyntaxReport) -> f64 {
    if syntax.sentences.is_empty() {
        return 0.0;
    }
    let length_penalty = if syntax.avg_sentence_length < 8.0 {
        (8.0 - syntax.avg_sentence_length) * 3.0
    } else if syntax.avg_sentence_length > 30.0 {
        (syntax.avg_sentence_length - 30.0) * 1.8
    } else {
        0.0
    };
    let variety_bonus = if syntax.sentences.len() > 1 {
        (syntax.sentence_length_std * 1.5).min(10.0)
    } else {
        4.0
    };
    let clause_bonus = ((syntax.avg_clause_depth - 1.0) * 10.0).clamp(0.0, 10.0);
    let passive_penalty = if syntax.passive_ratio > 0.35 {
        ((syntax.passive_ratio - 0.35) * 40.0).min(15.0)
    } else {
        0.0
    };

    (82.0 + variety_bonus + clause_bonus - length_penalty - passive_penalty).clamp(0.0, 100.0)
}

/// Compute a 0..100 discourse and logic score from cohesion ratio and Prolog logic gaps.
fn score_logic(syntax: &SyntaxReport, discourse: &DiscourseReport, logic_gaps: &[LogicGap]) -> f64 {
    if syntax.sentences.is_empty() {
        return 0.0;
    }
    let base = 60.0 + discourse.cohesion_ratio * 40.0;
    let gap_penalty = (logic_gaps.len() as f64 * 12.0).min(60.0);
    (base - gap_penalty).clamp(0.0, 100.0)
}

/// Map overall score and readability/vocabulary level to an estimated [`CefrLevel`].
fn estimate_cefr(overall: f64, lexical: &LexicalReport, syntax: &SyntaxReport) -> CefrLevel {
    if lexical.word_count == 0 {
        return CefrLevel::A1;
    }
    let grade_component = (syntax.flesch_kincaid_grade * 6.5).clamp(0.0, 100.0);
    let vocab_component = (lexical.advanced_ratio * 110.0).clamp(0.0, 100.0);
    let composite = overall * 0.50 + grade_component * 0.25 + vocab_component * 0.25;

    if composite >= 92.0 {
        CefrLevel::C2
    } else if composite >= 80.0 {
        CefrLevel::C1
    } else if composite >= 68.0 {
        CefrLevel::B2
    } else if composite >= 54.0 {
        CefrLevel::B1
    } else if composite >= 40.0 {
        CefrLevel::A2
    } else {
        CefrLevel::A1
    }
}

/// Compute the full multi-dimensional [`ScoreReport`].
pub fn compute_score(
    lexical: &LexicalReport,
    issues: &[WritingIssue],
    syntax: &SyntaxReport,
    discourse: &DiscourseReport,
    logic_gaps: &[LogicGap],
) -> ScoreReport {
    let lex_score = score_lexical(lexical);
    let gram_score = score_grammar(lexical.word_count, issues);
    let syn_score = score_syntax(syntax);
    let logic_score = score_logic(syntax, discourse, logic_gaps);
    let overall = lex_score * 0.25 + gram_score * 0.30 + syn_score * 0.20 + logic_score * 0.25;
    let cefr = estimate_cefr(overall, lexical, syntax);

    ScoreReport {
        overall: round_one_decimal(overall),
        lexical: round_one_decimal(lex_score),
        grammar: round_one_decimal(gram_score),
        syntax: round_one_decimal(syn_score),
        logic: round_one_decimal(logic_score),
        cefr,
    }
}
