//! Grammar and spelling checking layer backed by `harper-core`.

use std::sync::Arc;

use harper_core::linting::{LintGroup, LintKind, Linter, Suggestion};
use harper_core::spell::{Dictionary, FstDictionary};
use harper_core::{Dialect, Document};

use crate::model::{IssueKind, WritingIssue};
use crate::thesaurus::lookup_definition;

/// Map Harper's fine-grained [`LintKind`] to WritingWell's red/yellow highlight [`IssueKind`].
pub fn classify_lint_kind(kind: LintKind) -> IssueKind {
    match kind {
        LintKind::Spelling
        | LintKind::Typo
        | LintKind::WordChoice
        | LintKind::Malapropism
        | LintKind::Eggcorn => IssueKind::Word,
        _ => IssueKind::Syntax,
    }
}

/// Convert a Harper [`Suggestion`] into a displayable replacement string.
fn suggestion_to_string(suggestion: &Suggestion, original: &str) -> String {
    match suggestion {
        Suggestion::ReplaceWith(chars) => chars.iter().collect(),
        Suggestion::InsertAfter(chars) => {
            let suffix: String = chars.iter().collect();
            format!("{original}{suffix}")
        }
        Suggestion::Remove => String::new(),
    }
}

/// Return `true` when `[start, end)` is a single-letter hyphenated prefix such as
/// `S-expressions`, `B-tree`, `C-style`, or `N-gram`.
fn is_hyphenated_single_letter_prefix(source: &[char], start: usize, end: usize) -> bool {
    let is_single_alpha =
        end == start.saturating_add(1) && source.get(start).is_some_and(char::is_ascii_alphabetic);
    let followed_by_hyphen_word = source.get(end) == Some(&'-')
        && source
            .get(end.saturating_add(1))
            .is_some_and(char::is_ascii_alphabetic);
    is_single_alpha && followed_by_hyphen_word
}

/// Merge consecutive issues that share the exact same `(start, end)` span.
fn merge_duplicate_spans(issues: Vec<WritingIssue>) -> Vec<WritingIssue> {
    let mut merged: Vec<WritingIssue> = Vec::with_capacity(issues.len());
    for issue in issues {
        if let Some(prev) = merged.last_mut()
            && prev.start == issue.start
            && prev.end == issue.end
        {
            if prev.kind != IssueKind::Word && issue.kind == IssueKind::Word {
                prev.kind = IssueKind::Word;
            }
            for fix in issue.fixes {
                if !fix.is_empty() && !prev.fixes.contains(&fix) && prev.fixes.len() < 5 {
                    prev.fixes.push(fix);
                }
            }
            continue;
        }
        merged.push(issue);
    }
    merged
}

/// Word token with character offsets inside `source`.
struct WordToken {
    start: usize,
    end: usize,
    lower: String,
    followed_by_break: bool,
}

/// Tokenize ASCII words from `source`, noting clause-breaking punctuation after each word.
fn extract_word_tokens(source: &[char]) -> Vec<WordToken> {
    let mut tokens = Vec::new();
    let len = source.len();
    let mut i = 0;
    while i < len {
        if source.get(i).is_some_and(char::is_ascii_alphabetic) {
            let start = i;
            while i < len
                && source
                    .get(i)
                    .is_some_and(|c| c.is_ascii_alphabetic() || *c == '\'')
            {
                i = i.saturating_add(1);
            }
            let end = i;
            let lower: String = source
                .get(start..end)
                .unwrap_or(&[])
                .iter()
                .map(char::to_ascii_lowercase)
                .collect();
            let mut j = end;
            let mut followed_by_break = false;
            while j < len && source.get(j).is_some_and(|c| !c.is_ascii_alphabetic()) {
                if source
                    .get(j)
                    .is_some_and(|c| matches!(c, '.' | '!' | '?' | ';' | ':' | ',' | '\n'))
                {
                    followed_by_break = true;
                }
                j = j.saturating_add(1);
            }
            tokens.push(WordToken {
                start,
                end,
                lower,
                followed_by_break,
            });
        } else {
            i = i.saturating_add(1);
        }
    }
    tokens
}

/// Detect singular distributive quantifier agreement errors such as
/// `"Each of the modules have ..."` -> `"has"`.
fn check_distributive_agreement(source: &[char]) -> Vec<WritingIssue> {
    let tokens = extract_word_tokens(source);
    let mut out = Vec::new();
    let count = tokens.len();

    for i in 0..count {
        let Some(first) = tokens.get(i) else {
            continue;
        };
        if first.followed_by_break
            || !matches!(first.lower.as_str(), "each" | "one" | "neither" | "either")
        {
            continue;
        }
        let Some(second) = tokens.get(i.saturating_add(1)) else {
            continue;
        };
        if second.lower != "of" || second.followed_by_break {
            continue;
        }
        // Scan up to 4 subsequent tokens in the same clause for a plural finite verb.
        let scan_start = i.saturating_add(2);
        let scan_end = count.min(i.saturating_add(6));
        for k in scan_start..scan_end {
            let Some(tok) = tokens.get(k) else {
                break;
            };
            let singular_fix = match tok.lower.as_str() {
                "have" => Some("has"),
                "are" => Some("is"),
                "were" => Some("was"),
                "do" => Some("does"),
                _ => None,
            };
            if let Some(fix) = singular_fix {
                let span: String = source
                    .get(tok.start..tok.end)
                    .unwrap_or(&[])
                    .iter()
                    .collect();
                out.push(WritingIssue {
                    kind: IssueKind::Syntax,
                    category: String::from("Agreement"),
                    start: tok.start,
                    end: tok.end,
                    span,
                    fixes: vec![String::from(fix)],
                    message: format!(
                        "Singular distributive subject '{}' takes '{}'.",
                        first.lower, fix
                    ),
                });
                break;
            }
            if tok.followed_by_break || matches!(tok.lower.as_str(), "that" | "which" | "who") {
                break;
            }
        }
    }
    out
}

/// Return `true` when `span` is a CamelCase/PascalCase identifier composed of
/// dictionary words and optional single-letter uppercase suffixes/prefixes
/// (e.g., `WritingWell`, `WordNet`, `LispM`, `ModelX`).
fn is_camelcase_compound(span: &str, dictionary: &FstDictionary) -> bool {
    if span.len() < 4 || !span.chars().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let bytes = span.as_bytes();
    let mut segments: Vec<&str> = Vec::new();
    let mut start = 0usize;

    for i in 1..bytes.len() {
        let prev_lower = bytes
            .get(i.saturating_sub(1))
            .is_some_and(u8::is_ascii_lowercase);
        let curr_upper = bytes.get(i).is_some_and(u8::is_ascii_uppercase);
        if prev_lower && curr_upper {
            if let Some(seg) = span.get(start..i) {
                segments.push(seg);
            }
            start = i;
        }
    }
    if let Some(tail) = span.get(start..) {
        segments.push(tail);
    }

    if segments.len() < 2 {
        return false;
    }
    let has_dict_word = segments
        .iter()
        .any(|seg| seg.len() >= 2 && dictionary.contains_word_str(&seg.to_ascii_lowercase()));
    let all_valid = segments.iter().all(|seg| {
        (seg.len() >= 2 && dictionary.contains_word_str(&seg.to_ascii_lowercase()))
            || (seg.len() == 1 && seg.as_bytes().first().is_some_and(u8::is_ascii_uppercase))
    });
    has_dict_word && all_valid
}

/// If `span` is a closed compound of two valid dictionary words (each >= 3 chars),
/// return the most balanced space-separated split (e.g., `"Writingwell"` -> `"Writing well"`).
fn split_closed_compound(span: &str, dictionary: &FstDictionary) -> Option<String> {
    if span.len() < 6 || !span.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let len = span.len();
    let mid = len / 2;
    let mut best: Option<(usize, String)> = None;

    for split_at in 3..=len.saturating_sub(3) {
        let Some(left) = span.get(..split_at) else {
            continue;
        };
        let Some(right) = span.get(split_at..) else {
            continue;
        };
        if dictionary.contains_word_str(&left.to_ascii_lowercase())
            && dictionary.contains_word_str(&right.to_ascii_lowercase())
        {
            let distance = split_at.abs_diff(mid);
            let candidate = format!("{left} {right}");
            let is_better = best
                .as_ref()
                .is_none_or(|(best_dist, _)| distance < *best_dist);
            if is_better {
                best = Some((distance, candidate));
            }
        }
    }

    best.map(|(_, s)| s)
}

/// Run Harper's curated English linter group over `doc` and return structured issues.
pub fn analyze_grammar(
    doc: &Document,
    dictionary: Arc<FstDictionary>,
    dialect: Dialect,
) -> Vec<WritingIssue> {
    let mut linter = LintGroup::new_curated(Arc::clone(&dictionary), dialect);
    let lints = linter.lint(doc);
    let source = doc.get_source();

    let mut issues: Vec<WritingIssue> = lints
        .into_iter()
        .filter_map(|lint| {
            let kind = classify_lint_kind(lint.lint_kind);
            if kind == IssueKind::Word
                && is_hyphenated_single_letter_prefix(source, lint.span.start, lint.span.end)
            {
                return None;
            }
            let span = lint.get_str(source);
            if lint.lint_kind == LintKind::Spelling
                && is_camelcase_compound(&span, dictionary.as_ref())
            {
                return None;
            }

            let mut fixes: Vec<String> = lint
                .suggestions
                .iter()
                .map(|s| suggestion_to_string(s, &span))
                .take(5)
                .collect();

            if lint.lint_kind == LintKind::Spelling
                && let Some(split_fix) = split_closed_compound(&span, dictionary.as_ref())
            {
                fixes.retain(|f| f != &split_fix);
                fixes.insert(0, split_fix);
                fixes.truncate(5);
            }

            let message = if kind == IssueKind::Word {
                if let Some(first_fix) = fixes.first()
                    && let Some(gloss) = lookup_definition(first_fix, None)
                {
                    format!("{} ({first_fix}: {gloss})", lint.message)
                } else {
                    lint.message
                }
            } else {
                lint.message
            };

            Some(WritingIssue {
                kind,
                category: format!("{:?}", lint.lint_kind),
                start: lint.span.start,
                end: lint.span.end,
                span,
                fixes,
                message,
            })
        })
        .collect();

    issues.extend(check_distributive_agreement(source));
    issues.sort_by_key(|issue| (issue.start, issue.end));
    merge_duplicate_spans(issues)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_single_letter_hyphenated_prefix() {
        let dict = FstDictionary::curated();
        let doc = Document::new_plain_english(
            "The parser converts deterministic S-expressions into typed structures.",
            &dict,
        );
        let issues = analyze_grammar(&doc, dict, Dialect::American);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn merges_duplicate_span_issues() {
        let dict = FstDictionary::curated();
        let doc = Document::new_plain_english(
            "Their is a seperate module for parsing expressions.",
            &dict,
        );
        let issues = analyze_grammar(&doc, dict, Dialect::American);
        let their_count = issues.iter().filter(|i| i.span == "Their").count();
        assert_eq!(their_count, 1, "expected merged single issue for 'Their'");
    }

    #[test]
    fn catches_distributive_quantifier_agreement() {
        let dict = FstDictionary::curated();
        let doc =
            Document::new_plain_english("Each of the modules have its own test suite.", &dict);
        let issues = analyze_grammar(&doc, dict, Dialect::American);
        assert!(
            issues
                .iter()
                .any(|i| i.kind == IssueKind::Syntax && i.span == "have" && i.fixes == vec!["has"]),
            "expected 'have' -> 'has' issue, got: {issues:?}"
        );
    }

    #[test]
    fn ignores_camelcase_dictionary_compounds() {
        let dict = FstDictionary::curated();
        let doc = Document::new_plain_english(
            "WritingWell and LispM use WordNet for lexical lookup, while WritngWell and WritngM are misspelled.",
            &dict,
        );
        let issues = analyze_grammar(&doc, dict, Dialect::American);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i.span.as_str(), "WritingWell" | "WordNet" | "LispM")),
            "CamelCase dictionary compounds should not be flagged: {issues:?}"
        );
        assert!(
            issues.iter().any(|i| i.span == "WritngWell")
                && issues.iter().any(|i| i.span == "WritngM"),
            "misspelled CamelCase words should still be flagged: {issues:?}"
        );
    }

    #[test]
    fn suggests_space_split_for_closed_compound_words() {
        let dict = FstDictionary::curated();
        let doc = Document::new_plain_english("Writingwell improves prose.", &dict);
        let issues = analyze_grammar(&doc, dict, Dialect::American);
        let issue = issues.iter().find(|i| i.span == "Writingwell");
        assert!(
            issue.and_then(|i| i.fixes.first()).map(String::as_str) == Some("Writing well"),
            "expected 'Writing well' as top fix for 'Writingwell', got: {issues:?}"
        );
    }
}
