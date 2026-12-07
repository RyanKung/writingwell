//! Grammar and spelling checking layer backed by `harper-core`.

use std::sync::Arc;

use harper_core::linting::{LintGroup, LintKind, Linter, Suggestion};
use harper_core::spell::FstDictionary;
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

/// Run Harper's curated English linter group over `doc` and return structured issues.
pub fn analyze_grammar(
    doc: &Document,
    dictionary: Arc<FstDictionary>,
    dialect: Dialect,
) -> Vec<WritingIssue> {
    let mut linter = LintGroup::new_curated(dictionary, dialect);
    let lints = linter.lint(doc);
    let source = doc.get_source();

    let mut issues: Vec<WritingIssue> = lints
        .into_iter()
        .map(|lint| {
            let span = lint.get_str(source);
            let kind = classify_lint_kind(lint.lint_kind);
            let fixes: Vec<String> = lint
                .suggestions
                .iter()
                .map(|s| suggestion_to_string(s, &span))
                .take(5)
                .collect();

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

            WritingIssue {
                kind,
                category: format!("{:?}", lint.lint_kind),
                start: lint.span.start,
                end: lint.span.end,
                span,
                fixes,
                message,
            }
        })
        .collect();

    issues.sort_by_key(|issue| (issue.start, issue.end));
    issues
}
