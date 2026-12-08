//! Lexical analysis layer: word counts, diversity, overuse, and context-aware synonyms.

use std::collections::BTreeMap;

use harper_core::spell::Dictionary;
use harper_core::{Document, TokenKind};

use crate::model::{IssueKind, LexicalReport, PosTag, SynonymReport, WritingIssue};
use crate::thesaurus::{
    is_advanced_word, is_basic_word, lookup_definition, lookup_synonyms, normalize_lemma,
};

/// Convert Harper's dictionary word metadata into a broad [`PosTag`].
pub fn pos_from_token_kind(kind: &TokenKind) -> PosTag {
    let TokenKind::Word(Some(meta)) = kind else {
        return PosTag::Other;
    };
    if meta.is_verb() && !meta.is_noun() {
        PosTag::Verb
    } else if meta.is_noun() {
        PosTag::Noun
    } else if meta.is_verb() {
        PosTag::Verb
    } else if meta.is_adjective() {
        PosTag::Adjective
    } else if meta.is_adverb() {
        PosTag::Adverb
    } else if meta.is_pronoun() {
        PosTag::Pronoun
    } else if meta.is_conjunction() {
        PosTag::Conjunction
    } else if meta.preposition || meta.is_determiner() {
        PosTag::Function
    } else {
        PosTag::Other
    }
}

/// Analyze lexical statistics from a Harper [`Document`] and collected issues.
pub fn analyze_lexical(doc: &Document, issues: &[WritingIssue]) -> LexicalReport {
    let source = doc.get_source();
    let mut word_count = 0usize;
    let mut content_count = 0usize;
    let mut advanced_count = 0usize;
    let mut frequencies: BTreeMap<String, usize> = BTreeMap::new();

    for token in doc.tokens() {
        if !matches!(token.kind, TokenKind::Word(_)) {
            continue;
        }
        let raw = token.span.get_content_string(source);
        let lower = raw.to_ascii_lowercase();
        if !lower.chars().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        word_count += 1;
        *frequencies.entry(lower.clone()).or_insert(0) += 1;
        if !is_basic_word(&lower) {
            content_count += 1;
            if is_advanced_word(&lower) {
                advanced_count += 1;
            }
        }
    }

    let unique_words = frequencies.len();
    let type_token_ratio = if word_count == 0 {
        0.0
    } else {
        unique_words as f64 / word_count as f64
    };
    let advanced_ratio = if content_count == 0 {
        0.0
    } else {
        advanced_count as f64 / content_count as f64
    };

    let lexical_error_count = issues
        .iter()
        .filter(|issue| issue.kind == IssueKind::Word)
        .count();

    let overuse_threshold = (word_count / 25).max(3);
    let overused_words: Vec<String> = frequencies
        .into_iter()
        .filter(|(word, count)| {
            *count >= overuse_threshold && word.len() >= 4 && !is_basic_word(word)
        })
        .map(|(word, _)| word)
        .collect();

    LexicalReport {
        word_count,
        unique_words,
        type_token_ratio,
        advanced_ratio,
        lexical_error_count,
        overused_words,
    }
}

/// Infer the part of speech of `target_word` within `sentence` using Harper's dictionary.
pub fn infer_word_pos(target_word: &str, sentence: &str, dictionary: &impl Dictionary) -> PosTag {
    let target_norm = normalize_lemma(target_word);
    if !sentence.trim().is_empty() {
        let doc = Document::new_plain_english(sentence, dictionary);
        let source = doc.get_source();
        for token in doc.tokens() {
            if matches!(token.kind, TokenKind::Word(_)) {
                let raw = token.span.get_content_string(source);
                if normalize_lemma(&raw) == target_norm {
                    let pos = pos_from_token_kind(&token.kind);
                    if pos != PosTag::Other {
                        return pos;
                    }
                }
            }
        }
    }

    let chars: Vec<char> = target_word.chars().collect();
    if let Some(meta) = dictionary.get_word_metadata(&chars) {
        return pos_from_token_kind(&TokenKind::Word(Some(meta.into_owned())));
    }
    PosTag::Other
}

/// Look up context-aware synonyms and definition for `word` in `sentence`.
pub fn inspect_synonyms(
    word: &str,
    sentence: &str,
    dictionary: &impl Dictionary,
    limit: usize,
) -> SynonymReport {
    let pos = infer_word_pos(word, sentence, dictionary);
    let preferred = if pos == PosTag::Other {
        None
    } else {
        Some(pos)
    };
    let definition = lookup_definition(word, preferred).map(str::to_owned);
    let items = lookup_synonyms(word, preferred, limit);
    SynonymReport {
        word: word.trim().to_owned(),
        pos,
        definition,
        items,
    }
}
