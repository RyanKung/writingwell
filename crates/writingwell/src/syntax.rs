//! Syntax analysis layer: sentence segmentation, clause depth, passive voice,
//! readability, and SVO proposition extraction for Prolog logic inference.

use harper_core::spell::Dictionary;
use harper_core::{Document, TokenKind};

use crate::lexical::pos_from_token_kind;
use crate::model::{Polarity, PosTag, Proposition, SentenceSyntax, SyntaxReport};
use crate::thesaurus::{is_basic_word, normalize_lemma};

const SUBORDINATORS: &[&str] = &[
    "because", "although", "though", "whereas", "while", "unless", "until", "since", "whether",
    "which", "that", "who", "whose", "where", "when", "if",
];

const NEGATORS: &[&str] = &[
    "not", "never", "no", "cannot", "cant", "dont", "doesnt", "didnt", "wont", "wouldnt",
    "shouldnt", "couldnt", "isnt", "arent", "wasnt", "werent", "hasnt", "havent", "hadnt",
];

const BE_AUXILIARIES: &[&str] = &["is", "are", "was", "were", "be", "been", "being"];

const STOP_ENTITIES: &[&str] = &[
    "this",
    "that",
    "these",
    "those",
    "it",
    "they",
    "them",
    "we",
    "you",
    "he",
    "she",
    "there",
    "here",
    "however",
    "therefore",
    "thus",
    "hence",
    "moreover",
    "furthermore",
    "also",
    "then",
    "very",
    "just",
    "only",
    "still",
    "even",
    "such",
    "many",
    "much",
    "some",
    "more",
    "most",
];

/// Split text into paragraphs (separated by blank lines) and sentences.
pub fn segment_paragraphs_and_sentences(text: &str) -> Vec<Vec<String>> {
    let mut paragraphs = Vec::new();
    let mut current_para = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current_para.trim().is_empty() {
                let sents = split_sentences(&current_para);
                if !sents.is_empty() {
                    paragraphs.push(sents);
                }
                current_para.clear();
            }
        } else {
            if !current_para.is_empty() {
                current_para.push(' ');
            }
            current_para.push_str(trimmed);
        }
    }
    if !current_para.trim().is_empty() {
        let sents = split_sentences(&current_para);
        if !sents.is_empty() {
            paragraphs.push(sents);
        }
    }
    paragraphs
}

/// Split a paragraph string into non-empty sentences at terminal punctuation.
fn split_sentences(paragraph: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = paragraph.chars().collect();
    let len = chars.len();

    for (idx, &ch) in chars.iter().enumerate() {
        current.push(ch);
        let is_terminal = matches!(ch, '.' | '!' | '?');
        let next_is_boundary = idx + 1 >= len
            || chars
                .get(idx + 1)
                .is_some_and(|next| next.is_whitespace() || matches!(next, '"' | '\'' | ')'));
        if is_terminal && next_is_boundary {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                result.push(trimmed.to_owned());
            }
            current.clear();
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        result.push(tail.to_owned());
    }
    result
}

/// Estimate English syllable count for Flesch-Kincaid readability.
fn estimate_syllables(word: &str) -> usize {
    let lower: Vec<char> = word
        .chars()
        .filter(char::is_ascii_alphabetic)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if lower.is_empty() {
        return 0;
    }
    let is_vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut groups = 0usize;
    let mut prev_vowel = false;
    for &c in &lower {
        let v = is_vowel(c);
        if v && !prev_vowel {
            groups += 1;
        }
        prev_vowel = v;
    }
    if lower.ends_with(&['e']) && groups > 1 {
        groups -= 1;
    }
    groups.max(1)
}

/// Return true if a token looks like an English past participle.
fn looks_like_participle(lower: &str, pos: PosTag) -> bool {
    const IRREGULAR_PARTICIPLES: &[&str] = &[
        "written", "built", "made", "done", "seen", "given", "taken", "shown", "known", "found",
        "sent", "kept", "held", "driven", "proven", "chosen", "broken", "spoken", "stored", "used",
    ];
    if IRREGULAR_PARTICIPLES.contains(&lower) {
        return true;
    }
    lower.len() > 4 && lower.ends_with("ed") && matches!(pos, PosTag::Verb | PosTag::Adjective)
}

/// Analyze syntax of a single sentence using Harper's dictionary POS metadata.
fn analyze_sentence(
    id: String,
    paragraph: usize,
    position_in_paragraph: usize,
    text: String,
    dictionary: &impl Dictionary,
) -> (SentenceSyntax, usize) {
    let doc = Document::new_plain_english(&text, dictionary);
    let source = doc.get_source();

    let mut words: Vec<(String, PosTag)> = Vec::new();
    let mut syllables = 0usize;
    for token in doc.tokens() {
        if !matches!(token.kind, TokenKind::Word(_)) {
            continue;
        }
        let raw = token.span.get_content_string(source);
        let lower = raw.to_ascii_lowercase();
        if !lower.chars().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        syllables += estimate_syllables(&lower);
        let pos = pos_from_token_kind(&token.kind);
        words.push((lower, pos));
    }

    let word_count = words.len();
    let mut clause_depth = 1usize;
    let mut passive_voice = false;
    let mut polarity = Polarity::Positive;
    let mut entities: Vec<String> = Vec::new();

    for (idx, (word, pos)) in words.iter().enumerate() {
        let clean_apostrophe = word.replace('\'', "");
        if SUBORDINATORS.contains(&word.as_str()) {
            clause_depth += 1;
        }
        if NEGATORS.contains(&clean_apostrophe.as_str()) {
            polarity = Polarity::Negative;
        }
        if BE_AUXILIARIES.contains(&word.as_str())
            && let Some((next_word, next_pos)) = words.get(idx + 1)
            && looks_like_participle(next_word, *next_pos)
        {
            passive_voice = true;
        }
        if matches!(pos, PosTag::Noun | PosTag::Verb | PosTag::Adjective)
            && word.len() >= 3
            && !STOP_ENTITIES.contains(&word.as_str())
            && !BE_AUXILIARIES.contains(&word.as_str())
            && !is_basic_word(word)
        {
            let lemma = normalize_lemma(word);
            if !lemma.is_empty() && !entities.contains(&lemma) {
                entities.push(lemma);
            }
        }
    }

    let proposition = extract_proposition(&words, polarity);

    (
        SentenceSyntax {
            id,
            paragraph,
            position_in_paragraph,
            text,
            word_count,
            clause_depth,
            passive_voice,
            entities,
            proposition,
        },
        syllables,
    )
}

/// Extract a shallow SVO proposition from POS-tagged words.
fn extract_proposition(words: &[(String, PosTag)], polarity: Polarity) -> Option<Proposition> {
    let mut subject: Option<String> = None;
    let mut verb: Option<String> = None;
    let mut object: Option<String> = None;

    for (word, pos) in words {
        let clean = word.replace('\'', "");
        if NEGATORS.contains(&clean.as_str()) || SUBORDINATORS.contains(&word.as_str()) {
            continue;
        }
        if verb.is_none() {
            if subject.is_none() && matches!(pos, PosTag::Noun | PosTag::Pronoun) {
                let lemma = normalize_lemma(word);
                if !lemma.is_empty() {
                    subject = Some(lemma);
                }
            } else if subject.is_some()
                && *pos == PosTag::Verb
                && !BE_AUXILIARIES.contains(&word.as_str())
            {
                let lemma = normalize_lemma(word);
                if !lemma.is_empty() {
                    verb = Some(lemma);
                }
            }
        } else if object.is_none() && matches!(pos, PosTag::Noun | PosTag::Adjective) {
            let lemma = normalize_lemma(word);
            if !lemma.is_empty() && !STOP_ENTITIES.contains(&lemma.as_str()) {
                object = Some(lemma);
                break;
            }
        }
    }

    match (subject, verb) {
        (Some(s), Some(v)) => Some(Proposition {
            subject: s,
            verb: v,
            object: object.unwrap_or_else(|| "none".to_owned()),
            polarity,
        }),
        _ => None,
    }
}

/// Analyze syntax across all paragraphs and sentences in `text`.
pub fn analyze_syntax(text: &str, dictionary: &impl Dictionary) -> SyntaxReport {
    let paragraphs = segment_paragraphs_and_sentences(text);
    let mut sentences = Vec::new();
    let mut total_words = 0usize;
    let mut total_syllables = 0usize;
    let mut global_idx = 0usize;

    for (para_idx, para_sents) in paragraphs.into_iter().enumerate() {
        for (pos_idx, sent_text) in para_sents.into_iter().enumerate() {
            global_idx += 1;
            let id = format!("s{global_idx}");
            let (sent_syntax, syllables) =
                analyze_sentence(id, para_idx, pos_idx + 1, sent_text, dictionary);
            total_words += sent_syntax.word_count;
            total_syllables += syllables;
            sentences.push(sent_syntax);
        }
    }

    let count = sentences.len();
    if count == 0 {
        return SyntaxReport {
            sentences,
            avg_sentence_length: 0.0,
            sentence_length_std: 0.0,
            passive_ratio: 0.0,
            avg_clause_depth: 0.0,
            flesch_kincaid_grade: 0.0,
        };
    }

    let avg_len = total_words as f64 / count as f64;
    let variance = sentences
        .iter()
        .map(|s| {
            let diff = s.word_count as f64 - avg_len;
            diff * diff
        })
        .sum::<f64>()
        / count as f64;
    let passive_count = sentences.iter().filter(|s| s.passive_voice).count();
    let avg_depth = sentences.iter().map(|s| s.clause_depth as f64).sum::<f64>() / count as f64;

    let fk_grade = if total_words == 0 {
        0.0
    } else {
        (0.39 * avg_len + 11.8 * (total_syllables as f64 / total_words as f64) - 15.59)
            .clamp(0.0, 20.0)
    };

    SyntaxReport {
        sentences,
        avg_sentence_length: avg_len,
        sentence_length_std: variance.sqrt(),
        passive_ratio: passive_count as f64 / count as f64,
        avg_clause_depth: avg_depth,
        flesch_kincaid_grade: fk_grade,
    }
}
