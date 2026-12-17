//! Paragraph and discourse analysis layer: connectors, anaphora, and semantic cohesion.

use crate::model::{
    AnaphoraRef, ConnectorKind, DiscourseConnector, DiscourseReport, SentenceSyntax, SyntaxReport,
};
use crate::thesaurus::{are_antonyms, are_synonyms};

const CONNECTOR_CUES: &[(&str, ConnectorKind)] = &[
    ("for example", ConnectorKind::Example),
    ("for instance", ConnectorKind::Example),
    ("such as", ConnectorKind::Example),
    ("as a result", ConnectorKind::Effect),
    ("in conclusion", ConnectorKind::Effect),
    ("in summary", ConnectorKind::Effect),
    ("on the other hand", ConnectorKind::Contrast),
    ("in contrast", ConnectorKind::Contrast),
    ("in addition", ConnectorKind::Addition),
    ("above that", ConnectorKind::Addition),
    ("therefore", ConnectorKind::Effect),
    ("consequently", ConnectorKind::Effect),
    ("thus", ConnectorKind::Effect),
    ("hence", ConnectorKind::Effect),
    ("because", ConnectorKind::Cause),
    ("since", ConnectorKind::Cause),
    ("however", ConnectorKind::Contrast),
    ("nevertheless", ConnectorKind::Contrast),
    ("nonetheless", ConnectorKind::Contrast),
    ("although", ConnectorKind::Contrast),
    ("though", ConnectorKind::Contrast),
    ("whereas", ConnectorKind::Contrast),
    ("instead", ConnectorKind::Contrast),
    ("otherwise", ConnectorKind::Contrast),
    ("but", ConnectorKind::Contrast),
    ("yet", ConnectorKind::Contrast),
    ("moreover", ConnectorKind::Addition),
    ("furthermore", ConnectorKind::Addition),
    ("additionally", ConnectorKind::Addition),
    ("besides", ConnectorKind::Addition),
    ("if", ConnectorKind::Condition),
    ("unless", ConnectorKind::Condition),
];

/// Sentence-initial-only discourse cues (avoiding mid-sentence false matches like "so good").
const INITIAL_ONLY_CUES: &[(&str, ConnectorKind)] = &[
    ("so", ConnectorKind::Effect),
    ("and", ConnectorKind::Addition),
    ("also", ConnectorKind::Addition),
    ("another", ConnectorKind::Addition),
    ("still", ConnectorKind::Addition),
];

const INITIAL_ANAPHORA: &[&str] = &[
    "this", "these", "it", "they", "such", "that", "those", "them",
];

/// Detect a leading or prominent discourse connector in `sentence`.
fn detect_connector(sentence: &SentenceSyntax) -> Option<DiscourseConnector> {
    let lower = sentence.text.to_ascii_lowercase();
    for &(cue, kind) in CONNECTOR_CUES {
        if starts_with_cue(&lower, cue) || contains_clause_cue(&lower, cue) {
            return Some(DiscourseConnector {
                sentence_id: sentence.id.clone(),
                kind,
                cue: cue.to_owned(),
            });
        }
    }
    for &(cue, kind) in INITIAL_ONLY_CUES {
        if starts_with_cue(&lower, cue) {
            return Some(DiscourseConnector {
                sentence_id: sentence.id.clone(),
                kind,
                cue: cue.to_owned(),
            });
        }
    }
    None
}

fn starts_with_cue(lower: &str, cue: &str) -> bool {
    if let Some(rest) = lower.strip_prefix(cue) {
        return rest.is_empty()
            || rest.starts_with(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':'));
    }
    false
}

fn contains_clause_cue(lower: &str, cue: &str) -> bool {
    let needle = format!(", {cue} ");
    lower.contains(&needle) || lower.contains(&format!("; {cue} "))
}

/// Detect sentence-opening demonstrative/pronoun anaphora (within the first 3 words,
/// covering phrases like `"For that, ..."`, `"Some of them ..."`, `"At that time ..."`,
/// `"Normally this ..."`).
fn detect_initial_anaphora(sentence: &SentenceSyntax) -> Option<AnaphoraRef> {
    for raw_word in sentence.text.split_whitespace().take(3) {
        let word = raw_word
            .trim_matches(|c: char| !c.is_ascii_alphabetic())
            .to_ascii_lowercase();
        if INITIAL_ANAPHORA.contains(&word.as_str()) {
            return Some(AnaphoraRef {
                sentence_id: sentence.id.clone(),
                token: word,
            });
        }
    }
    None
}

/// Return true if two sentences share at least one identical or synonym-linked entity.
fn sentences_share_semantics(a: &SentenceSyntax, b: &SentenceSyntax) -> bool {
    for ea in &a.entities {
        for eb in &b.entities {
            if are_synonyms(ea, eb) {
                return true;
            }
        }
    }
    false
}

/// Return true if two sentences contain at least one antonym pair.
fn sentences_have_antonym(a: &SentenceSyntax, b: &SentenceSyntax) -> bool {
    for ea in &a.entities {
        for eb in &b.entities {
            if are_antonyms(ea, eb) {
                return true;
            }
        }
    }
    false
}

/// Analyze paragraph-level discourse structure from the syntax report.
pub fn analyze_discourse(syntax: &SyntaxReport) -> DiscourseReport {
    let sentences = &syntax.sentences;
    let paragraph_count = sentences.iter().map(|s| s.paragraph + 1).max().unwrap_or(0);

    let mut connectors = Vec::new();
    let mut anaphora = Vec::new();
    let mut semantic_links = Vec::new();
    let mut antonym_links = Vec::new();

    for sentence in sentences {
        if let Some(conn) = detect_connector(sentence) {
            connectors.push(conn);
        }
        if let Some(ana) = detect_initial_anaphora(sentence) {
            anaphora.push(ana);
        }
    }

    let mut adjacent_same_para = 0usize;
    let mut cohesive_pairs = 0usize;

    // Track semantic & antonym links across all same-paragraph sentence pairs (s_i -> s_j, i < j).
    for i in 0..sentences.len() {
        let Some(earlier) = sentences.get(i) else {
            continue;
        };
        for j in (i + 1)..sentences.len() {
            let Some(later) = sentences.get(j) else {
                continue;
            };
            if earlier.paragraph != later.paragraph {
                break;
            }
            let has_sem = sentences_share_semantics(earlier, later);
            let has_ant = sentences_have_antonym(earlier, later);
            if has_sem {
                semantic_links.push((earlier.id.clone(), later.id.clone()));
            }
            if has_ant {
                antonym_links.push((earlier.id.clone(), later.id.clone()));
            }
            if j == i + 1 {
                adjacent_same_para += 1;
                let has_any_sem = has_sem || semantic_links.iter().any(|(_, dst)| dst == &later.id);
                let has_any_ant = has_ant || antonym_links.iter().any(|(_, dst)| dst == &later.id);
                let has_conn = connectors.iter().any(|c| c.sentence_id == later.id);
                let has_ana = anaphora.iter().any(|a| a.sentence_id == later.id);
                if has_any_sem || has_any_ant || has_conn || has_ana {
                    cohesive_pairs += 1;
                }
            }
        }
    }

    let cohesion_ratio = if adjacent_same_para == 0 {
        1.0
    } else {
        cohesive_pairs as f64 / adjacent_same_para as f64
    };

    DiscourseReport {
        paragraph_count,
        connectors,
        anaphora,
        semantic_links,
        antonym_links,
        cohesion_ratio,
    }
}
