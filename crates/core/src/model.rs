//! Pure domain types for multi-granularity English writing analysis.

use serde::{Deserialize, Serialize};

/// Supported serialized output formats for FFI and CLI callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputFormat {
    /// Deterministic Lisp S-expression compatible with `lispm-writtingwell`.
    Sexp,
    /// Structured JSON document.
    Json,
}

impl OutputFormat {
    /// Parse a format selector (`"sexp"` or `"json"`).
    pub fn parse(raw: &str) -> Result<Self, crate::error::WritingWellError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sexp" | "s-exp" | "lisp" => Ok(Self::Sexp),
            "json" => Ok(Self::Json),
            other => Err(crate::error::WritingWellError::UnsupportedFormat(
                other.to_owned(),
            )),
        }
    }
}

/// Broad part-of-speech tag used across lexical, syntax, and thesaurus layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PosTag {
    /// Noun or proper noun.
    Noun,
    /// Verb or auxiliary.
    Verb,
    /// Adjective.
    Adjective,
    /// Adverb.
    Adverb,
    /// Pronoun.
    Pronoun,
    /// Conjunction.
    Conjunction,
    /// Preposition or determiner.
    Function,
    /// Unknown or unclassified token.
    Other,
}

impl PosTag {
    /// Lowercase symbolic name for Prolog facts and S-expressions.
    pub fn as_symbol(self) -> &'static str {
        match self {
            Self::Noun => "noun",
            Self::Verb => "verb",
            Self::Adjective => "adj",
            Self::Adverb => "adv",
            Self::Pronoun => "pron",
            Self::Conjunction => "conj",
            Self::Function => "func",
            Self::Other => "other",
        }
    }
}

/// Classification of an issue for editor highlighting (`word` = red, `syntax` = yellow).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IssueKind {
    /// Spelling, typo, or lexical choice error.
    Word,
    /// Grammar, agreement, punctuation, or structural error.
    Syntax,
}

/// A single lexical or grammatical issue with character offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WritingIssue {
    /// Highlight category (`Word` or `Syntax`).
    pub kind: IssueKind,
    /// Fine-grained rule category name (e.g. `"Spelling"`, `"Agreement"`).
    pub category: String,
    /// Zero-based inclusive character offset in the input text.
    pub start: usize,
    /// Zero-based exclusive character offset in the input text.
    pub end: usize,
    /// Exact offending substring from the input text.
    pub span: String,
    /// Suggested replacement strings.
    pub fixes: Vec<String>,
    /// Concise explanation or definition.
    pub message: String,
}

/// A synonym candidate with a short gloss/nuance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynonymEntry {
    /// Replacement word.
    pub word: String,
    /// Part of speech of this sense.
    pub pos: PosTag,
    /// Brief definition or nuance.
    pub gloss: String,
}

/// Response for synonym inspection of a word in context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynonymReport {
    /// Queried word.
    pub word: String,
    /// Inferred part of speech in the sentence context.
    pub pos: PosTag,
    /// Brief definition of the queried word, if known.
    pub definition: Option<String>,
    /// Candidate synonyms ordered by relevance.
    pub items: Vec<SynonymEntry>,
}

/// Lexical-level metrics for the analyzed text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexicalReport {
    /// Total word tokens.
    pub word_count: usize,
    /// Unique lowercase word count.
    pub unique_words: usize,
    /// Type-token ratio (`unique_words / word_count`), in `[0.0, 1.0]`.
    pub type_token_ratio: f64,
    /// Share of content words in the advanced/academic tier, in `[0.0, 1.0]`.
    pub advanced_ratio: f64,
    /// Count of spelling or lexical errors.
    pub lexical_error_count: usize,
    /// Content words repeated unusually often within the document.
    pub overused_words: Vec<String>,
}

/// Polarity of a syntactic proposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Polarity {
    /// Affirmative assertion.
    Positive,
    /// Negated assertion (`not`, `never`, `no`, `n't`).
    Negative,
}

impl Polarity {
    /// Prolog atom representation.
    pub fn as_atom(self) -> &'static str {
        match self {
            Self::Positive => "pos",
            Self::Negative => "neg",
        }
    }
}

/// Extracted subject-verb-object proposition from a sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proposition {
    /// Normalized subject lemma.
    pub subject: String,
    /// Normalized main verb lemma.
    pub verb: String,
    /// Normalized object lemma (or `"none"` when intransitive).
    pub object: String,
    /// Affirmative or negative polarity.
    pub polarity: Polarity,
}

/// Syntax-level analysis of a single sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentenceSyntax {
    /// Stable sentence identifier (`"s1"`, `"s2"`, ...).
    pub id: String,
    /// Zero-based paragraph index.
    pub paragraph: usize,
    /// One-based sentence position within its paragraph.
    pub position_in_paragraph: usize,
    /// Original sentence text.
    pub text: String,
    /// Word count in this sentence.
    pub word_count: usize,
    /// Estimated clause depth (subordinating conjunctions / relative clauses).
    pub clause_depth: usize,
    /// Whether passive voice construction was detected.
    pub passive_voice: bool,
    /// Key content lemmas (nouns/verbs/adjectives) for cohesion tracking.
    pub entities: Vec<String>,
    /// Extracted core proposition, if a subject and verb were identified.
    pub proposition: Option<Proposition>,
}

/// Document-wide syntax summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntaxReport {
    /// Per-sentence syntax breakdowns.
    pub sentences: Vec<SentenceSyntax>,
    /// Mean sentence length in words.
    pub avg_sentence_length: f64,
    /// Standard deviation of sentence lengths.
    pub sentence_length_std: f64,
    /// Share of sentences using passive voice.
    pub passive_ratio: f64,
    /// Mean clause depth across sentences.
    pub avg_clause_depth: f64,
    /// Estimated Flesch-Kincaid grade level.
    pub flesch_kincaid_grade: f64,
}

/// Category of an explicit discourse connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConnectorKind {
    /// Consequence or conclusion (`therefore`, `thus`, `hence`, `consequently`).
    Effect,
    /// Reason or cause (`because`, `since`).
    Cause,
    /// Contrast or concession (`however`, `but`, `although`, `yet`, `nevertheless`).
    Contrast,
    /// Exemplification (`for example`, `for instance`, `such as`).
    Example,
    /// Condition (`if`, `unless`, `provided`).
    Condition,
    /// Continuation or addition (`moreover`, `furthermore`, `additionally`).
    Addition,
}

impl ConnectorKind {
    /// Prolog atom representation.
    pub fn as_atom(self) -> &'static str {
        match self {
            Self::Effect => "effect",
            Self::Cause => "cause",
            Self::Contrast => "contrast",
            Self::Example => "example",
            Self::Condition => "condition",
            Self::Addition => "addition",
        }
    }
}

/// A detected discourse connector on a sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscourseConnector {
    /// Sentence identifier.
    pub sentence_id: String,
    /// Semantic relation kind.
    pub kind: ConnectorKind,
    /// Matched cue phrase.
    pub cue: String,
}

/// A sentence-initial anaphoric pronoun/demonstrative requiring a prior antecedent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnaphoraRef {
    /// Sentence identifier.
    pub sentence_id: String,
    /// Matched anaphoric token (`this`, `these`, `it`, `they`, `such`, `that`).
    pub token: String,
}

/// Paragraph-level discourse structure before Prolog reasoning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscourseReport {
    /// Total paragraph count.
    pub paragraph_count: usize,
    /// Explicit discourse connectors detected across sentences.
    pub connectors: Vec<DiscourseConnector>,
    /// Sentence-initial anaphoric references.
    pub anaphora: Vec<AnaphoraRef>,
    /// Adjacent sentence pairs with shared or synonym-linked entities.
    pub semantic_links: Vec<(String, String)>,
    /// Adjacent sentence pairs containing antonym pairs.
    pub antonym_links: Vec<(String, String)>,
    /// Share of adjacent same-paragraph sentence pairs that have cohesion.
    pub cohesion_ratio: f64,
}

/// Category of a logical or discourse gap inferred by Prolog rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicGapKind {
    /// Causal conclusion marker without a linked premise.
    UnsupportedConclusion,
    /// Contrast marker without polarity flip, antonym, or subject shift.
    BrokenContrast,
    /// Sentence-initial demonstrative/pronoun without a prior antecedent.
    DanglingReference,
    /// Adjacent same-paragraph sentences with neither entity overlap nor connector.
    TopicDrift,
    /// Same proposition asserted both positively and negatively without contrast.
    DirectContradiction,
    /// Example marker with no preceding general statement.
    UnanchoredExample,
    /// Custom user-defined Prolog rule match.
    Custom,
}

impl LogicGapKind {
    /// Prolog atom / S-expression symbol for this gap kind.
    pub fn as_symbol(self) -> &'static str {
        match self {
            Self::UnsupportedConclusion => "unsupported-conclusion",
            Self::BrokenContrast => "broken-contrast",
            Self::DanglingReference => "dangling-reference",
            Self::TopicDrift => "topic-drift",
            Self::DirectContradiction => "direct-contradiction",
            Self::UnanchoredExample => "unanchored-example",
            Self::Custom => "custom-logic-gap",
        }
    }
}

/// A logical gap inferred by the embedded Prolog engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicGap {
    /// Sentence identifier where the gap surfaces.
    pub sentence_id: String,
    /// Gap classification.
    pub kind: LogicGapKind,
    /// Concise explanation derived from the triggered Prolog rule.
    pub reason: String,
}

/// Estimated CEFR proficiency band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CefrLevel {
    /// Beginner.
    A1,
    /// Elementary.
    A2,
    /// Intermediate.
    B1,
    /// Upper intermediate.
    B2,
    /// Advanced.
    C1,
    /// Mastery.
    C2,
}

impl CefrLevel {
    /// Canonical string label (`"A1"` .. `"C2"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::A1 => "A1",
            Self::A2 => "A2",
            Self::B1 => "B1",
            Self::B2 => "B2",
            Self::C1 => "C1",
            Self::C2 => "C2",
        }
    }
}

/// Multi-dimensional writing score and ML-ready feature summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreReport {
    /// Overall weighted score in `[0.0, 100.0]`.
    pub overall: f64,
    /// Lexical quality score in `[0.0, 100.0]`.
    pub lexical: f64,
    /// Grammar accuracy score in `[0.0, 100.0]`.
    pub grammar: f64,
    /// Syntactic variety and readability score in `[0.0, 100.0]`.
    pub syntax: f64,
    /// Discourse coherence and logic score in `[0.0, 100.0]`.
    pub logic: f64,
    /// Estimated CEFR proficiency band.
    pub cefr: CefrLevel,
}

/// Full multi-granularity analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisReport {
    /// Lexical metrics.
    pub lexical: LexicalReport,
    /// Lexical (`Word`) and grammatical (`Syntax`) issues.
    pub issues: Vec<WritingIssue>,
    /// Sentence-level syntax metrics and propositions.
    pub syntax: SyntaxReport,
    /// Paragraph-level discourse structure.
    pub discourse: DiscourseReport,
    /// Logic gaps inferred via Prolog rules.
    pub logic_gaps: Vec<LogicGap>,
    /// Multi-dimensional writing score.
    pub score: ScoreReport,
}
