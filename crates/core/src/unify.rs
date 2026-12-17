//! Lexical feature-structure unification grammar for English syntax checking.
//!
//! Complements Harper's conservative pattern linters with five orthogonal,
//! deterministic grammaticality invariants derived from English phrase-structure
//! and unification grammar over `harper-core`'s POS-annotated lexicon:
//!
//! 1. **Modal-VP subcategorization**: modals (`can`, `will`, `should`, ...)
//!    require a bare-infinitive verb form.
//! 2. **NP number unification**: plural determiners (`all`, `many`, `several`,
//!    ...) require a plural head noun unless the head is uncountable or modifies
//!    a following noun.
//! 3. **Copula-predicate subcategorization**: finite `be` (`is`, `are`, `was`,
//!    `were`) cannot govern a bare finite verb.
//! 4. **Subject-verb number unification**: distributive singular subjects,
//!    coordinated `X and Y` subjects, and plural head nouns must unify in number
//!    with their finite verb.
//! 5. **Clause-boundary coordination**: independent finite clauses separated
//!    solely by a comma without a coordinator or subordinator form a comma
//!    splice.

use harper_core::spell::Dictionary;

use crate::model::{IssueKind, WritingIssue};

/// Punctuation boundary immediately following a lexical token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PunctBreak {
    None,
    Comma,
    ClauseStop,
}

/// Morphological and syntactic features extracted from `harper-core`'s lexicon.
#[derive(Debug, Clone, Copy, Default)]
struct LexFeatures {
    is_noun: bool,
    is_singular_countable_noun: bool,
    is_plural_noun: bool,
    is_mass_noun: bool,
    is_verb: bool,
    is_verb_lemma: bool,
    is_verb_3sg: bool,
    is_verb_simple_past_only: bool,
    is_verb_participle_or_prog: bool,
    is_adjective: bool,
    is_adverb: bool,
    is_determiner: bool,
    is_pronoun: bool,
    is_conjunction: bool,
    is_preposition: bool,
}

impl LexFeatures {
    /// Extract lexical features for `lower` from `dictionary`.
    fn from_dict(lower: &str, dictionary: &impl Dictionary) -> Self {
        let Some(meta) = dictionary.get_word_metadata_str(lower) else {
            return Self::default();
        };
        let is_plural = meta.is_non_singular_noun() && !meta.is_singular_noun_only();
        let is_singular_countable =
            meta.is_singular_noun() && meta.is_countable_noun() && !meta.is_mass_noun_only();
        Self {
            is_noun: meta.is_noun(),
            is_singular_countable_noun: is_singular_countable,
            is_plural_noun: is_plural,
            is_mass_noun: meta.is_non_countable_noun() || meta.is_mass_noun_only(),
            is_verb: meta.is_verb(),
            is_verb_lemma: meta.is_verb_lemma(),
            is_verb_3sg: meta.is_verb_third_person_singular_present_form(),
            is_verb_simple_past_only: meta.is_verb_simple_past_only(),
            is_verb_participle_or_prog: meta.is_verb_past_participle_form()
                || meta.is_verb_progressive_form(),
            is_adjective: meta.is_adjective(),
            is_adverb: meta.is_adverb(),
            is_determiner: meta.is_determiner(),
            is_pronoun: meta.is_pronoun(),
            is_conjunction: meta.is_conjunction(),
            is_preposition: meta.preposition,
        }
    }

    fn is_finite_verb_candidate(self, lower: &str) -> bool {
        is_copula(lower)
            || is_modal(lower)
            || is_contracted_clause_opener(lower)
            || (self.is_verb
                && (self.is_verb_lemma || self.is_verb_3sg || self.is_verb_simple_past_only))
    }
}

/// A lexical token with character offsets and lexicon-derived syntactic features.
struct LexToken {
    start: usize,
    end: usize,
    comma_pos: Option<usize>,
    lower: String,
    punct_after: PunctBreak,
    features: LexFeatures,
}

impl LexToken {
    fn has_break(&self) -> bool {
        self.punct_after != PunctBreak::None
    }

    fn span_str(&self, source: &[char]) -> String {
        source
            .get(self.start..self.end)
            .unwrap_or(&[])
            .iter()
            .collect()
    }
}

fn is_modal(lower: &str) -> bool {
    matches!(
        lower,
        "can" | "could" | "will" | "would" | "shall" | "should" | "may" | "might" | "must"
    )
}

fn is_copula(lower: &str) -> bool {
    matches!(lower, "is" | "are" | "was" | "were")
}

fn is_plural_determiner(lower: &str) -> bool {
    matches!(
        lower,
        "all" | "many" | "several" | "both" | "few" | "these" | "those" | "various" | "numerous"
    )
}

fn is_contracted_clause_opener(lower: &str) -> bool {
    matches!(
        lower,
        "it's" | "they're" | "we're" | "i'm" | "that's" | "he's" | "she's" | "there's"
    )
}

fn is_coordinator(lower: &str) -> bool {
    matches!(lower, "and" | "but" | "or" | "nor" | "for" | "yet" | "so")
}

fn is_subordinator(lower: &str) -> bool {
    matches!(
        lower,
        "because"
            | "although"
            | "though"
            | "when"
            | "while"
            | "if"
            | "unless"
            | "since"
            | "that"
            | "which"
            | "who"
            | "where"
            | "whereas"
            | "before"
            | "after"
    )
}

fn is_verb_modifier_adverb(lower: &str, feat: LexFeatures) -> bool {
    matches!(
        lower,
        "not" | "never" | "always" | "still" | "also" | "only" | "just" | "really" | "even"
    ) || (feat.is_adverb && !feat.is_noun && !feat.is_verb)
}

/// Tokenize `source` into lexical tokens annotated with `dictionary` features.
fn tokenize_lex(source: &[char], dictionary: &impl Dictionary) -> Vec<LexToken> {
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
            let mut punct_after = PunctBreak::None;
            let mut comma_pos = None;
            while j < len && source.get(j).is_some_and(|c| !c.is_ascii_alphabetic()) {
                match source.get(j) {
                    Some('.' | '!' | '?' | ';' | ':' | '\n') => {
                        punct_after = PunctBreak::ClauseStop;
                    }
                    Some(',') if punct_after == PunctBreak::None => {
                        punct_after = PunctBreak::Comma;
                        comma_pos = Some(j);
                    }
                    _ => {}
                }
                j = j.saturating_add(1);
            }
            let features = LexFeatures::from_dict(&lower, dictionary);
            tokens.push(LexToken {
                start,
                end,
                comma_pos,
                lower,
                punct_after,
                features,
            });
        } else {
            i = i.saturating_add(1);
        }
    }

    tokens
}

/// Derive a dictionary-verified base verb from a 3rd-person singular `-s` form.
fn stem_3sg_to_base(lower: &str, dictionary: &impl Dictionary) -> Option<String> {
    let candidates: Vec<String> = if let Some(stem) = lower.strip_suffix("ies") {
        vec![format!("{stem}y")]
    } else if let Some(stem) = lower.strip_suffix("es") {
        vec![stem.to_owned(), format!("{stem}e")]
    } else if let Some(stem) = lower.strip_suffix('s') {
        vec![stem.to_owned()]
    } else {
        Vec::new()
    };

    candidates.into_iter().find(|cand| {
        dictionary
            .get_word_metadata_str(cand)
            .is_some_and(|m| m.is_verb_lemma())
    })
}

/// Derive a dictionary-verified plural noun from a singular noun.
fn pluralize_noun(lower: &str, dictionary: &impl Dictionary) -> Option<String> {
    let candidates = if lower.ends_with('s')
        || lower.ends_with('x')
        || lower.ends_with('z')
        || lower.ends_with("ch")
        || lower.ends_with("sh")
    {
        vec![format!("{lower}es")]
    } else if let Some(stem) = lower.strip_suffix('y') {
        vec![format!("{stem}ies"), format!("{lower}s")]
    } else {
        vec![format!("{lower}s"), format!("{lower}es")]
    };

    candidates.into_iter().find(|cand| {
        dictionary
            .get_word_metadata_str(cand)
            .is_some_and(|m| m.is_non_singular_noun())
    })
}

/// Rule 1: `Modal + Adv* + V` requires a bare-infinitive verb form.
fn check_modal_vp(
    tokens: &[LexToken],
    source: &[char],
    dictionary: &impl Dictionary,
) -> Vec<WritingIssue> {
    let mut out = Vec::new();
    for i in 0..tokens.len() {
        let Some(modal) = tokens.get(i) else {
            continue;
        };
        if !is_modal(&modal.lower) || modal.has_break() {
            continue;
        }
        let mut k = i.saturating_add(1);
        let mut adv_steps = 0usize;
        while adv_steps < 2
            && let Some(tok) = tokens.get(k)
            && is_verb_modifier_adverb(&tok.lower, tok.features)
            && !tok.has_break()
        {
            k = k.saturating_add(1);
            adv_steps = adv_steps.saturating_add(1);
        }
        let Some(verb) = tokens.get(k) else {
            continue;
        };
        let invalid_form = (verb.features.is_verb_3sg || verb.features.is_verb_simple_past_only)
            && !verb.features.is_verb_lemma
            && !verb.features.is_adjective;
        if !invalid_form {
            continue;
        }
        let fixes = stem_3sg_to_base(&verb.lower, dictionary)
            .into_iter()
            .collect::<Vec<_>>();
        let fix_hint = fixes
            .first()
            .map(|f| format!(" Use base form '{f}'."))
            .unwrap_or_default();
        out.push(WritingIssue {
            kind: IssueKind::Syntax,
            category: String::from("VerbForm"),
            start: verb.start,
            end: verb.end,
            span: verb.span_str(source),
            fixes,
            message: format!(
                "Modal '{}' requires a base verb form rather than '{}'.{fix_hint}",
                modal.lower, verb.lower
            ),
        });
    }
    out
}

/// Rule 2: `Det[pl] + Adj* + HeadNoun` requires a plural head noun.
fn check_np_number(
    tokens: &[LexToken],
    source: &[char],
    dictionary: &impl Dictionary,
) -> Vec<WritingIssue> {
    let mut out = Vec::new();
    for i in 0..tokens.len() {
        let Some(det) = tokens.get(i) else {
            continue;
        };
        if !is_plural_determiner(&det.lower) || det.has_break() {
            continue;
        }
        // Skip "all the ...", "all of ...", "all my ..." (handled by following determiner).
        if let Some(next) = tokens.get(i.saturating_add(1))
            && (next.features.is_determiner
                || next.features.is_preposition
                || next.features.is_pronoun
                || is_copula(&next.lower))
        {
            continue;
        }
        let mut k = i.saturating_add(1);
        let mut adj_steps = 0usize;
        while adj_steps < 2
            && let Some(tok) = tokens.get(k)
            && tok.features.is_adjective
            && !tok.features.is_noun
            && !tok.has_break()
        {
            k = k.saturating_add(1);
            adj_steps = adj_steps.saturating_add(1);
        }
        let Some(head) = tokens.get(k) else {
            continue;
        };
        let singular_countable = head.features.is_singular_countable_noun
            && !head.features.is_plural_noun
            && !head.features.is_mass_noun
            && !head.features.is_determiner
            && !head.features.is_pronoun
            && !head.features.is_preposition
            && !head.features.is_conjunction
            && !head.features.is_adverb;
        if !singular_countable {
            continue;
        }
        // Do not flag compound noun modifiers like "all platform features" or "all node operators".
        let modifies_following_noun = !head.has_break()
            && tokens
                .get(k.saturating_add(1))
                .is_some_and(|n| n.features.is_noun && !is_copula(&n.lower));
        if modifies_following_noun {
            continue;
        }
        let Some(plural) = pluralize_noun(&head.lower, dictionary) else {
            continue;
        };
        out.push(WritingIssue {
            kind: IssueKind::Syntax,
            category: String::from("Agreement"),
            start: head.start,
            end: head.end,
            span: head.span_str(source),
            fixes: vec![plural.clone()],
            message: format!(
                "Plural determiner '{}' requires plural noun '{}' instead of '{}'.",
                det.lower, plural, head.lower
            ),
        });
    }
    out
}

/// Rule 3: Finite copula `Be + Adv* + BareVerb` is ungrammatical when `BareVerb`
/// is not an adjective, participle, progressive, or predicate noun.
fn check_copula_predicate(tokens: &[LexToken], source: &[char]) -> Vec<WritingIssue> {
    let mut out = Vec::new();
    for i in 0..tokens.len() {
        let Some(be) = tokens.get(i) else {
            continue;
        };
        if !is_copula(&be.lower) || be.has_break() {
            continue;
        }
        let mut k = i.saturating_add(1);
        let mut saw_adv = false;
        let mut adv_steps = 0usize;
        while adv_steps < 2
            && let Some(tok) = tokens.get(k)
            && is_verb_modifier_adverb(&tok.lower, tok.features)
            && !tok.has_break()
        {
            saw_adv = true;
            k = k.saturating_add(1);
            adv_steps = adv_steps.saturating_add(1);
        }
        let Some(pred) = tokens.get(k) else {
            continue;
        };
        let bare_verb = pred.features.is_verb_lemma
            && !pred.features.is_verb_participle_or_prog
            && !pred.features.is_adjective
            && !pred.features.is_determiner
            && !pred.features.is_preposition;
        if !bare_verb {
            continue;
        }
        // Only flag when either strictly verb-only OR adverb-modified stative/intransitive
        // verb without a determiner (e.g. "is still matter", "is always depend").
        let unambiguous = !pred.features.is_noun
            || (saw_adv
                && matches!(
                    pred.lower.as_str(),
                    "matter" | "exist" | "depend" | "belong" | "happen" | "occur" | "remain"
                ));
        if !unambiguous {
            continue;
        }
        let span: String = source
            .get(be.start..pred.end)
            .unwrap_or(&[])
            .iter()
            .collect();
        out.push(WritingIssue {
            kind: IssueKind::Syntax,
            category: String::from("VerbForm"),
            start: be.start,
            end: pred.end,
            span,
            fixes: Vec::new(),
            message: format!(
                "Copula '{}' cannot take bare verb '{}'; remove '{}' or use a participle/adjective form.",
                be.lower, pred.lower, be.lower
            ),
        });
    }
    out
}

/// Rule 4: Subject-verb number unification (distributive singular, coordinated
/// `X and Y`, and plural noun + singular finite verb).
fn check_subject_verb_agreement(
    tokens: &[LexToken],
    source: &[char],
    dictionary: &impl Dictionary,
) -> Vec<WritingIssue> {
    let mut out = Vec::new();
    let count = tokens.len();

    for i in 0..count {
        let Some(tok) = tokens.get(i) else {
            continue;
        };
        // 4a. Distributive singular: "Each/One/Neither/Either of <NP> <V-pl>"
        if !tok.has_break()
            && matches!(tok.lower.as_str(), "each" | "one" | "neither" | "either")
            && let Some(of_tok) = tokens.get(i.saturating_add(1))
            && of_tok.lower == "of"
            && !of_tok.has_break()
        {
            let scan_end = count.min(i.saturating_add(6));
            for k in i.saturating_add(2)..scan_end {
                let Some(v) = tokens.get(k) else {
                    break;
                };
                if let Some(fix) = match v.lower.as_str() {
                    "have" => Some("has"),
                    "are" => Some("is"),
                    "were" => Some("was"),
                    "do" => Some("does"),
                    _ => None,
                } {
                    out.push(WritingIssue {
                        kind: IssueKind::Syntax,
                        category: String::from("Agreement"),
                        start: v.start,
                        end: v.end,
                        span: v.span_str(source),
                        fixes: vec![String::from(fix)],
                        message: format!(
                            "Singular distributive subject '{}' takes '{}'.",
                            tok.lower, fix
                        ),
                    });
                    break;
                }
                if v.has_break() || matches!(v.lower.as_str(), "that" | "which" | "who") {
                    break;
                }
            }
        }

        // 4b. Coordinated subject: "<Term1> and <Term2> <Adv*> <V-3sg|is|was|has>"
        if !tok.has_break()
            && (tok.features.is_noun || tok.features.is_verb_lemma)
            && !tok.features.is_conjunction
            && !tok.features.is_preposition
            && let Some(and_tok) = tokens.get(i.saturating_add(1))
            && and_tok.lower == "and"
            && !and_tok.has_break()
            && let Some(rhs) = tokens.get(i.saturating_add(2))
            && (rhs.features.is_noun || rhs.features.is_pronoun)
            && !rhs.has_break()
        {
            let mut vk = i.saturating_add(3);
            let mut adv_steps = 0usize;
            while adv_steps < 2
                && let Some(adv) = tokens.get(vk)
                && is_verb_modifier_adverb(&adv.lower, adv.features)
                && !adv.has_break()
            {
                vk = vk.saturating_add(1);
                adv_steps = adv_steps.saturating_add(1);
            }
            // Skip prepositional objects like "between A and B is..."
            let preceded_by_prep = i > 0
                && tokens
                    .get(i.saturating_sub(1))
                    .is_some_and(|p| p.features.is_preposition && !p.has_break());
            if !preceded_by_prep && let Some(verb) = tokens.get(vk) {
                let plural_fix = match verb.lower.as_str() {
                    "is" => Some(String::from("are")),
                    "was" => Some(String::from("were")),
                    "has" => Some(String::from("have")),
                    _ if verb.features.is_verb_3sg && !verb.features.is_verb_lemma => {
                        stem_3sg_to_base(&verb.lower, dictionary)
                    }
                    _ => None,
                };
                if let Some(fix) = plural_fix {
                    out.push(WritingIssue {
                        kind: IssueKind::Syntax,
                        category: String::from("Agreement"),
                        start: verb.start,
                        end: verb.end,
                        span: verb.span_str(source),
                        fixes: vec![fix.clone()],
                        message: format!(
                            "Coordinated subject '{} and {}' takes plural '{}'.",
                            tok.lower, rhs.lower, fix
                        ),
                    });
                }
            }
        }

        // 4c. Plural NP subject across an optional prepositional phrase:
        // "all nodes in the network works" -> "work", "many servers on the edge is" -> "are"
        if !tok.has_break()
            && is_plural_determiner(&tok.lower)
            && let Some(head) = tokens.get(i.saturating_add(1))
            && head.features.is_plural_noun
            && !head.has_break()
        {
            let mut k = i.saturating_add(2);
            // Skip one optional prepositional phrase: Prep + Det? + Adj* + Noun
            if let Some(prep) = tokens.get(k)
                && prep.features.is_preposition
                && !prep.has_break()
            {
                k = k.saturating_add(1);
                let mut pp_steps = 0usize;
                while pp_steps < 4
                    && let Some(p_tok) = tokens.get(k)
                    && !p_tok.has_break()
                    && (p_tok.features.is_determiner
                        || p_tok.features.is_adjective
                        || p_tok.features.is_noun)
                {
                    let is_noun = p_tok.features.is_noun
                        && !p_tok.features.is_determiner
                        && !p_tok.features.is_adjective;
                    k = k.saturating_add(1);
                    pp_steps = pp_steps.saturating_add(1);
                    if is_noun {
                        break;
                    }
                }
            }
            // Skip optional verb-modifying adverbs
            let mut adv_steps = 0usize;
            while adv_steps < 2
                && let Some(adv) = tokens.get(k)
                && is_verb_modifier_adverb(&adv.lower, adv.features)
                && !adv.has_break()
            {
                k = k.saturating_add(1);
                adv_steps = adv_steps.saturating_add(1);
            }
            if let Some(verb) = tokens.get(k) {
                let plural_fix = match verb.lower.as_str() {
                    "is" => Some(String::from("are")),
                    "was" => Some(String::from("were")),
                    "has" => Some(String::from("have")),
                    _ if verb.features.is_verb_3sg
                        && !verb.features.is_verb_lemma
                        && !verb.features.is_adjective =>
                    {
                        stem_3sg_to_base(&verb.lower, dictionary)
                    }
                    _ => None,
                };
                if let Some(fix) = plural_fix {
                    out.push(WritingIssue {
                        kind: IssueKind::Syntax,
                        category: String::from("Agreement"),
                        start: verb.start,
                        end: verb.end,
                        span: verb.span_str(source),
                        fixes: vec![fix.clone()],
                        message: format!(
                            "Plural subject '{} {}' takes plural verb '{}'.",
                            tok.lower, head.lower, fix
                        ),
                    });
                }
            }
        }
    }
    out
}

/// Rule 5: Clause-boundary coordination (comma splice between independent clauses).
fn check_comma_splice(tokens: &[LexToken], source: &[char]) -> Vec<WritingIssue> {
    let mut out = Vec::new();
    let mut sentence_has_finite_verb = false;
    let mut clause_is_subordinate = false;
    let mut sentence_token_count = 0usize;
    let mut clause_token_count = 0usize;

    for i in 0..tokens.len() {
        let Some(tok) = tokens.get(i) else {
            continue;
        };
        if clause_token_count == 0 && is_subordinator(&tok.lower) {
            clause_is_subordinate = true;
        }
        clause_token_count = clause_token_count.saturating_add(1);
        sentence_token_count = sentence_token_count.saturating_add(1);
        if tok.features.is_finite_verb_candidate(&tok.lower) {
            sentence_has_finite_verb = true;
        }

        match tok.punct_after {
            PunctBreak::ClauseStop => {
                sentence_has_finite_verb = false;
                clause_is_subordinate = false;
                sentence_token_count = 0;
                clause_token_count = 0;
            }
            PunctBreak::Comma => {
                let next = tokens.get(i.saturating_add(1));
                let next2 = tokens.get(i.saturating_add(2));
                let starts_independent = next.is_some_and(|n| {
                    if is_coordinator(&n.lower) || is_subordinator(&n.lower) {
                        return false;
                    }
                    if is_contracted_clause_opener(&n.lower) {
                        return true;
                    }
                    // Uncontracted pronoun + finite auxiliary/copula ("it is", "they have", "there is")
                    if matches!(
                        n.lower.as_str(),
                        "there" | "it" | "they" | "we" | "he" | "she" | "that"
                    ) && next2.is_some_and(|n2| {
                        is_copula(&n2.lower)
                            || matches!(
                                n2.lower.as_str(),
                                "have" | "has" | "had" | "do" | "does" | "did"
                            )
                            || is_modal(&n2.lower)
                    }) {
                        return true;
                    }
                    // Direct finite clause opener: "all <noun> are/were"
                    if is_plural_determiner(&n.lower)
                        && tokens
                            .get(i.saturating_add(3))
                            .is_some_and(|n3| is_copula(&n3.lower))
                    {
                        return true;
                    }
                    false
                });

                if sentence_has_finite_verb
                    && !clause_is_subordinate
                    && sentence_token_count >= 3
                    && starts_independent
                    && let (Some(comma_idx), Some(next_tok)) = (tok.comma_pos, next)
                {
                    let span: String = source
                        .get(comma_idx..next_tok.end)
                        .unwrap_or(&[])
                        .iter()
                        .collect();
                    let next_str = next_tok.span_str(source);
                    out.push(WritingIssue {
                        kind: IssueKind::Syntax,
                        category: String::from("Punctuation"),
                        start: comma_idx,
                        end: next_tok.end,
                        span,
                        fixes: vec![format!("; {next_str}"), format!(". {next_str}")],
                        message: String::from(
                            "Possible comma splice joining two independent clauses; use a semicolon, period, or conjunction.",
                        ),
                    });
                }
                clause_is_subordinate = false;
                clause_token_count = 0;
            }
            PunctBreak::None => {}
        }
    }
    out
}

/// Run all five formal lexical feature-structure unification rules over `source`.
pub fn analyze_unification(source: &[char], dictionary: &impl Dictionary) -> Vec<WritingIssue> {
    let tokens = tokenize_lex(source, dictionary);
    let mut issues = Vec::new();
    issues.extend(check_modal_vp(&tokens, source, dictionary));
    issues.extend(check_np_number(&tokens, source, dictionary));
    issues.extend(check_copula_predicate(&tokens, source));
    issues.extend(check_subject_verb_agreement(&tokens, source, dictionary));
    issues.extend(check_comma_splice(&tokens, source));
    issues
}

#[cfg(test)]
mod tests {
    use harper_core::spell::MutableDictionary;

    use super::*;

    fn run(text: &str) -> Vec<WritingIssue> {
        let dict = MutableDictionary::curated();
        let chars: Vec<char> = text.chars().collect();
        analyze_unification(&chars, dict.as_ref())
    }

    #[test]
    fn rings_network_sample_catches_systematic_grammar_errors() {
        let text = "Four years ago, I created Rings Network. At that time web3 is not falling, \
decentralize and privacy is still matter, at that time I decided to create my idealism network, \
it's fully decentralized, supporting all platform, and all peers are symmetric.\n\n\
I want to create a network, which can runs on all platforms, including browser, native node, \
bare metals, all node are equal, there is no relay node, no way to be centralized.";
        let issues = run(text);
        let spans: Vec<&str> = issues.iter().map(|i| i.span.as_str()).collect();
        assert!(
            spans.contains(&"runs"),
            "expected modal-VP error on 'runs', got {spans:?}"
        );
        assert!(
            spans.contains(&"platform"),
            "expected NP-number error on 'platform', got {spans:?}"
        );
        assert!(
            spans.contains(&"node"),
            "expected NP-number error on 'node', got {spans:?}"
        );
        assert!(
            spans.iter().any(|s| s.contains("is still matter")),
            "expected copula-predicate error on 'is still matter', got {spans:?}"
        );
        assert!(
            spans.contains(&"is"),
            "expected coordinated-subject agreement error on 'is', got {spans:?}"
        );
        assert!(
            issues.iter().any(|i| i.category == "Punctuation"),
            "expected comma splice detection, got {spans:?}"
        );
    }

    #[test]
    fn valid_english_prose_has_zero_false_positives() {
        let text = "Four years ago, I created Rings Network. All platforms and all node operators \
can run the protocol cleanly. Caching is still fast, and privacy matters to every user. \
When a peer joins, it's automatically connected; there is no central server.";
        let issues = run(text);
        assert!(
            issues.is_empty(),
            "expected zero false positives on valid prose, got: {issues:?}"
        );
    }
}
