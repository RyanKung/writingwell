//! Embedded ISO Prolog engine (Scryer Prolog) and discourse logic-gap rules.
//!
//! Converts extracted syntax and discourse structures into standard ISO Prolog
//! facts, evaluates declarative logic-gap rules on a reusable thread-local
//! Scryer Prolog (`scryer-prolog`) WAM instance, and exports standalone `.pl`
//! programs for external inspection.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::error::WritingWellError;
use crate::model::{DiscourseReport, LogicGap, LogicGapKind, SyntaxReport};

/// Built-in ISO Prolog rules for detecting paragraph-level logical and discourse gaps.
pub const DEFAULT_LOGIC_RULES: &str = r#"
% 1. Unsupported conclusion
has_premise_link(S) :-
    semantic_link(_, S).
has_premise_link(S) :-
    anaphora(S, _).

logic_gap(S, unsupported_conclusion, "Conclusion connector without preceding premise") :-
    connector(S, effect, _),
    sentence(S, p1, pos1),
    \+ prev_sentence(_, S).

logic_gap(S, unsupported_conclusion, "Conclusion has no semantic link to prior premise") :-
    connector(S, effect, _),
    prev_sentence(_, S),
    \+ has_premise_link(S).

% 2. Broken contrast
has_contrast_signal(Prev, S) :-
    antonym_link(Prev, S).
has_contrast_signal(Prev, S) :-
    claim(Prev, _, _, _, P1),
    claim(S, _, _, _, P2),
    P1 \= P2.
has_contrast_signal(Prev, S) :-
    claim(Prev, Subj1, _, _, _),
    claim(S, Subj2, _, _, _),
    Subj1 \= Subj2.

logic_gap(S, broken_contrast, "Contrast connector without polarity flip, antonym, or subject shift") :-
    connector(S, contrast, _),
    prev_sentence(Prev, S),
    claim(Prev, _, _, _, _),
    claim(S, _, _, _, _),
    \+ has_contrast_signal(Prev, S).

% 3. Dangling reference (only when opening the document without prior paragraphs)
logic_gap(S, dangling_reference, "Sentence-initial reference lacks a prior sentence antecedent") :-
    anaphora(S, _),
    sentence(S, p1, pos1),
    \+ prev_sentence(_, S).

logic_gap(S, dangling_reference, "Sentence-initial reference has no entity in prior sentence") :-
    anaphora(S, _),
    prev_sentence(Prev, S),
    \+ has_entity(Prev, _).

% 4. Topic drift (checks semantic/antonym link to ANY earlier sentence in the paragraph)
logic_gap(S, topic_drift, "Abrupt topic shift with neither shared concepts nor transition marker") :-
    prev_sentence(_, S),
    has_entity(S, _),
    \+ semantic_link(_, S),
    \+ antonym_link(_, S),
    \+ connector(S, _, _),
    \+ anaphora(S, _).

% 5. Direct contradiction
logic_gap(S2, direct_contradiction, "Direct contradiction of an earlier claim without contrast marker") :-
    sentence(S1, Para, _),
    sentence(S2, Para, _),
    S1 \= S2,
    claim(S1, Subj, Verb, Obj, pos),
    claim(S2, Subj, Verb, Obj, neg),
    \+ connector(S2, contrast, _),
    \+ connector(S2, condition, _).

% 6. Unanchored example
logic_gap(S, unanchored_example, "Example marker appears without a preceding claim") :-
    connector(S, example, _),
    \+ prev_sentence(_, S).
"#;

const SCRYER_ISO_DIRECTIVES: &str = r#"
:- use_module(library(lists)).
:- discontiguous(sentence/3).
:- discontiguous(prev_sentence/2).
:- discontiguous(has_entity/2).
:- discontiguous(claim/5).
:- discontiguous(connector/3).
:- discontiguous(anaphora/2).
:- discontiguous(semantic_link/2).
:- discontiguous(antonym_link/2).
:- discontiguous(has_premise_link/1).
:- discontiguous(has_contrast_signal/2).
:- discontiguous(logic_gap/3).
:- dynamic(sentence/3).
:- dynamic(prev_sentence/2).
:- dynamic(has_entity/2).
:- dynamic(claim/5).
:- dynamic(connector/3).
:- dynamic(anaphora/2).
:- dynamic(semantic_link/2).
:- dynamic(antonym_link/2).
:- dynamic(has_premise_link/1).
:- dynamic(has_contrast_signal/2).
:- dynamic(logic_gap/3).
"#;

/// Format an arbitrary string safely as a Prolog atom.
fn prolog_atom(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect::<String>()
        .to_ascii_lowercase();
    if !clean.is_empty() && clean.chars().next().is_some_and(|c| c.is_ascii_lowercase()) {
        clean
    } else {
        let escaped = raw.replace('\'', "''");
        format!("'{escaped}'")
    }
}

/// Emit standard Prolog facts representing the document's syntax and discourse structure.
pub fn emit_prolog_facts(syntax: &SyntaxReport, discourse: &DiscourseReport) -> String {
    let mut out = String::new();
    out.push_str("% WritingWell extracted discourse facts\n");

    for sent in &syntax.sentences {
        let sid = prolog_atom(&sent.id);
        let para = format!("p{}", sent.paragraph + 1);
        let pos = format!("pos{}", sent.position_in_paragraph);
        out.push_str(&format!("sentence({sid}, {para}, {pos}).\n"));

        for entity in &sent.entities {
            out.push_str(&format!("has_entity({sid}, {}).\n", prolog_atom(entity)));
        }
        if let Some(prop) = &sent.proposition {
            out.push_str(&format!(
                "claim({sid}, {}, {}, {}, {}).\n",
                prolog_atom(&prop.subject),
                prolog_atom(&prop.verb),
                prolog_atom(&prop.object),
                prop.polarity.as_atom()
            ));
        }
    }

    for pair in syntax.sentences.windows(2) {
        if let (Some(prev), Some(curr)) = (pair.first(), pair.get(1))
            && prev.paragraph == curr.paragraph
        {
            out.push_str(&format!(
                "prev_sentence({}, {}).\n",
                prolog_atom(&prev.id),
                prolog_atom(&curr.id)
            ));
        }
    }

    for conn in &discourse.connectors {
        out.push_str(&format!(
            "connector({}, {}, {}).\n",
            prolog_atom(&conn.sentence_id),
            conn.kind.as_atom(),
            prolog_atom(&conn.cue)
        ));
    }

    for ana in &discourse.anaphora {
        out.push_str(&format!(
            "anaphora({}, {}).\n",
            prolog_atom(&ana.sentence_id),
            prolog_atom(&ana.token)
        ));
    }

    for (a, b) in &discourse.semantic_links {
        out.push_str(&format!(
            "semantic_link({}, {}).\n",
            prolog_atom(a),
            prolog_atom(b)
        ));
    }

    for (a, b) in &discourse.antonym_links {
        out.push_str(&format!(
            "antonym_link({}, {}).\n",
            prolog_atom(a),
            prolog_atom(b)
        ));
    }

    out
}

/// Export a complete standalone `.pl` program (facts + built-in logic-gap rules).
pub fn export_prolog_program(
    syntax: &SyntaxReport,
    discourse: &DiscourseReport,
    extra_rules: Option<&str>,
) -> String {
    let mut program = emit_prolog_facts(syntax, discourse);
    program.push('\n');
    program.push_str(DEFAULT_LOGIC_RULES);
    if let Some(custom) = extra_rules
        && !custom.trim().is_empty()
    {
        program.push_str("\n% Custom rules\n");
        program.push_str(custom);
        program.push('\n');
    }
    program
}

/// Run the embedded Scryer Prolog WAM to infer logical and discourse gaps.
pub fn infer_logic_gaps(
    syntax: &SyntaxReport,
    discourse: &DiscourseReport,
    extra_rules: Option<&str>,
) -> Result<Vec<LogicGap>, WritingWellError> {
    let program = export_prolog_program(syntax, discourse, extra_rules);
    infer_logic_gaps_scryer(&program)
}

fn classify_logic_gap_kind(kind_atom: &str) -> LogicGapKind {
    match kind_atom {
        "unsupported_conclusion" => LogicGapKind::UnsupportedConclusion,
        "broken_contrast" => LogicGapKind::BrokenContrast,
        "dangling_reference" => LogicGapKind::DanglingReference,
        "topic_drift" => LogicGapKind::TopicDrift,
        "direct_contradiction" => LogicGapKind::DirectContradiction,
        "unanchored_example" => LogicGapKind::UnanchoredExample,
        _ => LogicGapKind::Custom,
    }
}

fn scryer_term_text(term: &scryer_prolog::Term) -> Option<String> {
    match term {
        scryer_prolog::Term::Atom(s) | scryer_prolog::Term::String(s) => Some(s.clone()),
        _ => None,
    }
}

fn infer_logic_gaps_scryer(program: &str) -> Result<Vec<LogicGap>, WritingWellError> {
    thread_local! {
        static SCRYER_MACHINE: RefCell<scryer_prolog::Machine> =
            RefCell::new(scryer_prolog::MachineBuilder::default().build());
    }

    let mut iso_program = String::with_capacity(SCRYER_ISO_DIRECTIVES.len() + program.len() + 2);
    iso_program.push_str(SCRYER_ISO_DIRECTIVES);
    iso_program.push('\n');
    iso_program.push_str(program);

    SCRYER_MACHINE.with(|cell| {
        let mut machine = cell.borrow_mut();
        machine.load_module_string("writingwell", &iso_program);

        let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
        let mut gaps = Vec::new();

        for answer in machine.run_query("logic_gap(S, Kind, Reason).") {
            let leaf = answer.map_err(|err| WritingWellError::PrologParse {
                position: 0,
                message: format!("scryer-prolog query error: {err:?}"),
            })?;
            if let scryer_prolog::LeafAnswer::LeafAnswer { bindings, .. } = leaf
                && let (Some(s_term), Some(k_term), Some(r_term)) = (
                    bindings.get("S"),
                    bindings.get("Kind"),
                    bindings.get("Reason"),
                )
                && let (Some(sentence_id), Some(kind_atom), Some(reason)) = (
                    scryer_term_text(s_term),
                    scryer_term_text(k_term),
                    scryer_term_text(r_term),
                )
            {
                if !seen.insert((sentence_id.clone(), kind_atom.clone(), reason.clone())) {
                    continue;
                }
                gaps.push(LogicGap {
                    sentence_id,
                    kind: classify_logic_gap_kind(&kind_atom),
                    reason,
                });
            }
        }

        gaps.sort_by(|a, b| a.sentence_id.cmp(&b.sentence_id));
        Ok(gaps)
    })
}

#[cfg(test)]
mod tests {
    use harper_core::spell::MutableDictionary;

    use super::*;
    use crate::discourse::analyze_discourse;
    use crate::syntax::analyze_syntax;

    #[test]
    fn scryer_detects_all_six_builtin_logic_gap_classes() -> Result<(), WritingWellError> {
        let dict = MutableDictionary::curated();
        let cases = [
            ("This proves our point.", LogicGapKind::DanglingReference),
            (
                "Caching reduces latency. Therefore, bicycles are blue.",
                LogicGapKind::UnsupportedConclusion,
            ),
            (
                "Caching reduces latency. However, caching reduces latency.",
                LogicGapKind::BrokenContrast,
            ),
            (
                "Caching reduces latency. Bicycles are blue.",
                LogicGapKind::TopicDrift,
            ),
            (
                "Caching reduces latency. Caching does not reduce latency.",
                LogicGapKind::DirectContradiction,
            ),
            (
                "For example, caching reduces latency.",
                LogicGapKind::UnanchoredExample,
            ),
        ];

        for (text, expected_kind) in cases {
            let syntax = analyze_syntax(text, dict.as_ref());
            let discourse = analyze_discourse(&syntax);
            let gaps = infer_logic_gaps(&syntax, &discourse, None)?;
            assert!(
                gaps.iter().any(|g| g.kind == expected_kind),
                "expected {expected_kind:?} for {text:?}, got {gaps:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn scryer_supports_iso_prolog_custom_rules_with_findall_and_arithmetic()
    -> Result<(), WritingWellError> {
        let dict = MutableDictionary::curated();
        let text = "Caching reduces latency. Caching reduces latency. Caching reduces latency.";
        let syntax = analyze_syntax(text, dict.as_ref());
        let discourse = analyze_discourse(&syntax);
        let custom_rule = r#"
logic_gap(S, repeated_claim, "Paragraph repeats the same subject-verb claim at least 3 times") :-
    sentence(S, Para, pos1),
    claim(S, Subj, Verb, _, _),
    findall(Sx, (sentence(Sx, Para, _), claim(Sx, Subj, Verb, _, _)), Matches),
    length(Matches, Count),
    Count >= 3.
"#;
        let gaps = infer_logic_gaps(&syntax, &discourse, Some(custom_rule))?;
        assert!(
            gaps.iter()
                .any(|g| g.kind == LogicGapKind::Custom && g.sentence_id == "s1"),
            "expected custom repeated_claim gap on s1, got {gaps:?}"
        );
        Ok(())
    }

    #[test]
    fn scryer_scales_cleanly_on_long_documents() -> Result<(), WritingWellError> {
        let dict = MutableDictionary::curated();
        let mut text = String::new();
        for i in 0..200 {
            if i > 0 {
                text.push(' ');
            }
            text.push_str("Caching reduces latency.");
        }
        let syntax = analyze_syntax(&text, dict.as_ref());
        let discourse = analyze_discourse(&syntax);
        let gaps = infer_logic_gaps(&syntax, &discourse, None)?;
        assert!(gaps.is_empty(), "expected no logic gaps, got {gaps:?}");
        Ok(())
    }
}
