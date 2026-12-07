//! Embedded pure-Rust Prolog (SLD-resolution) engine and discourse logic-gap rules.
//!
//! Converts extracted syntax and discourse structures into standard Prolog facts,
//! executes declarative Horn-clause rules (with `\+` negation-as-failure and `\=`),
//! and exports standalone `.pl` programs for external inspection or SWI-Prolog.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::WritingWellError;
use crate::model::{DiscourseReport, LogicGap, LogicGapKind, SyntaxReport};

/// Maximum resolution steps per query to guarantee termination on custom rules.
const DEFAULT_STEP_BUDGET: usize = 20_000;

/// Built-in Prolog rules for detecting paragraph-level logical and discourse gaps.
pub const DEFAULT_LOGIC_RULES: &str = r#"
% 1. Unsupported conclusion
has_premise_link(S) :-
    semantic_link(_, S).
has_premise_link(S) :-
    anaphora(S, _).

logic_gap(S, unsupported_conclusion, 'Conclusion connector without preceding premise') :-
    connector(S, effect, _),
    \+ prev_sentence(_, S).

logic_gap(S, unsupported_conclusion, 'Conclusion has no semantic link to prior premise') :-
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

logic_gap(S, broken_contrast, 'Contrast connector without polarity flip, antonym, or subject shift') :-
    connector(S, contrast, _),
    prev_sentence(Prev, S),
    claim(Prev, _, _, _, _),
    claim(S, _, _, _, _),
    \+ has_contrast_signal(Prev, S).

% 3. Dangling reference
logic_gap(S, dangling_reference, 'Sentence-initial reference lacks a prior sentence antecedent') :-
    anaphora(S, _),
    \+ prev_sentence(_, S).

logic_gap(S, dangling_reference, 'Sentence-initial reference has no entity in prior sentence') :-
    anaphora(S, _),
    prev_sentence(Prev, S),
    \+ has_entity(Prev, _).

% 4. Topic drift
logic_gap(S, topic_drift, 'Abrupt topic shift with neither shared concepts nor transition marker') :-
    prev_sentence(Prev, S),
    has_entity(Prev, _),
    has_entity(S, _),
    \+ semantic_link(Prev, S),
    \+ antonym_link(Prev, S),
    \+ connector(S, _, _),
    \+ anaphora(S, _).

% 5. Direct contradiction
logic_gap(S2, direct_contradiction, 'Direct contradiction of an earlier claim without contrast marker') :-
    sentence(S1, Para, _),
    sentence(S2, Para, _),
    S1 \= S2,
    claim(S1, Subj, Verb, Obj, pos),
    claim(S2, Subj, Verb, Obj, neg),
    \+ connector(S2, contrast, _),
    \+ connector(S2, condition, _).

% 6. Unanchored example
logic_gap(S, unanchored_example, 'Example marker appears without a preceding claim') :-
    connector(S, example, _),
    \+ prev_sentence(_, S).
"#;

/// A Prolog term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// Constant atom.
    Atom(String),
    /// Logic variable.
    Var(String),
    /// Compound term `functor(arg1, ..., argN)`.
    Compound(String, Vec<Term>),
}

/// A goal inside a Horn clause body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Goal {
    /// Positive literal.
    Pos(Term),
    /// Negation as failure (`\+ Goal`).
    Not(Term),
    /// Structural inequality (`A \= B`).
    NotEq(Term, Term),
}

/// A Prolog Horn clause (`head :- body.`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clause {
    /// Clause head.
    pub head: Term,
    /// Clause body goals (empty for facts).
    pub body: Vec<Goal>,
}

/// Substitution mapping variable names to bound terms.
pub type Subst = BTreeMap<String, Term>;

/// Parsed Prolog knowledge base.
#[derive(Debug, Clone, Default)]
pub struct KnowledgeBase {
    clauses: Vec<Clause>,
}

impl KnowledgeBase {
    /// Parse Prolog source text and append all clauses into this knowledge base.
    pub fn load_source(&mut self, source: &str) -> Result<(), WritingWellError> {
        let tokens = tokenize(source)?;
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            anon_counter: 0,
        };
        while !parser.at_end() {
            let clause = parser.parse_clause()?;
            self.clauses.push(clause);
        }
        Ok(())
    }

    /// Query a single goal term and return all satisfying substitutions.
    pub fn query(&self, goal: &Term) -> Result<Vec<Subst>, WritingWellError> {
        let mut solutions = Vec::new();
        let mut fresh_counter = 0usize;
        let mut steps = 0usize;
        self.solve_goals(
            &[Goal::Pos(goal.clone())],
            &BTreeMap::new(),
            &mut fresh_counter,
            &mut steps,
            &mut solutions,
        )?;
        Ok(solutions)
    }

    fn solve_goals(
        &self,
        goals: &[Goal],
        subst: &Subst,
        fresh_counter: &mut usize,
        steps: &mut usize,
        solutions: &mut Vec<Subst>,
    ) -> Result<(), WritingWellError> {
        *steps += 1;
        if *steps > DEFAULT_STEP_BUDGET {
            return Err(WritingWellError::PrologStepLimit {
                limit: DEFAULT_STEP_BUDGET,
            });
        }
        let Some((first, rest)) = goals.split_first() else {
            solutions.push(subst.clone());
            return Ok(());
        };

        match first {
            Goal::NotEq(a, b) => {
                let ra = resolve(a, subst);
                let rb = resolve(b, subst);
                if unify(&ra, &rb, subst).is_none() {
                    self.solve_goals(rest, subst, fresh_counter, steps, solutions)?;
                }
            }
            Goal::Not(inner) => {
                let mut inner_sols = Vec::new();
                self.solve_goals(
                    &[Goal::Pos(inner.clone())],
                    subst,
                    fresh_counter,
                    steps,
                    &mut inner_sols,
                )?;
                if inner_sols.is_empty() {
                    self.solve_goals(rest, subst, fresh_counter, steps, solutions)?;
                }
            }
            Goal::Pos(term) => {
                for clause in &self.clauses {
                    let renamed = rename_clause(clause, fresh_counter);
                    if let Some(next_subst) = unify(term, &renamed.head, subst) {
                        let mut next_goals = Vec::with_capacity(renamed.body.len() + rest.len());
                        next_goals.extend(renamed.body);
                        next_goals.extend_from_slice(rest);
                        self.solve_goals(
                            &next_goals,
                            &next_subst,
                            fresh_counter,
                            steps,
                            solutions,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Apply a substitution transitively to a term.
pub fn resolve(term: &Term, subst: &Subst) -> Term {
    match term {
        Term::Var(name) => match subst.get(name) {
            Some(bound) => resolve(bound, subst),
            None => Term::Var(name.clone()),
        },
        Term::Atom(a) => Term::Atom(a.clone()),
        Term::Compound(f, args) => {
            let resolved_args = args.iter().map(|arg| resolve(arg, subst)).collect();
            Term::Compound(f.clone(), resolved_args)
        }
    }
}

fn occurs_in(var: &str, term: &Term, subst: &Subst) -> bool {
    match resolve(term, subst) {
        Term::Var(name) => name == var,
        Term::Atom(_) => false,
        Term::Compound(_, args) => args.iter().any(|a| occurs_in(var, a, subst)),
    }
}

fn unify(a: &Term, b: &Term, subst: &Subst) -> Option<Subst> {
    let ra = resolve(a, subst);
    let rb = resolve(b, subst);
    match (ra, rb) {
        (Term::Atom(x), Term::Atom(y)) if x == y => Some(subst.clone()),
        (Term::Var(x), Term::Var(y)) if x == y => Some(subst.clone()),
        (Term::Var(var), other) | (other, Term::Var(var)) => {
            if occurs_in(&var, &other, subst) {
                return None;
            }
            let mut next = subst.clone();
            next.insert(var, other);
            Some(next)
        }
        (Term::Compound(f1, a1), Term::Compound(f2, a2)) if f1 == f2 && a1.len() == a2.len() => {
            let mut acc = subst.clone();
            for (x, y) in a1.iter().zip(a2.iter()) {
                acc = unify(x, y, &acc)?;
            }
            Some(acc)
        }
        _ => None,
    }
}

fn rename_term(term: &Term, suffix: usize) -> Term {
    match term {
        Term::Atom(a) => Term::Atom(a.clone()),
        Term::Var(v) => Term::Var(format!("{v}#{suffix}")),
        Term::Compound(f, args) => Term::Compound(
            f.clone(),
            args.iter().map(|a| rename_term(a, suffix)).collect(),
        ),
    }
}

fn rename_clause(clause: &Clause, counter: &mut usize) -> Clause {
    *counter += 1;
    let suffix = *counter;
    let body = clause
        .body
        .iter()
        .map(|g| match g {
            Goal::Pos(t) => Goal::Pos(rename_term(t, suffix)),
            Goal::Not(t) => Goal::Not(rename_term(t, suffix)),
            Goal::NotEq(a, b) => Goal::NotEq(rename_term(a, suffix), rename_term(b, suffix)),
        })
        .collect();
    Clause {
        head: rename_term(&clause.head, suffix),
        body,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Atom(String),
    Var(String),
    LParen,
    RParen,
    Comma,
    Dot,
    Neck,
    Not,
    NotEq,
}

fn tokenize(source: &str) -> Result<Vec<Token>, WritingWellError> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = source.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '%' {
            while chars.get(i).is_some_and(|&c| c != '\n') {
                i += 1;
            }
            continue;
        }
        match ch {
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            '.' => {
                tokens.push(Token::Dot);
                i += 1;
            }
            ':' if chars.get(i + 1) == Some(&'-') => {
                tokens.push(Token::Neck);
                i += 2;
            }
            '\\' if chars.get(i + 1) == Some(&'+') => {
                tokens.push(Token::Not);
                i += 2;
            }
            '\\' if chars.get(i + 1) == Some(&'=') => {
                tokens.push(Token::NotEq);
                i += 2;
            }
            '\'' => {
                i += 1;
                let mut buf = String::new();
                while let Some(&c) = chars.get(i) {
                    if c == '\'' {
                        if chars.get(i + 1) == Some(&'\'') {
                            buf.push('\'');
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    buf.push(c);
                    i += 1;
                }
                tokens.push(Token::Atom(buf));
            }
            c if c.is_ascii_alphanumeric() || c == '_' => {
                let start = i;
                while chars
                    .get(i)
                    .is_some_and(|&k| k.is_ascii_alphanumeric() || k == '_')
                {
                    i += 1;
                }
                let text: String = chars.get(start..i).unwrap_or_default().iter().collect();
                if c.is_ascii_uppercase() || c == '_' {
                    tokens.push(Token::Var(text));
                } else {
                    tokens.push(Token::Atom(text));
                }
            }
            other => {
                return Err(WritingWellError::PrologParse {
                    position: i,
                    message: format!("unexpected character '{other}'"),
                });
            }
        }
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    anon_counter: usize,
}

impl<'a> Parser<'a> {
    fn at_end(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn expect(&mut self, expected: &Token) -> Result<(), WritingWellError> {
        match self.peek() {
            Some(tok) if tok == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(WritingWellError::PrologParse {
                position: self.pos,
                message: format!("expected {expected:?}, got {other:?}"),
            }),
        }
    }

    fn parse_clause(&mut self) -> Result<Clause, WritingWellError> {
        let head = self.parse_term()?;
        let mut body = Vec::new();
        if self.peek() == Some(&Token::Neck) {
            self.pos += 1;
            body.push(self.parse_goal()?);
            while self.peek() == Some(&Token::Comma) {
                self.pos += 1;
                body.push(self.parse_goal()?);
            }
        }
        self.expect(&Token::Dot)?;
        Ok(Clause { head, body })
    }

    fn parse_goal(&mut self) -> Result<Goal, WritingWellError> {
        if self.peek() == Some(&Token::Not) {
            self.pos += 1;
            let inner = self.parse_term()?;
            return Ok(Goal::Not(inner));
        }
        let left = self.parse_term()?;
        if self.peek() == Some(&Token::NotEq) {
            self.pos += 1;
            let right = self.parse_term()?;
            return Ok(Goal::NotEq(left, right));
        }
        Ok(Goal::Pos(left))
    }

    fn parse_term(&mut self) -> Result<Term, WritingWellError> {
        let Some(tok) = self.peek().cloned() else {
            return Err(WritingWellError::PrologParse {
                position: self.pos,
                message: "unexpected end of input".to_owned(),
            });
        };
        self.pos += 1;
        match tok {
            Token::Var(name) => {
                if name == "_" {
                    self.anon_counter += 1;
                    Ok(Term::Var(format!("_anon{}", self.anon_counter)))
                } else {
                    Ok(Term::Var(name))
                }
            }
            Token::Atom(name) => {
                if self.peek() == Some(&Token::LParen) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    args.push(self.parse_term()?);
                    while self.peek() == Some(&Token::Comma) {
                        self.pos += 1;
                        args.push(self.parse_term()?);
                    }
                    self.expect(&Token::RParen)?;
                    Ok(Term::Compound(name, args))
                } else {
                    Ok(Term::Atom(name))
                }
            }
            other => Err(WritingWellError::PrologParse {
                position: self.pos.saturating_sub(1),
                message: format!("expected term, got {other:?}"),
            }),
        }
    }
}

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

/// Run the embedded Prolog engine to infer logical and discourse gaps.
///
/// When compiled with `--features scryer`, executes the ISO-conforming
/// Scryer Prolog (`scryer-prolog`) WAM via a reusable thread-local machine;
/// otherwise executes the zero-dependency built-in SLD-resolution engine.
pub fn infer_logic_gaps(
    syntax: &SyntaxReport,
    discourse: &DiscourseReport,
    extra_rules: Option<&str>,
) -> Result<Vec<LogicGap>, WritingWellError> {
    #[cfg(feature = "scryer")]
    {
        let program = export_prolog_program(syntax, discourse, extra_rules);
        infer_logic_gaps_scryer(&program)
    }
    #[cfg(not(feature = "scryer"))]
    {
        infer_logic_gaps_builtin(syntax, discourse, extra_rules)
    }
}

/// Run the zero-dependency built-in SLD-resolution engine directly.
pub fn infer_logic_gaps_builtin(
    syntax: &SyntaxReport,
    discourse: &DiscourseReport,
    extra_rules: Option<&str>,
) -> Result<Vec<LogicGap>, WritingWellError> {
    let program = export_prolog_program(syntax, discourse, extra_rules);
    let mut kb = KnowledgeBase::default();
    kb.load_source(&program)?;

    let query = Term::Compound(
        "logic_gap".to_owned(),
        vec![
            Term::Var("S".to_owned()),
            Term::Var("Kind".to_owned()),
            Term::Var("Reason".to_owned()),
        ],
    );
    let solutions = kb.query(&query)?;

    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut gaps = Vec::new();

    for subst in solutions {
        let Term::Atom(sentence_id) = resolve(&Term::Var("S".to_owned()), &subst) else {
            continue;
        };
        let Term::Atom(kind_atom) = resolve(&Term::Var("Kind".to_owned()), &subst) else {
            continue;
        };
        let Term::Atom(reason) = resolve(&Term::Var("Reason".to_owned()), &subst) else {
            continue;
        };
        if !seen.insert((sentence_id.clone(), kind_atom.clone(), reason.clone())) {
            continue;
        }
        gaps.push(LogicGap {
            sentence_id,
            kind: classify_logic_gap_kind(&kind_atom),
            reason,
        });
    }

    gaps.sort_by(|a, b| a.sentence_id.cmp(&b.sentence_id));
    Ok(gaps)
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

#[cfg(feature = "scryer")]
const SCRYER_ISO_DIRECTIVES: &str = r#"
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

#[cfg(feature = "scryer")]
fn scryer_term_text(term: &scryer_prolog::Term) -> Option<String> {
    match term {
        scryer_prolog::Term::Atom(s) | scryer_prolog::Term::String(s) => Some(s.clone()),
        _ => None,
    }
}

#[cfg(feature = "scryer")]
fn infer_logic_gaps_scryer(program: &str) -> Result<Vec<LogicGap>, WritingWellError> {
    use std::cell::RefCell;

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

#[cfg(all(test, feature = "scryer"))]
mod scryer_tests {
    use harper_core::spell::FstDictionary;

    use super::*;
    use crate::discourse::analyze_discourse;
    use crate::syntax::analyze_syntax;

    #[test]
    fn scryer_prolog_matches_builtin_on_all_six_logic_gap_classes() -> Result<(), WritingWellError>
    {
        let dict = FstDictionary::curated();
        let samples = [
            "This proves our point. Caching reduces latency. Therefore, bicycles are blue.",
            "Caching reduces latency. Caching does not reduce latency.",
            "Caching reduces latency. However, caching reduces latency.",
            "For example, caching reduces latency.",
            "Caching reduces latency. Bicycles are blue. Mountains are tall.",
        ];
        for text in samples {
            let syntax = analyze_syntax(text, dict.as_ref());
            let discourse = analyze_discourse(&syntax);
            let builtin = infer_logic_gaps_builtin(&syntax, &discourse, None)?;
            let scryer = infer_logic_gaps(&syntax, &discourse, None)?;
            assert_eq!(
                scryer, builtin,
                "Scryer Prolog diverged from builtin SLD on: {text}"
            );
        }
        Ok(())
    }
}
