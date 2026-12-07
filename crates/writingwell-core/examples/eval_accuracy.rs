//! Accuracy and vocabulary-coverage evaluation suite for `writingwell-core`.
//!
//! Run with:
//! `cargo run --release -p writingwell-core --example eval_accuracy`

#![deny(missing_docs)]

use writingwell_core::Engine;
use writingwell_core::model::{IssueKind, LogicGapKind};
use writingwell_core::thesaurus::{lookup_definition, normalize_lemma, vocabulary_size};

/// Core general English content words sampled from NGSL.
const NGSL_SAMPLE: &[&str] = &[
    "time",
    "year",
    "people",
    "way",
    "day",
    "man",
    "thing",
    "woman",
    "life",
    "child",
    "world",
    "school",
    "state",
    "family",
    "student",
    "group",
    "country",
    "problem",
    "hand",
    "part",
    "place",
    "case",
    "week",
    "company",
    "system",
    "program",
    "question",
    "work",
    "government",
    "number",
    "night",
    "point",
    "home",
    "water",
    "room",
    "mother",
    "area",
    "money",
    "story",
    "fact",
    "month",
    "lot",
    "right",
    "study",
    "book",
    "eye",
    "job",
    "word",
    "business",
    "issue",
    "side",
    "kind",
    "head",
    "house",
    "service",
    "friend",
    "father",
    "power",
    "hour",
    "game",
    "line",
    "end",
    "member",
    "law",
    "car",
    "city",
    "community",
    "name",
    "president",
    "team",
    "minute",
    "idea",
    "kid",
    "body",
    "information",
    "back",
    "parent",
    "face",
    "level",
    "office",
    "door",
    "health",
    "person",
    "art",
    "war",
    "history",
    "party",
    "result",
    "change",
    "morning",
    "reason",
    "research",
    "make",
    "know",
    "take",
    "see",
    "come",
    "think",
    "look",
    "want",
    "give",
    "use",
    "find",
    "tell",
    "ask",
    "seem",
    "feel",
    "try",
    "leave",
    "call",
    "good",
    "new",
    "first",
    "last",
    "long",
    "great",
    "little",
    "own",
    "old",
    "big",
];

/// Academic English core headwords sampled from Coxhead's Academic Word List (AWL).
const AWL_SAMPLE: &[&str] = &[
    "analyze",
    "approach",
    "area",
    "assess",
    "assume",
    "authority",
    "available",
    "benefit",
    "concept",
    "consist",
    "constitute",
    "context",
    "contract",
    "create",
    "data",
    "define",
    "derive",
    "distribute",
    "economy",
    "environment",
    "establish",
    "estimate",
    "evident",
    "export",
    "factor",
    "finance",
    "formula",
    "function",
    "identify",
    "income",
    "indicate",
    "individual",
    "interpret",
    "involve",
    "issue",
    "labor",
    "legal",
    "legislate",
    "major",
    "method",
    "occur",
    "percent",
    "period",
    "policy",
    "principle",
    "proceed",
    "process",
    "require",
    "research",
    "respond",
    "role",
    "section",
    "sector",
    "significant",
    "similar",
    "source",
    "specific",
    "structure",
    "theory",
    "vary",
    "achieve",
    "acquire",
    "administrate",
    "affect",
    "appropriate",
    "aspect",
    "assist",
    "category",
    "chapter",
    "commission",
    "community",
    "complex",
    "compute",
    "conclude",
    "conduct",
    "consequent",
    "construct",
    "consume",
    "credit",
    "culture",
    "design",
    "distinct",
    "element",
    "equate",
    "evaluate",
    "feature",
    "final",
    "focus",
    "impact",
    "injure",
    "institute",
    "invest",
    "item",
    "journal",
    "maintain",
    "normal",
    "obtain",
    "participate",
    "perceive",
    "positive",
];

/// Irregular and inflected morphological test cases `(inflected, expected_lemma)`.
const LEMMA_CASES: &[(&str, &str)] = &[
    ("went", "go"),
    ("children", "child"),
    ("mice", "mouse"),
    ("better", "good"),
    ("written", "write"),
    ("running", "run"),
    ("studies", "study"),
    ("stopped", "stop"),
    ("analyzed", "analyze"),
    ("criteria", "criterion"),
    ("phenomena", "phenomenon"),
    ("geese", "goose"),
    ("teeth", "tooth"),
    ("bought", "buy"),
    ("thought", "think"),
    ("reducing", "reduce"),
    ("improved", "improve"),
    ("systems", "system"),
    ("boxes", "box"),
    ("taken", "take"),
];

/// Realistic spelling error cases `(sentence, wrong_span, expected_fix)`.
const SPELL_CASES: &[(&str, &str, &str)] = &[
    ("The systm reduces latency.", "systm", "system"),
    ("We recived the package yesterday.", "recived", "received"),
    (
        "This algorith runs in linear time.",
        "algorith",
        "algorithm",
    ),
    (
        "The goverment announced a policy.",
        "goverment",
        "government",
    ),
    ("She wrote a seperate report.", "seperate", "separate"),
    ("The experment failed twice.", "experment", "experiment"),
    ("Please chek the configuration.", "chek", "check"),
    ("The databse handles heavy load.", "databse", "database"),
    ("It is definatly an improvement.", "definatly", "definitely"),
    (
        "The enviroment affects performance.",
        "enviroment",
        "environment",
    ),
    (
        "He made a clear recomendation.",
        "recomendation",
        "recommendation",
    ),
    ("The documnt explains the protocol.", "documnt", "document"),
    (
        "We need better performnce here.",
        "performnce",
        "performance",
    ),
    ("The langauge design is simple.", "langauge", "language"),
    ("They built a reliabel service.", "reliabel", "reliable"),
    ("The reslut matched our model.", "reslut", "result"),
    ("Please reviw the changes.", "reviw", "review"),
    ("The netwrok connection dropped.", "netwrok", "network"),
    ("This aproach avoids overhead.", "aproach", "approach"),
    ("The memroy usage stayed flat.", "memroy", "memory"),
];

/// Grammar error sentences (positive GEC cases).
const GEC_ERROR_SENTENCES: &[&str] = &[
    "This is an book about compilers.",
    "She is a honest engineer.",
    "The the server restarted twice.",
    "We went to to the office early.",
    "There is many reasons to test carefully.",
    "He don't like slow builds.",
    "They was waiting for the response.",
    "I have been work on this problem.",
    "She can sings very well.",
    "Each of the modules have a test.",
    "This method is more better than before.",
    "We should of checked the logs earlier.",
    "The cache works good under load.",
    "Its a clear improvement in speed.",
    "Your going to see lower latency.",
];

/// Clean grammatical sentences (negative GEC cases for precision/FPR).
const GEC_CLEAN_SENTENCES: &[&str] = &[
    "Caching reduces network latency significantly.",
    "The compiler verifies type safety before generating machine code.",
    "Because the index stays in memory, lookups finish in microseconds.",
    "Although the protocol is simple, it handles packet loss gracefully.",
    "Developers write automated tests to catch regressions early.",
    "The parser converts source text into an abstract syntax tree.",
    "Each module exposes a narrow interface with explicit error types.",
    "Local execution eliminates network round trips and API costs.",
    "A balanced tree guarantees logarithmic lookup time in the worst case.",
    "Formal specifications clarify invariants before implementation begins.",
    "Clear prose avoids unnecessary jargon and keeps sentences direct.",
    "Consistent formatting makes large codebases easier to read.",
    "Memory safety prevents a whole class of security vulnerabilities.",
    "Deterministic builds ensure that two engineers get identical binaries.",
    "Empirical benchmarks reveal bottlenecks that intuition often misses.",
];

/// Coherent multi-sentence paragraphs for clean-text Prolog FPR and spelling FPR.
const CLEAN_PARAGRAPHS: &[&str] = &[
    "Caching reduces network latency across distributed services. Because caching keeps hot data close to the caller, it lowers average response time. As a result, the system handles higher traffic with lower hardware cost.",
    "Static type systems catch many defects before deployment. When types encode domain invariants, the compiler rejects invalid states early. Consequently, engineers spend less time debugging production crashes.",
    "Good technical writing values clarity over decoration. Short sentences convey concrete facts directly. However, complex ideas still require careful transitions so the reader can follow the argument.",
    "Unit tests verify individual functions in isolation. Integration tests, however, check how separate modules interact across boundaries. Together, these tests build confidence during refactoring.",
    "Relational databases rely on indexes to accelerate queries. Without an index, the database must scan every row in the table. Therefore, choosing the right index improves query performance dramatically.",
    "Garbage collection simplifies memory management for application developers. However, collection pauses can introduce unpredictable tail latency. For example, real-time systems often prefer deterministic ownership models instead.",
    "Formal verification proves that an algorithm satisfies its specification. Although writing proofs takes extra effort, the proofs eliminate entire categories of subtle bugs. In addition, the specification serves as precise documentation.",
    "Version control tracks every change made to a repository. When a regression appears, engineers inspect the commit history to locate the root cause. This history also explains why past design decisions were made.",
    "Compression reduces storage size and network bandwidth usage. Lossless compression preserves every bit of the original payload. Therefore, lossless compression is essential for source code and executable binaries.",
    "Modular design separates pure computation from external side effects. Pure functions take values and return values without hidden state. Because pure functions are deterministic, they are straightforward to test and reason about.",
];

/// Perturbed paragraphs for Prolog logic-gap recall/precision evaluation.
const LOGIC_GAP_CASES: &[(&str, LogicGapKind)] = &[
    (
        "Therefore, caching improves reliability.",
        LogicGapKind::UnsupportedConclusion,
    ),
    (
        "Caching reduces network latency. Therefore, bicycles are painted blue.",
        LogicGapKind::UnsupportedConclusion,
    ),
    (
        "The compiler checks types. Consequently, gardens need sunlight.",
        LogicGapKind::UnsupportedConclusion,
    ),
    (
        "Caching reduces latency. However, caching reduces latency.",
        LogicGapKind::BrokenContrast,
    ),
    (
        "The engine validates syntax. However, the engine validates syntax.",
        LogicGapKind::BrokenContrast,
    ),
    (
        "This proves that the design works.",
        LogicGapKind::DanglingReference,
    ),
    (
        "These show significant progress.",
        LogicGapKind::DanglingReference,
    ),
    (
        "It explains the entire architecture.",
        LogicGapKind::DanglingReference,
    ),
    (
        "Compilers optimize machine code. Penguins swim in cold oceans.",
        LogicGapKind::TopicDrift,
    ),
    (
        "Databases store structured records. Mountains rise above clouds.",
        LogicGapKind::TopicDrift,
    ),
    (
        "Caching reduces latency. Caching does not reduce latency.",
        LogicGapKind::DirectContradiction,
    ),
    (
        "Testing improves reliability. Testing does not improve reliability.",
        LogicGapKind::DirectContradiction,
    ),
    (
        "For example, caches store frequent keys.",
        LogicGapKind::UnanchoredExample,
    ),
    (
        "For instance, static analysis catches null dereferences.",
        LogicGapKind::UnanchoredExample,
    ),
];

/// Graded samples ordered from lowest (rank 1) to highest (rank 5) writing quality.
const GRADED_SAMPLES: &[(&str, &str)] = &[
    (
        "A2",
        "This is bad. The systm hav many problemz. It dont work good. Therefore, apples are red.",
    ),
    (
        "B1",
        "The system is fast and simple. The system is good for users. Users like the system because it is fast.",
    ),
    (
        "B2",
        "Local tools process text quickly without sending data to remote servers. Because processing stays local, users avoid network delays and keep private documents secure.",
    ),
    (
        "C1",
        "Deterministic static analyzers complement neural models by providing transparent, reproducible diagnostics. Although rule-based engines cannot resolve every semantic nuance, their predictable latency and explicit error explanations make them practical for real-time editorial feedback.",
    ),
];

fn eval_coverage(engine: &Engine, label: &str, words: &[&str]) {
    let mut with_def = 0usize;
    let mut with_syn1 = 0usize;
    let mut with_syn3 = 0usize;
    let mut missing = Vec::new();

    for &w in words {
        if lookup_definition(w, None).is_some() {
            with_def += 1;
        }
        let report = engine.synonyms(w, "", 6);
        if !report.items.is_empty() {
            with_syn1 += 1;
        }
        if report.items.len() >= 3 {
            with_syn3 += 1;
        } else {
            missing.push(w);
        }
    }
    let n = words.len() as f64;
    println!(
        "  {label:<12} n={:<3} | def={:5.1}% | syn>=1={:5.1}% | syn>=3={:5.1}%",
        words.len(),
        (with_def as f64 / n) * 100.0,
        (with_syn1 as f64 / n) * 100.0,
        (with_syn3 as f64 / n) * 100.0,
    );
    if !missing.is_empty() {
        let sample: Vec<&str> = missing.into_iter().take(8).collect();
        println!("    (<3 syns sample: {})", sample.join(", "));
    }
}

fn eval_lemmatizer() {
    let mut exact = 0usize;
    for &(inflected, expected) in LEMMA_CASES {
        if normalize_lemma(inflected) == expected {
            exact += 1;
        }
    }
    println!(
        "  Lemmatizer   n={:<3} | exact={:5.1}% ({exact}/{})",
        LEMMA_CASES.len(),
        (exact as f64 / LEMMA_CASES.len() as f64) * 100.0,
        LEMMA_CASES.len()
    );
}

fn eval_spelling(engine: &Engine) {
    let mut detected = 0usize;
    let mut top1 = 0usize;
    let mut top5 = 0usize;

    for &(sent, wrong, expected) in SPELL_CASES {
        let Ok(report) = engine.analyze(sent) else {
            continue;
        };
        if let Some(issue) = report
            .issues
            .iter()
            .find(|i| i.kind == IssueKind::Word && i.span.eq_ignore_ascii_case(wrong))
        {
            detected += 1;
            if issue
                .fixes
                .first()
                .is_some_and(|f| f.eq_ignore_ascii_case(expected))
            {
                top1 += 1;
            }
            if issue
                .fixes
                .iter()
                .take(5)
                .any(|f| f.eq_ignore_ascii_case(expected))
            {
                top5 += 1;
            }
        }
    }

    let mut clean_words = 0usize;
    let mut clean_word_fps = 0usize;
    for &para in CLEAN_PARAGRAPHS {
        if let Ok(report) = engine.analyze(para) {
            clean_words += report.lexical.word_count;
            clean_word_fps += report
                .issues
                .iter()
                .filter(|i| i.kind == IssueKind::Word)
                .count();
        }
    }

    let n = SPELL_CASES.len() as f64;
    let fpr = if clean_words == 0 {
        0.0
    } else {
        (clean_word_fps as f64 / clean_words as f64) * 100.0
    };
    println!(
        "  Spellcheck   n={:<3} | detect={:5.1}% | top1={:5.1}% | top5={:5.1}% | clean FPR={:.2}% ({clean_word_fps}/{clean_words} words)",
        SPELL_CASES.len(),
        (detected as f64 / n) * 100.0,
        (top1 as f64 / n) * 100.0,
        (top5 as f64 / n) * 100.0,
        fpr
    );
}

fn eval_gec(engine: &Engine) {
    let mut tp = 0usize;
    let mut fn_count = 0usize;
    for &sent in GEC_ERROR_SENTENCES {
        if let Ok(report) = engine.analyze(sent) {
            if !report.issues.is_empty() {
                tp += 1;
            } else {
                fn_count += 1;
            }
        }
    }
    let mut fp = 0usize;
    for &sent in GEC_CLEAN_SENTENCES {
        if let Ok(report) = engine.analyze(sent)
            && !report.issues.is_empty()
        {
            fp += 1;
        }
    }
    let precision = if tp + fp == 0 {
        0.0
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let recall = if tp + fn_count == 0 {
        0.0
    } else {
        tp as f64 / (tp + fn_count) as f64
    };
    let f05 = if precision + recall == 0.0 {
        0.0
    } else {
        (1.25 * precision * recall) / (0.25 * precision + recall)
    };
    println!(
        "  GEC (sent)   pos={} neg={} | P={:5.1}% | R={:5.1}% | F0.5={:5.1}% (tp={tp} fp={fp} fn={fn_count})",
        GEC_ERROR_SENTENCES.len(),
        GEC_CLEAN_SENTENCES.len(),
        precision * 100.0,
        recall * 100.0,
        f05 * 100.0
    );
}

fn eval_prolog(engine: &Engine) {
    let mut clean_sents = 0usize;
    let mut clean_gaps = 0usize;
    let mut fp_details = Vec::new();
    for (idx, &para) in CLEAN_PARAGRAPHS.iter().enumerate() {
        if let Ok(report) = engine.analyze(para) {
            clean_sents += report.syntax.sentences.len();
            for gap in &report.logic_gaps {
                clean_gaps += 1;
                fp_details.push(format!(
                    "p{} {}: {} ({})",
                    idx + 1,
                    gap.sentence_id,
                    gap.kind.as_symbol(),
                    gap.reason
                ));
            }
        }
    }

    let mut matched = 0usize;
    let mut missed = Vec::new();
    for (idx, &(text, expected)) in LOGIC_GAP_CASES.iter().enumerate() {
        if let Ok(report) = engine.analyze(text) {
            if report.logic_gaps.iter().any(|g| g.kind == expected) {
                matched += 1;
            } else {
                missed.push(format!("#{}: expected {}", idx + 1, expected.as_symbol()));
            }
        }
    }

    let fpr = if clean_sents == 0 {
        0.0
    } else {
        (clean_gaps as f64 / clean_sents as f64) * 100.0
    };
    let recall = (matched as f64 / LOGIC_GAP_CASES.len() as f64) * 100.0;
    println!(
        "  Prolog gaps  cases={:<2} | recall={:5.1}% ({matched}/{}) | clean FPR={:5.1}% ({clean_gaps}/{clean_sents} sents)",
        LOGIC_GAP_CASES.len(),
        recall,
        LOGIC_GAP_CASES.len(),
        fpr
    );
    for detail in fp_details {
        println!("    [clean FP] {detail}");
    }
    for miss in missed {
        println!("    [missed]   {miss}");
    }
}

fn eval_scoring(engine: &Engine) {
    let mut scores = Vec::new();
    for &(label, text) in GRADED_SAMPLES {
        if let Ok(report) = engine.analyze(text) {
            println!(
                "  Score [{label}]  overall={:5.1} (lex={:5.1} gram={:5.1} syn={:5.1} logic={:5.1}) -> CEFR {}",
                report.score.overall,
                report.score.lexical,
                report.score.grammar,
                report.score.syntax,
                report.score.logic,
                report.score.cefr.as_str()
            );
            scores.push(report.score.overall);
        }
    }
    let mut concordant = 0usize;
    let mut total_pairs = 0usize;
    for i in 0..scores.len() {
        for j in (i + 1)..scores.len() {
            total_pairs += 1;
            if let (Some(&a), Some(&b)) = (scores.get(i), scores.get(j))
                && b > a
            {
                concordant += 1;
            }
        }
    }
    if total_pairs > 0 {
        println!(
            "  Rank order   {concordant}/{total_pairs} monotonic pairs ({:.1}%)",
            (concordant as f64 / total_pairs as f64) * 100.0
        );
    }
}

fn main() {
    let engine = Engine::new();
    println!("=== WritingWell Accuracy & Coverage Evaluation ===");
    println!("WordNet indexed unique lemmas: {}", vocabulary_size());
    println!("\n[1] Vocabulary & Thesaurus Coverage");
    eval_coverage(&engine, "NGSL core", NGSL_SAMPLE);
    eval_coverage(&engine, "AWL acad", AWL_SAMPLE);
    eval_lemmatizer();

    println!("\n[2] Spelling & Grammar (GEC)");
    eval_spelling(&engine);
    eval_gec(&engine);

    println!("\n[3] Prolog Logic-Gap Detection");
    eval_prolog(&engine);

    println!("\n[4] Multi-Dimensional Scoring & CEFR Ordering");
    eval_scoring(&engine);
}
