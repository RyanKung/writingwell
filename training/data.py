"""Scaled multi-task dataset definitions (640 train / 200 strictly disjoint held-out).

Supports all 4 tasks sharing one encoder backbone:
1. GEC token edit tagging (200 train / 60 held-out)
2. Confusable word contextual disambiguation (180 train / 60 held-out)
3. Contextual synonym reranking (100 train / 30 held-out)
4. Sentence-pair NLI / coherence classification (160 train / 50 held-out)

Disjointness guarantee: every task enforces zero exact-sentence overlap between
its train and frozen held-out splits via deterministic construction and assertions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3

GEC_TAGS = [
    "KEEP",
    "REPLACE_ARTICLE_A",
    "REPLACE_ARTICLE_AN",
    "FIX_3SG_VERB",
    "DELETE_DUP",
    "FIX_PAST_BE",
    "FIX_SPELLING",
]
GEC_TAG_TO_ID = {tag: i for i, tag in enumerate(GEC_TAGS)}

CONFUSABLE_CLASSES = [
    "NONE",
    "there",
    "their",
    "they're",
    "affect",
    "effect",
    "its",
    "it's",
    "than",
    "then",
    "lose",
    "loose",
]
CONFUSABLE_TO_ID = {c: i for i, c in enumerate(CONFUSABLE_CLASSES)}

NLI_LABELS = ["entailment", "contradiction", "neutral"]
NLI_TO_ID = {lbl: i for i, lbl in enumerate(NLI_LABELS)}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


def tokenize_words(text: str) -> list[str]:
    """Deterministic regex tokenizer matching `crates/writingwell-core/src/ml.rs`."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


@dataclass
class Vocab:
    token_to_id: dict[str, int]

    @classmethod
    def build(cls, texts: list[str], max_size: int = 8192) -> Vocab:
        counts: dict[str, int] = {}
        for text in texts:
            for tok in tokenize_words(text):
                counts[tok] = counts.get(tok, 0) + 1
        table: dict[str, int] = {
            "[PAD]": PAD_ID,
            "[UNK]": UNK_ID,
            "[CLS]": CLS_ID,
            "[SEP]": SEP_ID,
        }
        for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(table) >= max_size:
                break
            if tok not in table:
                table[tok] = len(table)
        return cls(table)

    def encode_single(self, text: str, max_len: int) -> tuple[list[int], list[str]]:
        words = tokenize_words(text)[: max_len - 2]
        ids = [CLS_ID] + [self.token_to_id.get(w, UNK_ID) for w in words] + [SEP_ID]
        return ids, words

    def encode_pair(self, text_a: str, text_b: str, max_len: int) -> list[int]:
        budget = max_len - 3
        a_words = tokenize_words(text_a)[: budget // 2]
        b_words = tokenize_words(text_b)[: budget - len(a_words)]
        return (
            [CLS_ID]
            + [self.token_to_id.get(w, UNK_ID) for w in a_words]
            + [SEP_ID]
            + [self.token_to_id.get(w, UNK_ID) for w in b_words]
            + [SEP_ID]
        )


def _split_deterministic[T](items: list[T], n_train: int, n_eval: int) -> tuple[list[T], list[T]]:
    """Deterministically partition `items` into disjoint `(train, held_out)` slices."""
    assert len(items) >= n_train + n_eval, f"need {n_train + n_eval}, got {len(items)}"
    train: list[T] = []
    held: list[T] = []
    step = (n_train + n_eval) / n_eval
    eval_indices = {round(i * step) for i in range(n_eval)}
    for idx, item in enumerate(items):
        if idx in eval_indices and len(held) < n_eval:
            held.append(item)
        elif len(train) < n_train:
            train.append(item)
        elif len(held) < n_eval:
            held.append(item)
    return train[:n_train], held[:n_eval]


def build_gec_splits() -> tuple[list[tuple[str, dict[int, str]]], list[tuple[str, dict[int, str]]]]:
    """Return strictly disjoint `(200 train, 60 held_out)` GEC token tagging datasets."""
    items: list[tuple[str, dict[int, str]]] = [
        # Core parity anchors (always in train via first elements)
        ("He go to school every morning.", {1: "FIX_3SG_VERB"}),
        ("She have a new compiler.", {1: "FIX_3SG_VERB"}),
        ("Each of the modules have its own test.", {4: "FIX_3SG_VERB"}),
        ("One of the servers are offline.", {4: "FIX_3SG_VERB"}),
    ]

    # 1. 3sg verb agreement (44 examples)
    sg_subjs = [
        "The parser",
        "The engine",
        "The compiler",
        "The runtime",
        "The checker",
        "The ledger",
    ]
    sg_verbs = [
        ("reject", "invalid tokens"),
        ("check", "grammar offline"),
        ("emit", "structured reports"),
        ("track", "discourse links"),
        ("store", "verified entries"),
        ("run", "in milliseconds"),
        ("export", "clean bytecode"),
    ]
    for s in sg_subjs:
        for v, obj in sg_verbs:
            items.append((f"{s} {v} {obj}.", {2: "FIX_3SG_VERB"}))

    # 2. Distributive quantifiers (18 examples)
    dist_nouns = ["modules", "workers", "servers", "layers", "nodes", "caches"]
    dist_preds = [
        ("have", "its own test"),
        ("are", "offline today"),
        ("store", "a local copy"),
    ]
    for n in dist_nouns:
        for v, obj in dist_preds:
            items.append((f"Each of the {n} {v} {obj}.", {4: "FIX_3SG_VERB"}))

    # 3. Article a -> an (36 examples)
    vowel_nouns = [
        "engine",
        "error",
        "index",
        "alert",
        "apple",
        "isolated suite",
        "offset",
        "update",
        "entry",
        "edge case",
        "outline",
        "archive",
    ]
    a_frames = [
        ("We built a {x} in Rust.", 2),
        ("They found a {x} in the log.", 2),
        ("The module emits a {x} immediately.", 3),
    ]
    for vn in vowel_nouns:
        for tmpl, pos in a_frames:
            items.append((tmpl.format(x=vn), {pos: "REPLACE_ARTICLE_AN"}))

    # 4. Article an -> a (36 examples)
    cons_nouns = [
        "book",
        "parser",
        "module",
        "ledger",
        "cache",
        "benchmark",
        "protocol",
        "compiler",
        "report",
        "summary",
        "worker",
        "release",
    ]
    an_frames = [
        ("He wrote an {x} about compilers.", 2),
        ("We shipped an {x} without warnings.", 2),
        ("The system runs an {x} locally.", 3),
    ]
    for cn in cons_nouns:
        for tmpl, pos in an_frames:
            items.append((tmpl.format(x=cn), {pos: "REPLACE_ARTICLE_A"}))

    # 5. Duplicate adjacent words (30 examples)
    dup_nouns = [
        "parser",
        "cache",
        "ledger",
        "module",
        "engine",
        "benchmark",
        "report",
        "compiler",
        "queue",
        "runtime",
    ]
    dup_frames = [
        ("The the {x} rejected the input.", 1),
        ("We checked the the {x} twice.", 3),
        ("They inspected a a {x} yesterday.", 3),
    ]
    for dn in dup_nouns:
        for tmpl, pos in dup_frames:
            items.append((tmpl.format(x=dn), {pos: "DELETE_DUP"}))

    # 6. Past-tense 'be' agreement (28 examples)
    pl_subjs = ["They", "We", "You", "Those modules", "The tests", "The workers", "Both caches"]
    past_preds = [
        "waiting for the build",
        "running the benchmark",
        "checking the logs",
        "compiling cleanly",
    ]
    for ps in pl_subjs:
        pos = len(tokenize_words(ps))
        for pp in past_preds:
            items.append((f"{ps} was {pp}.", {pos: "FIX_PAST_BE"}))

    # 7. Misspellings (28 examples)
    typos = ["systm", "recieve", "algorithim", "behavoir", "documntation", "compilr", "latncy"]
    typo_frames = [
        ("The {t} reduces latency.", 1),
        ("We inspected the {t} carefully.", 3),
        ("Every {t} passed the suite.", 1),
        ("This {t} avoids runtime panics.", 1),
    ]
    for t in typos:
        for tmpl, pos in typo_frames:
            items.append((tmpl.format(t=t), {pos: "FIX_SPELLING"}))

    # 8. Clean negative controls (50 examples)
    clean_nouns = [
        "Caching",
        "Parsing",
        "Indexing",
        "Checking",
        "Compiling",
        "Benchmarking",
        "Logging",
        "Routing",
        "Scoring",
        "Testing",
    ]
    clean_preds = [
        "reduces tail latency significantly",
        "compiles cleanly without warnings",
        "runs deterministically offline in Rust",
        "avoids redundant network queries",
        "preserves strict memory safety",
    ]
    for cn in clean_nouns:
        for cp in clean_preds:
            items.append((f"{cn} {cp}.", {}))

    # Keep first 4 anchors strictly in train; split the rest deterministically.
    anchors = items[:4]
    tr_rest, ev = _split_deterministic(items[4:], 196, 60)
    train = anchors + tr_rest
    assert {s for s, _ in train}.isdisjoint({s for s, _ in ev})
    return train, ev


def build_confusable_splits() -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    """Return strictly disjoint `(180 train, 60 held_out)` confusable-word datasets."""
    items: list[tuple[str, int, str]] = [
        ("Caching has a large affect on latency.", 4, "effect"),
        ("Caching has a large effect on latency.", 4, "effect"),
    ]

    # 1. there (24)
    there_objs = [
        "module for parsing",
        "fast local cache",
        "strict clippy check",
        "frozen benchmark suite",
        "clean C header",
        "quarantine ledger",
        "deterministic test",
        "shared encoder",
        "pure state machine",
        "zero-dependency crate",
        "syntax analyzer",
        "offline runtime",
    ]
    for obj in there_objs:
        items.append((f"Their is a {obj}.", 0, "there"))
        items.append((f"There is a {obj}.", 0, "there"))

    # 2. their (24)
    their_subjs = [
        "code compiles cleanly",
        "tests pass on CI",
        "parser runs offline",
        "ledger isolates conflicts",
        "model stays deterministic",
        "cache warms quickly",
        "benchmark avoids leakage",
        "crate builds cleanly",
        "runtime prevents panics",
        "patch reduces latency",
        "header links cleanly",
        "weights load fast",
    ]
    for sub in their_subjs:
        items.append((f"There {sub}.", 0, "their"))
        items.append((f"Their {sub}.", 0, "their"))

    # 3. they're (20)
    theyre_preds = [
        "going to ship the release",
        "building a native Rust crate",
        "running the ablation suite",
        "testing the C ABI header",
        "auditing the quarantine ledger",
        "measuring p95 latency",
        "verifying numerical parity",
        "deploying the worker now",
        "training the shared encoder",
        "checking the frozen benchmark",
    ]
    for pred in theyre_preds:
        items.append((f"Their {pred}.", 0, "they're"))
        items.append((f"They're {pred}.", 0, "they're"))

    # 4. effect (22)
    effect_subjs = [
        "Caching",
        "Quarantine",
        "Gating",
        "Pruning",
        "Batching",
        "Indexing",
        "Inlining",
        "Locking",
        "Routing",
        "Scoring",
        "Compiling",
    ]
    for sub in effect_subjs:
        items.append((f"{sub} has a clear affect on speed.", 4, "effect"))
        items.append((f"{sub} has a clear effect on speed.", 4, "effect"))

    # 5. affect (22)
    affect_subjs = [
        "Latency",
        "Noise",
        "Poisoning",
        "Jitter",
        "Drift",
        "Contention",
        "Overflow",
        "Allocation",
        "Fragmentation",
        "Timeout",
        "Backpressure",
    ]
    for sub in affect_subjs:
        items.append((f"{sub} can effect model accuracy.", 2, "affect"))
        items.append((f"{sub} can affect model accuracy.", 2, "affect"))

    # 6. its (24)
    its_subjs = [
        "engine",
        "module",
        "crate",
        "parser",
        "ledger",
        "cache",
        "worker",
        "compiler",
        "runtime",
        "router",
        "scorer",
        "gate",
    ]
    for sub in its_subjs:
        items.append((f"The {sub} checks it's own state.", 3, "its"))
        items.append((f"The {sub} checks its own state.", 3, "its"))

    # 7. it's (22)
    its_c_preds = [
        "faster than the remote API",
        "ready for release now",
        "lower than before",
        "strictly deterministic offline",
        "clean enough to merge",
        "smaller than two megabytes",
        "safe against label flips",
        "portable across platforms",
        "verifiable with unit tests",
        "isolated from host I/O",
        "free of unsafe blocks",
    ]
    for pred in its_c_preds:
        items.append((f"Its {pred}.", 0, "it's"))
        items.append((f"It's {pred}.", 0, "it's"))

    # 8. than (22)
    than_pairs = [
        ("Rust", "Python"),
        ("Cache", "disk"),
        ("Local", "remote"),
        ("Pure", "stateful"),
        ("Static", "dynamic"),
        ("Native", "interpreted"),
        ("Fast", "slow"),
        ("Compact", "bloated"),
        ("Bounded", "unbounded"),
        ("Checked", "unchecked"),
        ("Compiled", "scripted"),
    ]
    for a, b in than_pairs:
        items.append((f"{a} is faster then {b} here.", 3, "than"))
        items.append((f"{a} is faster than {b} here.", 3, "than"))

    # 9. then (22)
    then_pairs = [
        ("Compile", "run the tests"),
        ("Train", "evaluate the model"),
        ("Build", "run clippy"),
        ("Parse", "check discourse"),
        ("Quarantine", "consolidate data"),
        ("Verify", "activate weights"),
        ("Freeze", "score candidates"),
        ("Format", "push the branch"),
        ("Export", "load safetensors"),
        ("Audit", "merge the patch"),
        ("Measure", "compare latency"),
    ]
    for a, b in then_pairs:
        items.append((f"{a} first than {b}.", 2, "then"))
        items.append((f"{a} first then {b}.", 2, "then"))

    # 10. lose (20)
    lose_objs = [
        "the encryption key",
        "any benchmark data",
        "the frozen baseline",
        "numerical parity",
        "memory safety",
        "the audit trail",
        "offline capability",
        "deterministic output",
        "the fallback model",
        "type safety",
    ]
    for obj in lose_objs:
        items.append((f"Do not loose {obj}.", 2, "lose"))
        items.append((f"Do not lose {obj}.", 2, "lose"))

    # 11. loose (20)
    loose_subjs = [
        "cable connection",
        "boundary check",
        "type contract",
        "module coupling",
        "schema guard",
        "lock constraint",
        "version pin",
        "cache policy",
        "error handling",
        "input filter",
    ]
    for sub in loose_subjs:
        items.append((f"The {sub} feels lose.", 4, "loose"))
        items.append((f"The {sub} feels loose.", 4, "loose"))

    anchors = items[:2]
    tr_rest, ev = _split_deterministic(items[2:], 178, 60)
    train = anchors + tr_rest
    assert {s for s, _, _ in train}.isdisjoint({s for s, _, _ in ev})
    return train, ev


def build_synonym_splits() -> tuple[
    list[tuple[str, int, str, str]], list[tuple[str, int, str, str]]
]:
    """Return strictly disjoint `(100 train, 30 held_out)` contextual synonym datasets."""
    items: list[tuple[str, int, str, str]] = [
        ("He runs fast during the race.", 2, "quickly with high speed", "abstaining from food"),
    ]

    sense_groups = [
        (
            "fast",
            "rapid and swift",
            "abstaining from food",
            [
                ("The fast {n} parses in milliseconds.", 1),
                ("We need a fast {n} for local editing.", 3),
            ],
        ),
        (
            "improve",
            "enhance and make better",
            "worsen or degrade",
            [
                ("We can improve {n} with caching.", 2),
                ("These changes improve {n} significantly.", 2),
            ],
        ),
        (
            "clear",
            "lucid and easy to understand",
            "remove objects from a table",
            [
                ("Write clear {n} for every crate.", 1),
                ("The report gives a clear {n} of metrics.", 4),
            ],
        ),
        (
            "reduce",
            "decrease and lower",
            "increase and expand",
            [
                ("Local models reduce {n} immediately.", 2),
                ("Strict gating can reduce {n} safely.", 3),
            ],
        ),
        (
            "solid",
            "dependable and sound",
            "liquid or gaseous state",
            [
                ("A solid {n} avoids runtime panics.", 1),
                ("They built a solid {n} in Rust.", 3),
            ],
        ),
        (
            "brief",
            "concise and short",
            "lengthy and verbose",
            [
                ("She drafted a brief {n} before release.", 3),
                ("Keep a brief {n} in the commit.", 2),
            ],
        ),
        (
            "light",
            "lightweight and minimal",
            "bright illumination from a lamp",
            [
                ("A light {n} fits easily in RAM.", 1),
                ("Prefer a light {n} without external deps.", 2),
            ],
        ),
        (
            "critical",
            "severe and urgent",
            "disapproving or fault-finding",
            [
                ("A critical {n} blocked the release.", 1),
                ("Fix the critical {n} before merging.", 2),
            ],
        ),
        (
            "strict",
            "rigorous and exact",
            "lenient and permissive",
            [
                ("Enforce a strict {n} on every PR.", 2),
                ("The compiler applies strict {n} checks.", 3),
            ],
        ),
        (
            "plain",
            "simple and unadorned",
            "flat open grassland",
            [
                ("Export plain {n} for easy inspection.", 1),
                ("Use plain {n} without hidden state.", 1),
            ],
        ),
        (
            "sharp",
            "steep and sudden",
            "having a cutting blade edge",
            [
                ("A sharp {n} in latency appeared.", 1),
                ("We saw a sharp {n} after caching.", 3),
            ],
        ),
        (
            "instant",
            "immediate and zero-delay",
            "slow and deferred",
            [
                ("Episodic memory gives instant {n} updates.", 3),
                ("Users expect instant {n} feedback.", 2),
            ],
        ),
        (
            "clean",
            "tidy and warning-free",
            "soiled or stained",
            [
                ("Keep a clean {n} across all crates.", 2),
                ("Every commit leaves a clean {n} build.", 4),
            ],
        ),
    ]
    nouns = ["engine", "parser", "latency", "documentation", "runtime"]
    for _word, pos_g, neg_g, frames in sense_groups:
        for noun in nouns:
            for tmpl, idx in frames:
                items.append((tmpl.format(n=noun), idx, pos_g, neg_g))

    anchors = items[:1]
    tr_rest, ev = _split_deterministic(items[1:], 99, 30)
    train = anchors + tr_rest
    assert {s for s, _, _, _ in train}.isdisjoint({s for s, _, _, _ in ev})
    return train, ev


def build_nli_splits() -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return strictly disjoint `(160 train, 50 held_out)` NLI / coherence datasets."""
    items: list[tuple[str, str, str]] = [
        ("Caching reduces latency.", "Caching does not reduce latency.", "contradiction"),
        ("Every test passed without errors.", "The test suite succeeded.", "entailment"),
    ]

    subjects = [
        "The parser",
        "The engine",
        "The compiler",
        "The runtime",
        "The ledger",
        "The cache",
        "The worker",
        "The router",
        "The scorer",
        "The module",
        "The crate",
        "The analyzer",
        "The gate",
        "The daemon",
    ]
    # Entailment pairs (70)
    entail_templates = [
        ("{s} runs offline in Rust.", "{s} requires no network calls."),
        ("{s} compiles without errors.", "Zero compilation errors occurred in {s}."),
        ("{s} isolates conflicting labels.", "Conflicting observations are quarantined by {s}."),
        ("{s} performs no disk I/O.", "{s} never writes to files directly."),
        ("{s} rolled back automatically.", "The previous safe model was restored by {s}."),
    ]
    for s in subjects:
        for a, b in entail_templates:
            items.append((a.format(s=s), b.format(s=s), "entailment"))

    # Contradiction pairs (70)
    contra_templates = [
        ("{s} is completely deterministic.", "{s} produces random outputs."),
        ("{s} reduces tail latency.", "{s} does not reduce tail latency."),
        ("{s} has zero dependencies.", "{s} requires twenty external packages."),
        ("{s} runs strictly locally.", "{s} requires a remote cloud API."),
        ("{s} passed every clippy check.", "{s} failed clippy with errors."),
    ]
    for s in subjects:
        for a, b in contra_templates:
            items.append((a.format(s=s), b.format(s=s), "contradiction"))

    # Neutral pairs (70)
    unrelated = [
        "Bicycles are painted blue.",
        "The weather is sunny today.",
        "Coffee tastes better hot.",
        "Trains arrive on schedule.",
        "Mountains are tall in winter.",
    ]
    for s in subjects:
        for u in unrelated:
            items.append((f"{s} processes text quickly.", u, "neutral"))

    anchors = items[:2]
    tr_rest, ev = _split_deterministic(items[2:], 158, 50)
    train = anchors + tr_rest
    assert {(a, b) for a, b, _ in train}.isdisjoint({(a, b) for a, b, _ in ev})
    return train, ev
