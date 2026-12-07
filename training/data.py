"""Multi-task dataset definitions, frozen held-out splits, and deterministic tokenizer.

Supports all 4 tasks sharing one encoder backbone:
1. GEC token edit tagging (GECToR-style non-autoregressive tags)
2. Confusable word contextual disambiguation
3. Contextual synonym reranking (contrastive cosine similarity)
4. Sentence-pair NLI / coherence classification (feeds Prolog facts)

Every task provides strictly disjoint `(train, held_out)` splits so the frozen
held-out evaluation gate never leaks into training or BCLR continual adaptation.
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
    def build(cls, texts: list[str], max_size: int = 8192) -> "Vocab":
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


def build_gec_splits() -> tuple[list[tuple[str, dict[int, str]]], list[tuple[str, dict[int, str]]]]:
    """Return disjoint `(train, held_out)` GEC token tagging datasets."""
    train: list[tuple[str, dict[int, str]]] = [
        # 3sg agreement (simple + distributive quantifiers)
        ("He go to school every morning.", {1: "FIX_3SG_VERB"}),
        ("She have a new compiler.", {1: "FIX_3SG_VERB"}),
        ("It run in under ten milliseconds.", {1: "FIX_3SG_VERB"}),
        ("The parser reject invalid tokens.", {2: "FIX_3SG_VERB"}),
        ("The engine check grammar offline.", {2: "FIX_3SG_VERB"}),
        ("Each of the modules have its own test.", {4: "FIX_3SG_VERB"}),
        ("One of the servers are offline.", {4: "FIX_3SG_VERB"}),
        ("Each of the workers process one queue.", {4: "FIX_3SG_VERB"}),
        ("Every node in the cluster store a replica.", {6: "FIX_3SG_VERB"}),
        ("One of the layers produce normalized logits.", {4: "FIX_3SG_VERB"}),
        # Article a -> an
        ("She ate a apple before lunch.", {2: "REPLACE_ARTICLE_AN"}),
        ("We built a engine in Rust.", {2: "REPLACE_ARTICLE_AN"}),
        ("They found a error in the parser.", {2: "REPLACE_ARTICLE_AN"}),
        ("He wrote a index for the ledger.", {2: "REPLACE_ARTICLE_AN"}),
        ("The module emits a alert on failure.", {3: "REPLACE_ARTICLE_AN"}),
        ("We need a isolated benchmark suite.", {2: "REPLACE_ARTICLE_AN"}),
        # Article an -> a
        ("He wrote an book about compilers.", {2: "REPLACE_ARTICLE_A"}),
        ("They saw an dog outside.", {2: "REPLACE_ARTICLE_A"}),
        ("We shipped an fast native module.", {2: "REPLACE_ARTICLE_A"}),
        ("She designed an clean protocol.", {2: "REPLACE_ARTICLE_A"}),
        ("The system runs an local model.", {3: "REPLACE_ARTICLE_A"}),
        ("They opened an pull request yesterday.", {2: "REPLACE_ARTICLE_A"}),
        # Duplicate adjacent words
        ("The the parser rejected the input.", {1: "DELETE_DUP"}),
        ("We checked the the logs twice.", {3: "DELETE_DUP"}),
        ("The cache is is warm now.", {3: "DELETE_DUP"}),
        ("She sent a a clear report.", {3: "DELETE_DUP"}),
        ("They ran to to the terminal.", {3: "DELETE_DUP"}),
        # Past tense 'be' agreement
        ("They was waiting for the build.", {1: "FIX_PAST_BE"}),
        ("We was running the benchmark.", {1: "FIX_PAST_BE"}),
        ("You was right about the latency.", {1: "FIX_PAST_BE"}),
        ("The tests was passing yesterday.", {2: "FIX_PAST_BE"}),
        ("Those modules was compiled cleanly.", {2: "FIX_PAST_BE"}),
        # Common misspellings
        ("The systm reduces latency.", {1: "FIX_SPELLING"}),
        ("We will recieve the report tomorrow.", {2: "FIX_SPELLING"}),
        ("The algorithim converges in milliseconds.", {1: "FIX_SPELLING"}),
        ("This behavoir causes a regression.", {1: "FIX_SPELLING"}),
        ("Please check the documntation carefully.", {3: "FIX_SPELLING"}),
        ("The compilr emits zero warnings.", {1: "FIX_SPELLING"}),
        # Clean negative sentences (0% FPR anchors)
        ("Caching reduces tail latency significantly.", {}),
        ("Every layer compiles cleanly without warnings.", {}),
        ("The parser converts S-expressions into structs.", {}),
        ("Pure functions stay isolated from side effects.", {}),
        ("Each of the modules has its own test.", {}),
        ("One of the servers is offline.", {}),
        ("We built an engine in Rust.", {}),
        ("He wrote a book about compilers.", {}),
        ("They were waiting for the build.", {}),
        ("We were running the benchmark.", {}),
        ("The system reduces latency.", {}),
        ("We will receive the report tomorrow.", {}),
    ]

    held_out: list[tuple[str, dict[int, str]]] = [
        ("He have a fast parser.", {1: "FIX_3SG_VERB"}),
        ("One of the modules are broken.", {4: "FIX_3SG_VERB"}),
        ("We saw a engine in the log.", {2: "REPLACE_ARTICLE_AN"}),
        ("She wrote an fast parser.", {2: "REPLACE_ARTICLE_A"}),
        ("We checked the the cache twice.", {3: "DELETE_DUP"}),
        ("They was running the parser.", {1: "FIX_PAST_BE"}),
        ("The systm compiles cleanly.", {1: "FIX_SPELLING"}),
        ("The engine compiles cleanly without warnings.", {}),
        ("Each of the workers has its own queue.", {}),
        ("We built an isolated benchmark suite.", {}),
    ]
    return train, held_out


def build_confusable_splits() -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    """Return disjoint `(train, held_out)` confusable-word disambiguation datasets."""
    train: list[tuple[str, int, str]] = [
        ("Their is a module for parsing.", 0, "there"),
        ("There is a module for parsing.", 0, "there"),
        ("Their are three benchmarks in the suite.", 0, "there"),
        ("There are three benchmarks in the suite.", 0, "there"),
        ("There code compiles cleanly.", 0, "their"),
        ("Their code compiles cleanly.", 0, "their"),
        ("There tests pass on every commit.", 0, "their"),
        ("Their tests pass on every commit.", 0, "their"),
        ("Their going to ship the release.", 0, "they're"),
        ("They're going to ship the release.", 0, "they're"),
        ("There building a native Rust crate.", 0, "they're"),
        ("They're building a native Rust crate.", 0, "they're"),
        ("Caching has a large affect on latency.", 4, "effect"),
        ("Caching has a large effect on latency.", 4, "effect"),
        ("The side affect breaks determinism.", 2, "effect"),
        ("The side effect breaks determinism.", 2, "effect"),
        ("Latency can effect user experience.", 2, "affect"),
        ("Latency can affect user experience.", 2, "affect"),
        ("Bad data will effect the model.", 3, "affect"),
        ("Bad data will affect the model.", 3, "affect"),
        ("The engine checks it's own cache.", 3, "its"),
        ("The engine checks its own cache.", 3, "its"),
        ("Each module keeps it's own ledger.", 3, "its"),
        ("Each module keeps its own ledger.", 3, "its"),
        ("Its faster than the remote API.", 0, "it's"),
        ("It's faster than the remote API.", 0, "it's"),
        ("Its ready for release now.", 0, "it's"),
        ("It's ready for release now.", 0, "it's"),
        ("Rust is faster then Python here.", 3, "than"),
        ("Rust is faster than Python here.", 3, "than"),
        ("Latency is lower then before.", 3, "than"),
        ("Latency is lower than before.", 3, "than"),
        ("Compile first than run the tests.", 2, "then"),
        ("Compile first then run the tests.", 2, "then"),
        ("Train the model than evaluate it.", 3, "then"),
        ("Train the model then evaluate it.", 3, "then"),
        ("Do not loose the encryption key.", 2, "lose"),
        ("Do not lose the encryption key.", 2, "lose"),
        ("We cannot loose any benchmark data.", 2, "lose"),
        ("We cannot lose any benchmark data.", 2, "lose"),
        ("The cable connection feels lose.", 4, "loose"),
        ("The cable connection feels loose.", 4, "loose"),
        ("Avoid lose coupling without clear types.", 1, "loose"),
        ("Avoid loose coupling without clear types.", 1, "loose"),
    ]

    held_out: list[tuple[str, int, str]] = [
        ("Their is a fast cache.", 0, "there"),
        ("There model compiles cleanly.", 0, "their"),
        ("Their shipping the release now.", 0, "they're"),
        ("The change has a clear affect on speed.", 5, "effect"),
        ("Noise can effect model accuracy.", 2, "affect"),
        ("The crate owns it's own state.", 3, "its"),
        ("Its lower than before.", 0, "it's"),
        ("The cache is faster then disk.", 4, "than"),
        ("Build the crate than run clippy.", 3, "then"),
        ("Do not loose the ledger.", 2, "lose"),
    ]
    return train, held_out


def build_synonym_splits() -> tuple[
    list[tuple[str, int, str, str]], list[tuple[str, int, str, str]]
]:
    """Return disjoint `(train, held_out)` contextual synonym reranking datasets."""
    train: list[tuple[str, int, str, str]] = [
        ("He runs fast during the race.", 2, "quickly with high speed", "abstaining from food"),
        ("The fast engine parses in milliseconds.", 1, "rapid and swift", "firmly fastened in place"),
        ("We can improve latency with caching.", 2, "enhance and make better", "worsen or degrade"),
        ("Write clear and concise documentation.", 1, "lucid and easy to understand", "remove objects from a table"),
        ("This change causes a significant speedup.", 4, "substantial and major", "trivial and minor"),
        ("Caching reduces memory pressure.", 1, "decreases and lowers", "increases and expands"),
        ("The solid design avoids runtime panics.", 1, "dependable and sound", "liquid or gaseous state"),
        ("She drafted a brief summary.", 3, "concise and short", "lengthy and verbose"),
        ("A light runtime fits in memory.", 1, "lightweight and minimal", "bright illumination from a lamp"),
        ("The critical bug broke production.", 1, "severe and urgent", "disapproving or fault-finding"),
        ("The sharp drop in latency helped.", 1, "steep and sudden", "having a cutting blade edge"),
        ("The plain text format is readable.", 1, "simple and unadorned", "flat open grassland"),
        ("The parser checks a strict grammar.", 4, "rigorous and exact", "lenient and permissive"),
        ("The cache provides instant recall.", 3, "immediate and zero-delay", "slow and deferred"),
    ]

    held_out: list[tuple[str, int, str, str]] = [
        ("The fast parser runs offline.", 1, "rapid and swift", "abstaining from food"),
        ("Caching reduces tail latency.", 1, "decreases and lowers", "increases and expands"),
        ("Write clear tests for every module.", 1, "lucid and easy to understand", "remove objects from a table"),
        ("She wrote a brief design note.", 3, "concise and short", "lengthy and verbose"),
    ]
    return train, held_out


def build_nli_splits() -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return disjoint `(train, held_out)` NLI / coherence datasets for Prolog fact injection."""
    train: list[tuple[str, str, str]] = [
        # Entailment
        ("Caching reduces tail latency.", "Latency decreases when caching is enabled.", "entailment"),
        ("Every test passed without errors.", "The test suite succeeded.", "entailment"),
        ("The parser runs offline in Rust.", "The parser requires no network calls.", "entailment"),
        ("All modules compile cleanly.", "Zero compilation errors occurred.", "entailment"),
        ("The ledger isolates conflicting labels.", "Conflicting observations are quarantined.", "entailment"),
        ("The benchmark set is immutable.", "Training never mutates the benchmark.", "entailment"),
        ("Pure functions perform no I/O.", "Pure functions do not touch disk.", "entailment"),
        ("The circuit breaker rolled back.", "The previous model was restored.", "entailment"),
        # Contradiction
        ("Caching reduces latency.", "Caching does not reduce latency.", "contradiction"),
        ("The engine is completely deterministic.", "The engine produces random outputs.", "contradiction"),
        ("All tests passed.", "Several tests failed.", "contradiction"),
        ("The server is online.", "The server is offline.", "contradiction"),
        ("The crate has zero dependencies.", "The crate requires twenty external packages.", "contradiction"),
        ("The model runs locally.", "The model requires a remote API.", "contradiction"),
        ("Every check passed cleanly.", "The clippy check failed with errors.", "contradiction"),
        ("The ledger rejected the leakage.", "The leaked example entered training.", "contradiction"),
        # Neutral
        ("The system reduces latency.", "Bicycles are blue.", "neutral"),
        ("We compiled the Emacs module.", "The weather is sunny today.", "neutral"),
        ("Rust checks memory safety.", "Coffee tastes better hot.", "neutral"),
        ("The parser reads S-expressions.", "Trains arrive on schedule.", "neutral"),
        ("The ledger merges labels monotonically.", "Mountains are tall in winter.", "neutral"),
        ("The benchmark finished in seconds.", "The library closes at nine.", "neutral"),
        ("We exported the safetensors file.", "Apples grow in orchards.", "neutral"),
        ("The circuit breaker monitors errors.", "Oceans cover most of Earth.", "neutral"),
    ]

    held_out: list[tuple[str, str, str]] = [
        ("Every module compiles without errors.", "Zero compilation errors occurred.", "entailment"),
        ("The engine runs offline.", "The engine requires no network calls.", "entailment"),
        ("The parser is deterministic.", "The parser produces random outputs.", "contradiction"),
        ("All checks passed.", "Several checks failed.", "contradiction"),
        ("The ledger isolates conflicts.", "Bicycles are blue.", "neutral"),
        ("Caching reduces latency.", "Coffee tastes better hot.", "neutral"),
    ]
    return train, held_out
