"""Multi-task dataset definitions and deterministic tokenizer for WritingWellMT.

Supports all 4 tasks sharing one encoder backbone:
1. GEC token edit tagging (GECToR-style non-autoregressive tags)
2. Confusable word contextual disambiguation
3. Contextual synonym reranking (contrastive cosine similarity)
4. Sentence-pair NLI / coherence classification (feeds Prolog facts)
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
    def build(cls, texts: list[str], max_size: int = 4096) -> "Vocab":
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


def build_gec_examples() -> list[tuple[str, dict[int, str]]]:
    """Return (sentence, {word_index: GEC_TAG}) bootstrap examples."""
    return [
        ("He go to school every morning.", {1: "FIX_3SG_VERB"}),
        ("She have a new compiler.", {1: "FIX_3SG_VERB"}),
        ("Each of the modules have its own test.", {4: "FIX_3SG_VERB"}),
        ("One of the servers are offline.", {4: "FIX_3SG_VERB"}),
        ("She ate a apple before lunch.", {2: "REPLACE_ARTICLE_AN"}),
        ("We built a engine in Rust.", {2: "REPLACE_ARTICLE_AN"}),
        ("He wrote an book about compilers.", {2: "REPLACE_ARTICLE_A"}),
        ("They saw an dog outside.", {2: "REPLACE_ARTICLE_A"}),
        ("The the parser rejected the input.", {1: "DELETE_DUP"}),
        ("We checked the the logs twice.", {3: "DELETE_DUP"}),
        ("They was waiting for the build.", {1: "FIX_PAST_BE"}),
        ("We was running the benchmark.", {1: "FIX_PAST_BE"}),
        ("The systm reduces latency.", {1: "FIX_SPELLING"}),
        ("We will recieve the report tomorrow.", {2: "FIX_SPELLING"}),
        ("Caching reduces tail latency significantly.", {}),
        ("Every layer compiles cleanly without warnings.", {}),
        ("The parser converts S-expressions into structs.", {}),
        ("Pure functions stay isolated from side effects.", {}),
    ]


def build_confusable_examples() -> list[tuple[str, int, str]]:
    """Return (sentence, target_word_index, correct_confusable_class)."""
    return [
        ("Their is a module for parsing.", 0, "there"),
        ("There is a module for parsing.", 0, "there"),
        ("There code compiles cleanly.", 0, "their"),
        ("Their code compiles cleanly.", 0, "their"),
        ("Their going to ship the release.", 0, "they're"),
        ("They're going to ship the release.", 0, "they're"),
        ("Caching has a large affect on latency.", 4, "effect"),
        ("Caching has a large effect on latency.", 4, "effect"),
        ("Latency can effect user experience.", 2, "affect"),
        ("Latency can affect user experience.", 2, "affect"),
        ("The engine checks it's own cache.", 3, "its"),
        ("The engine checks its own cache.", 3, "its"),
        ("Its faster than the remote API.", 0, "it's"),
        ("It's faster than the remote API.", 0, "it's"),
        ("Rust is faster then Python here.", 3, "than"),
        ("Rust is faster than Python here.", 3, "than"),
        ("Compile first than run the tests.", 2, "then"),
        ("Compile first then run the tests.", 2, "then"),
        ("Do not loose the encryption key.", 2, "lose"),
        ("Do not lose the encryption key.", 2, "lose"),
        ("The cable connection feels lose.", 4, "loose"),
        ("The cable connection feels loose.", 4, "loose"),
    ]


def build_synonym_examples() -> list[tuple[str, int, str, str]]:
    """Return (context_sentence, target_word_idx, positive_gloss, negative_gloss)."""
    return [
        ("He runs fast during the race.", 2, "quickly with high speed", "abstaining from food"),
        ("The fast engine parses in milliseconds.", 1, "rapid and swift", "firmly fastened in place"),
        ("We can improve latency with caching.", 2, "enhance and make better", "worsen or degrade"),
        ("Write clear and concise documentation.", 1, "lucid and easy to understand", "remove objects from a table"),
        ("This change causes a significant speedup.", 4, "substantial and major", "trivial and minor"),
        ("Caching reduces memory pressure.", 1, "decreases and lowers", "increases and expands"),
        ("The solid design avoids runtime panics.", 1, "dependable and sound", "liquid or gaseous state"),
        ("She drafted a brief summary.", 3, "concise and short", "lengthy and verbose"),
    ]


def build_nli_examples() -> list[tuple[str, str, str]]:
    """Return (premise, hypothesis, NLI_LABEL) examples for Prolog fact injection."""
    return [
        ("Caching reduces tail latency.", "Latency decreases when caching is enabled.", "entailment"),
        ("Every test passed without errors.", "The test suite succeeded.", "entailment"),
        ("The parser runs offline in Rust.", "The parser requires no network calls.", "entailment"),
        ("All modules compile cleanly.", "Zero compilation errors occurred.", "entailment"),
        ("Caching reduces latency.", "Caching does not reduce latency.", "contradiction"),
        ("The engine is completely deterministic.", "The engine produces random outputs.", "contradiction"),
        ("All tests passed.", "Several tests failed.", "contradiction"),
        ("The server is online.", "The server is offline.", "contradiction"),
        ("The system reduces latency.", "Bicycles are blue.", "neutral"),
        ("We compiled the Emacs module.", "The weather is sunny today.", "neutral"),
        ("Rust checks memory safety.", "Coffee tastes better hot.", "neutral"),
        ("The parser reads S-expressions.", "Trains arrive on schedule.", "neutral"),
    ]
