# writingwell-core

Lightweight, zero-LLM English writing analyzer in pure Rust with C ABI FFI, a native GNU Emacs Dynamic Module, WebAssembly bindings, an embedded Prolog logic-gap engine, a pure-Rust multi-task Transformer (`ml.rs`), and bounded continual learning (`continual.rs`, powered by [`ZeroProphet/bclr`](https://github.com/ZeroProphet/bclr)).

## Architecture

```mermaid
flowchart TD
    subgraph Hosts["Thin Host Bindings"]
        EMACS["writingwell-emacs<br/>GNU Emacs Dynamic Module"]
        CLI["writingwell-cli<br/>CLI Binary"]
        FFI["writingwell-ffi<br/>C ABI (.dylib / .so / .a)"]
        WASM["writingwell-wasm<br/>WebAssembly (Browser / Workers / Node)"]
    end

    Hosts --> ENGINE["writingwell-core::Engine"]

    subgraph Symbolic["Deterministic Symbolic Pipeline"]
        LEX["lexical.rs & thesaurus.rs<br/>Harper FST Dictionary & Synonyms"]
        GRAM["grammar.rs<br/>Grammar, Agreement & Span Merge"]
        SYN["syntax.rs & discourse.rs<br/>SVO Propositions, Anaphora & Cohesion"]
        PROLOG["prolog.rs<br/>Embedded Prolog Logic-Gap Engine"]
        LEX --> GRAM --> SYN --> PROLOG
    end

    subgraph Neural["Pure-Rust Multi-Task Neural Layer (ml.rs)"]
        ENC["Shared Pre-Norm Transformer<br/>safetensors F32, zero ML deps"]
        H1["GEC Edit Tagger"]
        H2["Confusable Disambiguator"]
        H3["Contextual Synonym Reranker"]
        H4["Sentence-Pair NLI"]
        ENC --> H1 & H2 & H3 & H4
    end

    subgraph BCLR["Bounded Continual Learning (continual.rs -> ZeroProphet/bclr)"]
        SAN["WritingWellSanitizer & FrozenWritingBenchmark"]
        LEDGER["QuarantineLedger<br/>Join-Semilattice (Consistent | Conflicted)"]
        EPISODIC["Fast Path: EpisodicStore<br/>Instant Override & FP Suppression"]
        SLOW["Slow Path: Idle Fresh-Weight Retrain<br/>Frozen Gate & Circuit-Breaker Rollback"]
        SAN --> LEDGER --> EPISODIC
        LEDGER --> SLOW
    end

    ENGINE --> Symbolic
    ENGINE --> Neural
    ENGINE --> BCLR
    EPISODIC -. "instant FP filter & overrides" .-> ENGINE
    H2 -. "confusable issues" .-> ENGINE
    H3 -. "synonym reranking" .-> ENGINE
    H4 -. "semantic contradictions" .-> PROLOG
    SLOW -. "verified safetensors swap" .-> ENC

    ENGINE --> OUT["scoring.rs & format.rs<br/>Multi-Dimensional Score · S-exp / JSON"]
```

## Capabilities

1. **Lexical analysis**: Curated English dictionary spellchecking (`harper-core`), context-aware synonym and definition lookup, vocabulary diversity (TTR), advanced vocabulary ratio, and overused-word detection.
2. **Grammar checking**: Curated English grammar, agreement, punctuation, redundancy, and usage rules (`harper-core`).
3. **Syntax analysis**: Paragraph/sentence segmentation, POS tagging, shallow SVO proposition extraction with polarity, clause depth, passive voice ratio, and Flesch-Kincaid grade level.
4. **Paragraph & discourse analysis**: Explicit discourse connectors (`cause`, `effect`, `contrast`, `condition`, `example`, `addition`), sentence-initial anaphora tracking, and synonym/antonym cohesion links.
5. **Embedded Prolog logic-gap engine**: Converts extracted syntax and discourse facts into standard Prolog (`sentence/3`, `prev_sentence/2`, `has_entity/2`, `claim/5`, `connector/3`, `anaphora/2`, `semantic_link/2`, `antonym_link/2`) and runs SLD-resolution Horn-clause rules to infer:
   - `unsupported_conclusion`
   - `broken_contrast`
   - `dangling_reference`
   - `topic_drift`
   - `direct_contradiction`
   - `unanchored_example`
   Also supports exporting standalone `.pl` programs and loading custom rules.
6. **Multi-dimensional scoring**: Outputs 0 to 100 scores across `lexical`, `grammar`, `syntax`, `logic`, `overall`, and an estimated CEFR band (`A1` to `C2`).

## Workspace Crates

- `crates/writingwell-core`: Pure Rust library.
- `crates/writingwell-ffi`: C ABI shared/static library (`libwritingwell.dylib` / `.so` / `.a`) with header [writingwell.h](crates/writingwell-ffi/include/writingwell.h).
- `crates/writingwell-emacs`: Native GNU Emacs 25+ Dynamic Module (`libwritingwell_native.dylib` / `.so`) providing `writingwell-native`.
- `crates/writingwell-wasm`: WebAssembly (`wasm-bindgen`) library for browsers, Cloudflare Workers, and Node.js.
- `crates/writingwell-cli`: CLI binary (`writingwell`).
- `paper/`: Technical paper ([main.pdf](paper/main.pdf), [main.tex](paper/main.tex)).

## Build & Verify

```sh
make test         # cargo test across workspace
make clippy       # strict panic-free clippy checks
make build        # release build (C FFI + Emacs module + CLI)
make build-wasm   # build web + nodejs WASM packages via wasm-pack
make test-emacs   # smoke-test Emacs (module-load ...) directly
make test-wasm    # build and smoke-test WASM in Node.js
```

## WebAssembly Usage

```js
import init, { analyze, score, synonyms, exportProlog, WritingWellEngine } from "./pkg-web/writingwell_wasm.js";

await init();
const sexp = analyze("The systm reduces latency. Therefore, bicycles are blue.", "sexp");
const json = JSON.parse(analyze("Caching reduces latency significantly.", "json"));
const syn  = JSON.parse(synonyms("improve", "We can improve latency.", 5, "json"));
const pl   = exportProlog("Caching reduces latency. Caching does not reduce latency.");
```

## Emacs Usage

```elisp
(module-load "/path/to/writingwell-core/target/release/libwritingwell_native.dylib")
(writingwell-native-analyze "The systm reduces latency. Therefore, bicycles are blue.")
(writingwell-native-synonyms "improve" "We can improve latency with caching.")
(writingwell-native-score "Caching reduces latency significantly.")
(writingwell-native-export-prolog "Caching reduces latency. Caching does not reduce latency.")
```

## Benchmark (vs. LLMs)

Measured on the 18-sentence labeled proofreading suite from `lispm-writtingwell` (`bench/dataset.eld`: spelling/gibberish, grammar/agreement/article/duplication, mixed errors, and 6 clean negative controls) using the same deterministic S-expression schema (`temperature = 0` for all LLMs; determinism measured as byte-identical output across repeated runs on the first 5 sentences):

| Engine | p50 (ms) | p95 (ms) | Prec | Rec | F1 | FPR (clean) | Parse Err | Determ | Tokens (in / out) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `writingwell-core` (main) | **6.61** | **8.01** | **94.1%** | **100.0%** | **97.0%** | **0.0%** | 0 | **100%** | **0 / 0** |
| `gpt-6.1-sol` | 3181.26 | 4493.91 | 93.8% | 93.8% | 93.8% | 0.0% | 0 | 40% | 1765 / 836 |
| `anthropic/claude-sonnet-5.5` | 2013.63 | 3121.70 | 92.3% | 92.3% | 92.3% | 0.0% | 1 | 40% | 2751 / 1386 |
| `google/gemini-4-argon` | 3473.42 | 5136.25 | 94.1% | 100.0% | 97.0% | 0.0% | 0 | 40% | 2228 / 501 |
| `deepseek-3.2` | 2097.44 | 4491.35 | 71.4% | 93.8% | 81.1% | 33.3% | 0 | 40% | N/A |
| `grok-4.7` | 5367.08 | 11142.84 | 94.1% | 100.0% | 97.0% | 0.0% | 0 | 20% | 23528 / 10456 |

Notes:
- `writingwell-core` matches the highest F1 (97.0%) and 0.0% clean-sentence FPR on this suite while running 300x to 800x faster at p50 with 0 tokens and 100% byte-level determinism.
- `deepseek-3.2` did not report token usage fields on the tested gateway.
