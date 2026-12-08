# writingwell

Zero-LLM English writing analyzer in pure Rust with embedded WordNet (63k lemmas), Harper grammar linting, an embedded [Scryer Prolog](https://codeberg.org/mthom/scryer-prolog) WAM logic-gap engine, a pure-Rust multi-task Transformer (`ml.rs`), bounded continual learning (`continual.rs`, powered by [`ZeroProphet/bclr`](https://github.com/ZeroProphet/bclr)), C ABI FFI, a native GNU Emacs Dynamic Module, and WebAssembly bindings.

## Architecture

```mermaid
flowchart LR
    Hosts["Hosts<br/>CLI · C FFI · Emacs · Wasm"] --> Engine["writingwell_core::Engine"]

    subgraph Core["Deterministic Core & Local Adaptation"]
        direction TB
        Sym["Symbolic Pipeline<br/>WordNet · Harper · Syntax · Discourse"]
        Prolog["Scryer Prolog WAM<br/>ISO Prolog Logic-Gap Rules"]
        ML["Multi-Task Transformer (ml.rs)<br/>GEC · Confusable · Synonym · NLI"]
        BCLR["BCLR (continual.rs)<br/>Quarantine · Episodic · Gate · Rollback"]
        Sym --> Prolog
        ML -. "NLI" .-> Prolog
        BCLR -. "FP filter / swap" .-> ML
    end

    Engine --> Sym & ML & BCLR
    Prolog --> Out["Scoring & Format<br/>CEFR · S-exp / JSON"]
    ML --> Out
```

## Capabilities

1. **Lexical analysis**: Curated English dictionary spellchecking (`harper-core`), embedded WordNet context-aware synonym and definition lookup, vocabulary diversity (TTR), advanced vocabulary ratio, and overused-word detection.
2. **Grammar checking**: Curated English grammar, agreement, punctuation, redundancy, and usage rules (`harper-core`).
3. **Syntax analysis**: Paragraph/sentence segmentation, POS tagging, shallow SVO proposition extraction with polarity, clause depth, passive voice ratio, and Flesch-Kincaid grade level.
4. **Paragraph & discourse analysis**: Explicit discourse connectors (`cause`, `effect`, `contrast`, `condition`, `example`, `addition`), sentence-initial anaphora tracking, and synonym/antonym cohesion links.
5. **Embedded Scryer Prolog logic-gap engine**: Converts extracted syntax and discourse facts into standard ISO Prolog (`sentence/3`, `prev_sentence/2`, `has_entity/2`, `claim/5`, `connector/3`, `anaphora/2`, `semantic_link/2`, `antonym_link/2`) and evaluates declarative rules on a thread-local [Scryer Prolog](https://codeberg.org/mthom/scryer-prolog) WAM (`library(lists)` preloaded) to infer:
   - `unsupported_conclusion`
   - `broken_contrast`
   - `dangling_reference`
   - `topic_drift`
   - `direct_contradiction`
   - `unanchored_example`
   Also supports exporting standalone `.pl` programs and loading custom ISO Prolog rules (including `findall/3`, `length/2`, and arithmetic comparisons).
6. **Multi-dimensional scoring**: Outputs 0 to 100 scores across `lexical`, `grammar`, `syntax`, `logic`, `overall`, and an estimated CEFR band (`A1` to `C2`).

## Workspace Crates

- [`crates/core`](crates/core/README.md) (`writingwell-core`): Pure Rust analysis library.
- [`crates/ffi`](crates/ffi/README.md) (`writingwell-ffi`): C ABI shared/static library (`libwritingwell.dylib` / `.so` / `.a`) with header [writingwell.h](crates/ffi/include/writingwell.h).
- [`crates/emacs`](crates/emacs/README.md) (`writingwell-emacs`): Native GNU Emacs 25+ Dynamic Module (`libwritingwell_native.dylib` / `.so`) providing `writingwell-native`.
- [`crates/wasm`](crates/wasm/README.md) (`writingwell-wasm`): WebAssembly (`wasm-bindgen`) library for browsers, Cloudflare Workers, and Node.js.
- [`crates/cli`](crates/cli/README.md) (`writingwell-cli`): CLI binary (`writingwell`).
- `paper/`: Technical report ([main.pdf](paper/main.pdf), [main.tex](paper/main.tex)).

## Build & Verify

```sh
make test         # cargo test across workspace
make clippy       # strict panic-free clippy checks
make build        # release build (C FFI + Emacs module + CLI)
make build-wasm   # build web + nodejs WASM packages via wasm-pack
make test-emacs   # smoke-test Emacs (module-load ...) directly
make test-wasm    # build and smoke-test WASM in Node.js
```

## Benchmarks

### 1. Proofreading vs. LLMs

Measured on the 18-sentence labeled proofreading suite from `lispm-writtingwell` (`bench/dataset.eld`: spelling/gibberish, grammar/agreement/article/duplication, mixed errors, and 6 clean negative controls) using the same deterministic S-expression schema (`temperature = 0` for all LLMs; determinism measured as byte-identical output across repeated runs on the first 5 sentences):

| Engine | p50 (ms) | p95 (ms) | Prec | Rec | F1 | FPR (clean) | Parse Err | Determ | Tokens (in / out) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `writingwell` (main) | **6.61** | **8.01** | **94.1%** | **100.0%** | **97.0%** | **0.0%** | 0 | **100%** | **0 / 0** |
| `gpt-6.1-sol` | 3181.26 | 4493.91 | 93.8% | 93.8% | 93.8% | 0.0% | 0 | 40% | 1765 / 836 |
| `anthropic/claude-sonnet-5.5` | 2013.63 | 3121.70 | 92.3% | 92.3% | 92.3% | 0.0% | 1 | 40% | 2751 / 1386 |
| `google/gemini-4-argon` | 3473.42 | 5136.25 | 94.1% | 100.0% | 97.0% | 0.0% | 0 | 40% | 2228 / 501 |
| `deepseek-3.2` | 2097.44 | 4491.35 | 71.4% | 93.8% | 81.1% | 33.3% | 0 | 40% | N/A |
| `grok-4.7` | 5367.08 | 11142.84 | 94.1% | 100.0% | 97.0% | 0.0% | 0 | 20% | 23528 / 10456 |

Notes:
- `writingwell` matches the highest F1 (97.0%) and 0.0% clean-sentence FPR on this suite while running 300x to 800x faster at p50 with 0 tokens and 100% byte-level determinism.
- `deepseek-3.2` did not report token usage fields on the tested gateway.

### 2. Long-Document Prolog Scaling (Scryer Prolog vs. Previous SLD Engine)

Pure Prolog inference latency (release build) across multi-paragraph documents from 10 to 400 sentences. Scryer Prolog's WAM indexing scales linearly in `O(n)` while the previous hand-written SLD engine degraded quadratically and hit its 20,000-step cap at 200 sentences:

| Sentences | Facts | Previous SLD Engine | Scryer Prolog WAM | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 105 | 32.60 ms | 4.60 ms | 7.1x |
| 50 | 1,040 | 2,454.88 ms | 27.92 ms | 87.9x |
| 100 | 2,179 | 10,354.71 ms | 55.87 ms | 185.3x |
| 200 | 4,687 | 20,117.03 ms (hit 20k step limit) | 107.07 ms | >188x |
| 400 | 9,409 | 36,030.43 ms (hit 20k step limit) | 210.43 ms | >171x |
