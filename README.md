# writingwell-core

Lightweight, zero-LLM English writing analyzer in pure Rust with C ABI FFI, a native GNU Emacs Dynamic Module, an embedded Prolog logic-gap engine, and a CLI.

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
