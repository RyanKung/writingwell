# writingwell-emacs

Native GNU Emacs 25+ dynamic module (`libwritingwell_native.dylib` / `.so`) providing the `writingwell-native` feature with zero external runtime dependencies.

## Build

```sh
cargo build --release -p writingwell-emacs
```

The compiled module is at `target/release/libwritingwell_native.dylib` (macOS) or `target/release/libwritingwell_native.so` (Linux).

## Emacs Usage

Load the dynamic module in Emacs (built with `--with-modules`):

```elisp
(module-load "/path/to/writingwell/target/release/libwritingwell_native.dylib")
(require 'writingwell-native)

;; Full analysis as an Emacs Lisp S-expression string (or pass "json")
(read (writingwell-native-analyze
       "The systm reduces latency. Therefore, bicycles are blue."
       "sexp"))

;; Score and CEFR estimate
(read (writingwell-native-score "Caching reduces latency." "sexp"))

;; Context-aware synonyms: (word &optional sentence limit format)
(read (writingwell-native-synonyms "improve" "We improve latency." 5 "sexp"))

;; Export standalone ISO Prolog program
(writingwell-native-export-prolog "Caching reduces latency.")
```

## Exported Functions

- `(writingwell-native-analyze TEXT &optional FORMAT)`
- `(writingwell-native-score TEXT &optional FORMAT)`
- `(writingwell-native-synonyms WORD &optional SENTENCE LIMIT FORMAT)`
- `(writingwell-native-export-prolog TEXT)`
