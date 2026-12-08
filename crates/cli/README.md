# writingwell-cli

Command-line frontend (`writingwell`) for `writingwell-core`.

## Build

```sh
cargo build --release -p writingwell-cli
# binary: target/release/writingwell
```

## Usage

```text
writingwell analyze [--json|--sexp] [TEXT]
writingwell score [--json|--sexp] [TEXT]
writingwell synonyms [--json|--sexp] WORD [SENTENCE]
writingwell prolog [TEXT]
```

Output defaults to `--sexp`. If `TEXT` is omitted, `analyze`, `score`, and `prolog` read UTF-8 text from `stdin`.

### Examples

```sh
# Full analysis in JSON
./target/release/writingwell analyze --json "The systm reduces latency. Therefore, bicycles are blue."

# Pipe a document from stdin
cat draft.txt | ./target/release/writingwell score --json

# Context-aware synonyms
./target/release/writingwell synonyms --json improve "We improve latency with caching."

# Export extracted Prolog facts and logic-gap rules
./target/release/writingwell prolog "Caching reduces latency. Caching does not reduce latency."
```
