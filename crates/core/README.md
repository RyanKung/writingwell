# writingwell-core

Pure-Rust zero-LLM English writing analysis library combining embedded WordNet (63k lemmas), Harper grammar linting, shallow syntax and discourse analysis, embedded Scryer Prolog logic-gap verification, optional local multi-task neural inference (`ml` + `bclr`), and deterministic scoring.

## Usage

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
writingwell-core = { git = "https://github.com/RyanKung/writingwell" }
```

Basic analysis, scoring, synonyms, and Prolog export:

```rust
use writingwell_core::Engine;
use writingwell_core::format::serialize_analysis;
use writingwell_core::model::OutputFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::new();

    let report = engine.analyze(
        "The systm reduces latency. Therefore, bicycles are blue."
    )?;
    println!("overall score: {:.1} ({:?})", report.score.overall, report.score.cefr);
    println!("issues: {}, logic gaps: {}", report.issues.len(), report.logic_gaps.len());

    let json = serialize_analysis(&report, OutputFormat::Json)?;
    println!("{json}");

    let syns = engine.synonyms("improve", "We can improve latency with caching.", 5);
    println!("synonyms: {}", syns.items.len());

    let prolog_src = engine.export_prolog("Caching reduces latency.");
    println!("{prolog_src}");
    Ok(())
}
```

### Custom ISO Prolog Rules

`Engine::with_extra_prolog_rules` appends standard ISO Prolog rules evaluated by the embedded Scryer Prolog WAM (`library(lists)` is preloaded). Use double-quoted strings for `logic_gap/3` descriptions:

```rust
use writingwell_core::Engine;

let rules = r#"
logic_gap(S, repeated_claim, "Paragraph repeats the same subject-verb claim at least 3 times") :-
    sentence(S, Para, pos1),
    claim(S, Subj, Verb, _, _),
    findall(Sx, (sentence(Sx, Para, _), claim(Sx, Subj, Verb, _, _)), Matches),
    length(Matches, Count),
    Count >= 3.
"#;

let engine = Engine::new().with_extra_prolog_rules(rules.to_owned());
```

## Testing & Evaluation

```sh
cargo test -p writingwell-core
cargo run --release -p writingwell-core --example eval_accuracy
```
