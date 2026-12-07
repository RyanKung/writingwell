//! Minimal CLI frontend for `writingwell-core`.

#![deny(missing_docs)]

use std::env;
use std::io::{self, Read};
use std::process::ExitCode;

use writingwell_core::Engine;
use writingwell_core::format::{serialize_analysis, serialize_score, serialize_synonyms};
use writingwell_core::model::OutputFormat;

fn read_stdin_or_arg(arg: Option<String>) -> io::Result<String> {
    if let Some(text) = arg {
        return Ok(text);
    }
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         writingwell analyze [--json|--sexp] [TEXT]\n  \
         writingwell score [--json|--sexp] [TEXT]\n  \
         writingwell synonyms [--json|--sexp] WORD [SENTENCE]\n  \
         writingwell prolog [TEXT]"
    );
}

fn run() -> Result<String, String> {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        return Err("missing command".to_owned());
    };

    let mut format = OutputFormat::Sexp;
    let mut positional = Vec::new();
    for arg in args {
        match arg.as_str() {
            "--json" => format = OutputFormat::Json,
            "--sexp" => format = OutputFormat::Sexp,
            _ => positional.push(arg),
        }
    }

    let engine = Engine::new();
    match cmd.as_str() {
        "analyze" => {
            let text = read_stdin_or_arg(positional.into_iter().next())
                .map_err(|e| format!("io error: {e}"))?;
            let report = engine.analyze(&text).map_err(|e| e.to_string())?;
            serialize_analysis(&report, format).map_err(|e| e.to_string())
        }
        "score" => {
            let text = read_stdin_or_arg(positional.into_iter().next())
                .map_err(|e| format!("io error: {e}"))?;
            let score = engine.score(&text).map_err(|e| e.to_string())?;
            serialize_score(&score, format).map_err(|e| e.to_string())
        }
        "synonyms" => {
            let mut iter = positional.into_iter();
            let Some(word) = iter.next() else {
                return Err("synonyms requires WORD".to_owned());
            };
            let sentence = iter.next().unwrap_or_default();
            let report = engine.synonyms(&word, &sentence, 6);
            serialize_synonyms(&report, format).map_err(|e| e.to_string())
        }
        "prolog" => {
            let text = read_stdin_or_arg(positional.into_iter().next())
                .map_err(|e| format!("io error: {e}"))?;
            Ok(engine.export_prolog(&text))
        }
        other => Err(format!("unknown command: {other}")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
