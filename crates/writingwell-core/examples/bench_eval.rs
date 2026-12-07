//! Fast in-process product-grade benchmark runner for `writingwell-core`.
//!
//! Reads a JSONL suite (`models/bench-product-v1/suite.jsonl`) containing:
//! - `gec`: error vs. clean sentence detection
//! - `logic`: 6-class Prolog logic-gap detection + clean/hard-negative FPR
//! - `cefr`: A1-C2 CEFR rank correlation, exact accuracy, and +/-1 band accuracy

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use serde::Deserialize;
use writingwell_core::Engine;
use writingwell_core::error::WritingWellError;
use writingwell_core::model::{CefrLevel, LogicGapKind};

#[derive(Deserialize)]
struct BenchRecord {
    suite: String,
    text: String,
    label: String,
}

fn cefr_to_rank(s: &str) -> Option<i32> {
    match s {
        "A1" => Some(1),
        "A2" => Some(2),
        "B1" => Some(3),
        "B2" => Some(4),
        "C1" => Some(5),
        "C2" => Some(6),
        _ => None,
    }
}

fn pred_cefr_to_rank(lvl: CefrLevel) -> i32 {
    match lvl {
        CefrLevel::A1 => 1,
        CefrLevel::A2 => 2,
        CefrLevel::B1 => 3,
        CefrLevel::B2 => 4,
        CefrLevel::C1 => 5,
        CefrLevel::C2 => 6,
    }
}

fn logic_kind_name(kind: LogicGapKind) -> &'static str {
    match kind {
        LogicGapKind::UnsupportedConclusion => "unsupported_conclusion",
        LogicGapKind::BrokenContrast => "broken_contrast",
        LogicGapKind::DanglingReference => "dangling_reference",
        LogicGapKind::TopicDrift => "topic_drift",
        LogicGapKind::DirectContradiction => "direct_contradiction",
        LogicGapKind::UnanchoredExample => "unanchored_example",
        LogicGapKind::Custom => "custom",
    }
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let a = x - mx;
        let b = y - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    let denom = (dx * dy).sqrt();
    if denom > 0.0 { num / denom } else { 0.0 }
}

fn main() -> Result<(), WritingWellError> {
    let path = std::env::args().nth(1).map_or_else(
        || PathBuf::from("models/bench-product-v1/suite.jsonl"),
        PathBuf::from,
    );
    let file = File::open(&path)
        .map_err(|e| WritingWellError::ModelLoad(format!("open {}: {e}", path.display())))?;
    let reader = BufReader::new(file);

    let engine = Engine::new();
    let mut gec_tp = 0usize;
    let mut gec_fp = 0usize;
    let mut gec_fn = 0usize;
    let mut gec_tn = 0usize;
    let mut gec_lat_us: Vec<u128> = Vec::new();

    let mut logic_pos_hits: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut logic_clean_fp = 0usize;
    let mut logic_clean_total = 0usize;

    let mut cefr_gold: Vec<f64> = Vec::new();
    let mut cefr_pred: Vec<f64> = Vec::new();
    let mut cefr_exact = 0usize;
    let mut cefr_within1 = 0usize;

    let total_start = Instant::now();
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| WritingWellError::ModelLoad(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: BenchRecord = serde_json::from_str(&line)
            .map_err(|e| WritingWellError::Serialization(e.to_string()))?;
        let t0 = Instant::now();
        let report = engine.analyze(&rec.text)?;
        let elapsed_us = t0.elapsed().as_micros();

        match rec.suite.as_str() {
            "gec" => {
                gec_lat_us.push(elapsed_us);
                let flagged = !report.issues.is_empty();
                match (rec.label.as_str(), flagged) {
                    ("error", true) => gec_tp += 1,
                    ("error", false) => gec_fn += 1,
                    ("clean", true) => gec_fp += 1,
                    ("clean", false) => gec_tn += 1,
                    _ => {}
                }
            }
            "logic" => {
                if rec.label == "clean" {
                    logic_clean_total += 1;
                    if !report.logic_gaps.is_empty() {
                        logic_clean_fp += 1;
                    }
                } else {
                    let entry = logic_pos_hits.entry(rec.label.clone()).or_insert((0, 0));
                    entry.1 += 1;
                    if report
                        .logic_gaps
                        .iter()
                        .any(|g| logic_kind_name(g.kind) == rec.label)
                    {
                        entry.0 += 1;
                    }
                }
            }
            "cefr" => {
                if let Some(g) = cefr_to_rank(&rec.label) {
                    let p = pred_cefr_to_rank(report.score.cefr);
                    cefr_gold.push(f64::from(g));
                    cefr_pred.push(f64::from(p));
                    if p == g {
                        cefr_exact += 1;
                    }
                    if (p - g).abs() <= 1 {
                        cefr_within1 += 1;
                    }
                }
            }
            _ => {}
        }
    }

    gec_lat_us.sort_unstable();
    let p50_ms = gec_lat_us.get(gec_lat_us.len() / 2).copied().unwrap_or(0) as f64 / 1000.0;
    let p95_ms = gec_lat_us
        .get((gec_lat_us.len().saturating_mul(95)) / 100)
        .copied()
        .unwrap_or(0) as f64
        / 1000.0;

    let prec = if gec_tp + gec_fp > 0 {
        gec_tp as f64 / (gec_tp + gec_fp) as f64
    } else {
        0.0
    };
    let rec = if gec_tp + gec_fn > 0 {
        gec_tp as f64 / (gec_tp + gec_fn) as f64
    } else {
        0.0
    };
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };
    let fpr = if gec_fp + gec_tn > 0 {
        gec_fp as f64 / (gec_fp + gec_tn) as f64
    } else {
        0.0
    };

    println!(
        "Total elapsed: {:.2}s (0 LLM tokens)",
        total_start.elapsed().as_secs_f64()
    );
    println!(
        "\n=== 1. GEC / Spelling (JFLEG, N={}) ===",
        gec_tp + gec_fp + gec_fn + gec_tn
    );
    println!(
        "TP={gec_tp} FP={gec_fp} FN={gec_fn} TN={gec_tn} | Prec={:.1}% Rec={:.1}% F1={:.1}% FPR={:.1}% | p50={p50_ms:.2}ms p95={p95_ms:.2}ms",
        prec * 100.0,
        rec * 100.0,
        f1 * 100.0,
        fpr * 100.0
    );

    println!(
        "\n=== 2. Six Prolog Logic-Gap Classes (N={}) ===",
        logic_clean_total + logic_pos_hits.values().map(|(_, t)| *t).sum::<usize>()
    );
    for (cls, (hits, total)) in &logic_pos_hits {
        println!(
            "  {cls:24}: {hits:3}/{total:3} ({:.1}%)",
            (*hits as f64 / (*total).max(1) as f64) * 100.0
        );
    }
    println!(
        "  Clean/Hard-Negative FPR : {logic_clean_fp}/{logic_clean_total} ({:.1}%)",
        (logic_clean_fp as f64 / logic_clean_total.max(1) as f64) * 100.0
    );

    let cn = cefr_gold.len();
    println!("\n=== 3. CEFR Grading (UniversalCEFR/readme_en, N={cn}) ===");
    println!(
        "Exact={:.1}% | Within-1-Band={:.1}% | Pearson-r={:.3}",
        (cefr_exact as f64 / cn.max(1) as f64) * 100.0,
        (cefr_within1 as f64 / cn.max(1) as f64) * 100.0,
        pearson(&cefr_gold, &cefr_pred)
    );

    Ok(())
}
