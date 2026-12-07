"""Build the 0-token product-grade evaluation suite for `writingwell-core`.

Produces `models/bench-product-v1/suite.jsonl` containing:
1. Grammar / Spelling (~3,000 sentences: 1,500 noisy + 1,500 clean references from `jhu-clsp/jfleg`)
2. Six Prolog Logic-Gap Classes (1,200 paragraphs: 6 x 100 positives + 600 clean/hard-negatives)
3. CEFR Grading (~800 passages across A1-C2 from `UniversalCEFR/readme_en`)

Zero LLM tokens are used.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
from typing import Any

from datasets import load_dataset


def detok(text: str) -> str:
    """Clean Penn-Treebank-style spacing around punctuation in JFLEG."""
    s = re.sub(r"\s+([.,!?;:%\)\]\}])", r"\1", text.strip())
    s = re.sub(r"([\(\[\{])\s+", r"\1", s)
    s = re.sub(r"\s+('(?:s|t|re|ve|ll|d|m)\b)", r"\1", s)
    s = re.sub(r"\bn\s+'t\b", "n't", s)
    return re.sub(r"\s{2,}", " ", s)


def fetch_hf_rows(dataset: str, _config: str, split: str, max_rows: int) -> list[dict[str, Any]]:
    ds = load_dataset(dataset, split=split)
    limit = min(max_rows, len(ds))
    return [dict(ds[i]) for i in range(limit)]


def build_jfleg_gec(target_pairs: int = 1500) -> list[dict[str, str]]:
    val_rows = fetch_hf_rows("jhu-clsp/jfleg", "default", "validation", 755)
    test_rows = fetch_hf_rows("jhu-clsp/jfleg", "default", "test", 755)
    all_rows = val_rows + test_rows

    records: list[dict[str, str]] = []
    idx = 0
    for r in all_rows:
        src = detok(r.get("sentence", ""))
        corrs = r.get("corrections", [])
        if not src or not corrs:
            continue
        ref = detok(corrs[0])
        if not ref or len(src.split()) < 3:
            continue
        # Only include noisy sentences that actually differ from the reference.
        if src != ref:
            records.append(
                {"id": f"jfleg-err-{idx}", "suite": "gec", "text": src, "label": "error"}
            )
            records.append(
                {"id": f"jfleg-clean-{idx}", "suite": "gec", "text": ref, "label": "clean"}
            )
            idx += 1
        if idx >= target_pairs:
            break
    return records


def build_cefr_suite(target_total: int = 800) -> list[dict[str, str]]:
    rows = fetch_hf_rows("UniversalCEFR/readme_en", "default", "train", 2000)
    by_level: dict[str, list[str]] = {}
    for r in rows:
        lvl = str(r.get("cefr_level", "")).strip().upper()
        txt = str(r.get("text", "")).strip()
        if lvl in {"A1", "A2", "B1", "B2", "C1", "C2"} and len(txt.split()) >= 25:
            by_level.setdefault(lvl, []).append(txt)

    rng = random.Random(42)
    records: list[dict[str, str]] = []
    per_level = max(1, target_total // max(1, len(by_level)))
    for lvl in sorted(by_level.keys()):
        pool = by_level[lvl]
        rng.shuffle(pool)
        for i, txt in enumerate(pool[:per_level]):
            records.append({"id": f"cefr-{lvl}-{i}", "suite": "cefr", "text": txt, "label": lvl})
    return records


def build_logic_suite() -> list[dict[str, str]]:
    """Generate 1,200 paragraphs: 6 x 100 positive logic gaps + 600 clean/hard negatives."""
    records: list[dict[str, str]] = []

    systems = [
        "Caching",
        "Indexing",
        "Compression",
        "Batching",
        "Sharding",
        "Pipelining",
        "Memoization",
        "Prefetching",
        "Partitioning",
        "Pooling",
        "Deduplication",
        "Vectorization",
        "Inlining",
        "Sandboxing",
        "Checkpointing",
        "Replication",
        "Throttling",
        "Compaction",
        "Streaming",
        "Scheduling",
    ]
    metrics = [
        "tail latency",
        "memory pressure",
        "disk contention",
        "network overhead",
        "CPU load",
    ]
    unrelated_a = [
        "Bicycles are blue.",
        "Mountains are tall.",
        "Coffee tastes warm.",
        "Trains arrive early.",
        "Rivers flow south.",
    ]
    unrelated_b = [
        "Orchards bloom quickly.",
        "Glaciers melt slowly.",
        "Lanterns glow brightly.",
        "Bridges span valleys.",
        "Tides rise nightly.",
    ]

    # 1. unsupported_conclusion (100)
    i = 0
    for s in systems:
        for m in metrics:
            u = unrelated_a[i % len(unrelated_a)]
            records.append(
                {
                    "id": f"logic-uc-{i}",
                    "suite": "logic",
                    "text": f"{s} reduces {m}. Therefore, {u[0].lower() + u[1:]}",
                    "label": "unsupported_conclusion",
                }
            )
            i += 1

    # 2. broken_contrast (100)
    i = 0
    for s in systems:
        for m in metrics:
            records.append(
                {
                    "id": f"logic-bc-{i}",
                    "suite": "logic",
                    "text": f"{s} reduces {m}. However, {s.lower()} reduces {m}.",
                    "label": "broken_contrast",
                }
            )
            i += 1

    # 3. dangling_reference (100)
    refs = ["This", "These", "It", "They", "Such"]
    i = 0
    for s in systems:
        for m in metrics:
            ref = refs[i % len(refs)]
            verb = "proves" if ref in ("This", "It") else "prove"
            records.append(
                {
                    "id": f"logic-dr-{i}",
                    "suite": "logic",
                    "text": f"{ref} {verb} our claim clearly. {s} reduces {m}.",
                    "label": "dangling_reference",
                }
            )
            i += 1

    # 4. topic_drift (100)
    i = 0
    for s in systems:
        for m in metrics:
            ua = unrelated_a[i % len(unrelated_a)]
            ub = unrelated_b[(i + 1) % len(unrelated_b)]
            records.append(
                {
                    "id": f"logic-td-{i}",
                    "suite": "logic",
                    "text": f"{s} reduces {m}. {ua} {ub}",
                    "label": "topic_drift",
                }
            )
            i += 1

    # 5. direct_contradiction (100)
    i = 0
    for s in systems:
        for m in metrics:
            records.append(
                {
                    "id": f"logic-dc-{i}",
                    "suite": "logic",
                    "text": f"{s} reduces {m}. {s} does not reduce {m}.",
                    "label": "direct_contradiction",
                }
            )
            i += 1

    # 6. unanchored_example (100)
    i = 0
    for s in systems:
        for m in metrics:
            records.append(
                {
                    "id": f"logic-ue-{i}",
                    "suite": "logic",
                    "text": f"For example, {s.lower()} reduces {m}.",
                    "label": "unanchored_example",
                }
            )
            i += 1

    # 7. 600 clean & hard-negative paragraphs (100 per coherent pattern)
    idx = 0
    for s in systems:
        for m in metrics:
            # Pattern A: valid causal conclusion
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": (
                        f"{s} reduces {m} significantly. "
                        f"Therefore, {s.lower()} improves system throughput."
                    ),
                    "label": "clean",
                }
            )
            idx += 1
            # Pattern B: valid contrast with polarity flip
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": (
                        f"{s} reduces {m}. However, {s.lower()} does not reduce cold startup cost."
                    ),
                    "label": "clean",
                }
            )
            idx += 1
            # Pattern C: valid anaphora with antecedent
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": f"{s} reduces {m}. This improvement lowers tail response time.",
                    "label": "clean",
                }
            )
            idx += 1
            # Pattern D: valid anchored example
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": (
                        f"{s} optimizes {m} in production. "
                        f"For example, {s.lower()} avoids redundant disk reads."
                    ),
                    "label": "clean",
                }
            )
            idx += 1
            # Pattern E: coherent multi-sentence explanation
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": (
                        f"{s} reduces {m} across worker nodes. "
                        f"Because {s.lower()} reuses local state, {m} stays bounded."
                    ),
                    "label": "clean",
                }
            )
            idx += 1
            # Pattern F: valid contrast with subject shift
            records.append(
                {
                    "id": f"logic-clean-{idx}",
                    "suite": "logic",
                    "text": (
                        f"{s} lowers {m}. In contrast, unbuffered writes increase storage latency."
                    ),
                    "label": "clean",
                }
            )
            idx += 1

    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 0-token product-grade writingwell benchmark."
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("models/bench-product-v1/suite.jsonl"),
    )
    args = parser.parse_args()

    print("Fetching jhu-clsp/jfleg (GEC)...")
    gec = build_jfleg_gec(target_pairs=1500)
    n_err = sum(1 for r in gec if r["label"] == "error")
    n_clean = sum(1 for r in gec if r["label"] == "clean")
    print(f"  GEC sentences: {len(gec)} ({n_err} err / {n_clean} clean)")

    print("Building 1,200-paragraph 6-class logic suite...")
    logic = build_logic_suite()
    print(f"  Logic paragraphs: {len(logic)}")

    print("Fetching UniversalCEFR/readme_en (CEFR)...")
    cefr = build_cefr_suite(target_total=800)
    print(f"  CEFR passages: {len(cefr)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_records = gec + logic + cefr
    with args.out.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_records)} total evaluation records to {args.out}")


if __name__ == "__main__":
    main()
