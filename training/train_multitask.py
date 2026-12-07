"""End-to-end multi-task trainer, frozen held-out evaluator, and BCLR exporter.

Trains all 4 heads jointly from fresh weights on one shared Transformer backbone,
optionally incorporates a BCLR consolidated supervision snapshot (`--extra-json`),
evaluates on the strictly disjoint frozen held-out split, and exports:
- `model.safetensors`
- `config.json`
- `parity.json` (exact CPU float32 reference outputs verified by Rust unit tests)
- `eval_report.json` (frozen held-out metrics consumed by BCLR's benchmark gate)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import torch
import torch.nn.functional as F
from data import (
    CONFUSABLE_CLASSES,
    CONFUSABLE_TO_ID,
    GEC_TAG_TO_ID,
    GEC_TAGS,
    NLI_LABELS,
    NLI_TO_ID,
    PAD_ID,
    Vocab,
    build_confusable_splits,
    build_gec_splits,
    build_nli_splits,
    build_synonym_splits,
)
from model import WritingWellMT
from safetensors.torch import save_file


def pad_batch(
    seqs: list[list[int]], max_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    width = min(max_len, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    for row, seq in enumerate(seqs):
        n = min(len(seq), width)
        ids[row, :n] = torch.tensor(seq[:n], dtype=torch.long, device=device)
        mask[row, :n] = 1
    return ids, mask


def encode_gec_batch(
    data: list[tuple[str, dict[int, str]]], vocab: Vocab, max_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labels_list = [], []
    for text, tag_map in data:
        ids, _ = vocab.encode_single(text, max_len)
        labels = [GEC_TAG_TO_ID["KEEP"]] * len(ids)
        for word_idx, tag in tag_map.items():
            pos = word_idx + 1  # +1 for [CLS]
            if pos < len(labels) - 1 and tag in GEC_TAG_TO_ID:
                labels[pos] = GEC_TAG_TO_ID[tag]
        seqs.append(ids)
        labels_list.append(labels)
    ids_t, mask_t = pad_batch(seqs, max_len, device)
    y_t = torch.full_like(ids_t, -100)
    for row, lbls in enumerate(labels_list):
        y_t[row, : len(lbls)] = torch.tensor(lbls, dtype=torch.long, device=device)
    return ids_t, mask_t, y_t


def encode_conf_batch(
    data: list[tuple[str, int, str]], vocab: Vocab, max_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, pos_list, y_list = [], [], []
    for text, word_idx, cls_name in data:
        ids, _ = vocab.encode_single(text, max_len)
        seqs.append(ids)
        pos_list.append(min(word_idx + 1, len(ids) - 1))
        y_list.append(CONFUSABLE_TO_ID[cls_name])
    ids_t, mask_t = pad_batch(seqs, max_len, device)
    return (
        ids_t,
        mask_t,
        torch.tensor(pos_list, dtype=torch.long, device=device),
        torch.tensor(y_list, dtype=torch.long, device=device),
    )


def encode_syn_batch(
    data: list[tuple[str, int, str, str]], vocab: Vocab, max_len: int, device: torch.device
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    c_seqs, c_pos, p_seqs, n_seqs = [], [], [], []
    for ctx, word_idx, pos_g, neg_g in data:
        c_ids, _ = vocab.encode_single(ctx, max_len)
        p_ids, _ = vocab.encode_single(pos_g, max_len)
        n_ids, _ = vocab.encode_single(neg_g, max_len)
        c_seqs.append(c_ids)
        c_pos.append(min(word_idx + 1, len(c_ids) - 1))
        p_seqs.append(p_ids)
        n_seqs.append(n_ids)
    c_ids_t, c_mask_t = pad_batch(c_seqs, max_len, device)
    p_ids_t, p_mask_t = pad_batch(p_seqs, max_len, device)
    n_ids_t, n_mask_t = pad_batch(n_seqs, max_len, device)
    zero_pos = torch.zeros(len(data), dtype=torch.long, device=device)
    return (
        c_ids_t,
        c_mask_t,
        torch.tensor(c_pos, dtype=torch.long, device=device),
        p_ids_t,
        p_mask_t,
        n_ids_t,
        n_mask_t,
        zero_pos,
    )


def encode_nli_batch(
    data: list[tuple[str, str, str]], vocab: Vocab, max_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, y_list = [], []
    for a, b, lbl in data:
        seqs.append(vocab.encode_pair(a, b, max_len))
        y_list.append(NLI_TO_ID[lbl])
    ids_t, mask_t = pad_batch(seqs, max_len, device)
    return ids_t, mask_t, torch.tensor(y_list, dtype=torch.long, device=device)


def evaluate_all(
    model: WritingWellMT,
    gec_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    conf_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    syn_batch: tuple[torch.Tensor, ...],
    nli_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        gec_ids, gec_mask, gec_y = gec_batch
        gec_logits = model.forward_gec(gec_ids, gec_mask)
        gec_acc = (
            (gec_logits.argmax(-1)[gec_y != -100] == gec_y[gec_y != -100]).float().mean().item()
        )

        conf_ids, conf_mask, conf_pos, conf_y = conf_batch
        conf_logits = model.forward_confusable(conf_ids, conf_mask)
        conf_picked = conf_logits[torch.arange(conf_y.size(0), device=conf_y.device), conf_pos]
        conf_acc = (conf_picked.argmax(-1) == conf_y).float().mean().item()

        c_ids, c_mask, c_pos, p_ids, p_mask, n_ids, n_mask, z_pos = syn_batch
        v_ctx = model.forward_syn_vec(c_ids, c_mask, c_pos)
        v_pos = model.forward_syn_vec(p_ids, p_mask, z_pos)
        v_neg = model.forward_syn_vec(n_ids, n_mask, z_pos)
        syn_acc = ((v_ctx * v_pos).sum(-1) > (v_ctx * v_neg).sum(-1)).float().mean().item()

        nli_ids, nli_mask, nli_y = nli_batch
        nli_acc = (model.forward_nli(nli_ids, nli_mask).argmax(-1) == nli_y).float().mean().item()

    return {
        "gec_acc": round(gec_acc, 4),
        "confusable_acc": round(conf_acc, 4),
        "synonym_acc": round(syn_acc, 4),
        "nli_acc": round(nli_acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train WritingWellMT from fresh weights and export safetensors."
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("models/multitask-v1"))
    parser.add_argument(
        "--extra-json",
        type=pathlib.Path,
        default=None,
        help="Optional BCLR consolidated examples JSON",
    )
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Training WritingWellMT on device={device}")

    gec_train, gec_eval = build_gec_splits()
    conf_train, conf_eval = build_confusable_splits()
    syn_train, syn_eval = build_synonym_splits()
    nli_train, nli_eval = build_nli_splits()

    # Optional BCLR slow-path consolidated supervision snapshot (never mutates held_out).
    if args.extra_json is not None and args.extra_json.exists():
        extra = json.loads(args.extra_json.read_text())
        for item in extra.get("confusable", []):
            conf_train.append((item["text"], int(item["word_idx"]), item["label"]))
        for item in extra.get("nli", []):
            nli_train.append((item["premise"], item["hypothesis"], item["label"]))
        for item in extra.get("gec", []):
            gec_train.append((item["text"], {int(k): v for k, v in item["tags"].items()}))

    # Build vocabulary strictly from training data (no held-out leakage).
    corpus: list[str] = (
        [s for s, _ in gec_train]
        + [s for s, _, _ in conf_train]
        + [x for s, _, p, n in syn_train for x in (s, p, n)]
        + [x for a, b, _ in nli_train for x in (a, b)]
    )
    vocab = Vocab.build(corpus)
    print(
        f"Vocab={len(vocab.token_to_id)} | Train sizes: "
        f"gec={len(gec_train)} conf={len(conf_train)} syn={len(syn_train)} nli={len(nli_train)}"
    )

    model = WritingWellMT(
        vocab_size=len(vocab.token_to_id),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        max_len=args.max_len,
        num_gec_tags=len(GEC_TAGS),
        num_confusable=len(CONFUSABLE_CLASSES),
        syn_dim=64,
        num_nli=len(NLI_LABELS),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)

    tr_gec = encode_gec_batch(gec_train, vocab, args.max_len, device)
    tr_conf = encode_conf_batch(conf_train, vocab, args.max_len, device)
    tr_syn = encode_syn_batch(syn_train, vocab, args.max_len, device)
    tr_nli = encode_nli_batch(nli_train, vocab, args.max_len, device)

    ev_gec = encode_gec_batch(gec_eval, vocab, args.max_len, device)
    ev_conf = encode_conf_batch(conf_eval, vocab, args.max_len, device)
    ev_syn = encode_syn_batch(syn_eval, vocab, args.max_len, device)
    ev_nli = encode_nli_batch(nli_eval, vocab, args.max_len, device)

    model.train()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()

        gec_logits = model.forward_gec(tr_gec[0], tr_gec[1])
        loss_gec = F.cross_entropy(
            gec_logits.view(-1, len(GEC_TAGS)), tr_gec[2].view(-1), ignore_index=-100
        )

        conf_logits = model.forward_confusable(tr_conf[0], tr_conf[1])
        conf_picked = conf_logits[torch.arange(tr_conf[3].size(0), device=device), tr_conf[2]]
        loss_conf = F.cross_entropy(conf_picked, tr_conf[3])

        v_ctx = model.forward_syn_vec(tr_syn[0], tr_syn[1], tr_syn[2])
        v_pos = model.forward_syn_vec(tr_syn[3], tr_syn[4], tr_syn[7])
        v_neg = model.forward_syn_vec(tr_syn[5], tr_syn[6], tr_syn[7])
        loss_syn = F.relu(0.4 - (v_ctx * v_pos).sum(dim=-1) + (v_ctx * v_neg).sum(dim=-1)).mean()

        nli_logits = model.forward_nli(tr_nli[0], tr_nli[1])
        loss_nli = F.cross_entropy(nli_logits, tr_nli[2])

        loss = loss_gec + loss_conf + loss_syn + loss_nli
        loss.backward()
        optimizer.step()

        if epoch in (1, 40, 80, args.epochs):
            print(
                f"epoch={epoch:3d} total={loss.item():.4f} "
                f"gec={loss_gec.item():.4f} conf={loss_conf.item():.4f} "
                f"syn={loss_syn.item():.4f} nli={loss_nli.item():.4f}"
            )

    train_metrics = evaluate_all(model, tr_gec, tr_conf, tr_syn, tr_nli)
    held_out_metrics = evaluate_all(model, ev_gec, ev_conf, ev_syn, ev_nli)
    print(f"Train accuracies:    {train_metrics}")
    print(f"Held-out accuracies: {held_out_metrics}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    state = {k: v.contiguous().float() for k, v in cpu_model.state_dict().items()}
    save_file(state, str(args.out_dir / "model.safetensors"))

    config = {
        "vocab_size": len(vocab.token_to_id),
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "d_ff": args.d_ff,
        "max_len": args.max_len,
        "gec_tags": GEC_TAGS,
        "confusable_classes": CONFUSABLE_CLASSES,
        "syn_dim": 64,
        "nli_labels": NLI_LABELS,
        "vocab": vocab.token_to_id,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (args.out_dir / "eval_report.json").write_text(
        json.dumps({"train": train_metrics, "held_out": held_out_metrics}, indent=2)
    )

    with torch.no_grad():
        s_ids, _ = vocab.encode_single("He go to school every morning.", args.max_len)
        s_t = torch.tensor([s_ids], dtype=torch.long)
        s_m = torch.ones_like(s_t)
        p_ids = vocab.encode_pair(
            "Caching reduces latency.", "Caching does not reduce latency.", args.max_len
        )
        p_t = torch.tensor([p_ids], dtype=torch.long)
        p_m = torch.ones_like(p_t)
        parity = {
            "single_text": "He go to school every morning.",
            "gec_logits_tok2": cpu_model.forward_gec(s_t, s_m)[0, 2].tolist(),
            "conf_logits_tok1": cpu_model.forward_confusable(s_t, s_m)[0, 1].tolist(),
            "syn_vec_tok2": cpu_model.forward_syn_vec(s_t, s_m, torch.tensor([2]))[0].tolist(),
            "pair_a": "Caching reduces latency.",
            "pair_b": "Caching does not reduce latency.",
            "nli_logits": cpu_model.forward_nli(p_t, p_m)[0].tolist(),
        }
        (args.out_dir / "parity.json").write_text(json.dumps(parity, indent=2))

    size_kb = (args.out_dir / "model.safetensors").stat().st_size / 1024.0
    print(f"Exported {args.out_dir / 'model.safetensors'} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
