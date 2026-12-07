"""End-to-end multi-task trainer and safetensors exporter for WritingWellMT.

Trains all 4 heads jointly on one shared Transformer backbone, exports
`model.safetensors`, `config.json`, and `parity.json` (reference PyTorch
outputs verified by Rust unit tests for exact numerical parity).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from data import (
    CONFUSABLE_CLASSES,
    CONFUSABLE_TO_ID,
    GEC_TAGS,
    GEC_TAG_TO_ID,
    NLI_LABELS,
    NLI_TO_ID,
    PAD_ID,
    Vocab,
    build_confusable_examples,
    build_gec_examples,
    build_nli_examples,
    build_synonym_examples,
)
from model import WritingWellMT


def pad_batch(seqs: list[list[int]], max_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    width = min(max_len, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    for row, seq in enumerate(seqs):
        n = min(len(seq), width)
        ids[row, :n] = torch.tensor(seq[:n], dtype=torch.long, device=device)
        mask[row, :n] = 1
    return ids, mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WritingWellMT and export safetensors.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("models/multitask-v1"))
    parser.add_argument("--epochs", type=int, default=120)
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
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Training WritingWellMT on device={device}")

    gec_data = build_gec_examples()
    conf_data = build_confusable_examples()
    syn_data = build_synonym_examples()
    nli_data = build_nli_examples()

    corpus: list[str] = (
        [s for s, _ in gec_data]
        + [s for s, _, _ in conf_data]
        + [x for s, _, p, n in syn_data for x in (s, p, n)]
        + [x for a, b, _ in nli_data for x in (a, b)]
    )
    vocab = Vocab.build(corpus)
    print(f"Vocab size: {len(vocab.token_to_id)}")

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    # Pre-encode all 4 task batches.
    gec_seqs, gec_labels = [], []
    for text, tag_map in gec_data:
        ids, _ = vocab.encode_single(text, args.max_len)
        labels = [GEC_TAG_TO_ID["KEEP"]] * len(ids)
        for word_idx, tag in tag_map.items():
            pos = word_idx + 1  # +1 for [CLS]
            if pos < len(labels) - 1:
                labels[pos] = GEC_TAG_TO_ID[tag]
        gec_seqs.append(ids)
        gec_labels.append(labels)

    conf_seqs, conf_pos, conf_y = [], [], []
    for text, word_idx, cls_name in conf_data:
        ids, _ = vocab.encode_single(text, args.max_len)
        conf_seqs.append(ids)
        conf_pos.append(word_idx + 1)
        conf_y.append(CONFUSABLE_TO_ID[cls_name])

    syn_ctx_seqs, syn_ctx_pos, syn_pos_seqs, syn_neg_seqs = [], [], [], []
    for ctx, word_idx, pos_g, neg_g in syn_data:
        c_ids, _ = vocab.encode_single(ctx, args.max_len)
        p_ids, _ = vocab.encode_single(pos_g, args.max_len)
        n_ids, _ = vocab.encode_single(neg_g, args.max_len)
        syn_ctx_seqs.append(c_ids)
        syn_ctx_pos.append(word_idx + 1)
        syn_pos_seqs.append(p_ids)
        syn_neg_seqs.append(n_ids)

    nli_seqs, nli_y = [], []
    for a, b, lbl in nli_data:
        nli_seqs.append(vocab.encode_pair(a, b, args.max_len))
        nli_y.append(NLI_TO_ID[lbl])

    gec_ids, gec_mask = pad_batch(gec_seqs, args.max_len, device)
    gec_y_t = torch.full_like(gec_ids, -100)
    for row, lbls in enumerate(gec_labels):
        gec_y_t[row, : len(lbls)] = torch.tensor(lbls, dtype=torch.long, device=device)

    conf_ids, conf_mask = pad_batch(conf_seqs, args.max_len, device)
    conf_pos_t = torch.tensor(conf_pos, dtype=torch.long, device=device)
    conf_y_t = torch.tensor(conf_y, dtype=torch.long, device=device)

    syn_c_ids, syn_c_mask = pad_batch(syn_ctx_seqs, args.max_len, device)
    syn_c_pos_t = torch.tensor(syn_ctx_pos, dtype=torch.long, device=device)
    syn_p_ids, syn_p_mask = pad_batch(syn_pos_seqs, args.max_len, device)
    syn_n_ids, syn_n_mask = pad_batch(syn_neg_seqs, args.max_len, device)
    zero_pos = torch.zeros(len(syn_data), dtype=torch.long, device=device)

    nli_ids, nli_mask = pad_batch(nli_seqs, args.max_len, device)
    nli_y_t = torch.tensor(nli_y, dtype=torch.long, device=device)

    model.train()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()

        # 1. GEC token tagging loss
        gec_logits = model.forward_gec(gec_ids, gec_mask)
        loss_gec = F.cross_entropy(gec_logits.view(-1, len(GEC_TAGS)), gec_y_t.view(-1), ignore_index=-100)

        # 2. Confusable disambiguation loss
        conf_logits = model.forward_confusable(conf_ids, conf_mask)
        conf_picked = conf_logits[torch.arange(len(conf_data), device=device), conf_pos_t]
        loss_conf = F.cross_entropy(conf_picked, conf_y_t)

        # 3. Contextual synonym contrastive loss
        v_ctx = model.forward_syn_vec(syn_c_ids, syn_c_mask, syn_c_pos_t)
        v_pos = model.forward_syn_vec(syn_p_ids, syn_p_mask, zero_pos)
        v_neg = model.forward_syn_vec(syn_n_ids, syn_n_mask, zero_pos)
        sim_pos = (v_ctx * v_pos).sum(dim=-1)
        sim_neg = (v_ctx * v_neg).sum(dim=-1)
        loss_syn = F.relu(0.4 - sim_pos + sim_neg).mean()

        # 4. NLI / coherence loss
        nli_logits = model.forward_nli(nli_ids, nli_mask)
        loss_nli = F.cross_entropy(nli_logits, nli_y_t)

        loss = loss_gec + loss_conf + loss_syn + loss_nli
        loss.backward()
        optimizer.step()

        if epoch in (1, 30, 60, args.epochs):
            print(
                f"epoch={epoch:3d} total={loss.item():.4f} "
                f"gec={loss_gec.item():.4f} conf={loss_conf.item():.4f} "
                f"syn={loss_syn.item():.4f} nli={loss_nli.item():.4f}"
            )

    # Evaluate on training bootstrap set (sanity check).
    model.eval()
    with torch.no_grad():
        gec_acc = (gec_logits.argmax(-1)[gec_y_t != -100] == gec_y_t[gec_y_t != -100]).float().mean().item()
        conf_acc = (model.forward_confusable(conf_ids, conf_mask)[torch.arange(len(conf_data), device=device), conf_pos_t].argmax(-1) == conf_y_t).float().mean().item()
        v_ctx = model.forward_syn_vec(syn_c_ids, syn_c_mask, syn_c_pos_t)
        v_pos = model.forward_syn_vec(syn_p_ids, syn_p_mask, zero_pos)
        v_neg = model.forward_syn_vec(syn_n_ids, syn_n_mask, zero_pos)
        syn_acc = ((v_ctx * v_pos).sum(-1) > (v_ctx * v_neg).sum(-1)).float().mean().item()
        nli_acc = (model.forward_nli(nli_ids, nli_mask).argmax(-1) == nli_y_t).float().mean().item()
        print(f"Final accuracies: gec={gec_acc:.1%} conf={conf_acc:.1%} syn={syn_acc:.1%} nli={nli_acc:.1%}")

    # Export safetensors + config.json + parity.json on CPU float32.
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

    # Dump exact reference outputs for Rust numerical parity test.
    with torch.no_grad():
        s_ids, _ = vocab.encode_single("He go to school every morning.", args.max_len)
        s_t = torch.tensor([s_ids], dtype=torch.long)
        s_m = torch.ones_like(s_t)
        p_ids = vocab.encode_pair("Caching reduces latency.", "Caching does not reduce latency.", args.max_len)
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
