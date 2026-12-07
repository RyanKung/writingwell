#!/usr/bin/env python3
"""Compile Princeton WordNet data.* and *.exc files into a compact zlib-compressed TSV.

Format (UTF-8 lines, zlib-compressed):
  S\t<synset_id>\t<pos:n|v|a|r>\t<hypernym_id_or_empty>\t<lemma1,lemma2,...>\t<short_gloss>
  A\t<lemma1>\t<lemma2>
  E\t<inflected>\t<base>
"""

import os
import re
import sys
import zlib

WORD_RE = re.compile(r"^[a-z]{2,24}$")

POS_FILES = [
    ("n", "data.noun", "noun.exc"),
    ("v", "data.verb", "verb.exc"),
    ("a", "data.adj", "adj.exc"),
    ("r", "data.adv", "adv.exc"),
]


def short_gloss(raw_gloss: str) -> str:
    # Strip example sentences after `; "`
    gloss = raw_gloss.strip()
    if '; "' in gloss:
        gloss = gloss.split('; "', 1)[0].strip()
    gloss = gloss.replace("\t", " ").replace("\n", " ").strip(" ;")
    if len(gloss) > 96:
        gloss = gloss[:93].rstrip() + "..."
    return gloss


def parse_wordnet(wn_dir: str):
    # First pass: map (pos, offset) -> compact integer id, lemmas, pointers, gloss
    raw_synsets = {}
    for pos, data_file, _ in POS_FILES:
        path = os.path.join(wn_dir, data_file)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line or line[0] == " ":
                    continue
                if "|" not in line:
                    continue
                head, gloss_part = line.split("|", 1)
                parts = head.split()
                if len(parts) < 6:
                    continue
                offset = parts[0]
                ss_type = parts[2]
                norm_pos = "a" if ss_type == "s" else ss_type
                w_cnt = int(parts[3], 16)
                lemmas = []
                idx = 4
                for _ in range(w_cnt):
                    w = parts[idx]
                    idx += 2  # skip lex_id
                    if "_" not in w and WORD_RE.match(w):
                        lemmas.append(w)
                p_cnt = int(parts[idx])
                idx += 1
                hypernym_offset = None
                antonym_ptrs = []
                for _ in range(p_cnt):
                    sym = parts[idx]
                    target_off = parts[idx + 1]
                    target_pos = parts[idx + 2]
                    src_tgt = parts[idx + 3]
                    idx += 4
                    if sym in ("@", "@i") and hypernym_offset is None:
                        t_pos = "a" if target_pos == "s" else target_pos
                        hypernym_offset = (t_pos, target_off)
                    elif sym == "!":
                        src_num = int(src_tgt[:2], 16)
                        tgt_num = int(src_tgt[2:], 16)
                        t_pos = "a" if target_pos == "s" else target_pos
                        antonym_ptrs.append((src_num, t_pos, target_off, tgt_num))

                if not lemmas:
                    continue
                # Also store full word list (1-indexed) for lexical antonym resolution
                all_words = []
                w_idx = 4
                for _ in range(w_cnt):
                    all_words.append(parts[w_idx])
                    w_idx += 2

                raw_synsets[(norm_pos, offset)] = {
                    "pos": norm_pos,
                    "lemmas": lemmas,
                    "all_words": all_words,
                    "gloss": short_gloss(gloss_part),
                    "hypernym": hypernym_offset,
                    "antonyms": antonym_ptrs,
                }

    # Assign compact integer IDs
    key_to_id = {}
    ordered_keys = sorted(raw_synsets.keys())
    for sid, key in enumerate(ordered_keys, start=1):
        key_to_id[key] = sid

    lines = []
    antonym_pairs = set()
    unique_lemmas = set()

    for key in ordered_keys:
        sid = key_to_id[key]
        info = raw_synsets[key]
        hyp_id = ""
        if info["hypernym"] in key_to_id:
            hyp_id = str(key_to_id[info["hypernym"]])
        for l in info["lemmas"]:
            unique_lemmas.add(l)
        lines.append(
            f"S\t{sid}\t{info['pos']}\t{hyp_id}\t{','.join(info['lemmas'])}\t{info['gloss']}"
        )
        for src_num, t_pos, t_off, tgt_num in info["antonyms"]:
            target = raw_synsets.get((t_pos, t_off))
            if not target:
                continue
            if 1 <= src_num <= len(info["all_words"]) and 1 <= tgt_num <= len(target["all_words"]):
                w1 = info["all_words"][src_num - 1]
                w2 = target["all_words"][tgt_num - 1]
                if WORD_RE.match(w1) and WORD_RE.match(w2) and w1 != w2:
                    pair = (w1, w2) if w1 < w2 else (w2, w1)
                    antonym_pairs.add(pair)

    for w1, w2 in sorted(antonym_pairs):
        lines.append(f"A\t{w1}\t{w2}")

    # Parse morphological exceptions
    exc_map = {}
    for _, _, exc_file in POS_FILES:
        path = os.path.join(wn_dir, exc_file)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    inflected, base = parts[0], parts[1]
                    if WORD_RE.match(inflected) and WORD_RE.match(base) and inflected != base:
                        exc_map.setdefault(inflected, base)

    for inflected, base in sorted(exc_map.items()):
        lines.append(f"E\t{inflected}\t{base}")

    payload = ("\n".join(lines) + "\n").encode("utf-8")
    compressed = zlib.compress(payload, level=9)
    return compressed, len(ordered_keys), len(unique_lemmas), len(antonym_pairs), len(exc_map)


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <wordnet_dir> <output_path>", file=sys.stderr)
        sys.exit(1)
    wn_dir, out_path = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    compressed, n_synsets, n_lemmas, n_antonyms, n_exc = parse_wordnet(wn_dir)
    with open(out_path, "wb") as f:
        f.write(compressed)
    print(
        f"Wrote {out_path}: {len(compressed) / 1024:.1f} KiB "
        f"({n_synsets} synsets, {n_lemmas} unique lemmas, {n_antonyms} antonym pairs, {n_exc} exceptions)"
    )


if __name__ == "__main__":
    main()
