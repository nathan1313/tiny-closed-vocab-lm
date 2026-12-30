#!/usr/bin/env python3
"""Calibrates hybrid neural-vs-static-n-gram blending parameters on a strictly zero-overlap dev split.

Verifies 0% overlap between the calibration dev split and any held-out benchmark utterances
listed in `--vocab-json` (`excludedBenchmarkPhrases`).

Usage:
  python3 python/calibrate_blend.py \\
    --bin path/to/model.bin \\
    --vocab-json examples/sample_vocab.json \\
    --next-words path/to/next_words.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binary_format import NumpyAACLModel  # noqa: E402

DEFAULT_DEV_UTTERANCES = [
    "I want to eat breakfast",
    "I want to eat dinner",
    "I want to drink juice",
    "I want to drink milk",
    "I want some crackers",
    "I want more apples",
    "I want a cookie please",
    "I want to go outside",
    "I want to go swimming",
    "I want to play blocks",
    "I want to listen to music",
    "I want to read a story",
    "I want to color a picture",
    "I need my blanket",
    "I need my headphones",
    "I need my jacket",
    "I need my backpack",
    "I need a tissue",
    "I need a spoon",
    "I need a fork",
    "I need some quiet",
    "I need more time",
    "I need to wash my hands",
    "I need to sit down",
    "I need to lie down",
    "I feel excited",
    "I feel nervous",
    "I feel frustrated",
    "I feel angry",
    "I feel sleepy",
    "I feel cold",
    "I feel hot",
    "I feel better now",
    "I am scared",
    "I am bored",
    "I am ready to go",
    "I am almost done",
    "I am still eating",
    "I am waiting for dad",
    "I don't want more",
    "I don't want to stop",
    "I don't like the noise",
    "I don't understand",
    "Can I have a banana",
    "Can I have a turn",
    "Can I have more crackers",
    "Can I play with you",
    "Can I sit by mom",
    "Can I help you",
    "Can we go to the library",
    "Can we go to the store",
    "Can you open this",
    "Can you help me please",
    "Can you read to me",
    "Can you turn it down",
    "Please stop talking",
    "Please wait for me",
    "Please give me space",
    "My tummy hurts",
    "My foot hurts",
    "My leg hurts",
    "My throat hurts",
    "That is funny",
    "That is really cool",
    "That is too loud",
    "That is my favorite",
    "Where is my shoes",
    "Where is my hat",
    "Where is the teacher",
    "Where are we going",
    "When are we leaving",
    "Who is coming over",
    "She is my friend",
    "He is playing outside",
    "We are going home",
    "They are eating lunch",
    "Put on my coat",
    "Take off my shoes",
    "Turn on the music",
    "Turn off the tv",
    "Close the window",
    "Open the window",
    "Let's play a game",
    "Let's go outside",
    "Good job friend",
    "See you soon",
]


def tokenize(text: str):
    cleaned = re.sub(r"[^a-z' ]+", " ", text.replace("\u2019", "'").lower())
    return [t.strip("'") for t in cleaned.split() if t.strip("'")]


def evaluate_blend(cases, scale_multi, cap_multi, scale_single, cap_single, power_exp, rank_bonus_max):
    h1 = h4 = long_h4 = long_n = 0
    for prefix, target, static_scores, preds in cases:
        scores = dict(static_scores)
        is_multi = len(prefix) >= 2
        sf = scale_multi if is_multi else scale_single
        cap = cap_multi if is_multi else cap_single
        prev = prefix[-1]
        for rank, (w, p) in enumerate(preds):
            if w == prev:
                continue
            base = min(cap, round(sf * (p ** power_exp)))
            rb = max(0, rank_bonus_max - rank) if (is_multi and p >= 0.03) else 0
            scores[w] = scores.get(w, 0) + base + rb
        top4 = [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:4]]
        if top4 and top4[0] == target:
            h1 += 1
        if target in top4:
            h4 += 1
        if is_multi:
            long_n += 1
            if target in top4:
                long_h4 += 1
    total = max(1, len(cases))
    return h4 / total, h1 / total, long_h4 / max(1, long_n)


def main():
    ap = argparse.ArgumentParser(description="Calibrate hybrid neural + n-gram blend weights.")
    ap.add_argument("--bin", required=True, help="Path to AACL v1/v2 binary model.")
    ap.add_argument("--vocab-json", required=True, help="Vocab JSON with optional excludedBenchmarkPhrases.")
    ap.add_argument("--next-words", required=True, help="Static n-gram table JSON ({afterWord, afterPair}).")
    ap.add_argument("--dev-utterances", default=None, help="Optional newline-delimited custom dev split.")
    args = ap.parse_args()

    with open(args.vocab_json, encoding="utf-8") as f:
        vocab_data = json.load(f)
    excluded = {" ".join(tokenize(p)) for p in vocab_data.get("excludedBenchmarkPhrases", [])}

    if args.dev_utterances:
        with open(args.dev_utterances, encoding="utf-8") as f:
            raw_dev = [line.strip() for line in f if line.strip()]
    else:
        raw_dev = DEFAULT_DEV_UTTERANCES

    clean_dev = [u for u in raw_dev if " ".join(tokenize(u)) not in excluded]
    if not clean_dev:
        raise RuntimeError("No clean dev utterances remain after held-out exclusion.")
    print(f"Using {len(clean_dev)}/{len(raw_dev)} strictly zero-overlap dev utterances.")

    with open(args.next_words, encoding="utf-8") as f:
        nw = json.load(f)
    after_pair = nw.get("afterPair", {})
    after_word = nw.get("afterWord", {})
    model = NumpyAACLModel(args.bin)
    vocab_set = set(model.id_to_word)

    cases = []
    for u in clean_dev:
        toks = tokenize(u)
        for i in range(1, len(toks)):
            if toks[i] not in vocab_set:
                continue
            prefix = toks[:i]
            target = toks[i]
            prev = prefix[-1]
            pair_list = after_pair.get(" ".join(prefix[-2:]), []) if len(prefix) >= 2 else []
            word_list = after_word.get(prev, [])
            static_scores = {}
            hits = {}
            for r, w in enumerate(pair_list[:8]):
                sc = 7 * max(1, 8 - r)
                static_scores[w] = max(static_scores.get(w, 0), sc)
                hits[w] = hits.get(w, 0) + 1
            for r, w in enumerate(word_list[:8]):
                sc = 4 * max(1, 8 - r)
                static_scores[w] = max(static_scores.get(w, 0), sc)
                hits[w] = hits.get(w, 0) + 1
            for w in list(static_scores.keys()):
                static_scores[w] += (hits[w] - 1) * 2
            preds = model.next_probs(prefix, top_k=24)
            cases.append((prefix, target, static_scores, preds))

    print(f"Loaded {len(cases)} dev-split next-word steps (0% overlap with held-out phrases).")

    base = evaluate_blend(cases, 62, 56, 46, 44, 0.50, 6)
    print(f"Baseline (62/56, 46/44, p=0.50, rb=6): hit@4={base[0]*100:.2f}% hit@1={base[1]*100:.2f}% len>=2={base[2]*100:.2f}%")

    best = (base, (62, 56, 46, 44, 0.50, 6))
    for sm in [56, 62, 70, 78, 86]:
        for ss in [40, 46, 54, 62]:
            for pe in [0.45, 0.50, 0.55]:
                for rb in [4, 6, 8]:
                    res = evaluate_blend(cases, sm, sm - 4, ss, ss - 2, pe, rb)
                    if (res[0], res[1], res[2]) > (best[0][0], best[0][1], best[0][2]):
                        best = (res, (sm, sm - 4, ss, ss - 2, pe, rb))
    r, cfg = best
    print(f"Best dev {cfg}: hit@4={r[0]*100:.2f}% hit@1={r[1]*100:.2f}% len>=2={r[2]*100:.2f}%")


if __name__ == "__main__":
    main()
