#!/usr/bin/env python3
"""Train and distill a compact closed-vocabulary causal Transformer (`AACL` v2 binary).

Architecture (~2.96 MB per-row symmetric int8 quantized at V=5,961, D=192, L=4, H=6, F=512):
  - Pre-LN RMSNorm, Rotary Positional Embeddings (RoPE), SwiGLU FFN, weight-tied LM head
  - Decoupled linear semantic projection (`sem_proj`) aligned to teacher SVD embeddings
  - Optional `<sep>` multi-turn conditioning & `<tag>` routine/context prefix tokens
  - Sequential two-teacher ensemble distillation (bf16/fp16) covering both single-token and
    multi-subword vocabulary entries (contractions, inflections, compounds), with Orthogonal
    Procrustes alignment averaging both teachers' semantic embedding bases
  - Straight-Through Estimator (STE) per-row symmetric int8 Quantization-Aware Training (QAT)
  - Strict zero-leakage filtering against any user-supplied held-out evaluation phrases

Example usage (Google Colab A100/L4 or local CUDA GPU):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u python/train_lm.py \\
    --vocab-json examples/sample_vocab.json \\
    --out-bin tiny_lm.bin \\
    --teacher Qwen/Qwen3-8B-Base \\
    --teacher2 tiiuae/Falcon3-7B-Base \\
    --teacher-dtype bf16 \\
    --max-single-prefixes 52000 \\
    --max-multi-prefixes 18000 \\
    --distill-batch-size 64 \\
    --epochs 28 \\
    --qat-epochs 6
"""
import argparse
import gc
import json
import math
import os
import random
import re
import struct
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MAGIC = b"AACL"
FORMAT_VERSION = 2
MAX_SEQ_LEN = 32

BOGUS_SINGLE_LETTERS = set("bcdefghjklmnopqrstuvwxyz")
TELEGRAPHIC_DROP = {"a", "an", "the", "to", "is", "am", "are", "of", "some"}

CONTEXT_TAG_PROMPTS = {
    "<morning>": "Morning routine at home. ",
    "<midday>": "Midday lunch routine. ",
    "<afternoon>": "Afternoon activity. ",
    "<evening>": "Evening dinner and wind-down. ",
    "<night>": "Late evening at home. ",
    "<mealtime>": "Mealtime eating and drinking. ",
    "<playtime>": "Playtime with toys and games. ",
    "<school>": "At school in the classroom. ",
    "<social>": "Talking with family and friends. ",
    "<bedtime>": "Bedtime getting ready for sleep. ",
}

_CONTRACTION_FIXES = [
    (re.compile(r"\bdo\s+n\s*'\s*t\b"), "don't"),
    (re.compile(r"\bca\s+n\s*'\s*t\b"), "can't"),
    (re.compile(r"\bwo\s+n\s*'\s*t\b"), "won't"),
    (re.compile(r"\bdid\s+n\s*'\s*t\b"), "didn't"),
    (re.compile(r"\bdoes\s+n\s*'\s*t\b"), "doesn't"),
    (re.compile(r"\bis\s+n\s*'\s*t\b"), "isn't"),
    (re.compile(r"\bare\s+n\s*'\s*t\b"), "aren't"),
    (re.compile(r"\bwas\s+n\s*'\s*t\b"), "wasn't"),
    (re.compile(r"\bwere\s+n\s*'\s*t\b"), "weren't"),
    (re.compile(r"\bwould\s+n\s*'\s*t\b"), "wouldn't"),
    (re.compile(r"\bcould\s+n\s*'\s*t\b"), "couldn't"),
    (re.compile(r"\bshould\s+n\s*'\s*t\b"), "shouldn't"),
    (re.compile(r"\b([a-z]+)\s+n\s*'\s*t\b"), r"\1n't"),
    (re.compile(r"\b([a-z]+)\s*'\s*(m|s|re|ve|ll|d|t)\b"), r"\1'\2"),
]

TAG_KEYWORDS = {
    "<morning>": {"morning", "breakfast", "cereal", "pancake", "toast", "eggs", "backpack", "bus", "awake", "dressed"},
    "<mealtime>": {
        "eat", "eating", "drink", "drinking", "hungry", "thirsty", "food", "snack", "lunch",
        "dinner", "breakfast", "water", "milk", "juice", "apple", "banana", "pizza", "cookie",
        "sandwich", "cup", "spoon", "fork", "napkin", "bite",
    },
    "<playtime>": {
        "play", "playing", "toy", "toys", "ball", "blocks", "bubbles", "swing", "slide",
        "puzzle", "game", "park", "playground", "outside", "bike", "truck", "doll", "train",
        "crayons", "turn",
    },
    "<school>": {
        "school", "teacher", "class", "classroom", "pencil", "paper", "desk", "recess",
        "library", "homework", "read", "book", "bus", "backpack",
    },
    "<social>": {
        "hi", "hello", "bye", "goodbye", "please", "thank", "sorry", "welcome", "friend",
        "friends", "hug", "love", "miss", "nice", "happy", "sad", "mad", "excited",
    },
    "<bedtime>": {
        "bed", "bedtime", "sleep", "sleepy", "tired", "night", "bath", "shower", "pajamas",
        "teeth", "brush", "blanket", "pillow", "story", "nap", "rest",
    },
}


def normalize_tokens(text: str):
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    for pat, repl in _CONTRACTION_FIXES:
        text = pat.sub(repl, text)
    raw = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    out = []
    for t in raw:
        t = t.strip("'")
        if not t or t in BOGUS_SINGLE_LETTERS:
            continue
        out.append(t)
    return out


def make_telegraphic(tokens):
    reduced = [t for t in tokens if t not in TELEGRAPHIC_DROP]
    if len(reduced) < 2 or reduced == tokens:
        return None
    return reduced


def infer_context_tag(tokens, rng):
    tset = set(tokens)
    matches = [tag for tag, kws in TAG_KEYWORDS.items() if tset & kws]
    if not matches:
        return None
    return rng.choice(matches)


def load_held_out_exclusions(vocab_data: dict, held_out_path: str | None) -> set[str]:
    """Collect normalized held-out phrases from vocab JSON and optional external file."""
    phrases = list(vocab_data.get("excludedBenchmarkPhrases", []))
    if held_out_path:
        with open(held_out_path, encoding="utf-8") as f:
            if held_out_path.endswith(".json"):
                raw = json.load(f)
                if isinstance(raw, list):
                    phrases.extend(str(p) for p in raw)
                elif isinstance(raw, dict):
                    for key in ("excludedBenchmarkPhrases", "held_out", "phrases"):
                        if isinstance(raw.get(key), list):
                            phrases.extend(str(p) for p in raw[key])
            else:
                phrases.extend(line.strip() for line in f if line.strip())

    excluded_norm = set()
    for p in phrases:
        toks = normalize_tokens(p)
        if toks:
            excluded_norm.add(" ".join(toks))
    return excluded_norm


def build_pragmatic_corpus(vocab_data, excluded_norm_set, seed=42):
    """Build optional structured everyday conversational templates from category word lists.

    Gracefully skips any template group whose category word list is empty in a custom vocab JSON.
    Strictly excludes every normalized utterance in `excluded_norm_set`.
    """
    rng = random.Random(seed)
    page_words = vocab_data.get("pageWords", {})
    word_set = set(vocab_data["vocab"])

    def page_singles(names, fallback=()):
        out = []
        for n in names:
            for w in page_words.get(n, []):
                if w in word_set and " " not in w and w not in BOGUS_SINGLE_LETTERS:
                    out.append(w)
        for w in fallback:
            if w in word_set and " " not in w and w not in BOGUS_SINGLE_LETTERS:
                out.append(w)
        return sorted(set(out))

    foods = page_singles(
        ["Food", "Fruits & Veggies", "Meals & Snacks", "Fruits", "Vegetables",
         "Snacks", "Sweets & Desserts", "Bread & Grains", "Meat & Protein", "Dairy"],
        fallback=["apple", "banana", "pizza", "cookie", "snack", "food", "cereal", "bread"],
    )
    drinks = page_singles(
        ["Drinks"],
        fallback=["water", "milk", "juice", "tea", "soda", "lemonade", "smoothie", "cocoa"],
    )
    places = page_singles(
        ["Places", "Community", "Places in the Community", "Outdoors & Camping"],
        fallback=["home", "school", "park", "outside", "bathroom", "bed", "store"],
    )
    toys = page_singles(
        ["Toys", "Toys & Games", "Sports & Play", "Sports", "Music & Arts", "Art & Crafts"],
        fallback=["ball", "book", "blocks", "game", "music", "toy"],
    )
    feelings = page_singles(
        ["Feelings", "More Feelings", "Emotions & Behavior"],
        fallback=["happy", "sad", "tired", "hungry", "thirsty", "excited", "sleepy"],
    )
    body_parts = page_singles(["Body", "Body Parts", "Body Detailed"], fallback=["head", "hand", "stomach"])
    people = page_singles(["People", "Jobs & Helpers", "Jobs"], fallback=["mom", "dad", "teacher", "friend"])
    actions = page_singles(
        ["Actions", "More Actions", "Verbs: Movement", "Verbs: Daily",
         "Verbs: Communication", "Verbs: Thinking", "Verbs: Making", "Verbs: Social & Play"],
        fallback=["eat", "drink", "play", "go", "help", "read", "sleep", "stop"],
    )
    clothing = page_singles(["Clothing", "Clothing: More"], fallback=["coat", "shoes", "hat"])
    animals = page_singles(["Animals", "Pets", "Farm Animals", "Wild Animals", "Sea Animals", "Birds"], fallback=["dog", "cat"])
    descriptors = page_singles(
        ["Descriptors", "More Descriptors", "Adjectives: Size & Shape", "Adjectives: Texture & Condition", "Colors"],
        fallback=["good", "hot", "cold", "loud", "big"],
    )
    household = page_singles(
        ["Household", "Bedroom", "Bathroom", "Living Room", "Furniture & Appliances", "Kitchen & Cooking"],
        fallback=["door", "light", "bed", "table"],
    )
    school = page_singles(["School", "School Supplies", "Classroom", "Subjects"], fallback=["book", "school", "teacher"])

    single_items = []
    multi_items = []

    def is_excluded(toks):
        return " ".join(toks) in excluded_norm_set

    def add_sent(s: str, copies: int = 1, tag=None):
        toks = normalize_tokens(s)
        if len(toks) < 2 or len(toks) > 13 or is_excluded(toks):
            return
        for _ in range(copies):
            single_items.append((tag, toks))

    def add_pair(prev_s: str, reply_s: str, copies: int = 1, tag=None):
        pt = normalize_tokens(prev_s)
        rt = normalize_tokens(reply_s)
        if len(pt) < 2 or len(rt) < 1 or len(pt) > 14 or len(rt) > 13:
            return
        if is_excluded(pt) or is_excluded(rt):
            return
        for _ in range(copies):
            multi_items.append((tag, pt, rt))

    core_foods = [w for w in [
        "apple", "banana", "pizza", "cookie", "cracker", "cheese", "bread", "chicken",
        "pasta", "snack", "sandwich", "cereal", "yogurt", "rice", "soup", "fruit",
        "cake", "chips", "eggs", "toast", "grapes", "strawberries", "pancake", "muffin",
    ] if w in word_set]
    breakfast_foods = [w for w in ["cereal", "pancake", "toast", "eggs", "banana", "yogurt", "muffin", "milk", "juice", "water"] if w in word_set]
    core_drinks = [w for w in ["water", "milk", "juice", "lemonade", "tea", "soda"] if w in word_set]
    core_toys = [w for w in ["ball", "book", "blocks", "bubbles", "swing", "slide", "puzzle", "game", "music", "bike", "toy"] if w in word_set]
    core_places = [w for w in ["home", "school", "park", "outside", "bathroom", "bed", "store", "playground", "kitchen", "library"] if w in word_set]
    core_feelings = [w for w in ["happy", "sad", "tired", "hungry", "thirsty", "mad", "angry", "scared", "excited", "sick", "bored", "good", "okay", "sleepy"] if w in word_set]
    core_people = [w for w in ["mom", "dad", "teacher", "friend", "sister", "brother", "grandma", "grandpa", "doctor"] if w in word_set]

    def pick_w(core_list, full_list):
        if core_list and (not full_list or rng.random() < 0.75):
            return rng.choice(core_list)
        if full_list:
            return rng.choice(full_list)
        return None

    # 1. Core requests + telegraphic + routine-tagged variants
    for _ in range(2800):
        f = pick_w(core_foods, foods)
        d = pick_w(core_drinks, drinks)
        if f and d:
            add_sent(rng.choice([
                f"i want {f}", f"i want some {f}", f"i want more {f}", f"i want to eat {f}",
                f"want eat {f}", f"more {f} please", f"eat {f} please",
                f"can i have {f}", f"can i have some {f}", f"i like {f}", f"i don't like {f}",
                f"i want {d}", f"i want to drink {d}", f"want drink {d}", f"more drink {d}",
                f"can i have some {d}", f"more {d} please",
            ]), tag="<mealtime>" if rng.random() < 0.45 else None)
        t = pick_w(core_toys, toys)
        p = pick_w(core_places, places)
        a = rng.choice(actions) if actions else None
        cands = []
        if t:
            cands.extend([
                f"i want to play with {t}", f"want play {t}", f"can i play with {t}",
                f"where is my {t}", f"i like my {t}", f"play {t} please",
            ])
        if p:
            cands.extend([
                f"i want to go to {p}", f"i want to go to the {p}", f"go {p} please",
                f"can we go to the {p}", f"let's go to the {p}",
            ])
        if a:
            cands.extend([
                f"i want to {a}", f"want {a}", f"i need to {a}", f"can i {a}", f"let me {a}",
                f"help me {a}", f"do you want to {a}", f"i like to {a}", f"i don't want to {a}",
            ])
        if cands:
            add_sent(rng.choice(cands), tag="<playtime>" if rng.random() < 0.35 else None)

    # 1b. Time-of-day & routine contextual sentences
    for _ in range(900):
        bf = rng.choice(breakfast_foods) if breakfast_foods else (foods[0] if foods else "food")
        add_sent(rng.choice([
            f"i want {bf}", f"i want {bf} please", f"can i have {bf}",
            "good morning", "i am awake", "time for breakfast", "put on my coat",
            "where is my backpack", "time for school", "get dressed please",
        ]), tag="<morning>")
    for _ in range(900):
        add_sent(rng.choice([
            "i am tired", "i feel sleepy", "i want water", "read a story",
            "take a bath", "put on pajamas", "brush my teeth", "good night",
            "turn off the light", "i need my blanket", "go to sleep", "hug please",
        ]), tag=rng.choice(["<bedtime>", "<evening>", "<night>"]))
    if school:
        for _ in range(800):
            sc = rng.choice(school)
            add_sent(rng.choice([
                f"i need my {sc}", f"where is my {sc}", "i need help teacher",
                "can i have a turn", "i need a break", "bathroom please",
                "i am finished", "all done with work", "time for recess", "my turn next",
            ]), tag="<school>")
    for _ in range(700):
        fl = pick_w(core_feelings, feelings)
        pe = pick_w(core_people, people)
        social_cands = [
            "thank you very much", "you're welcome", "can we play", "that's funny",
            "look at this", "come with me", "nice to see you",
        ]
        if pe:
            social_cands.extend([f"hi {pe}", f"bye {pe}", f"how are you {pe}"])
        if fl:
            social_cands.append(f"i feel {fl}")
        add_sent(rng.choice(social_cands), tag="<social>")

    # 2. Feelings, sensory & health
    sensory = [w for w in ["loud", "bright", "hot", "cold", "tight", "itchy", "sticky", "wet", "dark", "fast", "heavy", "hard", "soft", "noisy"] if w in word_set]
    for _ in range(1800):
        fl = pick_w(core_feelings, feelings)
        bp = rng.choice(body_parts) if body_parts else None
        sn = rng.choice(sensory) if sensory else None
        cands = ["i feel sick today", "i don't feel well", "i need medicine", "i need a doctor"]
        if fl:
            cands.extend([
                f"i feel {fl}", f"i am {fl}", f"i'm {fl}", f"i am very {fl}",
                f"i'm not {fl}", f"i am not {fl}", f"are you {fl}",
            ])
        if bp:
            cands.extend([f"my {bp} hurts", f"my {bp} is sore", f"hurt my {bp}"])
        if sn:
            cands.extend([f"it is too {sn}", f"that is too {sn}", f"it's too {sn}", f"no {sn}", f"too {sn} please"])
        add_sent(rng.choice(cands))

    # 3. Safety, refusal, advocacy & boundaries
    safety_utterances = [
        "don't touch me", "don't touch my body", "stop touching me",
        "don't do that", "stop doing that right now", "stop it now", "leave me alone",
        "i don't like that", "i don't want to", "no stop", "get away",
        "that hurts me", "you hurt me", "it hurts here", "call mom", "call dad",
        "get a teacher", "i need help now", "help me get out", "i want to leave",
        "i am scared", "i feel unsafe", "do not touch",
    ]
    for s in safety_utterances:
        add_sent(s, copies=18)

    # 4. Daily routines, people, clothing, objects, animals
    for _ in range(2000):
        cands = []
        pe = pick_w(core_people, people)
        if pe:
            cands.extend([f"where is {pe}", f"i want {pe}", f"call {pe}", f"play with {pe}", f"{pe} help me"])
        if clothing:
            cl = rng.choice(clothing)
            cands.extend([f"put on my {cl}", f"take off my {cl}", f"where are my {cl}"])
        if household:
            hh = rng.choice(household)
            cands.extend([f"open the {hh}", f"close the {hh}", f"turn on the {hh}", f"turn off the {hh}"])
        if animals and descriptors:
            an, ds = rng.choice(animals), rng.choice(descriptors)
            cands.extend([f"look at the {ds} {an}", f"i see a {ds} {an}", f"the {an} is {ds}"])
        if school:
            sc = rng.choice(school)
            cands.extend([f"i need my {sc}", f"where is my {sc}"])
        if cands:
            add_sent(rng.choice(cands))

    # 5. Multi-turn <sep> choice & conversational continuity pairs
    choice_pools = [p for p in [core_foods, foods, core_drinks, drinks, core_toys, toys, core_places, places] if len(p) >= 2]
    if choice_pools:
        for _ in range(3600):
            pool = rng.choice(choice_pools)
            a, b = rng.sample(pool, 2)
            chosen = rng.choice([a, b])
            q_tmpl = rng.choice([
                f"do you want {a} or {b}", f"would you like {a} or {b}",
                f"should we have {a} or {b}", f"want {a} or {b}",
            ])
            r_tmpl = rng.choice([
                f"i want {chosen}", f"want {chosen}", f"{chosen} please",
                f"i like {chosen}", f"can i have {chosen}", f"more {chosen}", f"{chosen}",
            ])
            add_pair(q_tmpl, r_tmpl, copies=1)

    for _ in range(2400):
        fl = pick_w(core_feelings, feelings)
        pl = pick_w(core_places, places)
        pe = pick_w(core_people, people)
        f = pick_w(core_foods, foods)
        d = pick_w(core_drinks, drinks)
        bp = rng.choice(body_parts) if body_parts else None
        t = pick_w(core_toys, toys)
        pairs = [
            ("are you ready", rng.choice(["yes i am ready", "no not yet", "wait a minute"])),
            ("do you want more", rng.choice(["yes more please", "no all done", "more please"])),
            ("are you all done", rng.choice(["yes all done", "no not done", "want more"])),
            ("i feel tired", rng.choice(["i need a break", "i want to rest", "go to bed"])),
            ("it is too loud", rng.choice(["i need a break", "turn it down", "i want to leave"])),
        ]
        if fl:
            pairs.extend([("how are you feeling", f"i feel {fl}"), ("are you feeling okay", f"i feel {fl}")])
        if pl:
            pairs.extend([("where should we go", f"i want to go to {pl}"), ("where are you going", f"go to {pl}")])
        if pe:
            pairs.append(("who do you want to see", f"i want {pe}"))
        if f:
            pairs.extend([("what do you want to eat", f"i want {f}"), ("i am hungry", f"i want {f}")])
        if d:
            pairs.extend([("what do you want to drink", f"i want {d}"), ("i am thirsty", f"i want {d}")])
        if t:
            pairs.append(("what do you want to play", f"i want to play {t}"))
        if bp:
            pairs.append(("where does it hurt", f"my {bp} hurts"))
        q, r = rng.choice(pairs)
        add_pair(q, r, copies=1)

    return single_items, multi_items


def load_real_spoken_corpora(vocab_set, excluded_norm_set, seed=42):
    """Download public spoken child, family, and everyday conversational corpora from Hugging Face.

    Sources:
      1. cambridge-climb/BabyLM `aochildes.txt` (North American CHILDES parent-child transcripts)
      2. cambridge-climb/BabyLM `bnc_spoken.txt` (spoken English)
      3. Estwld/empathetic_dialogues_llm (multi-turn emotional & everyday conversations)
      4. roskoN/dailydialog (everyday dialogue turns)
      5. bavard/personachat_truecased (conversational turn pairs)
      6. roneneldan/TinyStories (child-friendly direct speech)

    Strictly excludes every normalized utterance in `excluded_norm_set`.
    """
    rng = random.Random(seed)
    childes_sents, childes_pairs = [], []
    convo_sents, dialogue_sents, real_pairs = [], [], []
    seen_single, seen_pair = set(), set()

    def is_usable(toks, min_len=2, max_len=13, min_in_vocab_ratio=0.80):
        if len(toks) < min_len or len(toks) > max_len:
            return False
        in_v = sum(1 for t in toks if t in vocab_set)
        return (in_v / len(toks)) >= min_in_vocab_ratio and toks[-1] in vocab_set

    def consider_single(chunk: str, bucket: str):
        toks = normalize_tokens(chunk)
        if not is_usable(toks, min_len=2, max_len=13, min_in_vocab_ratio=0.82):
            return
        norm = " ".join(toks)
        if norm in excluded_norm_set or norm in seen_single:
            return
        seen_single.add(norm)
        tag = infer_context_tag(toks, rng) if rng.random() < 0.30 else None
        if bucket == "childes":
            childes_sents.append((tag, toks))
        elif bucket == "convo":
            convo_sents.append((tag, toks))
        else:
            dialogue_sents.append((tag, toks))

    def consider_pair(prev_chunk: str, reply_chunk: str, is_childes: bool = False):
        pt = normalize_tokens(prev_chunk)
        rt = normalize_tokens(reply_chunk)
        if not is_usable(pt, min_len=2, max_len=14, min_in_vocab_ratio=0.78):
            return
        if not is_usable(rt, min_len=2, max_len=13, min_in_vocab_ratio=0.85):
            return
        pn, rn = " ".join(pt), " ".join(rt)
        if pn in excluded_norm_set or rn in excluded_norm_set or pn == rn:
            return
        key = (pn, rn)
        if key in seen_pair:
            return
        seen_pair.add(key)
        tag = infer_context_tag(pt + rt, rng) if rng.random() < 0.25 else None
        if is_childes:
            childes_pairs.append((tag, pt, rt))
        else:
            real_pairs.append((tag, pt, rt))

    try:
        from huggingface_hub import hf_hub_download

        try:
            print("Loading cambridge-climb/BabyLM clean/100M/aochildes.txt (CHILDES)...")
            cpath = hf_hub_download("cambridge-climb/BabyLM", "clean/100M/aochildes.txt", repo_type="dataset")
            with open(cpath, encoding="utf-8", errors="ignore") as f:
                prev_utt = None
                for line_idx, line in enumerate(f):
                    if line_idx == 0:
                        continue
                    for sub in [s.strip() for s in re.split(r"[.!?;:\n]+", line) if s.strip()]:
                        consider_single(sub, "childes")
                        if prev_utt is not None:
                            consider_pair(prev_utt, sub, is_childes=True)
                        prev_utt = sub
                    if len(childes_sents) >= 120000:
                        break
        except Exception as e:
            print(f"Warning: CHILDES skipped ({e})")

        try:
            print("Loading cambridge-climb/BabyLM clean/100M/bnc_spoken.txt...")
            bpath = hf_hub_download("cambridge-climb/BabyLM", "clean/100M/bnc_spoken.txt", repo_type="dataset")
            with open(bpath, encoding="utf-8", errors="ignore") as f:
                for line_idx, line in enumerate(f):
                    if line_idx == 0:
                        continue
                    for sub in re.split(r"[.!?;:\n]+", line):
                        sub = sub.strip()
                        if sub and len(sub) <= 90:
                            consider_single(sub, "convo")
                    if len(convo_sents) >= 50000:
                        break
        except Exception as e:
            print(f"Warning: BNC spoken skipped ({e})")

        try:
            import pyarrow.parquet as pq
            for pname in ["data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"]:
                print(f"Loading Estwld/empathetic_dialogues_llm {pname}...")
                epath = hf_hub_download("Estwld/empathetic_dialogues_llm", pname, repo_type="dataset")
                tbl = pq.read_table(epath, columns=["conversations"])
                for conv in tbl["conversations"].to_pylist():
                    if not isinstance(conv, list):
                        continue
                    prev_sub = None
                    for turn in conv:
                        txt = (turn.get("content") or "") if isinstance(turn, dict) else ""
                        subs = [s.strip() for s in re.split(r"[.!?;:\n]+", txt) if s.strip()]
                        for sub in subs:
                            consider_single(sub, "convo")
                        if prev_sub and subs:
                            consider_pair(prev_sub, subs[0], is_childes=False)
                        prev_sub = subs[-1] if subs else None
        except Exception as e:
            print(f"Warning: EmpatheticDialogues skipped ({e})")

        for zname in ["train.zip", "validation.zip"]:
            try:
                print(f"Loading roskoN/dailydialog {zname}...")
                zpath = hf_hub_download("roskoN/dailydialog", zname, repo_type="dataset")
                with zipfile.ZipFile(zpath, "r") as zf:
                    for member in zf.namelist():
                        if not member.endswith(".txt"):
                            continue
                        if "dialogues_text" not in member and not member.endswith("train.txt") and not member.endswith("validation.txt"):
                            continue
                        text = zf.read(member).decode("utf-8", errors="ignore")
                        for line in text.splitlines():
                            turns = [t.strip() for t in line.split("__eou__") if t.strip()]
                            for idx, turn in enumerate(turns):
                                subs = [s.strip() for s in re.split(r"[.!?;:\n]+", turn) if s.strip()]
                                for sub in subs:
                                    consider_single(sub, "convo")
                                if idx > 0 and subs:
                                    psubs = [s.strip() for s in re.split(r"[.!?;:\n]+", turns[idx - 1]) if s.strip()]
                                    if psubs:
                                        consider_pair(psubs[-1], subs[0], is_childes=False)
            except Exception as e:
                print(f"Warning: DailyDialog {zname} skipped ({e})")

        for jname in ["personachat_truecased_full_train.json", "personachat_truecased_full_valid.json"]:
            try:
                print(f"Loading bavard/personachat_truecased {jname}...")
                jpath = hf_hub_download("bavard/personachat_truecased", jname, repo_type="dataset")
                pdata = json.load(open(jpath, encoding="utf-8", errors="ignore"))
                for row in (pdata if isinstance(pdata, list) else []):
                    if not isinstance(row, dict):
                        continue
                    hist = row.get("history", []) or []
                    cands = row.get("candidates", []) or []
                    reply = cands[-1] if cands else None
                    for utt in hist:
                        if isinstance(utt, str):
                            for sub in re.split(r"[.!?;:\n]+", utt):
                                consider_single(sub, "convo")
                    if isinstance(reply, str):
                        rsubs = [s.strip() for s in re.split(r"[.!?;:\n]+", reply) if s.strip()]
                        for sub in rsubs:
                            consider_single(sub, "convo")
                        if hist and isinstance(hist[-1], str) and rsubs:
                            hsubs = [s.strip() for s in re.split(r"[.!?;:\n]+", hist[-1]) if s.strip()]
                            if hsubs:
                                consider_pair(hsubs[-1], rsubs[0], is_childes=False)
            except Exception as e:
                print(f"Warning: PersonaChat {jname} skipped ({e})")

        for fname in ["TinyStoriesV2-GPT4-valid.txt"]:
            try:
                print(f"Loading roneneldan/TinyStories {fname}...")
                path = hf_hub_download("roneneldan/TinyStories", fname, repo_type="dataset")
                with open(path, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        for q in re.findall(r'"([^"]{3,140})"', line):
                            for sub in re.split(r"[.!?;:]+", q):
                                consider_single(sub, "dialogue")
                        if len(dialogue_sents) >= 35000:
                            break
            except Exception as e:
                print(f"Warning: TinyStories skipped ({e})")
    except Exception as e:
        print(f"Warning: external corpora step failed ({e})")

    rng.shuffle(childes_sents)
    rng.shuffle(convo_sents)
    rng.shuffle(dialogue_sents)
    rng.shuffle(childes_pairs)
    rng.shuffle(real_pairs)

    single_take = childes_sents[:95000] + convo_sents[:75000] + dialogue_sents[:25000]
    pair_take = childes_pairs[:25000] + real_pairs[:35000]
    print(
        f"Collected CHILDES={len(childes_sents)} (pairs={len(childes_pairs)}), "
        f"realConvo={len(convo_sents)} (pairs={len(real_pairs)}), childDialogue={len(dialogue_sents)} -> "
        f"using {len(single_take)} single + {len(pair_take)} multi-turn items."
    )
    return single_take, pair_take


def fake_quantize_per_row_int8(weight: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        max_abs = weight.abs().amax(dim=1, keepdim=True)
        scales = torch.where(max_abs > 1e-8, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(weight / scales), -127.0, 127.0) * scales
    return weight + (q - weight).detach()


def q_linear(x: torch.Tensor, weight: torch.Tensor, bias, qat: bool) -> torch.Tensor:
    w = fake_quantize_per_row_int8(weight) if qat else weight
    return F.linear(x, w, bias)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def build_rope_cache(max_seq_len: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(0, max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    s = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class CausalSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=True)
        self.ln2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal_mask, rope_cos, rope_sin, qat: bool = False):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = q_linear(h, self.wqkv.weight, self.wqkv.bias, qat)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(causal_mask[:T, :T] == 0, float("-inf"))
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(q_linear(out, self.wo.weight, self.wo.bias, qat))

        h2 = self.ln2(x)
        gate = F.silu(q_linear(h2, self.w_gate.weight, None, qat))
        up = q_linear(h2, self.w_up.weight, None, qat)
        x = x + self.drop(q_linear(gate * up, self.w_down.weight, None, qat))
        return x


class TinyClosedVocabLM(nn.Module):
    """Compact causal Transformer exporting to the AACL v2 binary format."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, max_seq_len: int, dropout: float = 0.08):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.sem_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.sem_proj.weight)
        self.blocks = nn.ModuleList([CausalSwiGLUBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_seq_len, max_seq_len)))
        cos, sin = build_rope_cache(max_seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def semantic_unit_embeddings(self, qat: bool = False):
        emb_w = fake_quantize_per_row_int8(self.token_embed.weight) if qat else self.token_embed.weight
        proj_w = fake_quantize_per_row_int8(self.sem_proj.weight) if qat else self.sem_proj.weight
        return F.normalize(F.linear(emb_w, proj_w), dim=-1)

    def forward(self, input_ids, qat: bool = False):
        emb_w = fake_quantize_per_row_int8(self.token_embed.weight) if qat else self.token_embed.weight
        x = F.embedding(input_ids, emb_w)
        for block in self.blocks:
            x = block(x, self.causal_mask, self.rope_cos, self.rope_sin, qat=qat)
        x = self.ln_f(x)
        return F.linear(x, emb_w, self.out_bias)


def write_quantized_matrix(f, tensor: torch.Tensor):
    arr = tensor.detach().cpu().float().numpy()
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    f.write(scales.tobytes())
    f.write(q.tobytes())


def write_float32_array(f, tensor: torch.Tensor):
    f.write(tensor.detach().cpu().float().numpy().astype(np.float32).tobytes())


def export_aacl_v2_binary(model: TinyClosedVocabLM, vocab, bos_id: int, unk_id: int, sep_id: int, out_path: str):
    model.eval()
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(
            "<10I",
            FORMAT_VERSION,
            model.vocab_size,
            model.d_model,
            model.n_layers,
            model.n_heads,
            model.d_ff,
            model.max_seq_len,
            bos_id,
            unk_id,
            sep_id,
        ))
        for w in vocab:
            b = w.encode("utf-8")
            f.write(struct.pack("<H", len(b)))
            f.write(b)

        write_quantized_matrix(f, model.token_embed.weight)
        write_quantized_matrix(f, model.sem_proj.weight)
        for blk in model.blocks:
            write_float32_array(f, blk.ln1.weight)
            write_quantized_matrix(f, blk.wqkv.weight)
            write_float32_array(f, blk.wqkv.bias)
            write_quantized_matrix(f, blk.wo.weight)
            write_float32_array(f, blk.wo.bias)
            write_float32_array(f, blk.ln2.weight)
            write_quantized_matrix(f, blk.w_gate.weight)
            write_quantized_matrix(f, blk.w_up.weight)
            write_quantized_matrix(f, blk.w_down.weight)
        write_float32_array(f, model.ln_f.weight)
        write_float32_array(f, model.out_bias)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported AACL v2 binary: {out_path} ({size_kb:.1f} KB / {size_kb / 1024.0:.2f} MB)")


def fmt_words(pref):
    formatted = []
    for idx, w in enumerate(pref):
        if w == "i":
            w2 = "I"
        elif w.startswith("i'"):
            w2 = "I" + w[1:]
        elif idx == 0:
            w2 = w[0].upper() + w[1:]
        else:
            w2 = w
        formatted.append(w2)
    return " ".join(formatted)


def run_single_teacher_distill(
    teacher_name: str,
    vocab: list,
    word_to_id: dict,
    special_end: int,
    prefix_specs: list,
    d_model: int,
    device: torch.device,
    tdtype: torch.dtype,
    batch_size: int = 48,
    top_k_store: int = 32,
    temperature: float = 1.20,
):
    """Distills ONE base teacher over `prefix_specs`, covering single- and multi-subword words.

    Frees GPU VRAM completely before returning so a second diverse teacher can run sequentially.
    """
    t0 = time.time()
    print(f"\n=== Loading teacher {teacher_name} ({tdtype}) ===")
    tokenizer = AutoTokenizer.from_pretrained(teacher_name)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_name, dtype=tdtype).to(device)
    teacher.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    single_ids = []
    single_teacher_ids = []
    multi_by_first = defaultdict(list)
    total_multi = 0

    with torch.no_grad():
        emb_table = teacher.get_input_embeddings().weight.float().cpu()
        raw_vecs = torch.zeros((len(vocab), emb_table.shape[1]), dtype=torch.float32)
        for idx, word in enumerate(vocab):
            if idx < special_end or word.startswith("<") or word in BOGUS_SINGLE_LETTERS:
                continue
            tids = tokenizer.encode(" " + word, add_special_tokens=False)
            if not tids:
                tids = tokenizer.encode(word, add_special_tokens=False)
            if tids:
                raw_vecs[idx] = emb_table[tids].mean(dim=0)
            if len(tids) == 1:
                single_ids.append(idx)
                single_teacher_ids.append(tids[0])
            elif 2 <= len(tids) <= 3 and " " not in word:
                multi_by_first[tids[0]].append((idx, tuple(tids[1:])))
                total_multi += 1

        mean_vec = raw_vecs[special_end:].mean(dim=0, keepdim=True)
        centered = raw_vecs - mean_vec
        centered[:special_end] = 0.0
        _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
        proj = centered @ Vh[:d_model].T
        unit_semantic = proj / proj.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    print(
        f"[{teacher_name}] Mapped {len(single_ids)} single + {total_multi} multi = "
        f"{len(single_ids) + total_multi}/{len(vocab) - special_end} vocab words in {time.time() - t0:.1f}s."
    )

    single_id_t = torch.tensor(single_ids, dtype=torch.long, device=device)
    single_teacher_t = torch.tensor(single_teacher_ids, dtype=torch.long, device=device)
    multi_first_set = set(multi_by_first.keys())

    priority_multi_words = [
        "don't", "i'm", "it's", "that's", "can't", "won't", "what's", "let's",
        "didn't", "doesn't", "isn't", "aren't", "you're", "we're", "they're",
        "i'll", "i've", "he's", "she's",
    ]
    priority_first_tids = set()
    for w in priority_multi_words:
        if w in word_to_id:
            tids = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(tids) >= 2 and tids[0] in multi_by_first:
                priority_first_tids.add(tids[0])

    per_prefix_probs = [None] * len(prefix_specs)
    t_dist = time.time()

    with torch.no_grad():
        for start in range(0, len(prefix_specs), batch_size):
            batch = prefix_specs[start : start + batch_size]
            texts = []
            max_len = 38
            for is_multi, tag, pt, rt in batch:
                ctx_cue = CONTEXT_TAG_PROMPTS.get(tag, "") if tag else ""
                if is_multi:
                    max_len = 60
                    if rt:
                        texts.append(f'{ctx_cue}Partner: "{fmt_words(pt)}"\nReply: "{fmt_words(rt)}')
                    else:
                        texts.append(f'{ctx_cue}Partner: "{fmt_words(pt)}"\nReply: "')
                else:
                    texts.append(f'{ctx_cue}Spoken everyday sentence: "{fmt_words(rt)}')

            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            out = teacher(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
                logits_to_keep=1,
            )
            log_p_full = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            single_lp = log_p_full.index_select(dim=-1, index=single_teacher_t)

            top_first_ids = torch.topk(log_p_full, k=18, dim=-1).indices.cpu().tolist()
            sub_jobs = []
            for bi in range(len(batch)):
                triggered = (set(top_first_ids[bi]) & multi_first_set) | priority_first_tids
                for ftid in triggered:
                    flp = float(log_p_full[bi, ftid].item())
                    if flp < -5.2:
                        continue
                    sub_jobs.append((bi, ftid, flp, multi_by_first[ftid]))

            extra_scores = defaultdict(list)
            if sub_jobs:
                sub_chunk = 96
                step3_jobs = []
                inp_t = enc["input_ids"]
                mask_t = enc["attention_mask"]
                ones1 = torch.ones((1, 1), dtype=mask_t.dtype, device=device)
                for sc_start in range(0, len(sub_jobs), sub_chunk):
                    chunk = sub_jobs[sc_start : sc_start + sub_chunk]
                    b_idx = torch.tensor([j[0] for j in chunk], dtype=torch.long, device=device)
                    f_tids = torch.tensor([[j[1]] for j in chunk], dtype=torch.long, device=device)
                    sub_out = teacher(
                        input_ids=torch.cat([inp_t[b_idx], f_tids], dim=1),
                        attention_mask=torch.cat([mask_t[b_idx], ones1.expand(len(chunk), 1)], dim=1),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    sub_lp = F.log_softmax(sub_out.logits[:, -1, :].float(), dim=-1)
                    for ci, (bi, ftid, flp, cands) in enumerate(chunk):
                        for wid, rem in cands:
                            lp2 = float(sub_lp[ci, rem[0]].item())
                            if len(rem) == 1:
                                extra_scores[bi].append((wid, flp + lp2))
                            elif flp + lp2 > -6.5:
                                step3_jobs.append((bi, ftid, rem[0], flp + lp2, wid, rem[1]))
                if step3_jobs:
                    for sc_start in range(0, len(step3_jobs), sub_chunk):
                        chunk = step3_jobs[sc_start : sc_start + sub_chunk]
                        b_idx = torch.tensor([j[0] for j in chunk], dtype=torch.long, device=device)
                        ext = torch.tensor([[j[1], j[2]] for j in chunk], dtype=torch.long, device=device)
                        sub_out = teacher(
                            input_ids=torch.cat([inp_t[b_idx], ext], dim=1),
                            attention_mask=torch.cat([mask_t[b_idx], torch.ones((len(chunk), 2), dtype=mask_t.dtype, device=device)], dim=1),
                            use_cache=False,
                            logits_to_keep=1,
                        )
                        sub_lp = F.log_softmax(sub_out.logits[:, -1, :].float(), dim=-1)
                        for ci, (bi, _, _, lp12, wid, t3) in enumerate(chunk):
                            extra_scores[bi].append((wid, lp12 + float(sub_lp[ci, t3].item())))

            k_top = min(top_k_store + 6, single_lp.shape[-1])
            top_s_lp, top_s_loc = torch.topk(single_lp, k=k_top, dim=-1)
            top_s_ids = single_id_t[top_s_loc].cpu().numpy()
            top_s_lp_np = top_s_lp.cpu().numpy()

            for bi, (is_multi, tag, pt, rt) in enumerate(batch):
                last_w = rt[-1] if rt else None
                last_id = word_to_id.get(last_w, -1) if last_w else -1
                merged = {}
                for j in range(top_s_ids.shape[1]):
                    wid = int(top_s_ids[bi, j])
                    if wid == last_id or wid < special_end:
                        continue
                    merged[wid] = float(top_s_lp_np[bi, j])
                for wid, lp in extra_scores.get(bi, []):
                    if wid == last_id or wid < special_end:
                        continue
                    if wid not in merged or lp > merged[wid]:
                        merged[wid] = lp
                if len(merged) < 8:
                    continue
                ranked = sorted(merged.items(), key=lambda kv: -kv[1])[:top_k_store]
                lps = np.array([kv[1] for kv in ranked], dtype=np.float64) / temperature
                lps -= lps.max()
                probs = np.exp(lps)
                probs /= max(probs.sum(), 1e-9)
                per_prefix_probs[start + bi] = {kv[0]: float(p) for kv, p in zip(ranked, probs)}

            if (start // batch_size) % 60 == 0:
                print(f"  [{teacher_name}] distilled {min(start + batch_size, len(prefix_specs))}/{len(prefix_specs)} ({time.time() - t_dist:.1f}s)")

    del teacher, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"=== Finished {teacher_name} in {time.time() - t0:.1f}s ===")
    return unit_semantic, per_prefix_probs


def main():
    parser = argparse.ArgumentParser(description="Train & distill an AACL v2 closed-vocabulary Transformer.")
    parser.add_argument("--vocab-json", required=True, help="JSON file with `vocab` list and optional `pageWords` / `excludedBenchmarkPhrases`.")
    parser.add_argument("--held-out", default=None, help="Optional JSON list or newline-delimited text file of held-out utterances to strictly exclude.")
    parser.add_argument("--out-bin", required=True, help="Output path for the quantized AACL v2 binary.")
    parser.add_argument("--teacher", default="auto", help="Primary HF teacher model ID (or 'auto').")
    parser.add_argument("--teacher2", default="auto", help="Optional second HF teacher model ID for 2-teacher ensemble (or '' / 'auto').")
    parser.add_argument("--teacher-dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--skip-hf-corpora", action="store_true", help="Skip downloading Hugging Face spoken corpora (use pragmatic templates only).")
    parser.add_argument("--max-single-prefixes", type=int, default=52000)
    parser.add_argument("--max-multi-prefixes", type=int, default=18000)
    parser.add_argument("--distill-batch-size", type=int, default=48)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--qat-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}, {vram_gb:.1f} GB VRAM)")

    if args.teacher == "auto":
        if vram_gb >= 36.0:
            args.teacher = "Qwen/Qwen3-14B-Base"
            args.teacher2 = "tiiuae/Falcon3-10B-Base" if args.teacher2 == "auto" else args.teacher2
        elif vram_gb >= 20.0:
            args.teacher = "Qwen/Qwen3-8B-Base"
            args.teacher2 = "tiiuae/Falcon3-7B-Base" if args.teacher2 == "auto" else args.teacher2
            args.distill_batch_size = min(args.distill_batch_size, 32)
        else:
            args.teacher = "Qwen/Qwen2.5-3B"
            args.teacher2 = ""
            args.teacher_dtype = "fp16"
    elif args.teacher2 == "auto":
        args.teacher2 = ""

    print(f"Teacher ensemble: T1={args.teacher} | T2={args.teacher2 or 'None'} | dtype={args.teacher_dtype}")

    with open(args.vocab_json, encoding="utf-8") as f:
        vocab_data = json.load(f)
    vocab = vocab_data["vocab"]
    word_to_id = {w: i for i, w in enumerate(vocab)}
    bos_id = word_to_id["<bos>"]
    unk_id = word_to_id["<unk>"]
    sep_id = word_to_id["<sep>"]
    special_end = sum(1 for w in vocab if w.startswith("<"))
    vocab_set = set(vocab[special_end:])

    excluded_norm = load_held_out_exclusions(vocab_data, args.held_out)
    print(f"Loaded vocab={len(vocab)} (special_end={special_end}, context_tags={max(0, special_end - 3)}), excluding {len(excluded_norm)} held-out phrases.")

    prag_single, prag_multi = build_pragmatic_corpus(vocab_data, excluded_norm)
    if args.skip_hf_corpora:
        nat_single, nat_multi = [], []
    else:
        nat_single, nat_multi = load_real_spoken_corpora(vocab_set, excluded_norm)

    all_single = prag_single + nat_single
    all_multi = prag_multi * 2 + nat_multi
    random.shuffle(all_single)
    random.shuffle(all_multi)
    print(f"Total corpus: single={len(all_single)} (prag={len(prag_single)}, nat={len(nat_single)}), multi={len(all_multi)}")

    stop_words = {
        "i", "you", "me", "my", "it", "a", "an", "the", "he", "she", "we", "they", "this", "that",
        "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "with", "and", "or",
        "not", "no", "yes", "do", "does", "did", "can", "will", "would", "have", "has", "had",
        "want", "need", "go", "get", "make", "very", "too", "so", "just", "now", "here", "there",
    }
    topic_pairs = []
    for _, sent in all_single:
        content = [word_to_id[w] for w in sent if w not in stop_words and w in word_to_id]
        if len(content) >= 2:
            for i in range(len(content)):
                for j in range(i + 1, min(len(content), i + 4)):
                    if content[i] != content[j]:
                        topic_pairs.append((content[i], content[j]))
    for _, pt, rt in all_multi:
        pc = [word_to_id[w] for w in pt if w not in stop_words and w in word_to_id]
        rc = [word_to_id[w] for w in rt if w not in stop_words and w in word_to_id]
        for a in pc[:4]:
            for b in rc[:4]:
                if a != b:
                    topic_pairs.append((a, b))
    random.shuffle(topic_pairs)
    topic_pairs = topic_pairs[:180000]
    topic_a = torch.tensor([p[0] for p in topic_pairs], dtype=torch.long)
    topic_b = torch.tensor([p[1] for p in topic_pairs], dtype=torch.long)
    print(f"Built {len(topic_pairs)} topical co-occurrence pairs.")

    single_counts = defaultdict(int)
    for tag, sent in all_single[:180000]:
        for end in range(1, min(len(sent), 10) + 1):
            single_counts[(tag, tuple(sent[:end]))] += 1
        tele = make_telegraphic(sent)
        if tele:
            for end in range(2, min(len(tele), 6) + 1):
                single_counts[(None, tuple(tele[:end]))] += 1

    for w in vocab[special_end:]:
        if " " not in w and w not in BOGUS_SINGLE_LETTERS:
            single_counts[(None, (w,))] += 1

    extra_stems = [
        ("i", "need"), ("i", "need", "a"), ("i", "need", "the"), ("i", "need", "to"), ("i", "need", "my"),
        ("i", "want"), ("i", "want", "a"), ("i", "want", "the"), ("i", "want", "to"), ("i", "want", "more"),
        ("i", "want", "some"), ("i", "don't"), ("i", "don't", "want"), ("i", "don't", "like"),
        ("i", "am"), ("i", "feel"), ("i", "like"), ("can", "i"), ("can", "i", "have"), ("can", "you"),
        ("do", "you"), ("do", "you", "want"), ("go", "to"), ("go", "to", "the"), ("it", "is"),
        ("where", "is"), ("where", "is", "my"), ("what", "is"), ("want", "eat"), ("want", "drink"),
        ("want", "play"), ("want", "go"), ("more", "drink"), ("go", "park"), ("need", "help"),
    ]
    for st in extra_stems:
        single_counts[(None, st)] += 900
    for tag in ["<morning>", "<mealtime>", "<playtime>", "<school>", "<social>", "<bedtime>"]:
        if tag in word_to_id:
            for st in [("i", "want"), ("i", "need"), ("i", "want", "to"), ("can", "i", "have"), ("more",)]:
                single_counts[(tag, st)] += 700

    top_single = [k for k, _ in sorted(single_counts.items(), key=lambda kv: (-kv[1], kv[0][0] or "", kv[0][1]))[: args.max_single_prefixes]]

    multi_counts = defaultdict(int)
    for tag, pt, rt in all_multi[:90000]:
        pt_t = tuple(pt[-12:])
        multi_counts[(tag, pt_t, ())] += 2
        for end in range(1, min(len(rt), 6) + 1):
            multi_counts[(tag, pt_t, tuple(rt[:end]))] += 1
    top_multi = [k for k, _ in sorted(multi_counts.items(), key=lambda kv: (-kv[1], kv[0][0] or "", kv[0][1], kv[0][2]))[: args.max_multi_prefixes]]

    prefix_specs = [(False, tag, (), rt) for (tag, rt) in top_single] + [(True, tag, pt, rt) for (tag, pt, rt) in top_multi]
    print(f"Total unique prefixes to distill: {len(prefix_specs)} ({len(top_single)} single + {len(top_multi)} multi)")

    tdtype = torch.bfloat16 if args.teacher_dtype == "bf16" else torch.float16
    sem1, probs1 = run_single_teacher_distill(
        teacher_name=args.teacher,
        vocab=vocab,
        word_to_id=word_to_id,
        special_end=special_end,
        prefix_specs=prefix_specs,
        d_model=args.d_model,
        device=device,
        tdtype=tdtype,
        batch_size=args.distill_batch_size,
    )

    if args.teacher2:
        sem2, probs2 = run_single_teacher_distill(
            teacher_name=args.teacher2,
            vocab=vocab,
            word_to_id=word_to_id,
            special_end=special_end,
            prefix_specs=prefix_specs,
            d_model=args.d_model,
            device=device,
            tdtype=tdtype,
            batch_size=args.distill_batch_size,
        )
        # Orthogonal Procrustes alignment: rotate Teacher 2 SVD basis onto Teacher 1 before averaging
        A = sem1[special_end:]
        B = sem2[special_end:]
        U, _, Vt = torch.linalg.svd(B.T @ A, full_matrices=False)
        R = U @ Vt
        sem2_aligned = sem2 @ R
        unit_semantic = F.normalize(0.55 * sem1 + 0.45 * sem2_aligned, dim=-1)
    else:
        probs2 = None
        unit_semantic = sem1

    init_embed = unit_semantic * 0.35
    for idx in range(special_end):
        init_embed[idx] = torch.zeros(args.d_model) if idx == unk_id else torch.randn(args.d_model) * 0.05

    top_k = 24
    distill_inputs, distill_lens, distill_top_ids, distill_top_probs = [], [], [], []
    for idx, (is_multi, tag, pt, rt) in enumerate(prefix_specs):
        p1 = probs1[idx]
        p2 = probs2[idx] if probs2 is not None else None
        if p1 is None and p2 is None:
            continue
        merged = defaultdict(float)
        if p1 is not None and p2 is not None:
            for k, v in p1.items():
                merged[k] += 0.55 * v
            for k, v in p2.items():
                merged[k] += 0.45 * v
        elif p1 is not None:
            merged.update(p1)
        else:
            merged.update(p2)
        if len(merged) < top_k:
            continue
        ranked = sorted(merged.items(), key=lambda kv: -kv[1])[:top_k]
        p_sum = sum(v for _, v in ranked)
        if p_sum <= 1e-8:
            continue

        seq = [bos_id]
        if tag and tag in word_to_id:
            seq.append(word_to_id[tag])
        if is_multi:
            seq += [word_to_id.get(w, unk_id) for w in pt[-12:]]
            seq.append(sep_id)
            seq += [word_to_id.get(w, unk_id) for w in rt[-12:]]
        else:
            seq += [word_to_id.get(w, unk_id) for w in rt[-(MAX_SEQ_LEN - 2) :]]
        if len(seq) > MAX_SEQ_LEN:
            seq = [bos_id] + seq[-(MAX_SEQ_LEN - 1) :]

        distill_inputs.append(seq + [0] * (MAX_SEQ_LEN - len(seq)))
        distill_lens.append(len(seq) - 1)
        distill_top_ids.append([k for k, _ in ranked])
        distill_top_probs.append([v / p_sum for _, v in ranked])

    del probs1, probs2
    gc.collect()

    hard_x, hard_y = [], []

    def append_hard(seq_ids, target_start_idx: int = 1):
        if len(seq_ids) < 2:
            return
        seq_ids = seq_ids[:MAX_SEQ_LEN]
        x = seq_ids[:-1]
        y = []
        for pos_i in range(1, len(seq_ids)):
            tid = seq_ids[pos_i]
            if pos_i < target_start_idx or tid < special_end:
                y.append(-100)
            else:
                y.append(tid)
        if all(t == -100 for t in y):
            return
        pad_len = MAX_SEQ_LEN - len(x)
        hard_x.append(x + [0] * pad_len)
        hard_y.append(y + [-100] * pad_len)

    for tag, sent in all_single:
        prefix_hdr = [bos_id, word_to_id[tag]] if (tag and tag in word_to_id) else [bos_id]
        ids = prefix_hdr + [word_to_id.get(w, unk_id) for w in sent[: MAX_SEQ_LEN - len(prefix_hdr)]]
        append_hard(ids, target_start_idx=len(prefix_hdr))
        if random.random() < 0.28:
            tele = make_telegraphic(sent)
            if tele:
                tids = [bos_id] + [word_to_id.get(w, unk_id) for w in tele[: MAX_SEQ_LEN - 1]]
                append_hard(tids, target_start_idx=1)

    for tag, pt, rt in all_multi:
        prefix_hdr = [bos_id, word_to_id[tag]] if (tag and tag in word_to_id) else [bos_id]
        p_ids = [word_to_id.get(w, unk_id) for w in pt[-12:]]
        r_ids = [word_to_id.get(w, unk_id) for w in rt[:12]]
        seq = prefix_hdr + p_ids + [sep_id] + r_ids
        append_hard(seq, target_start_idx=len(prefix_hdr) + len(p_ids) + 1)

    hard_x = torch.tensor(hard_x, dtype=torch.long)
    hard_y = torch.tensor(hard_y, dtype=torch.long)
    d_in_t = torch.tensor(distill_inputs, dtype=torch.long)
    d_pos_t = torch.tensor(distill_lens, dtype=torch.long)
    d_ids_t = torch.tensor(distill_top_ids, dtype=torch.long)
    d_probs_t = torch.tensor(distill_top_probs, dtype=torch.float32)

    print(f"Training tensors: hard_seqs={len(hard_x)}, distill_prefixes={len(d_in_t)}")

    model = TinyClosedVocabLM(
        vocab_size=len(vocab),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=MAX_SEQ_LEN,
        dropout=0.08,
    ).to(device)

    with torch.no_grad():
        model.token_embed.weight.copy_(init_embed.to(device))
    semantic_anchor = unit_semantic.to(device)

    print(f"Student TinyClosedVocabLM parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, max(len(hard_x) // args.batch_size, len(d_in_t) // args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=8e-5)

    qat_start_epoch = max(1, args.epochs - args.qat_epochs + 1)
    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        use_qat = epoch >= qat_start_epoch
        model.train()
        perm_h = torch.randperm(len(hard_x))
        perm_d = torch.randperm(len(d_in_t))
        loss_h_sum = 0.0
        loss_d_sum = 0.0
        n_steps = 0

        max_h = max(1, len(hard_x) - args.batch_size)
        max_d = max(1, len(d_in_t) - args.batch_size)
        for step in range(steps_per_epoch):
            sh = (step * args.batch_size) % max_h
            sd = (step * args.batch_size) % max_d
            hi = perm_h[sh : sh + args.batch_size]
            di = perm_d[sd : sd + args.batch_size]

            optimizer.zero_grad(set_to_none=True)

            bx, by = hard_x[hi].to(device), hard_y[hi].to(device)
            loss_h = F.cross_entropy(model(bx, qat=use_qat).view(-1, len(vocab)), by.view(-1), ignore_index=-100)

            dx, dp = d_in_t[di].to(device), d_pos_t[di].to(device)
            d_top_i, d_top_p = d_ids_t[di].to(device), d_probs_t[di].to(device)
            logits_d = model(dx, qat=use_qat)
            pos_logits = logits_d[torch.arange(len(di), device=device), dp, :]
            gathered_lp = F.log_softmax(pos_logits, dim=-1).gather(dim=-1, index=d_top_i)
            loss_d = -(d_top_p * gathered_lp).sum(dim=-1).mean()

            sem_norm = model.semantic_unit_embeddings(qat=use_qat)
            loss_sem = (1.0 - (sem_norm[special_end:] * semantic_anchor[special_end:]).sum(dim=-1)).mean()
            loss_topic = torch.tensor(0.0, device=device)
            if len(topic_a) >= 256:
                ti = torch.randint(0, len(topic_a), (256,))
                va = sem_norm[topic_a[ti].to(device)]
                vb = sem_norm[topic_b[ti].to(device)]
                vneg = sem_norm[torch.randint(special_end, len(vocab), (256,), device=device)]
                loss_topic = (F.relu(0.58 - (va * vb).sum(dim=-1)) + F.relu((va * vneg).sum(dim=-1) - 0.12)).mean()

            loss = 0.28 * loss_h + 0.72 * loss_d + 0.12 * loss_sem + 0.14 * loss_topic
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_h_sum += loss_h.item()
            loss_d_sum += loss_d.item()
            n_steps += 1

        if epoch == 1 or epoch == qat_start_epoch or epoch % 5 == 0 or epoch == args.epochs:
            qtag = " [QAT]" if use_qat else ""
            print(
                f"Epoch {epoch:2d}/{args.epochs}{qtag} | hard_ce={loss_h_sum / n_steps:.3f} "
                f"| distill_ce={loss_d_sum / n_steps:.3f} | elapsed={time.time() - t_train:.1f}s"
            )

    export_aacl_v2_binary(model, vocab, bos_id, unk_id, sep_id, args.out_bin)


if __name__ == "__main__":
    main()
