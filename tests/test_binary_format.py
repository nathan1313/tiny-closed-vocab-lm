"""Unit tests for the AACL v2 binary format, per-row int8 quantization, and NumPy reference runtime."""
import hashlib
import json
import os
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

from binary_format import (  # noqa: E402
    FORMAT_VERSION_V2,
    MAGIC,
    NumpyAACLModel,
    build_synthetic_v2_bytes,
    dequantize_per_row_int8,
    quantize_per_row_int8,
)
from calibrate_blend import evaluate_blend, tokenize  # noqa: E402


def test_per_row_int8_quantization_round_trip():
    rng = np.random.default_rng(7)
    mat = (rng.standard_normal((16, 32)) * 2.5).astype(np.float32)
    mat[3, :] = 0.0  # all-zero row edge case

    scales, q = quantize_per_row_int8(mat)
    assert scales.dtype == np.float32 and scales.shape == (16,)
    assert q.dtype == np.int8 and q.shape == (16, 32)
    assert int(q.min()) >= -127 and int(q.max()) <= 127
    assert scales[3] == 1.0
    assert np.all(q[3] == 0)

    recon = dequantize_per_row_int8(scales, q)
    # Per-row quantization error is bounded by <= 0.5 * scale per element
    max_err_per_row = np.max(np.abs(mat - recon), axis=1)
    assert np.all(max_err_per_row <= 0.501 * scales + 1e-6)


def test_binary_header_layout_size_and_deterministic_checksum(tmp_path):
    vocab_path = os.path.join(REPO_ROOT, "examples", "sample_vocab.json")
    with open(vocab_path, encoding="utf-8") as f:
        sample = json.load(f)
    vocab = sample["vocab"]

    blob_a = build_synthetic_v2_bytes(vocab=vocab, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16, seed=99)
    blob_b = build_synthetic_v2_bytes(vocab=vocab, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16, seed=99)
    assert hashlib.sha256(blob_a).hexdigest() == hashlib.sha256(blob_b).hexdigest()

    assert blob_a[:4] == MAGIC
    header = struct.unpack_from("<10I", blob_a, 4)
    version, vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, bos_id, unk_id, sep_id = header
    assert version == FORMAT_VERSION_V2
    assert vocab_size == len(vocab)
    assert (d_model, n_layers, n_heads, d_ff, max_seq_len) == (32, 2, 4, 64, 16)
    assert vocab[bos_id] == "<bos>"
    assert vocab[unk_id] == "<unk>"
    assert vocab[sep_id] == "<sep>"

    out_file = tmp_path / "tiny_v2.bin"
    out_file.write_bytes(blob_a)
    model = NumpyAACLModel(str(out_file))
    assert model.bytes_consumed == len(blob_a)
    assert model.id_to_word == vocab


def test_binary_reader_rejects_corrupt_or_truncated_files():
    blob = build_synthetic_v2_bytes(seed=11)

    with pytest.raises(ValueError, match="Bad AACL magic"):
        NumpyAACLModel(b"NOPE" + blob[4:])

    bad_ver = blob[:4] + struct.pack("<I", 99) + blob[8:]
    with pytest.raises(ValueError, match="Unsupported AACL format version"):
        NumpyAACLModel(bad_ver)

    with pytest.raises(ValueError, match="Truncated AACL binary"):
        NumpyAACLModel(blob[:-17])

    with pytest.raises(ValueError, match="Truncated AACL binary"):
        NumpyAACLModel(blob[:16])


def test_reference_forward_pass_probabilities_and_special_suppression():
    blob = build_synthetic_v2_bytes(d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16, seed=42)
    model = NumpyAACLModel(blob)

    probs = model.next_distribution(["i", "want", "to"])
    assert probs.shape == (model.vocab_size,)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    # Every special/context tag token (<bos>, <unk>, <sep>, <morning>, <bedtime>) must be suppressed
    for idx, word in enumerate(model.id_to_word):
        if word.startswith("<"):
            assert probs[idx] == 0.0, f"Special token {word} leaked non-zero probability {probs[idx]}"

    top5 = model.next_probs(["i", "want", "to"], top_k=5)
    assert len(top5) == 5
    assert [p for _, p in top5] == sorted([p for _, p in top5], reverse=True)
    assert all(not w.startswith("<") for w, _ in top5)


def test_kv_cache_prefill_and_step_one_token_matches_full_forward():
    blob = build_synthetic_v2_bytes(d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16, seed=123)
    model = NumpyAACLModel(blob)

    prefix = ["i", "want"]
    continuation = ["to", "drink", "water"]
    ids = model.build_input_ids(prefix)
    cache = model.prefill(ids)
    assert cache.seq_len == len(ids)

    running = list(prefix)
    for word in continuation:
        tok_id = model.word_to_id[word]
        kv_logits = model.step_one_token(tok_id, cache)
        running.append(word)
        full_logits = model.forward_logits(running)
        max_diff = float(np.max(np.abs(kv_logits - full_logits)))
        assert max_diff < 1e-4, f"KV-cache drifted from full forward at {running}: {max_diff}"

    # Verify boundary check when cache reaches max_seq_len
    cache.seq_len = model.max_seq_len
    assert model.step_one_token(model.word_to_id["water"], cache).size == 0


def test_multiturn_sep_context_tags_and_semantic_embeddings():
    blob = build_synthetic_v2_bytes(d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16, seed=2026)
    model = NumpyAACLModel(blob)

    # Multi-turn <sep> conditioning changes logits
    logits_single = model.forward_logits(["i", "want"])
    logits_multi = model.forward_logits(["i", "want"], previous_context=["drink", "water"])
    assert not np.allclose(logits_single, logits_multi)

    # Context tags (<morning> vs <bedtime>) change logits
    logits_morning = model.forward_logits(["i", "want"], context_tags=["<morning>"])
    logits_bedtime = model.forward_logits(["i", "want"], context_tags=["<bedtime>"])
    assert not np.allclose(logits_morning, logits_bedtime)

    # Decoupled semantic embeddings are L2-normalized
    norms = np.linalg.norm(model.unit_embed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    sims = model.semantic_similarities(["water"], ["water", "apple", "park"])
    assert abs(sims["water"] - 1.0) < 1e-5


def test_calibrate_blend_helpers():
    assert tokenize("I don't want it!") == ["i", "don't", "want", "it"]
    cases = [
        (["i", "want"], "water", {"apple": 20}, [("water", 0.7), ("apple", 0.2)]),
        (["i"], "want", {"need": 15}, [("want", 0.8), ("need", 0.1)]),
    ]
    h4, h1, long_h4 = evaluate_blend(cases, 62, 56, 46, 44, 0.50, 6)
    assert h4 == 1.0
    assert h1 == 1.0
    assert long_h4 == 1.0
