#!/usr/bin/env python3
"""AACL v1/v2 binary format encoder/decoder and pure-NumPy reference Transformer runtime.

Provides byte-exact serialization and reference inference matching both the Swift (Accelerate/vDSP)
and Kotlin on-device runtimes. Requires only NumPy and Python's standard library.

Binary layout (little-endian, AACL v2):
  1. Header (44 bytes):
       magic[4] = b"AACL"
       uint32 format_version (= 2)
       uint32 vocab_size (V)
       uint32 d_model (D)
       uint32 n_layers (L)
       uint32 n_heads (H)
       uint32 d_ff (F)
       uint32 max_seq_len (T)
       uint32 bos_id
       uint32 unk_id
       uint32 sep_id
  2. Vocabulary table (V entries):
       uint16 utf8_byte_len + utf8_bytes
  3. Embeddings & decoupled semantic projection:
       QMatrix(V, D) token_embed   (weight-tied with output LM head)
       QMatrix(D, D) sem_proj      (unit_embed = L2Norm(token_embed @ sem_proj^T))
  4. L causal Transformer blocks (Pre-LN RMSNorm + RoPE + SwiGLU):
       float32[D]     ln1
       QMatrix(3D, D) wqkv
       float32[3D]    bqkv
       QMatrix(D, D)  wo
       float32[D]     bo
       float32[D]     ln2
       QMatrix(F, D)  w_gate
       QMatrix(F, D)  w_up
       QMatrix(D, F)  w_down
  5. Final norm & LM head bias:
       float32[D] ln_f
       float32[V] out_bias

Where QMatrix(rows, cols) is stored as:
  float32[rows] scales
  int8[rows * cols] quantized_weights (row-major, symmetric per-row in [-127, 127])
"""
from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MAGIC = b"AACL"
FORMAT_VERSION_V1 = 1
FORMAT_VERSION_V2 = 2


@dataclass(frozen=True)
class AACLConfig:
    format_version: int
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    bos_id: int
    unk_id: int
    sep_id: Optional[int] = None


@dataclass
class KVCache:
    seq_len: int
    k_layers: List[np.ndarray]  # Each [seq_len, d_model] post-RoPE
    v_layers: List[np.ndarray]  # Each [seq_len, d_model]
    last_hidden: np.ndarray     # [d_model] post-ln_f
    unit_hidden: np.ndarray     # [d_model] L2-normalized

    def copy(self) -> "KVCache":
        return KVCache(
            seq_len=self.seq_len,
            k_layers=[k.copy() for k in self.k_layers],
            v_layers=[v.copy() for v in self.v_layers],
            last_hidden=self.last_hidden.copy(),
            unit_hidden=self.unit_hidden.copy(),
        )


def quantize_per_row_int8(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization matching STE QAT and on-device runtimes."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix for quantization, got shape {arr.shape}")
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q


def dequantize_per_row_int8(scales: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Reconstruct float32 matrix from per-row scales and int8 weights."""
    return q.astype(np.float32) * scales.astype(np.float32)[:, None]


def _write_qmatrix(buf: io.BytesIO, matrix: np.ndarray) -> None:
    scales, q = quantize_per_row_int8(matrix)
    buf.write(scales.astype("<f4").tobytes())
    buf.write(q.astype(np.int8).tobytes())


def _write_f32(buf: io.BytesIO, vec: np.ndarray) -> None:
    buf.write(np.asarray(vec, dtype="<f4").tobytes())


def write_aacl_v2_bytes(
    vocab: Sequence[str],
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    max_seq_len: int,
    bos_id: int,
    unk_id: int,
    sep_id: int,
    token_embed: np.ndarray,
    sem_proj: np.ndarray,
    layers: Sequence[Dict[str, np.ndarray]],
    ln_f: np.ndarray,
    out_bias: np.ndarray,
) -> bytes:
    """Serialize weights into the exact AACL v2 little-endian binary format."""
    vocab_size = len(vocab)
    if vocab_size <= 2:
        raise ValueError("vocab_size must be > 2")
    if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
        raise ValueError("d_model must be divisible by n_heads and head_dim must be even for RoPE")
    if len(layers) != n_layers:
        raise ValueError(f"Expected {n_layers} layers, got {len(layers)}")

    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(
        struct.pack(
            "<10I",
            FORMAT_VERSION_V2,
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            max_seq_len,
            bos_id,
            unk_id,
            sep_id,
        )
    )
    for word in vocab:
        encoded = word.encode("utf-8")
        if len(encoded) > 0xFFFF:
            raise ValueError(f"Token exceeds uint16 UTF-8 length limit: {word!r}")
        buf.write(struct.pack("<H", len(encoded)))
        buf.write(encoded)

    _write_qmatrix(buf, token_embed)
    _write_qmatrix(buf, sem_proj)
    for layer in layers:
        _write_f32(buf, layer["ln1"])
        _write_qmatrix(buf, layer["wqkv"])
        _write_f32(buf, layer["bqkv"])
        _write_qmatrix(buf, layer["wo"])
        _write_f32(buf, layer["bo"])
        _write_f32(buf, layer["ln2"])
        _write_qmatrix(buf, layer["w_gate"])
        _write_qmatrix(buf, layer["w_up"])
        _write_qmatrix(buf, layer["w_down"])
    _write_f32(buf, ln_f)
    _write_f32(buf, out_bias)
    return buf.getvalue()


def build_synthetic_v2_bytes(
    vocab: Optional[Sequence[str]] = None,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    d_ff: int = 64,
    max_seq_len: int = 16,
    seed: int = 42,
) -> bytes:
    """Create a deterministic, tiny random-weight AACL v2 binary for tests and parity checks."""
    if vocab is None:
        vocab = [
            "<bos>", "<unk>", "<sep>", "<morning>", "<bedtime>",
            "i", "want", "need", "to", "eat", "drink", "water",
            "apple", "pizza", "go", "home", "park", "play",
            "ball", "book", "please", "more", "help", "happy",
        ]
    vocab = list(vocab)
    rng = np.random.default_rng(seed)
    v = len(vocab)
    word_to_id = {w: i for i, w in enumerate(vocab)}
    bos_id = word_to_id["<bos>"]
    unk_id = word_to_id["<unk>"]
    sep_id = word_to_id["<sep>"]

    def randn(shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    token_embed = randn((v, d_model), 0.35)
    sem_proj = (np.eye(d_model, dtype=np.float32) + randn((d_model, d_model), 0.05)).astype(np.float32)
    layers = []
    for _ in range(n_layers):
        layers.append(
            {
                "ln1": np.ones(d_model, dtype=np.float32),
                "wqkv": randn((3 * d_model, d_model), 0.15),
                "bqkv": randn((3 * d_model,), 0.02),
                "wo": randn((d_model, d_model), 0.15),
                "bo": randn((d_model,), 0.02),
                "ln2": np.ones(d_model, dtype=np.float32),
                "w_gate": randn((d_ff, d_model), 0.15),
                "w_up": randn((d_ff, d_model), 0.15),
                "w_down": randn((d_model, d_ff), 0.15),
            }
        )
    ln_f = np.ones(d_model, dtype=np.float32)
    out_bias = randn((v,), 0.05)

    return write_aacl_v2_bytes(
        vocab=vocab,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        bos_id=bos_id,
        unk_id=unk_id,
        sep_id=sep_id,
        token_embed=token_embed,
        sem_proj=sem_proj,
        layers=layers,
        ln_f=ln_f,
        out_bias=out_bias,
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.where(norms > 1e-4, matrix / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


class NumpyAACLModel:
    """Reference pure-NumPy implementation of AACL v1/v2 causal Transformer inference."""

    def __init__(self, path_or_bytes: str | bytes | bytearray):
        if isinstance(path_or_bytes, (bytes, bytearray)):
            data = bytes(path_or_bytes)
        else:
            with open(path_or_bytes, "rb") as f:
                data = f.read()

        off = 0
        total_len = len(data)

        def require_bytes(n: int) -> None:
            if n < 0 or off + n > total_len:
                raise ValueError(f"Truncated AACL binary: need {n} bytes at offset {off}, total {total_len}")

        def read_u16() -> int:
            nonlocal off
            require_bytes(2)
            v = struct.unpack_from("<H", data, off)[0]
            off += 2
            return v

        def read_u32() -> int:
            nonlocal off
            require_bytes(4)
            v = struct.unpack_from("<I", data, off)[0]
            off += 4
            return v

        def read_f32(n: int) -> np.ndarray:
            nonlocal off
            require_bytes(4 * n)
            arr = np.frombuffer(data, dtype="<f4", count=n, offset=off).copy()
            off += 4 * n
            return arr

        def read_qmat(rows: int, cols: int) -> np.ndarray:
            nonlocal off
            scales = read_f32(rows)
            require_bytes(rows * cols)
            q = np.frombuffer(data, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols)
            off += rows * cols
            return dequantize_per_row_int8(scales, q)

        require_bytes(40)
        magic = data[0:4]
        off = 4
        if magic != MAGIC:
            raise ValueError(f"Bad AACL magic: {magic!r}")

        version = read_u32()
        if version not in (FORMAT_VERSION_V1, FORMAT_VERSION_V2):
            raise ValueError(f"Unsupported AACL format version: {version}")

        vocab_size = read_u32()
        d_model = read_u32()
        n_layers = read_u32()
        n_heads = read_u32()
        d_ff = read_u32()
        max_seq_len = read_u32()
        bos_id = read_u32()
        unk_id = read_u32()
        sep_id = read_u32() if version == FORMAT_VERSION_V2 else None

        if (
            vocab_size <= 2
            or d_model <= 0
            or n_layers <= 0
            or n_heads <= 0
            or d_model % n_heads != 0
            or d_ff <= 0
            or max_seq_len < 2
            or not (0 <= bos_id < vocab_size)
            or not (0 <= unk_id < vocab_size)
            or (sep_id is not None and not (0 <= sep_id < vocab_size))
        ):
            raise ValueError("Invalid AACL model configuration")

        head_dim = d_model // n_heads
        if version == FORMAT_VERSION_V2 and head_dim % 2 != 0:
            raise ValueError("RoPE requires even head_dim")

        self.config = AACLConfig(
            format_version=version,
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            bos_id=bos_id,
            unk_id=unk_id,
            sep_id=sep_id,
        )
        self.version = version
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.bos_id = bos_id
        self.unk_id = unk_id
        self.sep_id = sep_id

        self.id_to_word: List[str] = []
        self.word_to_id: Dict[str, int] = {}
        for idx in range(vocab_size):
            slen = read_u16()
            require_bytes(slen)
            w = data[off : off + slen].decode("utf-8")
            off += slen
            self.id_to_word.append(w)
            self.word_to_id[w] = idx

        suppressed = [i for i, w in enumerate(self.id_to_word) if w.startswith("<")]
        for sid in (bos_id, unk_id, sep_id):
            if sid is not None and sid not in suppressed:
                suppressed.append(sid)
        self.suppressed = suppressed

        self.token_embed = read_qmat(vocab_size, d_model)
        if version == FORMAT_VERSION_V2:
            self.sem_proj = read_qmat(d_model, d_model)
            sem_embed = np.einsum("vd,od->vo", self.token_embed, self.sem_proj, optimize=True).astype(np.float32)
            self.unit_embed = _normalize_rows(sem_embed)
            self.pos_embed = None
            inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
            pos = np.arange(max_seq_len, dtype=np.float32)[:, None]
            ang = pos * inv_freq[None, :]
            self.rope_cos = np.cos(ang).astype(np.float32)
            self.rope_sin = np.sin(ang).astype(np.float32)
        else:
            self.sem_proj = None
            self.unit_embed = _normalize_rows(self.token_embed)
            self.pos_embed = read_f32(max_seq_len * d_model).reshape(max_seq_len, d_model)
            self.rope_cos = None
            self.rope_sin = None

        self.layers = []
        for _ in range(n_layers):
            ln1 = read_f32(d_model)
            wqkv = read_qmat(3 * d_model, d_model)
            bqkv = read_f32(3 * d_model)
            wo = read_qmat(d_model, d_model)
            bo = read_f32(d_model)
            ln2 = read_f32(d_model)
            if version == FORMAT_VERSION_V2:
                w_gate = read_qmat(d_ff, d_model)
                w_up = read_qmat(d_ff, d_model)
                w_down = read_qmat(d_model, d_ff)
                self.layers.append((ln1, wqkv, bqkv, wo, bo, ln2, w_gate, w_up, w_down))
            else:
                w1 = read_qmat(d_ff, d_model)
                b1 = read_f32(d_ff)
                w2 = read_qmat(d_model, d_ff)
                b2 = read_f32(d_model)
                self.layers.append((ln1, wqkv, bqkv, wo, bo, ln2, w1, b1, w2, b2))
        self.ln_f = read_f32(d_model)
        self.out_bias = read_f32(vocab_size)
        self.bytes_consumed = off

    @staticmethod
    def _rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * w).astype(np.float32)

    def build_input_ids(
        self,
        tokens: Sequence[str],
        previous_context: Sequence[str] = (),
        context_tags: Sequence[str] = (),
    ) -> List[int]:
        tag_ids = [self.word_to_id[t.lower()] for t in list(context_tags)[:2] if t.lower() in self.word_to_id]
        if self.sep_id is not None and previous_context:
            overhead = 2 + len(tag_ids)
            curr_budget = min(12, max(1, self.max_seq_len - overhead - 1))
            curr_tail = list(tokens)[-curr_budget:] if tokens else []
            prev_budget = max(0, self.max_seq_len - overhead - len(curr_tail))
            prev_tail = list(previous_context)[-prev_budget:] if prev_budget > 0 else []
            return (
                [self.bos_id]
                + tag_ids
                + [self.word_to_id.get(w.lower(), self.unk_id) for w in prev_tail]
                + [self.sep_id]
                + [self.word_to_id.get(w.lower(), self.unk_id) for w in curr_tail]
            )
        max_ctx = max(1, self.max_seq_len - 1 - len(tag_ids))
        tail = list(tokens)[-max_ctx:] if tokens else []
        return [self.bos_id] + tag_ids + [self.word_to_id.get(w.lower(), self.unk_id) for w in tail]

    def _finalize_hidden(self, last_row: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        last_hidden = self._rms(last_row[None, :], self.ln_f)[0]
        norm = float(np.linalg.norm(last_hidden))
        unit_hidden = (last_hidden / norm).astype(np.float32) if norm > 1e-4 else last_hidden.copy()
        return last_hidden, unit_hidden

    def logits_from_hidden(self, last_hidden: np.ndarray) -> np.ndarray:
        return (self.token_embed @ last_hidden + self.out_bias).astype(np.float32)

    def softmax_probs(self, logits: np.ndarray) -> np.ndarray:
        out = logits.astype(np.float64).copy()
        out[self.suppressed] = -np.inf
        max_val = np.max(out)
        exps = np.where(np.isfinite(out), np.exp(out - max_val), 0.0)
        denom = max(float(np.sum(exps)), 1e-9)
        return (exps / denom).astype(np.float32)

    def prefill(self, ids: Sequence[int]) -> KVCache:
        clamped = list(ids)[-self.max_seq_len :]
        T = len(clamped)
        d = self.d_model
        H = self.n_heads
        hd = d // H
        x = self.token_embed[clamped].copy()
        if self.pos_embed is not None:
            x += self.pos_embed[:T]

        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scale = 1.0 / math.sqrt(hd)
        k_layers: List[np.ndarray] = []
        v_layers: List[np.ndarray] = []

        for layer in self.layers:
            ln1, wqkv, bqkv, wo, bo, ln2 = layer[:6]
            h = self._rms(x, ln1)
            qkv = h @ wqkv.T + bqkv
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(T, H, hd)
            k = k.reshape(T, H, hd)
            v = v.reshape(T, H, hd)
            if self.version == FORMAT_VERSION_V2:
                c = self.rope_cos[:T, None, :]
                s = self.rope_sin[:T, None, :]
                q1, q2 = q[..., : hd // 2], q[..., hd // 2 :]
                k1, k2 = k[..., : hd // 2], k[..., hd // 2 :]
                q = np.concatenate([q1 * c - q2 * s, q2 * c + q1 * s], axis=-1)
                k = np.concatenate([k1 * c - k2 * s, k2 * c + k1 * s], axis=-1)
            k_layers.append(k.reshape(T, d).copy())
            v_layers.append(v.reshape(T, d).copy())

            qt = q.transpose(1, 0, 2)
            kt = k.transpose(1, 0, 2)
            vt = v.transpose(1, 0, 2)
            att = (qt @ kt.transpose(0, 2, 1)) * scale + mask
            att -= att.max(axis=-1, keepdims=True)
            att = np.exp(att)
            att /= np.maximum(att.sum(axis=-1, keepdims=True), 1e-9)
            out = (att @ vt).transpose(1, 0, 2).reshape(T, d)
            x = x + (out @ wo.T + bo)

            h2 = self._rms(x, ln2)
            if self.version == FORMAT_VERSION_V2:
                w_gate, w_up, w_down = layer[6], layer[7], layer[8]
                g = h2 @ w_gate.T
                silu = g / (1.0 + np.exp(-g))
                u = h2 @ w_up.T
                x = x + ((silu * u) @ w_down.T)
            else:
                w1, b1, w2, b2 = layer[6], layer[7], layer[8], layer[9]
                ff = h2 @ w1.T + b1
                ff = 0.5 * ff * (1.0 + np.tanh(0.7978845608 * (ff + 0.044715 * ff * ff * ff)))
                x = x + (ff @ w2.T + b2)

        last_hidden, unit_hidden = self._finalize_hidden(x[-1])
        return KVCache(seq_len=T, k_layers=k_layers, v_layers=v_layers, last_hidden=last_hidden, unit_hidden=unit_hidden)

    def step_one_token(self, token_id: int, cache: KVCache) -> np.ndarray:
        """Incrementally decode one token using the cached post-RoPE K/V states."""
        t = cache.seq_len
        if t >= self.max_seq_len or not (0 <= token_id < self.vocab_size):
            return np.empty(0, dtype=np.float32)

        d = self.d_model
        H = self.n_heads
        hd = d // H
        scale = 1.0 / math.sqrt(hd)

        x = self.token_embed[token_id].copy()
        if self.pos_embed is not None:
            x = x + self.pos_embed[t]

        for layer_idx, layer in enumerate(self.layers):
            ln1, wqkv, bqkv, wo, bo, ln2 = layer[:6]
            h = self._rms(x[None, :], ln1)[0]
            qkv = h @ wqkv.T + bqkv
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(H, hd)
            k = k.reshape(H, hd)
            if self.version == FORMAT_VERSION_V2:
                c = self.rope_cos[t][None, :]
                s = self.rope_sin[t][None, :]
                q1, q2 = q[:, : hd // 2], q[:, hd // 2 :]
                k1, k2 = k[:, : hd // 2], k[:, hd // 2 :]
                q = np.concatenate([q1 * c - q2 * s, q2 * c + q1 * s], axis=-1)
                k = np.concatenate([k1 * c - k2 * s, k2 * c + k1 * s], axis=-1)

            k_all = np.vstack([cache.k_layers[layer_idx], k.reshape(1, d)])
            v_all = np.vstack([cache.v_layers[layer_idx], v.reshape(1, d)])
            cache.k_layers[layer_idx] = k_all
            cache.v_layers[layer_idx] = v_all

            new_len = t + 1
            k_heads = k_all.reshape(new_len, H, hd).transpose(1, 0, 2)  # [H, new_len, hd]
            v_heads = v_all.reshape(new_len, H, hd).transpose(1, 0, 2)  # [H, new_len, hd]
            scores = np.einsum("hd,hsd->hs", q, k_heads) * scale
            scores -= scores.max(axis=-1, keepdims=True)
            att = np.exp(scores)
            att /= np.maximum(att.sum(axis=-1, keepdims=True), 1e-9)
            out = np.einsum("hs,hsd->hd", att, v_heads).reshape(d)
            x = x + (out @ wo.T + bo)

            h2 = self._rms(x[None, :], ln2)[0]
            if self.version == FORMAT_VERSION_V2:
                w_gate, w_up, w_down = layer[6], layer[7], layer[8]
                g = h2 @ w_gate.T
                silu = g / (1.0 + np.exp(-g))
                u = h2 @ w_up.T
                x = x + ((silu * u) @ w_down.T)
            else:
                w1, b1, w2, b2 = layer[6], layer[7], layer[8], layer[9]
                ff = h2 @ w1.T + b1
                ff = 0.5 * ff * (1.0 + np.tanh(0.7978845608 * (ff + 0.044715 * ff * ff * ff)))
                x = x + (ff @ w2.T + b2)

        last_hidden, unit_hidden = self._finalize_hidden(x)
        cache.seq_len = t + 1
        cache.last_hidden = last_hidden
        cache.unit_hidden = unit_hidden
        return self.logits_from_hidden(last_hidden)

    def forward_logits(
        self,
        tokens: Sequence[str],
        previous_context: Sequence[str] = (),
        context_tags: Sequence[str] = (),
    ) -> np.ndarray:
        ids = self.build_input_ids(tokens, previous_context=previous_context, context_tags=context_tags)
        cache = self.prefill(ids)
        return self.logits_from_hidden(cache.last_hidden)

    def next_distribution(
        self,
        tokens: Sequence[str],
        previous_context: Sequence[str] = (),
        context_tags: Sequence[str] = (),
    ) -> np.ndarray:
        logits = self.forward_logits(tokens, previous_context=previous_context, context_tags=context_tags)
        return self.softmax_probs(logits)

    def next_probs(
        self,
        tokens: Sequence[str],
        top_k: int = 24,
        previous_context: Sequence[str] = (),
        context_tags: Sequence[str] = (),
    ) -> List[Tuple[str, float]]:
        probs = self.next_distribution(tokens, previous_context=previous_context, context_tags=context_tags)
        k = min(top_k, self.vocab_size)
        if k <= 0:
            return []
        top_idx = np.argpartition(-probs, k - 1)[:k]
        top_idx = top_idx[np.argsort(-probs[top_idx])]
        return [
            (self.id_to_word[int(i)], float(probs[int(i)]))
            for i in top_idx
            if probs[int(i)] > 1e-6 and not self.id_to_word[int(i)].startswith("<")
        ]

    def semantic_similarities(self, recent_words: Sequence[str], candidates: Sequence[str]) -> Dict[str, float]:
        centroid = np.zeros(self.d_model, dtype=np.float32)
        weight = 1.0
        matched = 0
        for raw in list(recent_words)[:8]:
            idx = self.word_to_id.get(raw.lower())
            if idx is not None:
                centroid += weight * self.unit_embed[idx]
                matched += 1
            weight *= 0.75
        if matched == 0:
            return {}
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-4:
            return {}
        centroid /= norm
        out: Dict[str, float] = {}
        for word in candidates:
            lower = word.lower()
            idx = self.word_to_id.get(lower)
            if idx is not None:
                sim = float(np.dot(self.unit_embed[idx], centroid))
                if sim > 0.0:
                    out[lower] = sim
        return out
