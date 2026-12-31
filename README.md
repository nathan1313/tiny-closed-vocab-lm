# tiny-closed-vocab-lm

A self-contained training pipeline, binary format (`AACL` v2), and zero-dependency on-device inference runtimes (**Swift / Apple Accelerate `vDSP`** and **pure Kotlin / JVM**) for a **2.96 MB int8-quantized 4-layer causal Transformer** over a closed whole-word vocabulary.

Originally engineered to power synchronous, 100% offline next-word prediction and 1-tap phrase completion on an offline tablet Augmentative & Alternative Communication (AAC) communicator — with **zero external ML runtimes** (no CoreML, ONNX Runtime, or llama.cpp), **zero network calls**, and **`<2.5 ms` average latency**.

> **Note on assets:** This repository contains the model architecture, two-teacher distillation & QAT training pipeline, binary specification, hybrid blend calibrator, synthetic examples, and paired Swift/Kotlin/NumPy runtimes. Proprietary commercial vocabularies and trained product weights are intentionally excluded.

---

## Highlights

- **Compact 4-Layer Causal Transformer (`~2.96 MB` on disk at `V=5,961`):**
  - `d_model=192`, `n_heads=6` (`head_dim=32`), **Pre-LN RMSNorm**, **RoPE** rotary positional embeddings, bias-free **SwiGLU** FFN (`d_ff=512`), `max_seq_len=32`, weight-tied input/output embeddings (`2,961,609` parameters).
  - **Per-row symmetric `int8` quantization** trained end-to-end with **Straight-Through Estimator (STE) QAT** (`scales: float32[rows]`, `weights: int8[rows * cols]`).
- **Closed Whole-Word Vocabulary:**
  - Every word, contraction (`don't`, `i'm`), and inflected form is a single token ID. Zero BPE subword splitting, zero out-of-vocabulary hallucinations, and exact probability distributions over your application's valid vocabulary.
- **Two-Teacher Sequential Ensemble Distillation + Orthogonal Procrustes Alignment:**
  - Sequentially distills closed-vocabulary next-word distributions (including exact chain-rule log-probs for 2–3 subword contractions/compounds) from two independent base LLM families (e.g., `Qwen/Qwen3-8B-Base` 55% + `tiiuae/Falcon3-7B-Base` 45% in `bf16`), freeing VRAM between teachers so 15B combined teacher parameters fit on a single 24 GB GPU.
  - Extracts each teacher's top-`d_model` SVD semantic basis and aligns Teacher 2 to Teacher 1 via **Orthogonal Procrustes (`R = U V^T`)** before averaging into a decoupled linear semantic projection (`sem_proj`).
- **Multi-Turn `<sep>` & Routine Context Tags:**
  - Native `<sep>` conditioning carries a partner's question or previous utterance across turns (`<bos> [<tag>] prev... <sep> current...`).
  - Optional context prefix tags (`<morning>`, `<mealtime>`, `<playtime>`, `<school>`, `<social>`, `<bedtime>`) condition predictions with zero size or latency overhead while being strictly masked out of output probabilities.
- **Paired On-Device Swift (`vDSP`) & Kotlin Runtimes:**
  - **KV-Cached Incremental Decoding (`prefill` + `stepOneToken`):** `<0.4 ms/token` incremental decoding powering `beamCompletions` multi-word phrase completions.
  - **Persistent On-Device kNN-LM Personal Memory (`KNNM`):** Cross-platform binary cache (Khandelwal et al.) storing `(unitHiddenState, chosenWord, timestamp)` tuples for instant zero-backprop per-user adaptation — even to custom out-of-vocabulary words added at runtime (`<0.15 ms` query).
  - **Zero-Shot Custom Word Semantic Inheritance:** `registerCustomWord(_:siblingWords:)` assigns brand-new OOV words the L2-normalized centroid of their category siblings in `sem_proj` space before tap #1.

---

## Architecture & Parameter Budget

```mermaid
flowchart TD
    T1["Teacher 1: Qwen3-8B-Base (55% bf16)"] --> DIST["Sequential Closed-Vocab Distillation & Procrustes SVD Alignment"]
    T2["Teacher 2: Falcon3-7B-Base (45% bf16)"] --> DIST
    DIST --> QAT["4-Layer Causal Transformer (SwiGLU + RoPE + STE int8 QAT)"]
    QAT --> BIN["AACL v2 Quantized Binary (2.96 MB, Per-Row int8)"]
    BIN --> IOS["Swift 6 Accelerate vDSP Runtime (KV-Cached Beam Search)"]
    BIN --> AND["Pure Kotlin / JVM Runtime (KV-Cached Beam Search)"]
    IOS <--> KNN["KNNM Persistent Per-User kNN-LM Memory (<0.15 ms)"]
    AND <--> KNN
```

Reference production configuration (`V = 5,961`, `D = 192`, `L = 4`, `H = 6`, `F = 512`, `T = 32`):

| Component | Shape / Spec | Storage |
|---|---|---|
| Token Embeddings (tied with LM head) | `[5,961, 192]` | Per-row `int8` + `fp32` scales |
| Decoupled Semantic Projection (`sem_proj`) | `[192, 192]` | Per-row `int8` + `fp32` scales |
| 4 × Pre-LN RMSNorm + RoPE Causal Attention | `wqkv [576, 192]`, `wo [192, 192]` | Per-row `int8` weights + `fp32` norms/biases |
| 4 × Bias-Free SwiGLU FFN | `w_gate [512, 192]`, `w_up [512, 192]`, `w_down [192, 512]` | Per-row `int8` + `fp32` scales |
| Final RMSNorm & Output Bias | `ln_f [192]`, `out_bias [5,961]` | `fp32` |
| **Total** | **`2,961,609` parameters** | **`2.96 MB` (`AACL` v2 binary)** |

---

## Binary Formats

### `AACL` v2 Model File (Little-Endian)

```text
[Header: 44 bytes]
  magic[4]          = "AACL" (0x41 0x41 0x43 0x4C)
  uint32 version    = 2  (v1 GELU + learned pos_embed is also supported by all readers)
  uint32 vocab_size (V)
  uint32 d_model    (D)
  uint32 n_layers   (L)
  uint32 n_heads    (H)  -- requires D % H == 0 and (D / H) % 2 == 0 for RoPE
  uint32 d_ff       (F)
  uint32 max_seq_len(T)
  uint32 bos_id
  uint32 unk_id
  uint32 sep_id

[Vocabulary Table: V entries]
  uint16 utf8_byte_len
  uint8[utf8_byte_len] utf8_token

[Embeddings]
  QMatrix(V, D)     token_embed
  QMatrix(D, D)     sem_proj

[Transformer Blocks × L]
  float32[D]        ln1.weight
  QMatrix(3D, D)    wqkv.weight
  float32[3D]       wqkv.bias
  QMatrix(D, D)     wo.weight
  float32[D]        wo.bias
  float32[D]        ln2.weight
  QMatrix(F, D)     w_gate.weight
  QMatrix(F, D)     w_up.weight
  QMatrix(D, F)     w_down.weight

[Output Head]
  float32[D]        ln_f.weight
  float32[V]        out_bias
```

Where `QMatrix(rows, cols)` encodes symmetric per-row `int8` quantization:
- `scales: float32[rows]` where `scales[r] = max(|W[r, :]|) / 127.0` (or `1.0` if row is zero)
- `weights: int8[rows * cols]` (row-major, clamped to `[-127, 127]`)
- Dequantization at load time: `W_hat[r, c] = float32(weights[r, c]) * scales[r]`

### `KNNM` v1 Personal kNN-LM Memory Cache (Little-Endian)

Shared identically between Swift (`NeuralPersonalMemory`) and Kotlin (`NeuralPersonalMemory`):

```text
[Header: 16 bytes]
  magic[4]          = "KNNM" (0x4B 0x4E 0x4E 0x4D)
  uint32 version    = 1
  uint32 dim        (D)
  uint32 count      (N)

[Entries × N]
  float64           unix_timestamp_seconds
  uint16            word_utf8_len
  uint8[len]        word_utf8
  float32[D]        unit_hidden_state
```

---

## Production Case Study: Offline Tablet AAC Benchmarks

Evaluated on a strictly **zero-leakage** held-out benchmark suite (all 449 held-out evaluation utterances normalized and excluded prior to corpus construction, distillation, and hybrid blend calibration; calibration dev split verified 0% overlap with held-out test cases):

- **Training Corpora:** 209,293 single-turn utterances and 67,918 multi-turn `<sep>` dialogues from North American CHILDES (`cambridge-climb/BabyLM` `aochildes.txt`), BNC Spoken, EmpatheticDialogues, DailyDialog, PersonaChat, TinyStories, and pragmatic templates.
- **Teachers:** `Qwen/Qwen3-8B-Base` (55%) + `tiiuae/Falcon3-7B-Base` (45%) distilled in `bf16` over 70,000 deduplicated prefixes (52k single-turn + telegraphic + context-tagged, 18k multi-turn `<sep>`), trained for 28 epochs including 6 epochs of STE `int8` QAT.

| Held-Out Benchmark (Zero-Leakage) | Static N-Gram Table | v1 (`1.5B` teacher, 1.63 MB) | v2 (`14B` teacher, 2.96 MB) | **v3 (`Qwen3-8B + Falcon3-7B` + CHILDES, 2.96 MB)** |
|---|---:|---:|---:|---:|
| **Phrase Benchmark (440 cases, hit@4)** | `43.2%` | `52.8%` | `55.0%` (`len>=2: 55.0%`) | **`58.4%`** (`257/440`, `hit@1: 36.6%`, **`len>=2: 62.8%`**) |
| **Conversational AAC (239 cases, hit@4)** | `43.9%` (`2+: 40.0%`) | — | `58.6%` (`2+: 55.7%`) | **`63.6%`** (**`2+ words: 67.9%`**, +27.9 pts vs table) |
| **Telegraphic Utterances (12 cases, hit@4)** | — | — | `100.0%` | **`91.7%`** (`11/12`) |
| **Multi-Turn `<sep>` Questions (8 cases, hit@4)** | — | — | `87.5%` | **`75.0%`** (`6/8`) |
| **Tablet Simulator Latency (Debug)** | — | `3.65 ms` p95 | `2.10 ms` avg / `4.70 ms` p95 | **`2.40 ms` avg / `6.39 ms` p95** (KV-cached beam `<25 ms`) |

---

## Repository Layout

```text
tiny-closed-vocab-lm/
├── examples/
│   └── sample_vocab.json               # Synthetic closed-vocabulary JSON schema example
├── python/
│   ├── binary_format.py                # Pure-NumPy AACL v1/v2 reader/writer + KV-cached reference runtime
│   ├── train_lm.py                     # 2-teacher bf16 distillation + Procrustes SVD + STE int8 QAT trainer
│   ├── calibrate_blend.py              # Zero-overlap dev-split hybrid neural + n-gram blend calibrator
│   └── requirements.txt
├── tests/
│   └── test_binary_format.py           # Pytest suite: quantization, header/truncation, forward & KV-cache parity
├── swift/
│   ├── Package.swift                   # Swift 6.0 SPM package (Accelerate / vDSP)
│   ├── Sources/TinyClosedVocabLM/
│   │   └── NeuralNextWordModel.swift
│   └── Tests/TinyClosedVocabLMTests/
│       └── TinyClosedVocabLMTests.swift
└── kotlin/
    └── src/main/kotlin/io/github/nathan1313/tinylm/
        └── NeuralNextWordModel.kt      # Pure Kotlin/JVM + Android runtime (zero Android SDK deps)
```

---

## Quickstart

### 1. Python — Verify Format & Reference Runtime

Core tests require only `numpy` and `pytest` (no GPU or PyTorch needed):

```bash
pip install numpy pytest
python3 -m pytest -v
```

#### Train & Distill Your Own Closed-Vocabulary Model (CUDA GPU / Colab)

Prepare a vocabulary JSON matching [`examples/sample_vocab.json`](examples/sample_vocab.json) (`vocab` starting with `["<bos>", "<unk>", "<sep>", ...optional <tags>..., ...words...]`, plus optional `pageWords` and `excludedBenchmarkPhrases`):

```bash
pip install -r python/requirements.txt

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u python/train_lm.py \
  --vocab-json examples/sample_vocab.json \
  --out-bin tiny_lm.bin \
  --teacher Qwen/Qwen3-8B-Base \
  --teacher2 tiiuae/Falcon3-7B-Base \
  --teacher-dtype bf16 \
  --max-single-prefixes 52000 \
  --max-multi-prefixes 18000 \
  --distill-batch-size 64 \
  --epochs 28 \
  --qat-epochs 6
```

Optional hybrid blend calibration on a strictly zero-overlap dev split:

```bash
python3 python/calibrate_blend.py \
  --bin tiny_lm.bin \
  --vocab-json examples/sample_vocab.json \
  --next-words path/to/next_words.json
```

### 2. Swift Package (iOS 16+ / macOS 13+, Swift 6)

Run the Swift test suite (builds synthetic `AACL` v2 fixtures and verifies `prefill`, `stepOneToken`, `nextWordDistribution`, `beamCompletions`, `KNNM` persistence, and zero-shot custom word embeddings):

```bash
cd swift && swift test
```

Usage:

```swift
import TinyClosedVocabLM

let model = try NeuralNextWordModel(contentsOf: modelURL)

// Full probability distribution over the closed vocabulary (special tokens suppressed)
let dist: [Float] = model.nextWordDistribution(
    after: ["i", "want"],
    previousContext: ["do", "you", "want", "milk", "or", "water"],
    contextTags: ["<morning>"]
)

// Top-K predictions + L2-normalized hidden state for on-device kNN-LM memory
let (preds, unitHidden) = model.nextWordWithHidden(
    after: ["i", "want"],
    previousContext: [],
    contextTags: ["<mealtime>"],
    topK: 5
)

// KV-cached incremental decoding
let ids = model.encodeInputIDs(after: ["i", "want"])
var cache = model.prefill(ids: ids)
let nextLogits = model.stepOneToken(tokenID: model.wordToID["to"]!, cache: &cache)

// Fast multi-word beam completions
let phrases = model.beamCompletions(after: ["i", "want"], beamWidth: 3, maxSteps: 3)

// Zero-backprop per-user kNN-LM memory (works for OOV custom words too!)
let memory = NeuralPersonalMemory()
memory.record(hiddenState: unitHidden, word: "goldfish")
try memory.save(to: cacheURL)
```

### 3. Kotlin (JVM / Android)

Drop [`NeuralNextWordModel.kt`](kotlin/src/main/kotlin/io/github/nathan1313/tinylm/NeuralNextWordModel.kt) into your Kotlin/JVM or Android project (zero Android SDK dependencies — load from `File`, `ByteArray`, or `AssetManager.open(...)`):

```kotlin
import io.github.nathan1313.tinylm.NeuralNextWordModel
import io.github.nathan1313.tinylm.NeuralPersonalMemory
import java.io.File

val model = NeuralNextWordModel.load(File("tiny_lm.bin"))

val top5 = model.nextWordProbabilities(
    after = listOf("i", "want"),
    previousContext = listOf("do", "you", "want", "milk", "or", "water"),
    contextTags = listOf("<morning>"),
    topK = 5,
)

val cache = model.prefill(model.encodeInputIds(after = listOf("i", "want")))
val nextLogits = model.stepOneToken(model.wordToId["to"]!!, cache)
val phrases = model.beamCompletions(after = listOf("i", "want"), beamWidth = 3, maxSteps = 3)
```

---

## License

MIT License — Copyright (c) 2026 Nathan Roth. See [LICENSE](LICENSE).
