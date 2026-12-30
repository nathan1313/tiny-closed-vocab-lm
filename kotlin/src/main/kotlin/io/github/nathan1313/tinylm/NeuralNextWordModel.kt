package io.github.nathan1313.tinylm

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Synchronous, strictly on-device neural next-word and semantic-topic scorer.
 *
 * Pure Kotlin/JVM & Android runtime matching the Swift (`Accelerate/vDSP`) implementation and
 * Python reference runtime byte-for-byte. Reads `AACL` v1 (GELU + learned positional embeddings)
 * and `AACL` v2 (SwiGLU + RoPE + `<sep>` multi-turn + context tags + decoupled `semProj`).
 *
 * Immutable model weights + thread-safe custom-word semantic cache make sharing a single instance
 * across threads safe, with zero Android SDK or external ML runtime dependencies.
 */
interface NeuralNextWordScoring {
    val supportsMultiTurn: Boolean get() = false
    val supportsContextTags: Boolean get() = false
    val hiddenDimension: Int get() = 0

    fun nextWordDistribution(
        after: List<String>,
        previousContext: List<String> = emptyList(),
        contextTags: List<String> = emptyList(),
    ): FloatArray = FloatArray(0)

    fun nextWordProbabilities(after: List<String>, topK: Int): List<Pair<String, Float>>

    fun nextWordProbabilities(
        after: List<String>,
        previousContext: List<String>,
        topK: Int,
    ): List<Pair<String, Float>> = nextWordProbabilities(after, topK)

    fun nextWordProbabilities(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
        topK: Int,
    ): List<Pair<String, Float>> = nextWordProbabilities(after, previousContext, topK)

    fun nextWordWithHidden(
        after: List<String>,
        previousContext: List<String>,
        topK: Int,
    ): Pair<List<Pair<String, Float>>, FloatArray> =
        nextWordProbabilities(after, previousContext, topK) to FloatArray(0)

    fun nextWordWithHidden(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
        topK: Int,
    ): Pair<List<Pair<String, Float>>, FloatArray> =
        nextWordWithHidden(after, previousContext, topK)

    fun finalHiddenState(
        after: List<String>,
        previousContext: List<String> = emptyList(),
    ): FloatArray = FloatArray(0)

    fun finalHiddenState(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
    ): FloatArray = finalHiddenState(after, previousContext)

    fun beamCompletions(
        after: List<String>,
        previousContext: List<String> = emptyList(),
        contextTags: List<String> = emptyList(),
        vocabulary: Set<String> = emptySet(),
        beamWidth: Int = 3,
        maxSteps: Int = 3,
        minProbability: Float = 0.04f,
    ): List<Pair<List<String>, Float>> = emptyList()

    fun registerCustomWord(word: String, siblingWords: List<String>) {}

    fun semanticSimilarities(forRecentWords: List<String>, candidates: List<String>): Map<String, Float>
    fun semanticNeighbors(
        forRecentWords: List<String>,
        excluding: Set<String>,
        limit: Int,
    ): List<Pair<String, Float>>
}

/**
 * On-device kNN-LM neural memory cache (Khandelwal et al.) for zero-backprop per-user
 * adaptation. Stores recent `(unitHiddenState, chosenWord)` pairs so the Transformer
 * adapts immediately to personal phrasing and out-of-vocabulary custom words.
 */
class NeuralPersonalMemory(private val capacity: Int = DEFAULT_CAPACITY) {
    data class Hit(val word: String, val probability: Float, val maxSimilarity: Float)

    private class Entry(val hidden: FloatArray, val word: String, val timestampMs: Long)

    private val entries = ArrayDeque<Entry>(minOf(256, capacity))

    val size: Int get() = entries.size

    fun clear() {
        entries.clear()
    }

    /**
     * Persists personal hidden-state memory in compact `KNNM` binary format
     * (cross-platform identical to the Swift `NeuralPersonalMemory.save(to:)` format).
     */
    fun save(file: File) {
        file.parentFile?.mkdirs()
        val first = entries.firstOrNull()
        if (first == null) {
            if (file.exists()) file.delete()
            return
        }
        val dim = first.hidden.size
        val valid = entries.filter { it.hidden.size == dim }
        val encodedWords = valid.map { it.word.toByteArray(Charsets.UTF_8).let { b -> if (b.size > 65535) b.copyOf(65535) else b } }
        val totalSize = 16 + valid.indices.sumOf { 10 + encodedWords[it].size + dim * 4 }
        val buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(BINARY_MAGIC)
        buf.putInt(BINARY_VERSION)
        buf.putInt(dim)
        buf.putInt(valid.size)
        for (i in valid.indices) {
            val e = valid[i]
            val wb = encodedWords[i]
            buf.putDouble(e.timestampMs.toDouble() / 1000.0)
            buf.putShort(wb.size.toShort())
            buf.put(wb)
            for (v in e.hidden) buf.putFloat(v)
        }
        val tmp = File(file.parentFile, "${file.name}.tmp")
        tmp.writeBytes(buf.array())
        if (!tmp.renameTo(file)) {
            file.writeBytes(buf.array())
            tmp.delete()
        }
    }

    /**
     * Restores a previously saved `KNNM` binary memory file. Invalid or dimension-mismatched
     * files return false cleanly so model upgrades never fail on stale caches.
     */
    fun load(file: File, expectedDimension: Int? = null): Boolean {
        if (!file.exists()) return false
        val bytes = runCatching { file.readBytes() }.getOrNull() ?: return false
        if (bytes.size < 16) return false
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4)
        buf.get(magic)
        if (!magic.contentEquals(BINARY_MAGIC)) return false
        val version = buf.int
        if (version != BINARY_VERSION) return false
        val dim = buf.int
        val count = buf.int
        if (dim <= 0 || dim > 2048 || count < 0 || count > 10_000) return false
        if (expectedDimension != null && expectedDimension > 0 && dim != expectedDimension) return false

        val loaded = ArrayList<Entry>(minOf(count, capacity))
        for (i in 0 until count) {
            if (buf.remaining() < 10) return false
            val tsSeconds = buf.double
            val wordLen = buf.short.toInt() and 0xFFFF
            if (buf.remaining() < wordLen + dim * 4) return false
            val wBytes = ByteArray(wordLen)
            buf.get(wBytes)
            val word = String(wBytes, Charsets.UTF_8)
            val hidden = FloatArray(dim) { buf.float }
            loaded.add(Entry(hidden, word, (tsSeconds * 1000.0).toLong()))
        }
        entries.clear()
        val start = max(0, loaded.size - capacity)
        for (i in start until loaded.size) {
            entries.addLast(loaded[i])
        }
        return true
    }

    fun record(hiddenState: FloatArray, word: String, timestampMs: Long = System.currentTimeMillis()) {
        val clean = word.trim().lowercase()
        if (hiddenState.isEmpty() || clean.isEmpty()) return
        while (entries.size >= capacity) {
            entries.removeFirst()
        }
        entries.addLast(Entry(hiddenState.copyOf(), clean, timestampMs))
    }

    fun probabilities(
        forHiddenState: FloatArray,
        nowMs: Long = System.currentTimeMillis(),
        temperature: Float = 0.08f,
        minSimilarity: Float = 0.65f,
        topNeighbors: Int = 32,
    ): List<Hit> {
        if (forHiddenState.isEmpty() || entries.isEmpty()) return emptyList()
        val d = forHiddenState.size
        val hits = ArrayList<Triple<String, Float, Float>>(minOf(entries.size, 64))

        for (entry in entries) {
            if (entry.hidden.size != d) continue
            var dot = 0f
            for (i in 0 until d) {
                dot += forHiddenState[i] * entry.hidden[i]
            }
            if (dot < minSimilarity) continue
            val ageMs = max(0L, nowMs - entry.timestampMs).toDouble()
            val recency = 2.0.pow(-ageMs / HABIT_HALF_LIFE_MS).toFloat()
            hits.add(Triple(entry.word, dot, max(0.05f, recency)))
        }
        if (hits.isEmpty()) return emptyList()

        val selected = if (hits.size > topNeighbors) {
            hits.sortedByDescending { it.second }.take(topNeighbors)
        } else {
            hits
        }

        var maxSim = -1f
        for (h in selected) if (h.second > maxSim) maxSim = h.second
        val invTemp = 1f / max(temperature, 1e-3f)

        val wordWeights = HashMap<String, Pair<Float, Float>>()
        var totalWeight = 0f
        for ((word, sim, recency) in selected) {
            val w = exp(((sim - maxSim) * invTemp).toDouble()).toFloat() * recency
            totalWeight += w
            val cur = wordWeights[word]
            if (cur == null) {
                wordWeights[word] = w to sim
            } else {
                wordWeights[word] = (cur.first + w) to max(cur.second, sim)
            }
        }
        if (totalWeight <= 1e-9f) return emptyList()

        return wordWeights.entries
            .map { Hit(it.key, it.value.first / totalWeight, it.value.second) }
            .sortedByDescending { it.probability }
    }

    companion object {
        const val DEFAULT_CAPACITY = 1024
        private val BINARY_MAGIC = byteArrayOf(0x4B, 0x4E, 0x4E, 0x4D) // "KNNM"
        private const val BINARY_VERSION = 1
        private const val HABIT_HALF_LIFE_MS = 30.0 * 24.0 * 60.0 * 60.0 * 1000.0
    }
}

class NeuralNextWordModel private constructor(
    val config: Config,
    val idToWord: List<String>,
    val wordToId: Map<String, Int>,
    private val tokenEmbed: FloatArray,
    private val unitEmbed: FloatArray,
    private val posEmbed: FloatArray?,
    private val ropeCos: FloatArray?,
    private val ropeSin: FloatArray?,
    private val layers: List<LayerWeights>,
    private val lnF: FloatArray,
    private val outBias: FloatArray,
) : NeuralNextWordScoring {

    data class Config(
        val formatVersion: Int,
        val vocabSize: Int,
        val dModel: Int,
        val nLayers: Int,
        val nHeads: Int,
        val dFF: Int,
        val maxSeqLen: Int,
        val bosId: Int,
        val unkId: Int,
        val sepId: Int?,
    )

    override val supportsMultiTurn: Boolean get() = config.sepId != null
    override val supportsContextTags: Boolean get() = wordToId.containsKey("<morning>")
    override val hiddenDimension: Int get() = config.dModel

    private val suppressedSpecialIds: IntArray = run {
        val ids = LinkedHashSet<Int>()
        for (i in idToWord.indices) {
            if (idToWord[i].startsWith("<")) ids.add(i)
        }
        ids.add(config.bosId)
        ids.add(config.unkId)
        config.sepId?.let { ids.add(it) }
        ids.toIntArray()
    }

    private val customUnitEmbeds = ConcurrentHashMap<String, FloatArray>()

    /** Reusable KV-cache for incremental `<0.4ms/token` autoregressive decoding & beam search. */
    class KVCache(
        var seqLen: Int,
        val kLayers: Array<FloatArray>,
        val vLayers: Array<FloatArray>,
        var lastHidden: FloatArray,
        var unitHidden: FloatArray,
    ) {
        fun deepCopy(): KVCache = KVCache(
            seqLen = seqLen,
            kLayers = Array(kLayers.size) { kLayers[it].copyOf() },
            vLayers = Array(vLayers.size) { vLayers[it].copyOf() },
            lastHidden = lastHidden.copyOf(),
            unitHidden = unitHidden.copyOf(),
        )
    }

    private sealed class FfnWeights {
        class Gelu(
            val w1: FloatArray, // [dFF, dModel]
            val b1: FloatArray, // [dFF]
            val w2: FloatArray, // [dModel, dFF]
            val b2: FloatArray, // [dModel]
        ) : FfnWeights()

        class SwiGlu(
            val wGate: FloatArray, // [dFF, dModel]
            val wUp: FloatArray,   // [dFF, dModel]
            val wDown: FloatArray, // [dModel, dFF]
        ) : FfnWeights()
    }

    private class LayerWeights(
        val ln1: FloatArray,   // [dModel]
        val wqkv: FloatArray,  // [3 * dModel, dModel] row-major
        val bqkv: FloatArray,  // [3 * dModel]
        val wo: FloatArray,    // [dModel, dModel]
        val bo: FloatArray,    // [dModel]
        val ln2: FloatArray,   // [dModel]
        val ffn: FfnWeights,
    )

    companion object {
        private val MAGIC = byteArrayOf(0x41, 0x41, 0x43, 0x4C) // "AACL"
        private const val FORMAT_VERSION_V1 = 1
        private const val FORMAT_VERSION_V2 = 2

        fun load(file: File): NeuralNextWordModel = fromBytes(file.readBytes())

        fun load(inputStream: InputStream): NeuralNextWordModel =
            fromBytes(inputStream.use { it.readBytes() })

        fun fromBytes(bytes: ByteArray): NeuralNextWordModel {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (buf.remaining() < 40) error("Truncated AACL binary header")

            val magic = ByteArray(4)
            buf.get(magic)
            require(magic.contentEquals(MAGIC)) { "Invalid magic in AACL binary" }

            val version = buf.int
            require(version == FORMAT_VERSION_V1 || version == FORMAT_VERSION_V2) {
                "Unsupported AACL format version: $version"
            }

            val vocabSize = buf.int
            val dModel = buf.int
            val nLayers = buf.int
            val nHeads = buf.int
            val dFF = buf.int
            val maxSeqLen = buf.int
            val bosId = buf.int
            val unkId = buf.int
            val sepId: Int? = if (version == FORMAT_VERSION_V2) buf.int else null

            require(
                vocabSize > 2 &&
                    dModel > 0 &&
                    nLayers > 0 &&
                    nHeads > 0 &&
                    dModel % nHeads == 0 &&
                    dFF > 0 &&
                    maxSeqLen >= 2 &&
                    bosId in 0 until vocabSize &&
                    unkId in 0 until vocabSize &&
                    (sepId == null || sepId in 0 until vocabSize),
            ) { "Invalid config in AACL binary" }

            val headDim = dModel / nHeads
            if (version == FORMAT_VERSION_V2) {
                require(headDim % 2 == 0) { "RoPE requires even headDim" }
            }

            val config = Config(
                formatVersion = version,
                vocabSize = vocabSize,
                dModel = dModel,
                nLayers = nLayers,
                nHeads = nHeads,
                dFF = dFF,
                maxSeqLen = maxSeqLen,
                bosId = bosId,
                unkId = unkId,
                sepId = sepId,
            )

            val words = ArrayList<String>(vocabSize)
            val lookup = HashMap<String, Int>(vocabSize * 2)
            for (idx in 0 until vocabSize) {
                val len = buf.short.toInt() and 0xFFFF
                val strBytes = ByteArray(len)
                buf.get(strBytes)
                val word = String(strBytes, Charsets.UTF_8)
                words.add(word)
                lookup[word] = idx
            }

            val tokenEmbed = readQuantizedMatrix(buf, vocabSize, dModel)
            val unitEmbed: FloatArray
            val posEmbed: FloatArray?
            val ropeCos: FloatArray?
            val ropeSin: FloatArray?

            if (version == FORMAT_VERSION_V2) {
                val semProj = readQuantizedMatrix(buf, dModel, dModel)
                val semEmbed = FloatArray(vocabSize * dModel)
                for (r in 0 until vocabSize) {
                    val tokOff = r * dModel
                    val outOff = r * dModel
                    for (o in 0 until dModel) {
                        val pOff = o * dModel
                        var acc = 0f
                        for (i in 0 until dModel) {
                            acc += tokenEmbed[tokOff + i] * semProj[pOff + i]
                        }
                        semEmbed[outOff + o] = acc
                    }
                }
                unitEmbed = normalizeRows(semEmbed, vocabSize, dModel)
                posEmbed = null
                val (cosTbl, sinTbl) = buildRopeTables(maxSeqLen, headDim)
                ropeCos = cosTbl
                ropeSin = sinTbl
            } else {
                unitEmbed = normalizeRows(tokenEmbed, vocabSize, dModel)
                posEmbed = readFloatArray(buf, maxSeqLen * dModel)
                ropeCos = null
                ropeSin = null
            }

            val layers = ArrayList<LayerWeights>(nLayers)
            for (l in 0 until nLayers) {
                val ln1 = readFloatArray(buf, dModel)
                val wqkv = readQuantizedMatrix(buf, 3 * dModel, dModel)
                val bqkv = readFloatArray(buf, 3 * dModel)
                val wo = readQuantizedMatrix(buf, dModel, dModel)
                val bo = readFloatArray(buf, dModel)
                val ln2 = readFloatArray(buf, dModel)
                val ffn = if (version == FORMAT_VERSION_V2) {
                    val wGate = readQuantizedMatrix(buf, dFF, dModel)
                    val wUp = readQuantizedMatrix(buf, dFF, dModel)
                    val wDown = readQuantizedMatrix(buf, dModel, dFF)
                    FfnWeights.SwiGlu(wGate, wUp, wDown)
                } else {
                    val w1 = readQuantizedMatrix(buf, dFF, dModel)
                    val b1 = readFloatArray(buf, dFF)
                    val w2 = readQuantizedMatrix(buf, dModel, dFF)
                    val b2 = readFloatArray(buf, dModel)
                    FfnWeights.Gelu(w1, b1, w2, b2)
                }
                layers.add(LayerWeights(ln1, wqkv, bqkv, wo, bo, ln2, ffn))
            }

            val lnF = readFloatArray(buf, dModel)
            val outBias = readFloatArray(buf, vocabSize)

            return NeuralNextWordModel(
                config = config,
                idToWord = words,
                wordToId = lookup,
                tokenEmbed = tokenEmbed,
                unitEmbed = unitEmbed,
                posEmbed = posEmbed,
                ropeCos = ropeCos,
                ropeSin = ropeSin,
                layers = layers,
                lnF = lnF,
                outBias = outBias,
            )
        }

        private fun buildRopeTables(maxSeqLen: Int, headDim: Int, base: Double = 10000.0): Pair<FloatArray, FloatArray> {
            val half = headDim / 2
            val invFreq = DoubleArray(half) { i -> 1.0 / base.pow((2.0 * i) / headDim.toDouble()) }
            val cosTbl = FloatArray(maxSeqLen * half)
            val sinTbl = FloatArray(maxSeqLen * half)
            for (t in 0 until maxSeqLen) {
                val baseIdx = t * half
                for (i in 0 until half) {
                    val angle = t.toDouble() * invFreq[i]
                    cosTbl[baseIdx + i] = cos(angle).toFloat()
                    sinTbl[baseIdx + i] = sin(angle).toFloat()
                }
            }
            return cosTbl to sinTbl
        }

        private fun readFloatArray(buf: ByteBuffer, count: Int): FloatArray {
            val out = FloatArray(count)
            for (i in 0 until count) {
                out[i] = buf.float
            }
            return out
        }

        private fun readQuantizedMatrix(buf: ByteBuffer, rows: Int, cols: Int): FloatArray {
            val scales = readFloatArray(buf, rows)
            val out = FloatArray(rows * cols)
            for (r in 0 until rows) {
                val scale = scales[r]
                val rowStart = r * cols
                for (c in 0 until cols) {
                    out[rowStart + c] = buf.get().toFloat() * scale
                }
            }
            return out
        }

        private fun normalizeRows(matrix: FloatArray, rows: Int, cols: Int): FloatArray {
            val out = FloatArray(rows * cols)
            for (r in 0 until rows) {
                val off = r * cols
                var sumSq = 0f
                for (c in 0 until cols) {
                    val v = matrix[off + c]
                    sumSq += v * v
                }
                val inv = if (sumSq > 1e-8f) 1f / sqrt(sumSq) else 0f
                for (c in 0 until cols) {
                    out[off + c] = matrix[off + c] * inv
                }
            }
            return out
        }
    }

    override fun nextWordDistribution(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
    ): FloatArray {
        val (logits, _) = forwardStep(after, previousContext, contextTags)
        return softmax(logits, suppressedSpecialIds)
    }

    override fun nextWordProbabilities(after: List<String>, topK: Int): List<Pair<String, Float>> =
        nextWordProbabilities(after, emptyList(), emptyList(), topK)

    override fun nextWordProbabilities(
        after: List<String>,
        previousContext: List<String>,
        topK: Int,
    ): List<Pair<String, Float>> = nextWordWithHidden(after, previousContext, emptyList(), topK).first

    override fun nextWordProbabilities(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
        topK: Int,
    ): List<Pair<String, Float>> = nextWordWithHidden(after, previousContext, contextTags, topK).first

    override fun nextWordWithHidden(
        after: List<String>,
        previousContext: List<String>,
        topK: Int,
    ): Pair<List<Pair<String, Float>>, FloatArray> =
        nextWordWithHidden(after, previousContext, emptyList(), topK)

    override fun nextWordWithHidden(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
        topK: Int,
    ): Pair<List<Pair<String, Float>>, FloatArray> {
        if (topK <= 0) return emptyList<Pair<String, Float>>() to FloatArray(0)
        val (logits, unitHidden) = forwardStep(after, previousContext, contextTags)
        val probs = softmax(logits, suppressedSpecialIds)
        return selectTopK(probs, topK) to unitHidden
    }

    private fun selectTopK(probs: FloatArray, topK: Int): List<Pair<String, Float>> {
        val k = min(topK, config.vocabSize)
        val bestIds = IntArray(k)
        val bestProbs = FloatArray(k) { -1f }
        var filled = 0
        var minProb = -1f

        for (id in 0 until config.vocabSize) {
            val p = probs[id]
            if (filled < k) {
                var pos = filled
                while (pos > 0 && bestProbs[pos - 1] < p) {
                    bestProbs[pos] = bestProbs[pos - 1]
                    bestIds[pos] = bestIds[pos - 1]
                    pos--
                }
                bestProbs[pos] = p
                bestIds[pos] = id
                filled++
                if (filled == k) minProb = bestProbs[k - 1]
            } else if (p > minProb) {
                var pos = k - 1
                while (pos > 0 && bestProbs[pos - 1] < p) {
                    bestProbs[pos] = bestProbs[pos - 1]
                    bestIds[pos] = bestIds[pos - 1]
                    pos--
                }
                bestProbs[pos] = p
                bestIds[pos] = id
                minProb = bestProbs[k - 1]
            }
        }

        val result = ArrayList<Pair<String, Float>>(filled)
        for (i in 0 until filled) {
            val p = bestProbs[i]
            if (p <= 1e-6f) continue
            val word = idToWord[bestIds[i]]
            if (word.startsWith("<")) continue
            result.add(word to p)
        }
        return result
    }

    override fun finalHiddenState(after: List<String>, previousContext: List<String>): FloatArray =
        finalHiddenState(after, previousContext, emptyList())

    override fun finalHiddenState(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
    ): FloatArray = forwardHidden(after, previousContext, contextTags).second

    fun forwardLogits(
        after: List<String>,
        previousContext: List<String> = emptyList(),
        contextTags: List<String> = emptyList(),
    ): FloatArray = forwardStep(after, previousContext, contextTags).first

    fun encodeInputIds(
        after: List<String>,
        previousContext: List<String> = emptyList(),
        contextTags: List<String> = emptyList(),
    ): IntArray = buildInputIds(after, previousContext, contextTags)

    fun prefill(ids: IntArray): KVCache {
        val clamped = if (ids.size > config.maxSeqLen) ids.copyOfRange(ids.size - config.maxSeqLen, ids.size) else ids
        val seqLen = clamped.size
        val d = config.dModel
        val nHeads = config.nHeads
        val headDim = d / nHeads
        val halfDim = headDim / 2
        val dFF = config.dFF
        val attnScale = 1f / sqrt(headDim.toFloat())

        val x = FloatArray(seqLen * d)
        val posTbl = posEmbed
        if (posTbl != null) {
            for (t in 0 until seqLen) {
                val tokOff = clamped[t] * d
                val posOff = t * d
                for (i in 0 until d) x[posOff + i] = tokenEmbed[tokOff + i] + posTbl[posOff + i]
            }
        } else {
            for (t in 0 until seqLen) {
                System.arraycopy(tokenEmbed, clamped[t] * d, x, t * d, d)
            }
        }

        val normBuf = FloatArray(seqLen * d)
        val qkv = FloatArray(seqLen * 3 * d)
        val attnOut = FloatArray(seqLen * d)
        val projOut = FloatArray(seqLen * d)
        val ffHidden = FloatArray(seqLen * dFF)
        val ffUp = if (config.formatVersion == FORMAT_VERSION_V2) FloatArray(seqLen * dFF) else FloatArray(0)
        val scores = FloatArray(seqLen)

        val kLayers = Array(layers.size) { FloatArray(config.maxSeqLen * d) }
        val vLayers = Array(layers.size) { FloatArray(config.maxSeqLen * d) }

        for (layerIdx in layers.indices) {
            val layer = layers[layerIdx]
            rmsNorm(x, layer.ln1, seqLen, d, normBuf)
            linearRowMajor(normBuf, layer.wqkv, layer.bqkv, seqLen, d, 3 * d, qkv)

            if (ropeCos != null && ropeSin != null) {
                for (t in 0 until seqLen) {
                    val rowBase = t * 3 * d
                    val ropeBase = t * halfDim
                    for (h in 0 until nHeads) {
                        val qBase = rowBase + h * headDim
                        val kBase = rowBase + d + h * headDim
                        for (i in 0 until halfDim) {
                            val c = ropeCos[ropeBase + i]
                            val s = ropeSin[ropeBase + i]

                            val q1 = qkv[qBase + i]
                            val q2 = qkv[qBase + halfDim + i]
                            qkv[qBase + i] = q1 * c - q2 * s
                            qkv[qBase + halfDim + i] = q2 * c + q1 * s

                            val k1 = qkv[kBase + i]
                            val k2 = qkv[kBase + halfDim + i]
                            qkv[kBase + i] = k1 * c - k2 * s
                            qkv[kBase + halfDim + i] = k2 * c + k1 * s
                        }
                    }
                }
            }

            val kBuf = kLayers[layerIdx]
            val vBuf = vLayers[layerIdx]
            for (t in 0 until seqLen) {
                val rowBase = t * 3 * d
                val dstBase = t * d
                System.arraycopy(qkv, rowBase + d, kBuf, dstBase, d)
                System.arraycopy(qkv, rowBase + 2 * d, vBuf, dstBase, d)
            }

            for (h in 0 until nHeads) {
                val hBase = h * headDim
                for (t in 0 until seqLen) {
                    val qOff = t * 3 * d + hBase
                    var maxScore = Float.NEGATIVE_INFINITY
                    for (s in 0..t) {
                        val kOff = s * d + hBase
                        var dot = 0f
                        for (i in 0 until headDim) dot += qkv[qOff + i] * kBuf[kOff + i]
                        val scaled = dot * attnScale
                        scores[s] = scaled
                        if (scaled > maxScore) maxScore = scaled
                    }
                    var sumExp = 0f
                    for (s in 0..t) {
                        val e = exp((scores[s] - maxScore).toDouble()).toFloat()
                        scores[s] = e
                        sumExp += e
                    }
                    val invSum = 1f / max(sumExp, 1e-9f)
                    val outOff = t * d + hBase
                    for (i in 0 until headDim) attnOut[outOff + i] = 0f
                    for (s in 0..t) {
                        val w = scores[s] * invSum
                        val vOff = s * d + hBase
                        for (i in 0 until headDim) attnOut[outOff + i] += w * vBuf[vOff + i]
                    }
                }
            }

            linearRowMajor(attnOut, layer.wo, layer.bo, seqLen, d, d, projOut)
            for (i in x.indices) x[i] += projOut[i]

            rmsNorm(x, layer.ln2, seqLen, d, normBuf)
            when (val ffn = layer.ffn) {
                is FfnWeights.Gelu -> {
                    linearRowMajor(normBuf, ffn.w1, ffn.b1, seqLen, d, dFF, ffHidden)
                    geluInPlace(ffHidden)
                    linearRowMajor(ffHidden, ffn.w2, ffn.b2, seqLen, dFF, d, projOut)
                    for (i in x.indices) x[i] += projOut[i]
                }
                is FfnWeights.SwiGlu -> {
                    linearRowMajorNoBias(normBuf, ffn.wGate, seqLen, d, dFF, ffHidden)
                    linearRowMajorNoBias(normBuf, ffn.wUp, seqLen, d, dFF, ffUp)
                    for (idx in 0 until seqLen * dFF) {
                        val g = ffHidden[idx]
                        val silu = g / (1f + exp((-g).toDouble()).toFloat())
                        ffHidden[idx] = silu * ffUp[idx]
                    }
                    linearRowMajorNoBias(ffHidden, ffn.wDown, seqLen, dFF, d, projOut)
                    for (i in x.indices) x[i] += projOut[i]
                }
            }
        }

        val (lastHidden, unitHidden) = finalizeLastHidden(x, seqLen)
        return KVCache(seqLen, kLayers, vLayers, lastHidden, unitHidden)
    }

    fun stepOneToken(tokenId: Int, cache: KVCache): FloatArray {
        val t = cache.seqLen
        if (t >= config.maxSeqLen || tokenId !in 0 until config.vocabSize) return FloatArray(0)
        val d = config.dModel
        val nHeads = config.nHeads
        val headDim = d / nHeads
        val halfDim = headDim / 2
        val dFF = config.dFF
        val attnScale = 1f / sqrt(headDim.toFloat())

        val x = FloatArray(d)
        val tokOff = tokenId * d
        val posTbl = posEmbed
        if (posTbl != null) {
            val posOff = t * d
            for (i in 0 until d) x[i] = tokenEmbed[tokOff + i] + posTbl[posOff + i]
        } else {
            System.arraycopy(tokenEmbed, tokOff, x, 0, d)
        }

        val normBuf = FloatArray(d)
        val qkv = FloatArray(3 * d)
        val attnOut = FloatArray(d)
        val projOut = FloatArray(d)
        val ffHidden = FloatArray(dFF)
        val ffUp = if (config.formatVersion == FORMAT_VERSION_V2) FloatArray(dFF) else FloatArray(0)
        val newLen = t + 1
        val scores = FloatArray(newLen)

        for (layerIdx in layers.indices) {
            val layer = layers[layerIdx]
            rmsNorm(x, layer.ln1, 1, d, normBuf)
            linearRowMajor(normBuf, layer.wqkv, layer.bqkv, 1, d, 3 * d, qkv)

            if (ropeCos != null && ropeSin != null) {
                val ropeBase = t * halfDim
                for (h in 0 until nHeads) {
                    val qBase = h * headDim
                    val kBase = d + h * headDim
                    for (i in 0 until halfDim) {
                        val c = ropeCos[ropeBase + i]
                        val s = ropeSin[ropeBase + i]

                        val q1 = qkv[qBase + i]
                        val q2 = qkv[qBase + halfDim + i]
                        qkv[qBase + i] = q1 * c - q2 * s
                        qkv[qBase + halfDim + i] = q2 * c + q1 * s

                        val k1 = qkv[kBase + i]
                        val k2 = qkv[kBase + halfDim + i]
                        qkv[kBase + i] = k1 * c - k2 * s
                        qkv[kBase + halfDim + i] = k2 * c + k1 * s
                    }
                }
            }

            val kBuf = cache.kLayers[layerIdx]
            val vBuf = cache.vLayers[layerIdx]
            val dstBase = t * d
            System.arraycopy(qkv, d, kBuf, dstBase, d)
            System.arraycopy(qkv, 2 * d, vBuf, dstBase, d)

            for (h in 0 until nHeads) {
                val hBase = h * headDim
                var maxScore = Float.NEGATIVE_INFINITY
                for (s in 0 until newLen) {
                    val kOff = s * d + hBase
                    var dot = 0f
                    for (i in 0 until headDim) dot += qkv[hBase + i] * kBuf[kOff + i]
                    val scaled = dot * attnScale
                    scores[s] = scaled
                    if (scaled > maxScore) maxScore = scaled
                }
                var sumExp = 0f
                for (s in 0 until newLen) {
                    val e = exp((scores[s] - maxScore).toDouble()).toFloat()
                    scores[s] = e
                    sumExp += e
                }
                val invSum = 1f / max(sumExp, 1e-9f)
                for (i in 0 until headDim) attnOut[hBase + i] = 0f
                for (s in 0 until newLen) {
                    val w = scores[s] * invSum
                    val vOff = s * d + hBase
                    for (i in 0 until headDim) attnOut[hBase + i] += w * vBuf[vOff + i]
                }
            }

            linearRowMajor(attnOut, layer.wo, layer.bo, 1, d, d, projOut)
            for (i in 0 until d) x[i] += projOut[i]

            rmsNorm(x, layer.ln2, 1, d, normBuf)
            when (val ffn = layer.ffn) {
                is FfnWeights.Gelu -> {
                    linearRowMajor(normBuf, ffn.w1, ffn.b1, 1, d, dFF, ffHidden)
                    geluInPlace(ffHidden)
                    linearRowMajor(ffHidden, ffn.w2, ffn.b2, 1, dFF, d, projOut)
                    for (i in 0 until d) x[i] += projOut[i]
                }
                is FfnWeights.SwiGlu -> {
                    linearRowMajorNoBias(normBuf, ffn.wGate, 1, d, dFF, ffHidden)
                    linearRowMajorNoBias(normBuf, ffn.wUp, 1, d, dFF, ffUp)
                    for (idx in 0 until dFF) {
                        val g = ffHidden[idx]
                        val silu = g / (1f + exp((-g).toDouble()).toFloat())
                        ffHidden[idx] = silu * ffUp[idx]
                    }
                    linearRowMajorNoBias(ffHidden, ffn.wDown, 1, dFF, d, projOut)
                    for (i in 0 until d) x[i] += projOut[i]
                }
            }
        }

        val (lastHidden, unitHidden) = finalizeLastHidden(x, 1)
        cache.seqLen = newLen
        cache.lastHidden = lastHidden
        cache.unitHidden = unitHidden
        return logitsFromHidden(lastHidden)
    }

    override fun beamCompletions(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String>,
        vocabulary: Set<String>,
        beamWidth: Int,
        maxSteps: Int,
        minProbability: Float,
    ): List<Pair<List<String>, Float>> {
        if (beamWidth <= 0 || maxSteps <= 0) return emptyList()
        val ids = buildInputIds(after, previousContext, contextTags)
        if (ids.size >= config.maxSeqLen) return emptyList()

        val baseCache = prefill(ids)
        val firstProbs = softmax(logitsFromHidden(baseCache.lastHidden), suppressedSpecialIds)
        val anchorWord = after.lastOrNull()?.lowercase() ?: ""

        val firstCands = selectTopK(firstProbs, max(beamWidth * 4, 12))
            .filter { (w, p) -> (vocabulary.isEmpty() || vocabulary.contains(w)) && w != anchorWord && p >= minProbability }
            .take(beamWidth)
        if (firstCands.isEmpty()) return emptyList()

        data class BeamState(
            val words: List<String>,
            val logProb: Float,
            val cache: KVCache,
        )

        var beams = firstCands.map { (w, p) ->
            BeamState(listOf(w), ln(max(p, 1e-6f)), baseCache)
        }
        val completed = mutableListOf<Pair<List<String>, Float>>()
        fun normScore(logProb: Float, count: Int): Float =
            exp((logProb / max(1, count).toDouble().pow(0.72))).toFloat()

        for (step in 1 until maxSteps) {
            val nextBeams = mutableListOf<BeamState>()
            for (beam in beams) {
                val lastWord = beam.words.lastOrNull()
                val lastId = lastWord?.let { wordToId[it] }
                if (lastId == null) {
                    completed.add(beam.words to normScore(beam.logProb, beam.words.size))
                    continue
                }
                val nextCache = beam.cache.deepCopy()
                val logits = stepOneToken(lastId, nextCache)
                if (logits.isEmpty()) {
                    completed.add(beam.words to normScore(beam.logProb, beam.words.size))
                    continue
                }
                val probs = softmax(logits, suppressedSpecialIds)
                val used = HashSet<String>(beam.words).apply { if (anchorWord.isNotEmpty()) add(anchorWord) }
                val stepMinProb = if (step == 1) 0.08f else 0.14f
                val exts = selectTopK(probs, 8)
                    .filter { (w, p) -> (vocabulary.isEmpty() || vocabulary.contains(w)) && !used.contains(w) && p >= stepMinProb }
                    .take(2)
                if (exts.isEmpty()) {
                    completed.add(beam.words to normScore(beam.logProb, beam.words.size))
                } else {
                    for ((w, p) in exts) {
                        nextBeams.add(BeamState(beam.words + w, beam.logProb + ln(max(p, 1e-6f)), nextCache))
                    }
                }
            }
            beams = nextBeams.sortedByDescending { normScore(it.logProb, it.words.size) }.take(beamWidth)
            if (beams.isEmpty()) break
        }
        for (beam in beams) {
            completed.add(beam.words to normScore(beam.logProb, beam.words.size))
        }
        val seen = HashSet<String>()
        return completed
            .sortedByDescending { it.second }
            .filter { seen.add(it.first.joinToString(" ")) }
    }

    private fun buildInputIds(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String> = emptyList(),
    ): IntArray {
        val tagIds = ArrayList<Int>(2)
        for (tag in contextTags.take(2)) {
            wordToId[tag.lowercase()]?.let { tagIds.add(it) }
        }

        val sepId = config.sepId
        if (sepId != null && previousContext.isNotEmpty()) {
            val overhead = 2 + tagIds.size
            val currBudget = min(12, max(1, config.maxSeqLen - overhead - 1))
            val currTail = if (after.size > currBudget) after.subList(after.size - currBudget, after.size) else after
            val prevBudget = max(0, config.maxSeqLen - overhead - currTail.size)
            val prevTail = if (previousContext.size > prevBudget) {
                previousContext.subList(previousContext.size - prevBudget, previousContext.size)
            } else {
                previousContext
            }
            val ids = IntArray(overhead + prevTail.size + currTail.size)
            var idx = 0
            ids[idx++] = config.bosId
            for (tid in tagIds) ids[idx++] = tid
            for (tok in prevTail) ids[idx++] = wordToId[tok.lowercase()] ?: config.unkId
            ids[idx++] = sepId
            for (tok in currTail) ids[idx++] = wordToId[tok.lowercase()] ?: config.unkId
            return ids
        } else {
            val maxContext = max(1, config.maxSeqLen - 1 - tagIds.size)
            val tail = if (after.size > maxContext) after.subList(after.size - maxContext, after.size) else after
            val ids = IntArray(tail.size + 1 + tagIds.size)
            var idx = 0
            ids[idx++] = config.bosId
            for (tid in tagIds) ids[idx++] = tid
            for (tok in tail) {
                ids[idx++] = wordToId[tok.lowercase()] ?: config.unkId
            }
            return ids
        }
    }

    private fun finalizeLastHidden(x: FloatArray, seqLen: Int): Pair<FloatArray, FloatArray> {
        val d = config.dModel
        val lastOffset = (seqLen - 1) * d
        val lastHidden = FloatArray(d)
        var sumSq = 0f
        for (i in 0 until d) {
            val v = x[lastOffset + i]
            sumSq += v * v
        }
        val invRMS = 1f / sqrt(sumSq / d.toFloat() + 1e-5f)
        for (i in 0 until d) lastHidden[i] = x[lastOffset + i] * invRMS * lnF[i]

        var hNormSq = 0f
        for (i in 0 until d) hNormSq += lastHidden[i] * lastHidden[i]
        val unitHidden = FloatArray(d)
        val invH = if (hNormSq > 1e-8f) 1f / sqrt(hNormSq) else 0f
        for (i in 0 until d) unitHidden[i] = lastHidden[i] * invH
        return lastHidden to unitHidden
    }

    private fun logitsFromHidden(lastHidden: FloatArray): FloatArray {
        val d = config.dModel
        val logits = FloatArray(config.vocabSize)
        for (v in 0 until config.vocabSize) {
            val vOff = v * d
            var dot = outBias[v]
            for (i in 0 until d) dot += tokenEmbed[vOff + i] * lastHidden[i]
            logits[v] = dot
        }
        return logits
    }

    private fun forwardHidden(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String> = emptyList(),
    ): Pair<FloatArray, FloatArray> {
        val ids = buildInputIds(after, previousContext, contextTags)
        val seqLen = ids.size
        val d = config.dModel
        val nHeads = config.nHeads
        val headDim = d / nHeads
        val halfDim = headDim / 2
        val dFF = config.dFF
        val attnScale = 1f / sqrt(headDim.toFloat())

        val x = FloatArray(seqLen * d)
        val posTbl = posEmbed
        if (posTbl != null) {
            for (t in 0 until seqLen) {
                val tokOff = ids[t] * d
                val posOff = t * d
                for (i in 0 until d) {
                    x[posOff + i] = tokenEmbed[tokOff + i] + posTbl[posOff + i]
                }
            }
        } else {
            for (t in 0 until seqLen) {
                val tokOff = ids[t] * d
                val outOff = t * d
                System.arraycopy(tokenEmbed, tokOff, x, outOff, d)
            }
        }

        val normBuf = FloatArray(seqLen * d)
        val qkv = FloatArray(seqLen * 3 * d)
        val attnOut = FloatArray(seqLen * d)
        val projOut = FloatArray(seqLen * d)
        val ffHidden = FloatArray(seqLen * dFF)
        val ffUp = if (config.formatVersion == FORMAT_VERSION_V2) FloatArray(seqLen * dFF) else FloatArray(0)
        val scores = FloatArray(seqLen)

        for (layer in layers) {
            rmsNorm(x, layer.ln1, seqLen, d, normBuf)
            linearRowMajor(normBuf, layer.wqkv, layer.bqkv, seqLen, d, 3 * d, qkv)

            if (ropeCos != null && ropeSin != null) {
                for (t in 0 until seqLen) {
                    val rowBase = t * 3 * d
                    val ropeBase = t * halfDim
                    for (h in 0 until nHeads) {
                        val qBase = rowBase + h * headDim
                        val kBase = rowBase + d + h * headDim
                        for (i in 0 until halfDim) {
                            val c = ropeCos[ropeBase + i]
                            val s = ropeSin[ropeBase + i]

                            val q1 = qkv[qBase + i]
                            val q2 = qkv[qBase + halfDim + i]
                            qkv[qBase + i] = q1 * c - q2 * s
                            qkv[qBase + halfDim + i] = q2 * c + q1 * s

                            val k1 = qkv[kBase + i]
                            val k2 = qkv[kBase + halfDim + i]
                            qkv[kBase + i] = k1 * c - k2 * s
                            qkv[kBase + halfDim + i] = k2 * c + k1 * s
                        }
                    }
                }
            }

            for (h in 0 until nHeads) {
                val hBase = h * headDim
                for (t in 0 until seqLen) {
                    val qOff = t * 3 * d + hBase
                    var maxScore = Float.NEGATIVE_INFINITY
                    for (s in 0..t) {
                        val kOff = s * 3 * d + d + hBase
                        var dot = 0f
                        for (i in 0 until headDim) {
                            dot += qkv[qOff + i] * qkv[kOff + i]
                        }
                        val scaled = dot * attnScale
                        scores[s] = scaled
                        if (scaled > maxScore) maxScore = scaled
                    }
                    var sumExp = 0f
                    for (s in 0..t) {
                        val e = exp((scores[s] - maxScore).toDouble()).toFloat()
                        scores[s] = e
                        sumExp += e
                    }
                    val invSum = 1f / max(sumExp, 1e-9f)
                    val outOff = t * d + hBase
                    for (i in 0 until headDim) attnOut[outOff + i] = 0f
                    for (s in 0..t) {
                        val w = scores[s] * invSum
                        val vOff = s * 3 * d + 2 * d + hBase
                        for (i in 0 until headDim) {
                            attnOut[outOff + i] += w * qkv[vOff + i]
                        }
                    }
                }
            }

            linearRowMajor(attnOut, layer.wo, layer.bo, seqLen, d, d, projOut)
            for (i in x.indices) x[i] += projOut[i]

            rmsNorm(x, layer.ln2, seqLen, d, normBuf)
            when (val ffn = layer.ffn) {
                is FfnWeights.Gelu -> {
                    linearRowMajor(normBuf, ffn.w1, ffn.b1, seqLen, d, dFF, ffHidden)
                    geluInPlace(ffHidden)
                    linearRowMajor(ffHidden, ffn.w2, ffn.b2, seqLen, dFF, d, projOut)
                    for (i in x.indices) x[i] += projOut[i]
                }
                is FfnWeights.SwiGlu -> {
                    linearRowMajorNoBias(normBuf, ffn.wGate, seqLen, d, dFF, ffHidden)
                    linearRowMajorNoBias(normBuf, ffn.wUp, seqLen, d, dFF, ffUp)
                    for (idx in 0 until seqLen * dFF) {
                        val g = ffHidden[idx]
                        val silu = g / (1f + exp((-g).toDouble()).toFloat())
                        ffHidden[idx] = silu * ffUp[idx]
                    }
                    linearRowMajorNoBias(ffHidden, ffn.wDown, seqLen, dFF, d, projOut)
                    for (i in x.indices) x[i] += projOut[i]
                }
            }
        }

        return finalizeLastHidden(x, seqLen)
    }

    private fun forwardStep(
        after: List<String>,
        previousContext: List<String>,
        contextTags: List<String> = emptyList(),
    ): Pair<FloatArray, FloatArray> {
        val (lastHidden, unitHidden) = forwardHidden(after, previousContext, contextTags)
        return logitsFromHidden(lastHidden) to unitHidden
    }

    override fun registerCustomWord(word: String, siblingWords: List<String>) {
        val clean = word.trim().lowercase()
        if (clean.isEmpty() || wordToId.containsKey(clean)) return
        val d = config.dModel
        val sum = FloatArray(d)
        var matched = 0
        for (sib in siblingWords) {
            val id = wordToId[sib.trim().lowercase()] ?: continue
            val off = id * d
            for (i in 0 until d) sum[i] += unitEmbed[off + i]
            matched++
        }
        if (matched == 0) return
        var sumSq = 0f
        for (i in 0 until d) sumSq += sum[i] * sum[i]
        if (sumSq <= 1e-8f) return
        val inv = 1f / sqrt(sumSq)
        for (i in 0 until d) sum[i] *= inv
        customUnitEmbeds[clean] = sum
    }

    override fun semanticSimilarities(
        forRecentWords: List<String>,
        candidates: List<String>,
    ): Map<String, Float> {
        if (candidates.isEmpty()) return emptyMap()
        val centroid = topicCentroid(forRecentWords) ?: return emptyMap()
        val d = config.dModel
        val out = HashMap<String, Float>(candidates.size)
        for (word in candidates) {
            val lower = word.lowercase()
            val id = wordToId[lower]
            var dot = 0f
            if (id != null) {
                val off = id * d
                for (i in 0 until d) dot += unitEmbed[off + i] * centroid[i]
            } else {
                val customVec = customUnitEmbeds[lower] ?: continue
                if (customVec.size != d) continue
                for (i in 0 until d) dot += customVec[i] * centroid[i]
            }
            if (dot > 0f) out[lower] = dot
        }
        return out
    }

    override fun semanticNeighbors(
        forRecentWords: List<String>,
        excluding: Set<String>,
        limit: Int,
    ): List<Pair<String, Float>> {
        if (limit <= 0) return emptyList()
        val centroid = topicCentroid(forRecentWords) ?: return emptyList()
        val d = config.dModel
        val excluded = HashSet<String>(excluding.size + forRecentWords.size)
        excluding.forEach { excluded.add(it.lowercase()) }
        forRecentWords.forEach { excluded.add(it.lowercase()) }

        val best = ArrayList<Pair<String, Float>>(limit + 1)
        var minSim = 0.25f

        fun consider(word: String, sim: Float) {
            if (sim <= minSim || word.startsWith("<") || excluded.contains(word)) return
            if (best.size < limit) {
                best.add(word to sim)
                if (best.size == limit) {
                    best.sortByDescending { it.second }
                    minSim = max(0.25f, best[limit - 1].second)
                }
            } else {
                var pos = limit - 1
                while (pos > 0 && best[pos - 1].second < sim) {
                    best[pos] = best[pos - 1]
                    pos--
                }
                best[pos] = word to sim
                minSim = max(0.25f, best[limit - 1].second)
            }
        }

        for (id in 0 until config.vocabSize) {
            if (id == config.bosId || id == config.unkId || id == config.sepId) continue
            val off = id * d
            var sim = 0f
            for (i in 0 until d) sim += unitEmbed[off + i] * centroid[i]
            consider(idToWord[id], sim)
        }
        for ((customWord, vec) in customUnitEmbeds) {
            if (vec.size != d) continue
            var sim = 0f
            for (i in 0 until d) sim += vec[i] * centroid[i]
            consider(customWord, sim)
        }
        if (best.size < limit) best.sortByDescending { it.second }
        return best
    }

    private fun topicCentroid(recentWords: List<String>): FloatArray? {
        val d = config.dModel
        val centroid = FloatArray(d)
        var weight = 1f
        var matched = 0
        for (raw in recentWords.take(8)) {
            val lower = raw.lowercase()
            val id = wordToId[lower]
            if (id != null) {
                val off = id * d
                for (i in 0 until d) centroid[i] += weight * unitEmbed[off + i]
                matched++
            } else {
                val customVec = customUnitEmbeds[lower]
                if (customVec != null && customVec.size == d) {
                    for (i in 0 until d) centroid[i] += weight * customVec[i]
                    matched++
                }
            }
            weight *= 0.75f
        }
        if (matched == 0) return null
        var sumSq = 0f
        for (i in 0 until d) sumSq += centroid[i] * centroid[i]
        if (sumSq <= 1e-8f) return null
        val inv = 1f / sqrt(sumSq)
        for (i in 0 until d) centroid[i] *= inv
        return centroid
    }

    private fun rmsNorm(input: FloatArray, weight: FloatArray, seqLen: Int, d: Int, out: FloatArray) {
        for (t in 0 until seqLen) {
            val off = t * d
            var sumSq = 0f
            for (i in 0 until d) {
                val v = input[off + i]
                sumSq += v * v
            }
            val invRMS = 1f / sqrt(sumSq / d.toFloat() + 1e-5f)
            for (i in 0 until d) {
                out[off + i] = input[off + i] * invRMS * weight[i]
            }
        }
    }

    /** Computes out[t, o] = bias[o] + sum_i input[t, i] * weight[o, i]. */
    private fun linearRowMajor(
        input: FloatArray,
        weight: FloatArray,
        bias: FloatArray,
        seqLen: Int,
        inDim: Int,
        outDim: Int,
        out: FloatArray,
    ) {
        for (t in 0 until seqLen) {
            val inOff = t * inDim
            val outOff = t * outDim
            for (o in 0 until outDim) {
                val wOff = o * inDim
                var acc = bias[o]
                for (i in 0 until inDim) {
                    acc += input[inOff + i] * weight[wOff + i]
                }
                out[outOff + o] = acc
            }
        }
    }

    /** Computes out[t, o] = sum_i input[t, i] * weight[o, i] (bias-free SwiGLU). */
    private fun linearRowMajorNoBias(
        input: FloatArray,
        weight: FloatArray,
        seqLen: Int,
        inDim: Int,
        outDim: Int,
        out: FloatArray,
    ) {
        for (t in 0 until seqLen) {
            val inOff = t * inDim
            val outOff = t * outDim
            for (o in 0 until outDim) {
                val wOff = o * inDim
                var acc = 0f
                for (i in 0 until inDim) {
                    acc += input[inOff + i] * weight[wOff + i]
                }
                out[outOff + o] = acc
            }
        }
    }

    private fun geluInPlace(values: FloatArray) {
        val k0 = 0.7978845608f
        val k1 = 0.044715f
        for (i in values.indices) {
            val x = values[i]
            val inner = k0 * (x + k1 * x * x * x)
            values[i] = 0.5f * x * (1f + tanh(inner.toDouble()).toFloat())
        }
    }

    private fun softmax(logits: FloatArray, suppressIds: IntArray): FloatArray {
        val out = logits.copyOf()
        for (sid in suppressIds) {
            if (sid in out.indices) out[sid] = Float.NEGATIVE_INFINITY
        }
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in out) if (v > maxVal) maxVal = v
        var sumExp = 0f
        for (i in out.indices) {
            val v = out[i]
            if (v.isFinite()) {
                val e = exp((v - maxVal).toDouble()).toFloat()
                out[i] = e
                sumExp += e
            } else {
                out[i] = 0f
            }
        }
        val inv = 1f / max(sumExp, 1e-9f)
        for (i in out.indices) out[i] *= inv
        return out
    }
}
