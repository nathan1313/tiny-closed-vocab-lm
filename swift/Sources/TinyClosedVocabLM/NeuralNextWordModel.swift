import Accelerate
import Foundation

/// Synchronous, strictly on-device neural next-word and semantic-topic scorer.
///
/// Designed for low-latency (`<5ms` p95) offline inference with zero network calls
/// and zero external ML runtime dependencies.
public protocol NeuralNextWordScoring: Sendable {
    /// Whether this model supports `<sep>` multi-turn / previous-utterance conditioning.
    var supportsMultiTurn: Bool { get }

    /// Whether this model supports time-of-day & routine context prefix tags
    /// (`<morning>`, `<evening>`, `<mealtime>`, `<playtime>`, `<school>`, `<social>`, `<bedtime>`).
    var supportsContextTags: Bool { get }

    /// Hidden state dimension (`dModel`) for on-device kNN-LM personalization (`0` if unsupported).
    var hiddenDimension: Int { get }

    /// Returns the full post-softmax probability distribution over `vocabSize` tokens
    /// (with special `<...>` tokens suppressed to `0`).
    func nextWordDistribution(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String]
    ) -> [Float]

    /// Returns the top `topK` predicted next words (lowercased) with calibrated
    /// probabilities in `0...1`, sorted highest probability first.
    /// An empty `tokens` array predicts sentence-starting words.
    func nextWordProbabilities(after tokens: [String], topK: Int) -> [(word: String, probability: Float)]

    /// Multi-turn variant conditioning on `previousContext` separated by `<sep>` before `tokens`.
    func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> [(word: String, probability: Float)]

    /// Context-conditioned variant adding optional routine/time tags (`<morning>`, `<mealtime>`).
    func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> [(word: String, probability: Float)]

    /// Runs ONE forward pass returning both top-K next-word probabilities AND the L2-normalized
    /// final hidden state (used by ``NeuralPersonalMemory`` for zero-cost kNN-LM blending).
    func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float])

    /// Context-tag variant of ``nextWordWithHidden(after:previousContext:topK:)``.
    func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float])

    /// Returns the L2-normalized final hidden state for `(previousContext, tokens)`.
    func finalHiddenState(after tokens: [String], previousContext: [String]) -> [Float]

    /// Context-tag variant of ``finalHiddenState(after:previousContext:)``.
    func finalHiddenState(after tokens: [String], previousContext: [String], contextTags: [String]) -> [Float]

    /// KV-cached multi-word beam search for multi-token phrase completions.
    func beamCompletions(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        vocabulary: Set<String>,
        beamWidth: Int,
        maxSteps: Int,
        minProbability: Float
    ) -> [(words: [String], score: Float)]

    /// Registers a zero-shot semantic embedding for a newly added out-of-vocabulary custom word
    /// by inheriting the L2-normalized semantic centroid of known sibling words.
    func registerCustomWord(_ word: String, siblingWords: [String])

    /// Returns cosine similarities in `0...1` between the semantic centroid of
    /// `recentWords` and each candidate word in `candidates`.
    func semanticSimilarities(for recentWords: [String], candidates: [String]) -> [String: Float]

    /// Returns the top `limit` semantically closest vocabulary words to `recentWords`,
    /// excluding any word in `excluding` and any word already in `recentWords`.
    func semanticNeighbors(
        for recentWords: [String],
        excluding: Set<String>,
        limit: Int
    ) -> [(word: String, similarity: Float)]
}

public extension NeuralNextWordScoring {
    var supportsMultiTurn: Bool { false }
    var supportsContextTags: Bool { false }
    var hiddenDimension: Int { 0 }

    func nextWordDistribution(
        after tokens: [String],
        previousContext: [String] = [],
        contextTags: [String] = []
    ) -> [Float] {
        []
    }

    func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> [(word: String, probability: Float)] {
        nextWordProbabilities(after: tokens, topK: topK)
    }

    func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> [(word: String, probability: Float)] {
        nextWordProbabilities(after: tokens, previousContext: previousContext, topK: topK)
    }

    func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float]) {
        (nextWordProbabilities(after: tokens, previousContext: previousContext, topK: topK), [])
    }

    func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float]) {
        nextWordWithHidden(after: tokens, previousContext: previousContext, topK: topK)
    }

    func finalHiddenState(after tokens: [String], previousContext: [String]) -> [Float] {
        []
    }

    func finalHiddenState(after tokens: [String], previousContext: [String], contextTags: [String]) -> [Float] {
        finalHiddenState(after: tokens, previousContext: previousContext)
    }

    func beamCompletions(
        after tokens: [String],
        previousContext: [String] = [],
        contextTags: [String] = [],
        vocabulary: Set<String> = [],
        beamWidth: Int = 3,
        maxSteps: Int = 3,
        minProbability: Float = 0.04
    ) -> [(words: [String], score: Float)] {
        []
    }

    func registerCustomWord(_ word: String, siblingWords: [String]) {}
}

/// On-device kNN-LM neural memory cache (Khandelwal et al.) for zero-backprop per-user
/// adaptation. Stores recent `(unitHiddenState, chosenWord)` pairs so the Transformer
/// adapts immediately to personal phrasing, routines, and out-of-vocabulary custom words.
///
/// Runs synchronously in `<0.15ms` via `vDSP_dotpr` with zero network calls.
public final class NeuralPersonalMemory {
    public struct Entry: Sendable {
        public let hidden: [Float] // L2-normalized [dModel]
        public let word: String    // lowercased chosen word (may be OOV)
        public let at: Date

        public init(hidden: [Float], word: String, at: Date) {
            self.hidden = hidden
            self.word = word
            self.at = at
        }
    }

    public static let defaultCapacity = 1024
    public static let habitHalfLife: TimeInterval = 30 * 24 * 60 * 60
    public static let binaryMagic: [UInt8] = [0x4B, 0x4E, 0x4E, 0x4D] // "KNNM"
    public static let binaryVersion: UInt32 = 1

    private let capacity: Int
    private var entries: [Entry] = []

    public init(capacity: Int = NeuralPersonalMemory.defaultCapacity) {
        self.capacity = max(16, capacity)
        self.entries.reserveCapacity(min(256, self.capacity))
    }

    public var count: Int { entries.count }

    public func clear() {
        entries.removeAll(keepingCapacity: true)
    }

    /// Persists personal hidden-state memory in compact `KNNM` binary format
    /// (cross-platform identical to the Kotlin runtime). Strictly device-local.
    public func save(to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        guard let first = entries.first else {
            if FileManager.default.fileExists(atPath: url.path) {
                try? FileManager.default.removeItem(at: url)
            }
            return
        }
        let dim = first.hidden.count
        let valid = entries.filter { $0.hidden.count == dim }
        var buf = Data()
        buf.reserveCapacity(16 + valid.count * (16 + dim * 4))
        buf.append(contentsOf: Self.binaryMagic)
        appendUInt32(Self.binaryVersion, to: &buf)
        appendUInt32(UInt32(dim), to: &buf)
        appendUInt32(UInt32(valid.count), to: &buf)
        for entry in valid {
            appendUInt64(entry.at.timeIntervalSince1970.bitPattern, to: &buf)
            let wordBytes = Array(entry.word.utf8)
            let wordLen = min(wordBytes.count, Int(UInt16.max))
            appendUInt16(UInt16(wordLen), to: &buf)
            buf.append(contentsOf: wordBytes.prefix(wordLen))
            for v in entry.hidden {
                appendUInt32(v.bitPattern, to: &buf)
            }
        }
        try buf.write(to: url, options: .atomic)
    }

    /// Restores a previously saved `KNNM` binary memory file. Invalid or dimension-mismatched
    /// files return `false` cleanly so model upgrades never fail on stale caches.
    @discardableResult
    public func load(from url: URL, expectedDimension: Int? = nil) -> Bool {
        guard let data = try? Data(contentsOf: url), data.count >= 16 else { return false }
        let bytes = Array(data)
        guard bytes[0] == Self.binaryMagic[0],
              bytes[1] == Self.binaryMagic[1],
              bytes[2] == Self.binaryMagic[2],
              bytes[3] == Self.binaryMagic[3] else { return false }

        var offset = 4
        func readU16() -> UInt16? {
            guard offset + 2 <= bytes.count else { return nil }
            let v = UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
            offset += 2
            return v
        }
        func readU32() -> UInt32? {
            guard offset + 4 <= bytes.count else { return nil }
            let v = UInt32(bytes[offset])
                | (UInt32(bytes[offset + 1]) << 8)
                | (UInt32(bytes[offset + 2]) << 16)
                | (UInt32(bytes[offset + 3]) << 24)
            offset += 4
            return v
        }
        func readU64() -> UInt64? {
            guard offset + 8 <= bytes.count else { return nil }
            var v: UInt64 = 0
            for b in 0..<8 {
                v |= UInt64(bytes[offset + b]) << UInt64(b * 8)
            }
            offset += 8
            return v
        }

        guard let version = readU32(), version == Self.binaryVersion,
              let dimU32 = readU32(), let countU32 = readU32() else { return false }
        let dim = Int(dimU32)
        let count = Int(countU32)
        guard dim > 0 && dim <= 2048, count >= 0 && count <= 10_000 else { return false }
        if let expectedDimension, expectedDimension > 0, dim != expectedDimension {
            return false
        }

        var loaded: [Entry] = []
        loaded.reserveCapacity(min(count, capacity))
        for _ in 0..<count {
            guard let tsBits = readU64(), let wordLen = readU16() else { return false }
            let wLen = Int(wordLen)
            guard offset + wLen + dim * 4 <= bytes.count else { return false }
            guard let word = String(bytes: bytes[offset..<(offset + wLen)], encoding: .utf8) else { return false }
            offset += wLen
            var hidden = [Float](repeating: 0, count: dim)
            for i in 0..<dim {
                guard let bits = readU32() else { return false }
                hidden[i] = Float(bitPattern: bits)
            }
            loaded.append(Entry(hidden: hidden, word: word, at: Date(timeIntervalSince1970: Double(bitPattern: tsBits))))
        }
        entries = Array(loaded.suffix(capacity))
        return true
    }

    private func appendUInt16(_ value: UInt16, to data: inout Data) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
    }

    private func appendUInt32(_ value: UInt32, to data: inout Data) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
        data.append(UInt8((value >> 16) & 0xFF))
        data.append(UInt8((value >> 24) & 0xFF))
    }

    private func appendUInt64(_ value: UInt64, to data: inout Data) {
        for b in 0..<8 {
            data.append(UInt8((value >> UInt64(b * 8)) & 0xFF))
        }
    }

    public func record(hiddenState: [Float], word: String, at date: Date = Date()) {
        let clean = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !hiddenState.isEmpty, !clean.isEmpty else { return }
        if entries.count >= capacity {
            entries.removeFirst(entries.count - capacity + 1)
        }
        entries.append(Entry(hidden: hiddenState, word: clean, at: date))
    }

    /// Queries the personal hidden-state memory and returns recency-weighted kNN probabilities
    /// over candidate words, along with the strongest cosine similarity hit.
    public func probabilities(
        for hiddenState: [Float],
        now: Date = Date(),
        temperature: Float = 0.08,
        minSimilarity: Float = 0.65,
        topNeighbors: Int = 32
    ) -> [(word: String, probability: Float, maxSimilarity: Float)] {
        guard !hiddenState.isEmpty, !entries.isEmpty else { return [] }
        let d = hiddenState.count

        var hits: [(word: String, sim: Float, recencyWeight: Float)] = []
        hits.reserveCapacity(min(entries.count, 64))

        for entry in entries {
            guard entry.hidden.count == d else { continue }
            var dot: Float = 0
            vDSP_dotpr(hiddenState, 1, entry.hidden, 1, &dot, vDSP_Length(d))
            guard dot >= minSimilarity else { continue }
            let age = max(0, now.timeIntervalSince(entry.at))
            let recency = Float(exp2(-age / Self.habitHalfLife))
            hits.append((entry.word, dot, max(0.05, recency)))
        }
        guard !hits.isEmpty else { return [] }

        if hits.count > topNeighbors {
            hits.sort { $0.sim > $1.sim }
            hits = Array(hits.prefix(topNeighbors))
        }

        let maxSim = hits.reduce(Float(-1)) { max($0, $1.sim) }
        let invTemp = 1.0 / max(temperature, 1e-3)
        var wordWeights: [String: (weight: Float, bestSim: Float)] = [:]
        var totalWeight: Float = 0

        for hit in hits {
            let w = expf((hit.sim - maxSim) * invTemp) * hit.recencyWeight
            totalWeight += w
            if var cur = wordWeights[hit.word] {
                cur.weight += w
                if hit.sim > cur.bestSim { cur.bestSim = hit.sim }
                wordWeights[hit.word] = cur
            } else {
                wordWeights[hit.word] = (w, hit.sim)
            }
        }
        guard totalWeight > 1e-9 else { return [] }

        return wordWeights
            .map { (word: $0.key, probability: $0.value.weight / totalWeight, maxSimilarity: $0.value.bestSim) }
            .sorted { $0.probability > $1.probability }
    }
}

/// Compact closed-vocabulary causal Transformer language model executed synchronously
/// on-device via Apple Accelerate (`vDSP`), with zero external runtime dependencies.
///
/// Supports both `AACL` v1 (GELU + learned positional embeddings) and `AACL` v2:
/// - Closed whole-word vocabulary (zero BPE splitting, zero out-of-vocabulary hallucinations).
/// - Pre-LN RMSNorm causal Transformer with SwiGLU FFN, RoPE rotary positional embeddings,
///   `<sep>` multi-turn conditioning, and optional routine/context prefix tags.
/// - Decoupled semantic projection (`semProj`) precomputed at load time for sub-millisecond
///   cosine similarity & nearest-neighbor lookups without interfering with LM grammar logits.
/// - Per-row symmetric int8 quantized weight storage trained with STE QAT.
///
/// Immutable weights after `init` plus lock-protected custom embeddings make sharing a single
/// instance across threads safe.
public final class NeuralNextWordModel: NeuralNextWordScoring, @unchecked Sendable {

    public static let magic: [UInt8] = [0x41, 0x41, 0x43, 0x4C] // "AACL"
    public static let formatVersionV1: UInt32 = 1
    public static let formatVersionV2: UInt32 = 2

    public struct Config: Sendable, Equatable {
        public let formatVersion: UInt32
        public let vocabSize: Int
        public let dModel: Int
        public let nLayers: Int
        public let nHeads: Int
        public let dFF: Int
        public let maxSeqLen: Int
        public let bosID: Int
        public let unkID: Int
        public let sepID: Int?

        public init(
            formatVersion: UInt32,
            vocabSize: Int,
            dModel: Int,
            nLayers: Int,
            nHeads: Int,
            dFF: Int,
            maxSeqLen: Int,
            bosID: Int,
            unkID: Int,
            sepID: Int?
        ) {
            self.formatVersion = formatVersion
            self.vocabSize = vocabSize
            self.dModel = dModel
            self.nLayers = nLayers
            self.nHeads = nHeads
            self.dFF = dFF
            self.maxSeqLen = maxSeqLen
            self.bosID = bosID
            self.unkID = unkID
            self.sepID = sepID
        }
    }

    private enum FFNWeights {
        case gelu(w1T: [Float], b1: [Float], w2T: [Float], b2: [Float])
        case swiglu(wGateT: [Float], wUpT: [Float], wDownT: [Float])
    }

    private struct LayerWeights {
        let ln1: [Float]      // [dModel]
        let wqkvT: [Float]    // [dModel, 3 * dModel] (transposed for vDSP_mmul)
        let bqkv: [Float]     // [3 * dModel]
        let woT: [Float]      // [dModel, dModel]
        let bo: [Float]       // [dModel]
        let ln2: [Float]      // [dModel]
        let ffn: FFNWeights
    }

    public let config: Config
    public let idToWord: [String]
    public let wordToID: [String: Int]
    private let suppressedSpecialIDs: [Int]

    public var supportsMultiTurn: Bool { config.sepID != nil }
    public var supportsContextTags: Bool { wordToID["<morning>"] != nil }
    public var hiddenDimension: Int { config.dModel }

    private let tokenEmbed: [Float]   // [vocabSize, dModel]
    private let unitEmbed: [Float]    // [vocabSize, dModel], L2-normalized semantic space
    private let posEmbed: [Float]?    // v1 only: [maxSeqLen, dModel]
    private let ropeCos: [Float]?     // v2 only: [maxSeqLen, headDim/2]
    private let ropeSin: [Float]?     // v2 only: [maxSeqLen, headDim/2]
    private let layers: [LayerWeights]
    private let lnF: [Float]          // [dModel]
    private let outBias: [Float]      // [vocabSize]

    /// Thread-safe zero-shot semantic embeddings for user-added custom OOV words
    /// (inherited from the semantic centroid of known sibling words before tap #1).
    private let customEmbedLock = NSLock()
    private var customUnitEmbeds: [String: [Float]] = [:]

    /// Reusable KV-cache for incremental `<0.4ms/token` autoregressive decoding & beam search.
    public struct KVCache: Sendable {
        public var seqLen: Int
        public var kLayers: [[Float]] // [nLayers][seqLen * dModel] (post-RoPE)
        public var vLayers: [[Float]] // [nLayers][seqLen * dModel]
        public var lastHidden: [Float] // [dModel] post-final-RMSNorm
        public var unitHidden: [Float] // [dModel] L2-normalized
    }

    public static func load(
        from bundle: Bundle,
        resource: String = "model",
        withExtension ext: String = "bin"
    ) -> NeuralNextWordModel? {
        guard let url = bundle.url(forResource: resource, withExtension: ext),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? NeuralNextWordModel(data: data)
    }

    public convenience init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        try self.init(data: data)
    }

    public enum LoadError: Error, Equatable, Sendable {
        case truncated
        case badMagic
        case unsupportedVersion(UInt32)
        case invalidConfig
        case invalidUTF8
    }

    public init(data: Data) throws {
        var reader = BinaryReader(data: data)
        let magic = try reader.readBytes(4)
        guard magic == Self.magic else { throw LoadError.badMagic }
        let version = try reader.readUInt32()
        guard version == Self.formatVersionV1 || version == Self.formatVersionV2 else {
            throw LoadError.unsupportedVersion(version)
        }

        let vocabSize = Int(try reader.readUInt32())
        let dModel = Int(try reader.readUInt32())
        let nLayers = Int(try reader.readUInt32())
        let nHeads = Int(try reader.readUInt32())
        let dFF = Int(try reader.readUInt32())
        let maxSeqLen = Int(try reader.readUInt32())
        let bosID = Int(try reader.readUInt32())
        let unkID = Int(try reader.readUInt32())
        let sepID: Int? = (version == Self.formatVersionV2) ? Int(try reader.readUInt32()) : nil

        guard vocabSize > 2,
              dModel > 0,
              nLayers > 0,
              nHeads > 0,
              dModel % nHeads == 0,
              dFF > 0,
              maxSeqLen >= 2,
              bosID >= 0 && bosID < vocabSize,
              unkID >= 0 && unkID < vocabSize,
              (sepID == nil || (sepID! >= 0 && sepID! < vocabSize))
        else {
            throw LoadError.invalidConfig
        }

        let headDim = dModel / nHeads
        if version == Self.formatVersionV2 && headDim % 2 != 0 {
            throw LoadError.invalidConfig
        }

        self.config = Config(
            formatVersion: version,
            vocabSize: vocabSize,
            dModel: dModel,
            nLayers: nLayers,
            nHeads: nHeads,
            dFF: dFF,
            maxSeqLen: maxSeqLen,
            bosID: bosID,
            unkID: unkID,
            sepID: sepID
        )

        var words: [String] = []
        words.reserveCapacity(vocabSize)
        var lookup: [String: Int] = [:]
        lookup.reserveCapacity(vocabSize)
        for idx in 0..<vocabSize {
            let len = Int(try reader.readUInt16())
            let bytes = try reader.readBytes(len)
            guard let s = String(bytes: bytes, encoding: .utf8) else { throw LoadError.invalidUTF8 }
            words.append(s)
            lookup[s] = idx
        }
        self.idToWord = words
        self.wordToID = lookup
        var suppressed: [Int] = []
        for (idx, w) in words.enumerated() where w.hasPrefix("<") {
            suppressed.append(idx)
        }
        if !suppressed.contains(bosID) { suppressed.append(bosID) }
        if !suppressed.contains(unkID) { suppressed.append(unkID) }
        if let sepID, !suppressed.contains(sepID) { suppressed.append(sepID) }
        self.suppressedSpecialIDs = suppressed

        let embed = try reader.readQuantizedMatrix(rows: vocabSize, cols: dModel)
        self.tokenEmbed = embed

        if version == Self.formatVersionV2 {
            let semProj = try reader.readQuantizedMatrix(rows: dModel, cols: dModel)
            let semProjT = Self.transpose(semProj, rows: dModel, cols: dModel)
            var semEmbed = [Float](repeating: 0, count: vocabSize * dModel)
            vDSP_mmul(embed, 1, semProjT, 1, &semEmbed, 1, vDSP_Length(vocabSize), vDSP_Length(dModel), vDSP_Length(dModel))
            self.unitEmbed = Self.normalizeRows(semEmbed, rows: vocabSize, cols: dModel)
            self.posEmbed = nil
            let (cosTbl, sinTbl) = Self.buildRopeTables(maxSeqLen: maxSeqLen, headDim: headDim)
            self.ropeCos = cosTbl
            self.ropeSin = sinTbl
        } else {
            self.unitEmbed = Self.normalizeRows(embed, rows: vocabSize, cols: dModel)
            self.posEmbed = try reader.readFloat32Array(count: maxSeqLen * dModel)
            self.ropeCos = nil
            self.ropeSin = nil
        }

        var builtLayers: [LayerWeights] = []
        builtLayers.reserveCapacity(nLayers)
        for _ in 0..<nLayers {
            let ln1 = try reader.readFloat32Array(count: dModel)
            let wqkv = try reader.readQuantizedMatrix(rows: 3 * dModel, cols: dModel)
            let bqkv = try reader.readFloat32Array(count: 3 * dModel)
            let wo = try reader.readQuantizedMatrix(rows: dModel, cols: dModel)
            let bo = try reader.readFloat32Array(count: dModel)
            let ln2 = try reader.readFloat32Array(count: dModel)

            let ffn: FFNWeights
            if version == Self.formatVersionV2 {
                let wGate = try reader.readQuantizedMatrix(rows: dFF, cols: dModel)
                let wUp = try reader.readQuantizedMatrix(rows: dFF, cols: dModel)
                let wDown = try reader.readQuantizedMatrix(rows: dModel, cols: dFF)
                ffn = .swiglu(
                    wGateT: Self.transpose(wGate, rows: dFF, cols: dModel),
                    wUpT: Self.transpose(wUp, rows: dFF, cols: dModel),
                    wDownT: Self.transpose(wDown, rows: dModel, cols: dFF)
                )
            } else {
                let w1 = try reader.readQuantizedMatrix(rows: dFF, cols: dModel)
                let b1 = try reader.readFloat32Array(count: dFF)
                let w2 = try reader.readQuantizedMatrix(rows: dModel, cols: dFF)
                let b2 = try reader.readFloat32Array(count: dModel)
                ffn = .gelu(
                    w1T: Self.transpose(w1, rows: dFF, cols: dModel),
                    b1: b1,
                    w2T: Self.transpose(w2, rows: dModel, cols: dFF),
                    b2: b2
                )
            }

            builtLayers.append(LayerWeights(
                ln1: ln1,
                wqkvT: Self.transpose(wqkv, rows: 3 * dModel, cols: dModel),
                bqkv: bqkv,
                woT: Self.transpose(wo, rows: dModel, cols: dModel),
                bo: bo,
                ln2: ln2,
                ffn: ffn
            ))
        }
        self.layers = builtLayers
        self.lnF = try reader.readFloat32Array(count: dModel)
        self.outBias = try reader.readFloat32Array(count: vocabSize)
    }

    // MARK: - Next-Word Inference

    public func nextWordDistribution(
        after tokens: [String],
        previousContext: [String] = [],
        contextTags: [String] = []
    ) -> [Float] {
        let (logits, _) = forwardStep(after: tokens, previousContext: previousContext, contextTags: contextTags)
        return Self.softmax(logits, suppressing: suppressedSpecialIDs)
    }

    public func nextWordProbabilities(after tokens: [String], topK: Int) -> [(word: String, probability: Float)] {
        nextWordProbabilities(after: tokens, previousContext: [], contextTags: [], topK: topK)
    }

    public func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> [(word: String, probability: Float)] {
        nextWordWithHidden(after: tokens, previousContext: previousContext, contextTags: [], topK: topK).predictions
    }

    public func nextWordProbabilities(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> [(word: String, probability: Float)] {
        nextWordWithHidden(after: tokens, previousContext: previousContext, contextTags: contextTags, topK: topK).predictions
    }

    public func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float]) {
        nextWordWithHidden(after: tokens, previousContext: previousContext, contextTags: [], topK: topK)
    }

    public func nextWordWithHidden(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String],
        topK: Int
    ) -> (predictions: [(word: String, probability: Float)], unitHidden: [Float]) {
        guard topK > 0 else { return ([], []) }
        let (logits, unitHidden) = forwardStep(after: tokens, previousContext: previousContext, contextTags: contextTags)
        let probs = Self.softmax(logits, suppressing: suppressedSpecialIDs)
        return (selectTopK(probs: probs, topK: topK), unitHidden)
    }

    private func selectTopK(probs: [Float], topK: Int) -> [(word: String, probability: Float)] {
        let k = min(topK, config.vocabSize)
        var best: [(id: Int, prob: Float)] = []
        best.reserveCapacity(k + 1)
        var minProb: Float = -1

        for id in 0..<config.vocabSize {
            let p = probs[id]
            if best.count < k {
                best.append((id, p))
                if best.count == k {
                    best.sort { $0.prob > $1.prob }
                    minProb = best[k - 1].prob
                }
            } else if p > minProb {
                var pos = k - 1
                while pos > 0 && best[pos - 1].prob < p {
                    best[pos] = best[pos - 1]
                    pos -= 1
                }
                best[pos] = (id, p)
                minProb = best[k - 1].prob
            }
        }
        if best.count < k {
            best.sort { $0.prob > $1.prob }
        }
        return best.compactMap { entry in
            guard entry.prob > 1e-6 else { return nil }
            let word = idToWord[entry.id]
            guard !word.hasPrefix("<") else { return nil }
            return (word: word, probability: entry.prob)
        }
    }

    public func finalHiddenState(after tokens: [String], previousContext: [String] = []) -> [Float] {
        finalHiddenState(after: tokens, previousContext: previousContext, contextTags: [])
    }

    public func finalHiddenState(after tokens: [String], previousContext: [String], contextTags: [String]) -> [Float] {
        forwardHidden(after: tokens, previousContext: previousContext, contextTags: contextTags).unitHidden
    }

    /// Runs the full causal Transformer forward pass on `[<bos>, (<tag>,) (prev..., <sep>,) tokens...]`
    /// and returns raw logits of length `vocabSize` for the final position.
    public func forwardLogits(after tokens: [String], previousContext: [String] = [], contextTags: [String] = []) -> [Float] {
        forwardStep(after: tokens, previousContext: previousContext, contextTags: contextTags).logits
    }

    /// Encodes `(tokens, previousContext, contextTags)` into model token IDs suitable for ``prefill(ids:)``.
    public func encodeInputIDs(
        after tokens: [String],
        previousContext: [String] = [],
        contextTags: [String] = []
    ) -> [Int] {
        buildInputIDs(after: tokens, previousContext: previousContext, contextTags: contextTags)
    }

    // MARK: - KV-Cached Incremental Decoding & Beam Search

    /// Runs prefill over `ids` and captures per-layer post-RoPE K/V caches so subsequent
    /// tokens can be decoded incrementally in `<0.4ms/token` via ``stepOneToken(tokenID:cache:)``.
    public func prefill(ids: [Int]) -> KVCache {
        let clampedIDs = ids.count > config.maxSeqLen ? Array(ids.suffix(config.maxSeqLen)) : ids
        let seqLen = clampedIDs.count
        let d = config.dModel
        let nHeads = config.nHeads
        let headDim = d / nHeads
        let halfDim = headDim / 2
        let dFF = config.dFF
        let attnScale: Float = 1.0 / sqrt(Float(headDim))

        var x = [Float](repeating: 0, count: seqLen * d)
        if let posEmbed {
            for t in 0..<seqLen {
                let tokOffset = clampedIDs[t] * d
                let posOffset = t * d
                for i in 0..<d {
                    x[posOffset + i] = tokenEmbed[tokOffset + i] + posEmbed[posOffset + i]
                }
            }
        } else {
            for t in 0..<seqLen {
                let tokOffset = clampedIDs[t] * d
                let outOffset = t * d
                for i in 0..<d {
                    x[outOffset + i] = tokenEmbed[tokOffset + i]
                }
            }
        }

        var normBuf = [Float](repeating: 0, count: seqLen * d)
        var qkv = [Float](repeating: 0, count: seqLen * 3 * d)
        var attnOut = [Float](repeating: 0, count: seqLen * d)
        var projOut = [Float](repeating: 0, count: seqLen * d)
        var ffHidden = [Float](repeating: 0, count: seqLen * dFF)
        var ffUp = config.formatVersion == Self.formatVersionV2 ? [Float](repeating: 0, count: seqLen * dFF) : []
        var scores = [Float](repeating: 0, count: seqLen)

        var kLayers = [[Float]]()
        var vLayers = [[Float]]()
        kLayers.reserveCapacity(layers.count)
        vLayers.reserveCapacity(layers.count)

        for layer in layers {
            Self.rmsNorm(input: x, weight: layer.ln1, seqLen: seqLen, d: d, out: &normBuf)
            vDSP_mmul(normBuf, 1, layer.wqkvT, 1, &qkv, 1, vDSP_Length(seqLen), vDSP_Length(3 * d), vDSP_Length(d))
            Self.addBias(matrix: &qkv, bias: layer.bqkv, rows: seqLen, cols: 3 * d)

            if let ropeCos, let ropeSin {
                for t in 0..<seqLen {
                    let rowBase = t * 3 * d
                    let ropeBase = t * halfDim
                    for h in 0..<nHeads {
                        let qBase = rowBase + h * headDim
                        let kBase = rowBase + d + h * headDim
                        for i in 0..<halfDim {
                            let c = ropeCos[ropeBase + i]
                            let s = ropeSin[ropeBase + i]

                            let q1 = qkv[qBase + i]
                            let q2 = qkv[qBase + halfDim + i]
                            qkv[qBase + i] = q1 * c - q2 * s
                            qkv[qBase + halfDim + i] = q2 * c + q1 * s

                            let k1 = qkv[kBase + i]
                            let k2 = qkv[kBase + halfDim + i]
                            qkv[kBase + i] = k1 * c - k2 * s
                            qkv[kBase + halfDim + i] = k2 * c + k1 * s
                        }
                    }
                }
            }

            var kBuf = [Float](repeating: 0, count: seqLen * d)
            var vBuf = [Float](repeating: 0, count: seqLen * d)
            for t in 0..<seqLen {
                let rowBase = t * 3 * d
                let dstBase = t * d
                for i in 0..<d {
                    kBuf[dstBase + i] = qkv[rowBase + d + i]
                    vBuf[dstBase + i] = qkv[rowBase + 2 * d + i]
                }
            }
            kLayers.append(kBuf)
            vLayers.append(vBuf)

            for h in 0..<nHeads {
                let hBase = h * headDim
                for t in 0..<seqLen {
                    let qOff = t * 3 * d + hBase
                    var maxScore: Float = -.infinity
                    for s in 0...t {
                        let kOff = s * d + hBase
                        var dot: Float = 0
                        qkv.withUnsafeBufferPointer { qPtr in
                            kBuf.withUnsafeBufferPointer { kPtr in
                                vDSP_dotpr(qPtr.baseAddress! + qOff, 1, kPtr.baseAddress! + kOff, 1, &dot, vDSP_Length(headDim))
                            }
                        }
                        let scaled = dot * attnScale
                        scores[s] = scaled
                        if scaled > maxScore { maxScore = scaled }
                    }
                    var sumExp: Float = 0
                    for s in 0...t {
                        let e = expf(scores[s] - maxScore)
                        scores[s] = e
                        sumExp += e
                    }
                    let invSum = 1.0 / max(sumExp, 1e-9)
                    let outOff = t * d + hBase
                    for i in 0..<headDim { attnOut[outOff + i] = 0 }
                    for s in 0...t {
                        let w = scores[s] * invSum
                        let vOff = s * d + hBase
                        for i in 0..<headDim {
                            attnOut[outOff + i] += w * vBuf[vOff + i]
                        }
                    }
                }
            }

            vDSP_mmul(attnOut, 1, layer.woT, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(d))
            Self.addBias(matrix: &projOut, bias: layer.bo, rows: seqLen, cols: d)
            vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))

            Self.rmsNorm(input: x, weight: layer.ln2, seqLen: seqLen, d: d, out: &normBuf)

            switch layer.ffn {
            case let .gelu(w1T, b1, w2T, b2):
                vDSP_mmul(normBuf, 1, w1T, 1, &ffHidden, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                Self.addBias(matrix: &ffHidden, bias: b1, rows: seqLen, cols: dFF)
                Self.geluInPlace(&ffHidden)
                vDSP_mmul(ffHidden, 1, w2T, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(dFF))
                Self.addBias(matrix: &projOut, bias: b2, rows: seqLen, cols: d)
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))

            case let .swiglu(wGateT, wUpT, wDownT):
                vDSP_mmul(normBuf, 1, wGateT, 1, &ffHidden, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                vDSP_mmul(normBuf, 1, wUpT, 1, &ffUp, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                for idx in 0..<(seqLen * dFF) {
                    let g = ffHidden[idx]
                    let silu = g / (1.0 + expf(-g))
                    ffHidden[idx] = silu * ffUp[idx]
                }
                vDSP_mmul(ffHidden, 1, wDownT, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(dFF))
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))
            }
        }

        let (lastHidden, unitHidden) = finalizeLastHidden(x: x, seqLen: seqLen)
        return KVCache(seqLen: seqLen, kLayers: kLayers, vLayers: vLayers, lastHidden: lastHidden, unitHidden: unitHidden)
    }

    /// Appends a single token to `cache` in O(T) without recomputing earlier prefix tokens,
    /// returning raw next-word logits `[vocabSize]` (or `[]` if `maxSeqLen` is reached).
    public func stepOneToken(tokenID: Int, cache: inout KVCache) -> [Float] {
        let t = cache.seqLen
        guard t < config.maxSeqLen, tokenID >= 0, tokenID < config.vocabSize else { return [] }
        let d = config.dModel
        let nHeads = config.nHeads
        let headDim = d / nHeads
        let halfDim = headDim / 2
        let dFF = config.dFF
        let attnScale: Float = 1.0 / sqrt(Float(headDim))

        var x = [Float](repeating: 0, count: d)
        let tokOffset = tokenID * d
        if let posEmbed {
            let posOffset = t * d
            for i in 0..<d {
                x[i] = tokenEmbed[tokOffset + i] + posEmbed[posOffset + i]
            }
        } else {
            for i in 0..<d {
                x[i] = tokenEmbed[tokOffset + i]
            }
        }

        var normBuf = [Float](repeating: 0, count: d)
        var qkv = [Float](repeating: 0, count: 3 * d)
        var attnOut = [Float](repeating: 0, count: d)
        var projOut = [Float](repeating: 0, count: d)
        var ffHidden = [Float](repeating: 0, count: dFF)
        var ffUp = config.formatVersion == Self.formatVersionV2 ? [Float](repeating: 0, count: dFF) : []
        let newLen = t + 1
        var scores = [Float](repeating: 0, count: newLen)

        for (layerIdx, layer) in layers.enumerated() {
            Self.rmsNorm(input: x, weight: layer.ln1, seqLen: 1, d: d, out: &normBuf)
            vDSP_mmul(normBuf, 1, layer.wqkvT, 1, &qkv, 1, 1, vDSP_Length(3 * d), vDSP_Length(d))
            vDSP_vadd(qkv, 1, layer.bqkv, 1, &qkv, 1, vDSP_Length(3 * d))

            if let ropeCos, let ropeSin {
                let ropeBase = t * halfDim
                for h in 0..<nHeads {
                    let qBase = h * headDim
                    let kBase = d + h * headDim
                    for i in 0..<halfDim {
                        let c = ropeCos[ropeBase + i]
                        let s = ropeSin[ropeBase + i]

                        let q1 = qkv[qBase + i]
                        let q2 = qkv[qBase + halfDim + i]
                        qkv[qBase + i] = q1 * c - q2 * s
                        qkv[qBase + halfDim + i] = q2 * c + q1 * s

                        let k1 = qkv[kBase + i]
                        let k2 = qkv[kBase + halfDim + i]
                        qkv[kBase + i] = k1 * c - k2 * s
                        qkv[kBase + halfDim + i] = k2 * c + k1 * s
                    }
                }
            }

            cache.kLayers[layerIdx].append(contentsOf: qkv[d..<(2 * d)])
            cache.vLayers[layerIdx].append(contentsOf: qkv[(2 * d)..<(3 * d)])

            let kBuf = cache.kLayers[layerIdx]
            let vBuf = cache.vLayers[layerIdx]

            for h in 0..<nHeads {
                let hBase = h * headDim
                var maxScore: Float = -.infinity
                for s in 0..<newLen {
                    let kOff = s * d + hBase
                    var dot: Float = 0
                    qkv.withUnsafeBufferPointer { qPtr in
                        kBuf.withUnsafeBufferPointer { kPtr in
                            vDSP_dotpr(qPtr.baseAddress! + hBase, 1, kPtr.baseAddress! + kOff, 1, &dot, vDSP_Length(headDim))
                        }
                    }
                    let scaled = dot * attnScale
                    scores[s] = scaled
                    if scaled > maxScore { maxScore = scaled }
                }
                var sumExp: Float = 0
                for s in 0..<newLen {
                    let e = expf(scores[s] - maxScore)
                    scores[s] = e
                    sumExp += e
                }
                let invSum = 1.0 / max(sumExp, 1e-9)
                for i in 0..<headDim { attnOut[hBase + i] = 0 }
                for s in 0..<newLen {
                    let w = scores[s] * invSum
                    let vOff = s * d + hBase
                    for i in 0..<headDim {
                        attnOut[hBase + i] += w * vBuf[vOff + i]
                    }
                }
            }

            vDSP_mmul(attnOut, 1, layer.woT, 1, &projOut, 1, 1, vDSP_Length(d), vDSP_Length(d))
            vDSP_vadd(projOut, 1, layer.bo, 1, &projOut, 1, vDSP_Length(d))
            vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(d))

            Self.rmsNorm(input: x, weight: layer.ln2, seqLen: 1, d: d, out: &normBuf)

            switch layer.ffn {
            case let .gelu(w1T, b1, w2T, b2):
                vDSP_mmul(normBuf, 1, w1T, 1, &ffHidden, 1, 1, vDSP_Length(dFF), vDSP_Length(d))
                vDSP_vadd(ffHidden, 1, b1, 1, &ffHidden, 1, vDSP_Length(dFF))
                Self.geluInPlace(&ffHidden)
                vDSP_mmul(ffHidden, 1, w2T, 1, &projOut, 1, 1, vDSP_Length(d), vDSP_Length(dFF))
                vDSP_vadd(projOut, 1, b2, 1, &projOut, 1, vDSP_Length(d))
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(d))

            case let .swiglu(wGateT, wUpT, wDownT):
                vDSP_mmul(normBuf, 1, wGateT, 1, &ffHidden, 1, 1, vDSP_Length(dFF), vDSP_Length(d))
                vDSP_mmul(normBuf, 1, wUpT, 1, &ffUp, 1, 1, vDSP_Length(dFF), vDSP_Length(d))
                for idx in 0..<dFF {
                    let g = ffHidden[idx]
                    let silu = g / (1.0 + expf(-g))
                    ffHidden[idx] = silu * ffUp[idx]
                }
                vDSP_mmul(ffHidden, 1, wDownT, 1, &projOut, 1, 1, vDSP_Length(d), vDSP_Length(dFF))
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(d))
            }
        }

        let (lastHidden, unitHidden) = finalizeLastHidden(x: x, seqLen: 1)
        cache.seqLen = newLen
        cache.lastHidden = lastHidden
        cache.unitHidden = unitHidden
        return logitsFromHidden(lastHidden)
    }

    public func beamCompletions(
        after tokens: [String],
        previousContext: [String] = [],
        contextTags: [String] = [],
        vocabulary: Set<String> = [],
        beamWidth: Int = 3,
        maxSteps: Int = 3,
        minProbability: Float = 0.04
    ) -> [(words: [String], score: Float)] {
        guard beamWidth > 0, maxSteps > 0 else { return [] }
        let ids = buildInputIDs(after: tokens, previousContext: previousContext, contextTags: contextTags)
        guard ids.count < config.maxSeqLen else { return [] }

        let baseCache = prefill(ids: ids)
        let firstLogits = logitsFromHidden(baseCache.lastHidden)
        let firstProbs = Self.softmax(firstLogits, suppressing: suppressedSpecialIDs)
        let anchorWord = tokens.last?.lowercased() ?? ""

        let firstCandidates = selectTopK(probs: firstProbs, topK: max(beamWidth * 4, 12))
            .filter { (vocabulary.isEmpty || vocabulary.contains($0.word)) && $0.word != anchorWord && $0.probability >= minProbability }
            .prefix(beamWidth)

        guard !firstCandidates.isEmpty else { return [] }

        struct BeamState {
            var words: [String]
            var logProb: Float
            var cache: KVCache
            var finished: Bool
        }

        var beams: [BeamState] = firstCandidates.map { cand in
            BeamState(
                words: [cand.word],
                logProb: logf(max(cand.probability, 1e-6)),
                cache: baseCache,
                finished: false
            )
        }

        var completed: [(words: [String], score: Float)] = []
        let lengthAlpha: Float = 0.72
        func normScore(logProb: Float, count: Int) -> Float {
            expf(logProb / powf(Float(max(1, count)), lengthAlpha))
        }

        for step in 1..<maxSteps {
            var nextBeams: [BeamState] = []
            for beam in beams {
                if beam.finished {
                    completed.append((beam.words, normScore(logProb: beam.logProb, count: beam.words.count)))
                    continue
                }
                guard let lastWord = beam.words.last, let lastID = wordToID[lastWord] else {
                    completed.append((beam.words, normScore(logProb: beam.logProb, count: beam.words.count)))
                    continue
                }
                var nextCache = beam.cache
                let logits = stepOneToken(tokenID: lastID, cache: &nextCache)
                if logits.isEmpty {
                    completed.append((beam.words, normScore(logProb: beam.logProb, count: beam.words.count)))
                    continue
                }
                let probs = Self.softmax(logits, suppressing: suppressedSpecialIDs)
                let usedSet = Set(beam.words).union(anchorWord.isEmpty ? [] : [anchorWord])
                let stepMinProb: Float = step == 1 ? 0.08 : 0.14
                let extensions = selectTopK(probs: probs, topK: 8)
                    .filter { (vocabulary.isEmpty || vocabulary.contains($0.word)) && !usedSet.contains($0.word) && $0.probability >= stepMinProb }
                    .prefix(2)

                if extensions.isEmpty {
                    completed.append((beam.words, normScore(logProb: beam.logProb, count: beam.words.count)))
                } else {
                    for ext in extensions {
                        nextBeams.append(BeamState(
                            words: beam.words + [ext.word],
                            logProb: beam.logProb + logf(max(ext.probability, 1e-6)),
                            cache: nextCache,
                            finished: false
                        ))
                    }
                }
            }
            nextBeams.sort {
                normScore(logProb: $0.logProb, count: $0.words.count) > normScore(logProb: $1.logProb, count: $1.words.count)
            }
            beams = Array(nextBeams.prefix(beamWidth))
            if beams.isEmpty { break }
        }

        for beam in beams {
            completed.append((beam.words, normScore(logProb: beam.logProb, count: beam.words.count)))
        }

        var seenKeys = Set<String>()
        return completed
            .sorted { $0.score > $1.score }
            .filter { seenKeys.insert($0.words.joined(separator: " ")).inserted }
    }

    private func buildInputIDs(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String] = []
    ) -> [Int] {
        var tagIDs: [Int] = []
        if !contextTags.isEmpty {
            for tag in contextTags.prefix(2) {
                if let tid = wordToID[tag.lowercased()] {
                    tagIDs.append(tid)
                }
            }
        }

        var ids: [Int] = []
        if let sepID = config.sepID, !previousContext.isEmpty {
            let overhead = 2 + tagIDs.count
            let currBudget = min(12, max(1, config.maxSeqLen - overhead - 1))
            let currTail = tokens.suffix(currBudget)
            let prevBudget = max(0, config.maxSeqLen - overhead - currTail.count)
            let prevTail = previousContext.suffix(prevBudget)
            ids.reserveCapacity(overhead + prevTail.count + currTail.count)
            ids.append(config.bosID)
            ids.append(contentsOf: tagIDs)
            for token in prevTail {
                ids.append(wordToID[token.lowercased()] ?? config.unkID)
            }
            ids.append(sepID)
            for token in currTail {
                ids.append(wordToID[token.lowercased()] ?? config.unkID)
            }
        } else {
            let maxContext = max(1, config.maxSeqLen - 1 - tagIDs.count)
            let tail = tokens.suffix(maxContext)
            ids.reserveCapacity(tail.count + 1 + tagIDs.count)
            ids.append(config.bosID)
            ids.append(contentsOf: tagIDs)
            for token in tail {
                ids.append(wordToID[token.lowercased()] ?? config.unkID)
            }
        }
        return ids
    }

    private func finalizeLastHidden(x: [Float], seqLen: Int) -> (lastHidden: [Float], unitHidden: [Float]) {
        let d = config.dModel
        let lastOffset = (seqLen - 1) * d
        var lastHidden = [Float](repeating: 0, count: d)
        var sumSq: Float = 0
        x.withUnsafeBufferPointer { ptr in
            vDSP_dotpr(ptr.baseAddress! + lastOffset, 1, ptr.baseAddress! + lastOffset, 1, &sumSq, vDSP_Length(d))
        }
        let invRMS = 1.0 / sqrtf(sumSq / Float(d) + 1e-5)
        for i in 0..<d {
            lastHidden[i] = x[lastOffset + i] * invRMS * lnF[i]
        }

        var hNormSq: Float = 0
        vDSP_dotpr(lastHidden, 1, lastHidden, 1, &hNormSq, vDSP_Length(d))
        var unitHidden = lastHidden
        if hNormSq > 1e-8 {
            var invH = 1.0 / sqrtf(hNormSq)
            vDSP_vsmul(lastHidden, 1, &invH, &unitHidden, 1, vDSP_Length(d))
        }
        return (lastHidden, unitHidden)
    }

    private func logitsFromHidden(_ lastHidden: [Float]) -> [Float] {
        var logits = [Float](repeating: 0, count: config.vocabSize)
        vDSP_mmul(tokenEmbed, 1, lastHidden, 1, &logits, 1, vDSP_Length(config.vocabSize), 1, vDSP_Length(config.dModel))
        vDSP_vadd(logits, 1, outBias, 1, &logits, 1, vDSP_Length(config.vocabSize))
        return logits
    }

    private func forwardHidden(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String] = []
    ) -> (lastHidden: [Float], unitHidden: [Float]) {
        let ids = buildInputIDs(after: tokens, previousContext: previousContext, contextTags: contextTags)
        let seqLen = ids.count
        let d = config.dModel
        let nHeads = config.nHeads
        let headDim = d / nHeads
        let halfDim = headDim / 2
        let dFF = config.dFF
        let attnScale: Float = 1.0 / sqrt(Float(headDim))

        var x = [Float](repeating: 0, count: seqLen * d)
        if let posEmbed {
            for t in 0..<seqLen {
                let tokOffset = ids[t] * d
                let posOffset = t * d
                for i in 0..<d {
                    x[posOffset + i] = tokenEmbed[tokOffset + i] + posEmbed[posOffset + i]
                }
            }
        } else {
            for t in 0..<seqLen {
                let tokOffset = ids[t] * d
                let outOffset = t * d
                for i in 0..<d {
                    x[outOffset + i] = tokenEmbed[tokOffset + i]
                }
            }
        }

        var normBuf = [Float](repeating: 0, count: seqLen * d)
        var qkv = [Float](repeating: 0, count: seqLen * 3 * d)
        var attnOut = [Float](repeating: 0, count: seqLen * d)
        var projOut = [Float](repeating: 0, count: seqLen * d)
        var ffHidden = [Float](repeating: 0, count: seqLen * dFF)
        var ffUp = config.formatVersion == Self.formatVersionV2 ? [Float](repeating: 0, count: seqLen * dFF) : []
        var scores = [Float](repeating: 0, count: seqLen)

        for layer in layers {
            Self.rmsNorm(input: x, weight: layer.ln1, seqLen: seqLen, d: d, out: &normBuf)
            vDSP_mmul(normBuf, 1, layer.wqkvT, 1, &qkv, 1, vDSP_Length(seqLen), vDSP_Length(3 * d), vDSP_Length(d))
            Self.addBias(matrix: &qkv, bias: layer.bqkv, rows: seqLen, cols: 3 * d)

            if let ropeCos, let ropeSin {
                for t in 0..<seqLen {
                    let rowBase = t * 3 * d
                    let ropeBase = t * halfDim
                    for h in 0..<nHeads {
                        let qBase = rowBase + h * headDim
                        let kBase = rowBase + d + h * headDim
                        for i in 0..<halfDim {
                            let c = ropeCos[ropeBase + i]
                            let s = ropeSin[ropeBase + i]

                            let q1 = qkv[qBase + i]
                            let q2 = qkv[qBase + halfDim + i]
                            qkv[qBase + i] = q1 * c - q2 * s
                            qkv[qBase + halfDim + i] = q2 * c + q1 * s

                            let k1 = qkv[kBase + i]
                            let k2 = qkv[kBase + halfDim + i]
                            qkv[kBase + i] = k1 * c - k2 * s
                            qkv[kBase + halfDim + i] = k2 * c + k1 * s
                        }
                    }
                }
            }

            for h in 0..<nHeads {
                let hBase = h * headDim
                for t in 0..<seqLen {
                    let qOff = t * 3 * d + hBase
                    var maxScore: Float = -.infinity
                    for s in 0...t {
                        let kOff = s * 3 * d + d + hBase
                        var dot: Float = 0
                        qkv.withUnsafeBufferPointer { ptr in
                            vDSP_dotpr(ptr.baseAddress! + qOff, 1, ptr.baseAddress! + kOff, 1, &dot, vDSP_Length(headDim))
                        }
                        let scaled = dot * attnScale
                        scores[s] = scaled
                        if scaled > maxScore { maxScore = scaled }
                    }
                    var sumExp: Float = 0
                    for s in 0...t {
                        let e = expf(scores[s] - maxScore)
                        scores[s] = e
                        sumExp += e
                    }
                    let invSum = 1.0 / max(sumExp, 1e-9)
                    let outOff = t * d + hBase
                    for i in 0..<headDim { attnOut[outOff + i] = 0 }
                    for s in 0...t {
                        let w = scores[s] * invSum
                        let vOff = s * 3 * d + 2 * d + hBase
                        for i in 0..<headDim {
                            attnOut[outOff + i] += w * qkv[vOff + i]
                        }
                    }
                }
            }

            vDSP_mmul(attnOut, 1, layer.woT, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(d))
            Self.addBias(matrix: &projOut, bias: layer.bo, rows: seqLen, cols: d)
            vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))

            Self.rmsNorm(input: x, weight: layer.ln2, seqLen: seqLen, d: d, out: &normBuf)

            switch layer.ffn {
            case let .gelu(w1T, b1, w2T, b2):
                vDSP_mmul(normBuf, 1, w1T, 1, &ffHidden, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                Self.addBias(matrix: &ffHidden, bias: b1, rows: seqLen, cols: dFF)
                Self.geluInPlace(&ffHidden)
                vDSP_mmul(ffHidden, 1, w2T, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(dFF))
                Self.addBias(matrix: &projOut, bias: b2, rows: seqLen, cols: d)
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))

            case let .swiglu(wGateT, wUpT, wDownT):
                vDSP_mmul(normBuf, 1, wGateT, 1, &ffHidden, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                vDSP_mmul(normBuf, 1, wUpT, 1, &ffUp, 1, vDSP_Length(seqLen), vDSP_Length(dFF), vDSP_Length(d))
                for idx in 0..<(seqLen * dFF) {
                    let g = ffHidden[idx]
                    let silu = g / (1.0 + expf(-g))
                    ffHidden[idx] = silu * ffUp[idx]
                }
                vDSP_mmul(ffHidden, 1, wDownT, 1, &projOut, 1, vDSP_Length(seqLen), vDSP_Length(d), vDSP_Length(dFF))
                vDSP_vadd(x, 1, projOut, 1, &x, 1, vDSP_Length(seqLen * d))
            }
        }

        return finalizeLastHidden(x: x, seqLen: seqLen)
    }

    private func forwardStep(
        after tokens: [String],
        previousContext: [String],
        contextTags: [String] = []
    ) -> (logits: [Float], unitHidden: [Float]) {
        let (lastHidden, unitHidden) = forwardHidden(after: tokens, previousContext: previousContext, contextTags: contextTags)
        return (logitsFromHidden(lastHidden), unitHidden)
    }

    // MARK: - Semantic Topic Embeddings & Zero-Shot Custom Words

    /// Registers a zero-shot semantic vector for an out-of-vocabulary custom word by averaging
    /// the L2-normalized semantic embeddings of known sibling words. Works before tap #1 with zero retraining.
    public func registerCustomWord(_ word: String, siblingWords: [String]) {
        let clean = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !clean.isEmpty, wordToID[clean] == nil else { return }
        let d = config.dModel
        var sum = [Float](repeating: 0, count: d)
        var matched = 0
        for sibling in siblingWords {
            let sLower = sibling.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard let id = wordToID[sLower] else { continue }
            let offset = id * d
            for i in 0..<d {
                sum[i] += unitEmbed[offset + i]
            }
            matched += 1
        }
        guard matched > 0 else { return }
        var sumSq: Float = 0
        vDSP_dotpr(sum, 1, sum, 1, &sumSq, vDSP_Length(d))
        guard sumSq > 1e-8 else { return }
        var invNorm = 1.0 / sqrtf(sumSq)
        vDSP_vsmul(sum, 1, &invNorm, &sum, 1, vDSP_Length(d))

        customEmbedLock.lock()
        customUnitEmbeds[clean] = sum
        customEmbedLock.unlock()
    }

    private func snapshotCustomEmbeds() -> [String: [Float]] {
        customEmbedLock.lock()
        defer { customEmbedLock.unlock() }
        return customUnitEmbeds
    }

    public func semanticSimilarities(for recentWords: [String], candidates: [String]) -> [String: Float] {
        guard !candidates.isEmpty, let centroid = topicCentroid(for: recentWords) else { return [:] }
        let d = config.dModel
        let customSnapshot = snapshotCustomEmbeds()
        var result: [String: Float] = [:]
        result.reserveCapacity(candidates.count)
        for word in candidates {
            let lower = word.lowercased()
            var dot: Float = 0
            if let id = wordToID[lower] {
                unitEmbed.withUnsafeBufferPointer { ptr in
                    vDSP_dotpr(ptr.baseAddress! + id * d, 1, centroid, 1, &dot, vDSP_Length(d))
                }
            } else if let customVec = customSnapshot[lower], customVec.count == d {
                vDSP_dotpr(customVec, 1, centroid, 1, &dot, vDSP_Length(d))
            } else {
                continue
            }
            if dot > 0 {
                result[lower] = dot
            }
        }
        return result
    }

    public func semanticNeighbors(
        for recentWords: [String],
        excluding: Set<String> = [],
        limit: Int
    ) -> [(word: String, similarity: Float)] {
        guard limit > 0, let centroid = topicCentroid(for: recentWords) else { return [] }
        let d = config.dModel
        var sims = [Float](repeating: 0, count: config.vocabSize)
        vDSP_mmul(unitEmbed, 1, centroid, 1, &sims, 1, vDSP_Length(config.vocabSize), 1, vDSP_Length(d))

        let excluded = excluding.union(recentWords.map { $0.lowercased() })
        var best: [(word: String, similarity: Float)] = []
        best.reserveCapacity(limit + 1)
        var minSim: Float = 0.25

        func consider(_ word: String, sim: Float) {
            guard sim > minSim, !word.hasPrefix("<"), !excluded.contains(word) else { return }
            if best.count < limit {
                best.append((word, sim))
                if best.count == limit {
                    best.sort { $0.similarity > $1.similarity }
                    minSim = max(0.25, best[limit - 1].similarity)
                }
            } else {
                var pos = limit - 1
                while pos > 0 && best[pos - 1].similarity < sim {
                    best[pos] = best[pos - 1]
                    pos -= 1
                }
                best[pos] = (word, sim)
                minSim = max(0.25, best[limit - 1].similarity)
            }
        }

        for id in 0..<config.vocabSize {
            if id == config.bosID || id == config.unkID || id == config.sepID { continue }
            consider(idToWord[id], sim: sims[id])
        }
        let customSnapshot = snapshotCustomEmbeds()
        for (customWord, vec) in customSnapshot where vec.count == d {
            var dot: Float = 0
            vDSP_dotpr(vec, 1, centroid, 1, &dot, vDSP_Length(d))
            consider(customWord, sim: dot)
        }
        if best.count < limit {
            best.sort { $0.similarity > $1.similarity }
        }
        return best
    }

    private func topicCentroid(for recentWords: [String]) -> [Float]? {
        let d = config.dModel
        let customSnapshot = snapshotCustomEmbeds()
        var centroid = [Float](repeating: 0, count: d)
        var weight: Float = 1.0
        var matched = 0
        for raw in recentWords.prefix(8) {
            let lower = raw.lowercased()
            if let id = wordToID[lower] {
                let offset = id * d
                for i in 0..<d {
                    centroid[i] += weight * unitEmbed[offset + i]
                }
                matched += 1
            } else if let customVec = customSnapshot[lower], customVec.count == d {
                for i in 0..<d {
                    centroid[i] += weight * customVec[i]
                }
                matched += 1
            }
            weight *= 0.75
        }
        guard matched > 0 else { return nil }
        var sumSq: Float = 0
        vDSP_dotpr(centroid, 1, centroid, 1, &sumSq, vDSP_Length(d))
        guard sumSq > 1e-8 else { return nil }
        var invNorm = 1.0 / sqrtf(sumSq)
        vDSP_vsmul(centroid, 1, &invNorm, &centroid, 1, vDSP_Length(d))
        return centroid
    }

    // MARK: - Math Helpers

    private static func buildRopeTables(maxSeqLen: Int, headDim: Int, base: Float = 10000.0) -> ([Float], [Float]) {
        let half = headDim / 2
        var invFreq = [Float](repeating: 0, count: half)
        for i in 0..<half {
            invFreq[i] = 1.0 / powf(base, Float(2 * i) / Float(headDim))
        }
        var cosTbl = [Float](repeating: 0, count: maxSeqLen * half)
        var sinTbl = [Float](repeating: 0, count: maxSeqLen * half)
        for t in 0..<maxSeqLen {
            let ft = Float(t)
            let baseIdx = t * half
            for i in 0..<half {
                let angle = ft * invFreq[i]
                cosTbl[baseIdx + i] = cosf(angle)
                sinTbl[baseIdx + i] = sinf(angle)
            }
        }
        return (cosTbl, sinTbl)
    }

    private static func rmsNorm(input: [Float], weight: [Float], seqLen: Int, d: Int, out: inout [Float]) {
        for t in 0..<seqLen {
            let offset = t * d
            var sumSq: Float = 0
            input.withUnsafeBufferPointer { ptr in
                vDSP_dotpr(ptr.baseAddress! + offset, 1, ptr.baseAddress! + offset, 1, &sumSq, vDSP_Length(d))
            }
            let invRMS = 1.0 / sqrtf(sumSq / Float(d) + 1e-5)
            for i in 0..<d {
                out[offset + i] = input[offset + i] * invRMS * weight[i]
            }
        }
    }

    private static func addBias(matrix: inout [Float], bias: [Float], rows: Int, cols: Int) {
        for r in 0..<rows {
            let offset = r * cols
            for c in 0..<cols {
                matrix[offset + c] += bias[c]
            }
        }
    }

    private static func geluInPlace(_ values: inout [Float]) {
        let k0: Float = 0.7978845608 // sqrt(2 / pi)
        let k1: Float = 0.044715
        for i in values.indices {
            let x = values[i]
            let inner = k0 * (x + k1 * x * x * x)
            values[i] = 0.5 * x * (1.0 + tanhf(inner))
        }
    }

    private static func softmax(_ logits: [Float], suppressing: [Int]) -> [Float] {
        var out = logits
        for id in suppressing where id >= 0 && id < out.count {
            out[id] = -.infinity
        }
        var maxVal: Float = -.infinity
        vDSP_maxv(out, 1, &maxVal, vDSP_Length(out.count))
        var sumExp: Float = 0
        for i in out.indices {
            if out[i].isFinite {
                let e = expf(out[i] - maxVal)
                out[i] = e
                sumExp += e
            } else {
                out[i] = 0
            }
        }
        var invSum = 1.0 / max(sumExp, 1e-9)
        vDSP_vsmul(out, 1, &invSum, &out, 1, vDSP_Length(out.count))
        return out
    }

    private static func transpose(_ matrix: [Float], rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        vDSP_mtrans(matrix, 1, &out, 1, vDSP_Length(cols), vDSP_Length(rows))
        return out
    }

    private static func normalizeRows(_ matrix: [Float], rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let offset = r * cols
            var sumSq: Float = 0
            matrix.withUnsafeBufferPointer { ptr in
                vDSP_dotpr(ptr.baseAddress! + offset, 1, ptr.baseAddress! + offset, 1, &sumSq, vDSP_Length(cols))
            }
            let inv = sumSq > 1e-8 ? 1.0 / sqrtf(sumSq) : 0
            for c in 0..<cols {
                out[offset + c] = matrix[offset + c] * inv
            }
        }
        return out
    }

    // MARK: - Binary Deserialization

    private struct BinaryReader {
        let bytes: [UInt8]
        var offset: Int = 0

        init(data: Data) {
            self.bytes = Array(data)
        }

        mutating func readBytes(_ count: Int) throws -> [UInt8] {
            guard count >= 0, offset + count <= bytes.count else { throw LoadError.truncated }
            let slice = Array(bytes[offset..<(offset + count)])
            offset += count
            return slice
        }

        mutating func readUInt16() throws -> UInt16 {
            guard offset + 2 <= bytes.count else { throw LoadError.truncated }
            let value = UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
            offset += 2
            return value
        }

        mutating func readUInt32() throws -> UInt32 {
            guard offset + 4 <= bytes.count else { throw LoadError.truncated }
            let value = UInt32(bytes[offset])
                | (UInt32(bytes[offset + 1]) << 8)
                | (UInt32(bytes[offset + 2]) << 16)
                | (UInt32(bytes[offset + 3]) << 24)
            offset += 4
            return value
        }

        mutating func readFloat32Array(count: Int) throws -> [Float] {
            guard count >= 0, offset + count * 4 <= bytes.count else { throw LoadError.truncated }
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let bits = UInt32(bytes[offset])
                    | (UInt32(bytes[offset + 1]) << 8)
                    | (UInt32(bytes[offset + 2]) << 16)
                    | (UInt32(bytes[offset + 3]) << 24)
                out[i] = Float(bitPattern: bits)
                offset += 4
            }
            return out
        }

        mutating func readQuantizedMatrix(rows: Int, cols: Int) throws -> [Float] {
            let scales = try readFloat32Array(count: rows)
            let count = rows * cols
            guard offset + count <= bytes.count else { throw LoadError.truncated }
            var out = [Float](repeating: 0, count: count)
            for r in 0..<rows {
                let scale = scales[r]
                let rowStart = r * cols
                for c in 0..<cols {
                    let q = Int8(bitPattern: bytes[offset])
                    out[rowStart + c] = Float(q) * scale
                    offset += 1
                }
            }
            return out
        }
    }
}
