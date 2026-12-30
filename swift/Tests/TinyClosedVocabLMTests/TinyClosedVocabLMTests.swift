import Foundation
import XCTest
@testable import TinyClosedVocabLM

final class TinyClosedVocabLMTests: XCTestCase {

    // MARK: - Synthetic AACL v2 Binary Fixture Builder

    private static let sampleVocab: [String] = [
        "<bos>", "<unk>", "<sep>", "<morning>", "<bedtime>",
        "i", "want", "need", "to", "eat", "drink", "water",
        "apple", "pizza", "go", "home", "park", "play",
        "ball", "book", "please", "more", "help", "happy",
    ]

    private static func makeSyntheticV2Binary(
        vocab: [String] = sampleVocab,
        dModel: Int = 32,
        nLayers: Int = 2,
        nHeads: Int = 4,
        dFF: Int = 64,
        maxSeqLen: Int = 16,
        seed: UInt64 = 42
    ) -> Data {
        var state = seed
        func nextFloat(scale: Float = 0.2) -> Float {
            // Deterministic SplitMix64 -> [-1, 1] * scale
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            z = z ^ (z >> 31)
            let unit = Float(z & 0xFFFFFF) / Float(0xFFFFFF)
            return (unit * 2.0 - 1.0) * scale
        }

        var data = Data()
        func appendU16(_ v: UInt16) {
            data.append(UInt8(v & 0xFF))
            data.append(UInt8((v >> 8) & 0xFF))
        }
        func appendU32(_ v: UInt32) {
            data.append(UInt8(v & 0xFF))
            data.append(UInt8((v >> 8) & 0xFF))
            data.append(UInt8((v >> 16) & 0xFF))
            data.append(UInt8((v >> 24) & 0xFF))
        }
        func appendF32(_ values: [Float]) {
            for v in values { appendU32(v.bitPattern) }
        }
        func appendQMatrix(rows: Int, cols: Int, values: [Float]) {
            var scales = [Float](repeating: 1.0, count: rows)
            var qBytes = [UInt8](repeating: 0, count: rows * cols)
            for r in 0..<rows {
                let rowStart = r * cols
                var maxAbs: Float = 0
                for c in 0..<cols {
                    maxAbs = max(maxAbs, abs(values[rowStart + c]))
                }
                let scale: Float = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0
                scales[r] = scale
                for c in 0..<cols {
                    let q = Int8(max(-127, min(127, Int(roundf(values[rowStart + c] / scale)))))
                    qBytes[rowStart + c] = UInt8(bitPattern: q)
                }
            }
            appendF32(scales)
            data.append(contentsOf: qBytes)
        }

        let vocabSize = vocab.count
        let bosID = vocab.firstIndex(of: "<bos>")!
        let unkID = vocab.firstIndex(of: "<unk>")!
        let sepID = vocab.firstIndex(of: "<sep>")!

        // Header
        data.append(contentsOf: NeuralNextWordModel.magic)
        appendU32(NeuralNextWordModel.formatVersionV2)
        appendU32(UInt32(vocabSize))
        appendU32(UInt32(dModel))
        appendU32(UInt32(nLayers))
        appendU32(UInt32(nHeads))
        appendU32(UInt32(dFF))
        appendU32(UInt32(maxSeqLen))
        appendU32(UInt32(bosID))
        appendU32(UInt32(unkID))
        appendU32(UInt32(sepID))

        // Vocab table
        for w in vocab {
            let bytes = Array(w.utf8)
            appendU16(UInt16(bytes.count))
            data.append(contentsOf: bytes)
        }

        // Token embeddings & decoupled sem_proj
        let tokenEmbed = (0..<(vocabSize * dModel)).map { _ in nextFloat(scale: 0.35) }
        appendQMatrix(rows: vocabSize, cols: dModel, values: tokenEmbed)

        var semProj = (0..<(dModel * dModel)).map { _ in nextFloat(scale: 0.05) }
        for i in 0..<dModel { semProj[i * dModel + i] += 1.0 }
        appendQMatrix(rows: dModel, cols: dModel, values: semProj)

        // Transformer blocks
        for _ in 0..<nLayers {
            appendF32([Float](repeating: 1.0, count: dModel)) // ln1
            appendQMatrix(rows: 3 * dModel, cols: dModel, values: (0..<(3 * dModel * dModel)).map { _ in nextFloat(scale: 0.15) })
            appendF32((0..<(3 * dModel)).map { _ in nextFloat(scale: 0.02) })
            appendQMatrix(rows: dModel, cols: dModel, values: (0..<(dModel * dModel)).map { _ in nextFloat(scale: 0.15) })
            appendF32((0..<dModel).map { _ in nextFloat(scale: 0.02) })
            appendF32([Float](repeating: 1.0, count: dModel)) // ln2
            appendQMatrix(rows: dFF, cols: dModel, values: (0..<(dFF * dModel)).map { _ in nextFloat(scale: 0.15) })
            appendQMatrix(rows: dFF, cols: dModel, values: (0..<(dFF * dModel)).map { _ in nextFloat(scale: 0.15) })
            appendQMatrix(rows: dModel, cols: dFF, values: (0..<(dModel * dFF)).map { _ in nextFloat(scale: 0.15) })
        }

        // Final RMSNorm & LM head bias (slight bias toward common words so beam search has confident steps)
        appendF32([Float](repeating: 1.0, count: dModel))
        var outBias = (0..<vocabSize).map { _ in nextFloat(scale: 0.05) }
        for fav in ["to", "water", "eat", "go", "home"] {
            if let idx = vocab.firstIndex(of: fav) { outBias[idx] += 1.5 }
        }
        appendF32(outBias)

        return data
    }

    // MARK: - Tests

    func testLoadsSyntheticBinaryAndValidatesErrors() throws {
        let blob = Self.makeSyntheticV2Binary()
        let model = try NeuralNextWordModel(data: blob)

        XCTAssertEqual(model.config.formatVersion, NeuralNextWordModel.formatVersionV2)
        XCTAssertEqual(model.config.vocabSize, Self.sampleVocab.count)
        XCTAssertEqual(model.config.dModel, 32)
        XCTAssertEqual(model.config.nLayers, 2)
        XCTAssertEqual(model.config.nHeads, 4)
        XCTAssertEqual(model.config.dFF, 64)
        XCTAssertEqual(model.config.maxSeqLen, 16)
        XCTAssertTrue(model.supportsMultiTurn)
        XCTAssertTrue(model.supportsContextTags)
        XCTAssertEqual(model.hiddenDimension, 32)

        // File URL round-trip
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("tiny_lm_test_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try blob.write(to: tmpURL)
        let fromDisk = try NeuralNextWordModel(contentsOf: tmpURL)
        XCTAssertEqual(fromDisk.config, model.config)

        // Error handling
        var badMagic = blob
        badMagic[0] = 0x58
        XCTAssertThrowsError(try NeuralNextWordModel(data: badMagic)) { err in
            XCTAssertEqual(err as? NeuralNextWordModel.LoadError, .badMagic)
        }

        var badVersion = blob
        badVersion[4] = 99
        XCTAssertThrowsError(try NeuralNextWordModel(data: badVersion)) { err in
            XCTAssertEqual(err as? NeuralNextWordModel.LoadError, .unsupportedVersion(99))
        }

        let truncated = blob.prefix(blob.count - 12)
        XCTAssertThrowsError(try NeuralNextWordModel(data: Data(truncated))) { err in
            XCTAssertEqual(err as? NeuralNextWordModel.LoadError, .truncated)
        }
    }

    func testNextWordDistributionAndSpecialTokenSuppression() throws {
        let model = try NeuralNextWordModel(data: Self.makeSyntheticV2Binary())

        let dist = model.nextWordDistribution(after: ["i", "want"])
        XCTAssertEqual(dist.count, model.config.vocabSize)
        XCTAssertTrue(dist.allSatisfy { $0.isFinite && $0 >= 0 })

        let sum = dist.reduce(0, +)
        XCTAssertEqual(sum, 1.0, accuracy: 1e-4, "Probability distribution must sum to 1.0")

        for (idx, word) in model.idToWord.enumerated() where word.hasPrefix("<") {
            XCTAssertEqual(dist[idx], 0.0, "Special token \(word) must be strictly suppressed")
        }

        let top5 = model.nextWordProbabilities(after: ["i", "want"], topK: 5)
        XCTAssertEqual(top5.count, 5)
        XCTAssertTrue(top5.allSatisfy { !$0.word.hasPrefix("<") && $0.probability > 0 })
        for i in 1..<top5.count {
            XCTAssertGreaterThanOrEqual(top5[i - 1].probability, top5[i].probability)
        }

        // Context tags and multi-turn <sep> condition the output distribution
        let morningDist = model.nextWordDistribution(after: ["i", "want"], contextTags: ["<morning>"])
        let bedtimeDist = model.nextWordDistribution(after: ["i", "want"], contextTags: ["<bedtime>"])
        let maxTagDiff = zip(morningDist, bedtimeDist).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(maxTagDiff, 1e-4, "Different context tags must alter the output distribution")

        let multiDist = model.nextWordDistribution(after: ["i", "want"], previousContext: ["drink", "water"])
        let maxMultiDiff = zip(dist, multiDist).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(maxMultiDiff, 1e-4, "Previous turn across <sep> must alter the output distribution")
    }

    func testPrefillAndStepOneTokenMatchFullForwardPass() throws {
        let model = try NeuralNextWordModel(data: Self.makeSyntheticV2Binary(seed: 123))
        let prefix = ["i", "want"]
        let continuation = ["to", "drink", "water"]

        let prefixIDs = model.encodeInputIDs(after: prefix)
        var cache = model.prefill(ids: prefixIDs)
        XCTAssertEqual(cache.seqLen, prefixIDs.count)

        var running = prefix
        for word in continuation {
            let nextID = try XCTUnwrap(model.wordToID[word])
            let kvLogits = model.stepOneToken(tokenID: nextID, cache: &cache)
            running.append(word)
            let fullLogits = model.forwardLogits(after: running)

            XCTAssertEqual(kvLogits.count, fullLogits.count)
            let maxDiff = zip(kvLogits, fullLogits).map { abs($0 - $1) }.max() ?? .infinity
            XCTAssertLessThan(maxDiff, 1e-4, "KV-cached stepOneToken drifted from full forward by \(maxDiff)")
        }

        // Hitting maxSeqLen returns empty logits cleanly
        cache.seqLen = model.config.maxSeqLen
        XCTAssertTrue(model.stepOneToken(tokenID: model.wordToID["water"]!, cache: &cache).isEmpty)
    }

    func testBeamCompletionsProducesValidScoredPhrases() throws {
        let model = try NeuralNextWordModel(data: Self.makeSyntheticV2Binary(seed: 77))
        let beams = model.beamCompletions(
            after: ["i", "want"],
            vocabulary: Set(Self.sampleVocab),
            beamWidth: 3,
            maxSteps: 3,
            minProbability: 0.01
        )
        XCTAssertFalse(beams.isEmpty, "beamCompletions should return candidate continuations")
        XCTAssertTrue(beams.allSatisfy { !$0.words.isEmpty && $0.score > 0 && $0.score.isFinite })
        XCTAssertTrue(beams.allSatisfy { $0.words.allSatisfy { !$0.hasPrefix("<") } })
        for i in 1..<beams.count {
            XCTAssertGreaterThanOrEqual(beams[i - 1].score, beams[i].score)
        }
        // Verify default empty vocabulary parameter allows full model vocabulary
        let beamsDefaultVocab = model.beamCompletions(after: ["i", "want"], beamWidth: 3, maxSteps: 2, minProbability: 0.01)
        XCTAssertFalse(beamsDefaultVocab.isEmpty)
    }

    func testPersonalKnnMemoryAndZeroShotCustomWordEmbeddings() throws {
        let model = try NeuralNextWordModel(data: Self.makeSyntheticV2Binary(seed: 314))

        // 1. kNN-LM binary KNNM persistence round-trip
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("knnm_test_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let (preds, h) = model.nextWordWithHidden(after: ["i", "want", "eat"], previousContext: [], topK: 4)
        XCTAssertFalse(preds.isEmpty)
        XCTAssertEqual(h.count, model.hiddenDimension)
        let norm = sqrt(h.reduce(0) { $0 + $1 * $1 })
        XCTAssertEqual(norm, 1.0, accuracy: 1e-4)

        let mem1 = NeuralPersonalMemory(capacity: 64)
        let t0 = Date(timeIntervalSince1970: 1_800_000_000)
        mem1.record(hiddenState: h, word: "goldfish", at: t0)
        mem1.record(hiddenState: h, word: "goldfish", at: t0.addingTimeInterval(10))
        try mem1.save(to: tmpURL)

        let mem2 = NeuralPersonalMemory(capacity: 64)
        XCTAssertTrue(mem2.load(from: tmpURL, expectedDimension: model.hiddenDimension))
        XCTAssertEqual(mem2.count, 2)
        let hits = mem2.probabilities(for: h, now: t0.addingTimeInterval(20))
        XCTAssertEqual(hits.first?.word, "goldfish")
        XCTAssertEqual(hits.first?.probability ?? 0, 1.0, accuracy: 1e-4)

        // Dimension mismatch rejected cleanly
        XCTAssertFalse(mem2.load(from: tmpURL, expectedDimension: model.hiddenDimension + 16))

        // 2. Zero-shot custom word inherits sibling semantic centroid
        model.registerCustomWord("pretzel", siblingWords: ["apple", "pizza"])
        let sims = model.semanticSimilarities(for: ["apple", "pizza"], candidates: ["pretzel", "apple"])
        XCTAssertGreaterThan(sims["pretzel"] ?? 0, 0.90, "Custom word should closely match its sibling centroid")
        let neighbors = model.semanticNeighbors(for: ["apple", "pizza"], excluding: [], limit: 5)
        XCTAssertTrue(neighbors.contains(where: { $0.word == "pretzel" }))
    }
}
