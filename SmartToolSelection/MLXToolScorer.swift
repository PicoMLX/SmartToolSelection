import Foundation
import MLXDecisions
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

/// MLX conversions used in the document-routing evaluation. Include the auxiliary
/// decision head and tokenizer files from the same revision as the backbone.
nonisolated struct DecisionCheckpoint: Sendable {
    let repository: String
    let revision: String
    let files: [String: Int]

    var cachePath: String { "\(repository)/\(revision)" }
    var byteCount: Int { files.values.reduce(0, +) }

    static let nemotron = Self(
        repository: "pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit",
        revision: "3aee4c192048f2037b9acad984ced5619d25fbd2",
        files: [
            "config.json": 1_528,
            "decision.json": 6_455,
            "model.safetensors.index.json": 55_681,
            "special_tokens_map.json": 420,
            "tokenizer.json": 17_077_484,
            "tokenizer_config.json": 177_328,
            "model.safetensors": 4_775_870_494,
        ])

    static let flash = Self(
        repository: "kamikaze-san/pplx-decider-flash-v1.3-mlx",
        revision: "873be3c04ef31a0bde480d9773db562bcd77d4bb",
        files: [
            "config.json": 3_208,
            "decision_config.json": 4_687,
            "joint_config.json": 273,
            "readout.safetensors": 1_305_712,
            "tokenizer.json": 19_989_325,
            "tokenizer_config.json": 1_164,
            "model.safetensors": 2_367_237_149,
        ])
}

/// Both checkpoints can compare the entire bundled catalog in a single choice.
/// MLXDecisions returns validated distributions in question and option order.
nonisolated struct MLXToolScorer: Sendable {
    typealias Question = DecisionRequest.NamedQuestion
    let predict: @Sendable (String, [Question]) async throws -> [[Double]]

    static func load(directory: URL) async throws -> Self {
        let container = try await DecisionModelFactory.shared.loadContainer(
            from: directory, using: #huggingFaceTokenizerLoader())
        return Self { query, questions in
            let response = try await container.predict(.init(state: .text(query), questions: questions))
            return response.answers.map(\.probabilities)
        }
    }

    func scores(query: String, tools: [Tool], scoring: DecisionScoring) async throws -> [ToolSearchScore] {
        try Task.checkCancellation()
        guard !tools.isEmpty else { return [] }
        switch scoring {
        case .multipleChoice:
            var options = tools.map { DecisionOption($0.id, description: $0.capability) }
            options.append(DecisionOption("none", description: "None of these tools is relevant to the request."))
            let question = Question(name: "tool", question: .choice(
                "Select the tool most relevant to the request. Choose none if no tool is relevant.",
                options: options))
            let answers = try await predict(query, [question])
            try Task.checkCancellation()
            guard answers.count == 1, let probabilities = answers.first, probabilities.count == options.count else {
                throw DecisionError.invalidProbabilities("Expected one probability per tool and one for no match.")
            }
            // Preserve the no-match probability mass, but never show it as a tool.
            return probabilities.dropLast().map { ToolSearchScore(score: $0, isChoiceProbability: true) }

        case .boolean:
            // Flash packs every question into one sequence. Bound its length and
            // give both models cancellation points between groups.
            let batchSize = 16
            var scores: [ToolSearchScore] = []
            for start in stride(from: 0, to: tools.count, by: batchSize) {
                let questions = tools[start...].prefix(batchSize).map { tool in
                    Question(name: tool.id, question: .bool(
                        "Does the user's request require the following capability: \(tool.capability)?"))
                }
                let answers = try await predict(query, questions)
                try Task.checkCancellation()
                guard answers.count == questions.count else {
                    throw DecisionError.invalidProbabilities("Expected one relevance answer per tool.")
                }
                for pair in answers {
                    guard pair.count == 2 else {
                        throw DecisionError.invalidProbabilities("Expected false and true probabilities.")
                    }
                    scores.append(ToolSearchScore(score: pair[1], confidence: pair.max()))
                }
            }
            return scores
        }
    }
}
