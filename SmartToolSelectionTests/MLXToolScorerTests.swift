import Foundation
import MLXDecisions
import Testing

@testable import SmartToolSelection

struct MLXToolScorerTests {
    @Test("Only the new choices use the pinned 4-bit MLX decision checkpoints")
    func checkpoints() throws {
        #expect(Backend.allCases.filter { $0.checkpoint != nil } == [.nemotron, .flash])
        let flash = try #require(Backend.flash.checkpoint)
        let nemotron = try #require(Backend.nemotron.checkpoint)
        #expect(flash.repository == "kamikaze-san/pplx-decider-flash-v1.3-mlx")
        #expect(nemotron.repository == "pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit")
        #expect(flash.files["readout.safetensors"] == 1_305_712)
        #expect(flash.files["joint_config.json"] != nil)
        #expect(flash.files["decision_config.json"] != nil)
        #expect(nemotron.files["decision.json"] != nil)
        for checkpoint in [flash, nemotron] {
            #expect(checkpoint.revision.count == 40)
            #expect(checkpoint.cachePath == checkpoint.repository + "/" + checkpoint.revision)
            #expect(checkpoint.files["tokenizer.json"] != nil)
            #expect(checkpoint.files["tokenizer_config.json"] != nil)
            #expect(checkpoint.files["model.safetensors"] != nil)
        }
    }

    @MainActor
    @Test("One shared choice covers every tool and retains the no-match probability mass")
    func catalogChoice() async throws {
        let tools = ToolCatalog.load()
        let scorer = MLXToolScorer { query, questions in
            #expect(query == "Find a flight")
            #expect(questions.count == 1)
            let named = try #require(questions.first)
            guard case .choice(let options) = named.question.criteria else {
                Issue.record("Expected a choice question")
                return []
            }
            #expect(options.count == 152)
            #expect(options.dropLast().map(\.label) == tools.map(\.id))
            #expect(options.dropLast().compactMap(\.description) == tools.map(\.capability))
            #expect(options.last?.label == "none")
            return [Array(repeating: 0, count: tools.count - 1) + [0.4, 0.6]]
        }
        let scores = try await scorer.scores(query: "Find a flight", tools: tools, scoring: .multipleChoice)
        let ranked = try rankedTools(tools, scores: scores)
        #expect(ranked.count == 5)
        #expect(ranked.first?.id == tools.last?.id)
        #expect(ranked.first?.score == 0.4)
        #expect(ranked.allSatisfy { $0.isChoiceProbability && $0.confidence == nil })
        #expect(ranked.dropFirst().map(\.id) == tools.prefix(4).map(\.id))
    }

    @Test("Boolean groups keep catalog order and rank by P(true), including the tail group")
    func booleanScores() async throws {
        let tools = (0..<35).map {
            Tool(name: "tool_\($0)", description: " ", domain: "demo", parameters: [], keywords: [])
        }
        let scorer = MLXToolScorer { query, questions in
            #expect(query == "find")
            #expect((1...16).contains(questions.count))
            return try questions.map { named in
                #expect(named.question.kind == .bool)
                let tool = try #require(tools.first { $0.id == named.name })
                #expect(named.question.instructions.contains(tool.name))
                return tool == tools.last ? [0.3, 0.7] : [0.99, 0.01]
            }
        }
        let scores = try await scorer.scores(query: "find", tools: tools, scoring: .boolean)
        let ranked = try rankedTools(tools, scores: scores)
        #expect(ranked.first?.id == tools.last?.id)
        #expect(ranked.first?.score == 0.7)
        #expect(ranked.first?.confidence == 0.7)
        #expect(ranked.last?.confidence == 0.99)
        #expect(ranked.allSatisfy { !$0.isChoiceProbability })
    }

    @Test("Cancelling Boolean inference stops before the next group")
    func cancelledBooleanSearch() async {
        let tool = Tool(name: "flight", description: "Find flights", domain: "travel", parameters: [], keywords: [])
        let tools = (0..<35).map { Tool(name: "tool_\($0)", description: "", domain: "test", parameters: [], keywords: []) }
        let scorer = MLXToolScorer { _, questions in
            #expect(questions.first?.name == tool.id)
            withUnsafeCurrentTask { $0?.cancel() }
            return questions.map { _ in [0.3, 0.7] }
        }
        let search = Task {
            try await scorer.scores(query: "find", tools: [tool] + tools, scoring: .boolean)
        }
        await #expect(throws: CancellationError.self) { try await search.value }
    }

    @Test("Missing answers never produce partial rankings", arguments: DecisionScoring.allCases)
    func invalidAnswers(scoring: DecisionScoring) async throws {
        let scorer = MLXToolScorer { _, _ in [[1.0]] }
        let tools = [Tool(name: "flight", description: "", domain: "travel", parameters: [], keywords: [])]
        #expect(try await scorer.scores(query: "test", tools: [], scoring: scoring).isEmpty)
        await #expect(throws: DecisionError.self) {
            try await scorer.scores(query: "test", tools: tools, scoring: scoring)
        }
    }
}

/// Opt in with the app’s model cache containing both pinned checkpoints.
/// No network or performance measurements are part of these tests.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["SMART_TOOL_SELECTION_MLX_MODELS"] != nil))
struct MLXDecisionSmokeTests {
    @MainActor
    @Test("The real MLX backend scores the full catalog and answers Boolean questions",
          arguments: [Backend.flash, .nemotron])
    func inference(backend: Backend) async throws {
        let root = try #require(ProcessInfo.processInfo.environment["SMART_TOOL_SELECTION_MLX_MODELS"])
        let checkpoint = try #require(backend.checkpoint)
        let directory = URL(filePath: root).appending(path: checkpoint.cachePath)
        for (name, size) in checkpoint.files {
            let file = directory.appending(component: name)
            let actual = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize
            try #require(actual == size, "Unexpected size for \(name)")
        }
        let engine = CatalogSearchEngine()
        let tools = ToolCatalog.load()
        try await engine.load(directory: directory, backend: backend, precision: .float16, tools: tools)
        let query = "Find a business class flight from Vancouver to Tokyo"
        let scores = try await engine.scores(for: query, tools: tools, scoring: .multipleChoice)
        let ranked = try rankedTools(tools, scores: scores)
        #expect(ranked.count == 5)
        #expect(ranked.contains { $0.tool.name == "search_flights" })
        #expect(scores.allSatisfy { $0.isChoiceProbability && (0...1).contains($0.score) })
        let pair = tools.filter { ["search_flights", "search_products"].contains($0.name) }
        let boolean = try await engine.scores(for: query, tools: pair, scoring: .boolean)
        #expect(boolean.count == 2)
        #expect(try rankedTools(pair, scores: boolean).first?.tool.name == "search_flights")
        await engine.unload()
    }
}
