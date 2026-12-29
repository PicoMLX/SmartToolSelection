//  SmartToolSelectionTests.swift
//  End-to-end checks for the on-device retrieval engine. Run via Xcode/xcodebuild
//  (the MLX Metal library is only bundled there). The retrieval tests are skipped
//  automatically when the local model directories are absent.

import Foundation
import Testing

@testable import SmartToolSelection

// MLX-swift shares one global Metal stream + allocator, so it is not safe to evaluate
// from multiple threads at once. Swift Testing runs a suite's tests in parallel by
// default, which let the GPU-backed tests below overlap during encode or — more often —
// when one test's model deallocated while another was still evaluating, an intermittent
// EXC_BAD_ACCESS *after* the assertions had already passed. `.serialized` runs them one
// at a time so model load / encode / teardown never overlap.
@Suite(.serialized)
struct SmartToolSelectionTests {

    static let docs = [
        "Paris is the capital and most populous city of France.",
        "Berlin is the capital of Germany and a major cultural hub.",
        "The Eiffel Tower, located in Paris, was completed in 1889.",
        "Bananas are an excellent dietary source of potassium.",
        "France is a country in Western Europe known for its cuisine.",
    ]
    static let query = "What is the capital of France?"

    // Tests reuse whatever the app already downloaded from mlx-community into its
    // Application Support cache (launch the app once to populate it). A model that
    // isn't cached makes its test skip, so the suite stays offline and needs no
    // local checkout path.
    static func cachedDir(_ backend: Backend, _ quant: Quant = .bf16) -> URL {
        let root = ProcessInfo.processInfo.environment["SMART_TOOL_SELECTION_RETRIEVERS"]
            .map { URL(filePath: $0) }
            ?? URL.applicationSupportDirectory.appending(path: "SmartToolSelection/models")
        return root.appending(path: modelRepoId(backend: backend, quant: quant))
    }
    static func dirExists(_ backend: Backend) -> Bool {
        let directory = cachedDir(backend)
        // A cancelled first download can leave just the config and tokenizer.
        return ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"].allSatisfy {
            FileManager.default.fileExists(atPath: directory.appending(component: $0).path)
        }
    }

    private func order(_ scores: [Float]) -> [Int] {
        scores.enumerated().sorted { $0.element > $1.element }.map(\.offset)
    }

    @Test(
        "Embedding backend ranks France/Paris above an unrelated doc",
        .enabled(if: dirExists(.embedding)))
    func embeddingRanking() async throws {
        let engine = RetrievalEngine()
        try await engine.load(directory: Self.cachedDir(.embedding))
        await engine.buildIndex(routingTexts: Self.docs)
        let scores = await engine.scores(for: Self.query)

        #expect(scores.count == Self.docs.count)
        let ranked = order(scores)
        #expect([0, 2, 4].contains(ranked[0]))  // a France/Paris doc is top
        #expect(!ranked.prefix(2).contains(3))  // bananas is not near the top
    }

    @Test(
        "ColBERT backend ranks France/Paris above an unrelated doc",
        .enabled(if: dirExists(.colbert)))
    func colbertRanking() async throws {
        let engine = RetrievalEngine()
        try await engine.load(directory: Self.cachedDir(.colbert))
        await engine.buildIndex(routingTexts: Self.docs)
        let scores = await engine.scores(for: Self.query)

        #expect(scores.count == Self.docs.count)
        let ranked = order(scores)
        #expect([0, 2, 4].contains(ranked[0]))
        #expect(!ranked.prefix(2).contains(3))
    }

    @MainActor
    @Test(
        "ColBERT query augmentation lifts the top score (~0.62 -> ~0.8)",
        .enabled(if: dirExists(.colbert)))
    func colbertAugmentationLiftsScore() async throws {
        let engine = RetrievalEngine()
        try await engine.load(directory: Self.cachedDir(.colbert))
        let doc = ToolCatalog.load().first { $0.name == "search_products" }!.routingText
        await engine.buildIndex(routingTexts: [doc])
        let scores = await engine.scores(for: "show me cheap blue outdoor chairs")
        // Un-augmented this query scores ~0.62; query augmentation (with the correct
        // pad token = eos) lifts it to ~0.83. Guards against a wrong augmentation token.
        #expect(scores[0] > 0.72, "expected augmentation lift, got \(scores[0])")
    }

    @Test("routingText embeds parameter names, enum options, and keyword examples")
    func routingTextComposition() {
        let tool = Tool(
            name: "search_products",
            description: "Search the catalog.",
            domain: "ecommerce",
            parameters: [
                ToolParameter(
                    name: "price_range", type: "string", description: "",
                    enumValues: ["under_50", "over_500"], required: false,
                    itemsType: nil, itemsEnum: nil)
            ],
            keywords: ["table", "lamp"])
        let rt = tool.routingText
        #expect(rt.contains("parameters: price range"))
        #expect(rt.contains("options: under 50, over 500"))
        #expect(rt.contains("examples: table, lamp"))
    }

    @MainActor
    @Test("Catalog loads all 151 bundled tools across 7 domains")
    func catalogLoads() {
        let tools = ToolCatalog.load()
        #expect(tools.count == 151)
        #expect(Set(tools.map(\.domain)).count == 7)
    }
}
