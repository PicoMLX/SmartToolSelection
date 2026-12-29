# Smart Tool Selection

A native, on-device Swift port of LiquidAI's [ColBERT Tool Selection Space](https://huggingface.co/spaces/LiquidAI/colbert-tool-selection) — the same demo, running entirely on Apple Silicon with no server.

> Type a request to select the **5 most relevant tools** from a catalog of **151**. Compare Embedding, ColBERT, Laya, Nemotron, and Flash on the same request.

<p align="center">
  <img src="Screenshots/home.png" width="49%" alt="Home screen: backend and precision toggles, a search box, and example queries">
  &nbsp;
  <img src="Screenshots/results.png" width="49%" alt="Results: the top-5 ranked tools with match scores and parameter chips">
</p>

## What it does

The app indexes 151 tool definitions spanning 7 domains (e-commerce, devops, travel, support, and more). For each request it scores every tool and shows the top 5 — the candidate set you would route to an LLM instead of all 151 schemas.

Each of the five backends scores the full catalog.

- **Embedding** — `LFM2.5-Embedding-350M`: one CLS-pooled vector per tool, ranked by cosine similarity.
- **ColBERT** — `LFM2.5-ColBERT-350M`: one vector per token, ranked by MaxSim late interaction. This is the default, matching the original Space.
- **Laya** — the multilingual decision model through [PicoDecisions](https://github.com/PicoMLX/PicoDecisions): grouped multiple-choice questions narrow the full catalog to a shared final ranking. A Boolean mode retains the independent relevance baseline for comparison.
- **Nemotron** — NVIDIA Nemotron 3.5 Decision 8B through MLXDecisions, with one shared choice across all tools or a Boolean relevance question per tool.
- **Flash** — Perplexity Decider Flash v1.3 through MLXDecisions, with the same two scoring modes.

All five return the same top-five tool cards for a downstream LLM to choose from. The demo does not generate arguments or execute tools.

## How it works

Everything runs in-process on the device:

1. **Load** the selected backend. Switching backends releases the previous model and index before loading its replacement.
2. **Score** the catalog. Embedding and ColBERT index each tool's routing text (name, description, parameter names, enum values, and keywords), reuse that cached index, and encode the request with [MLX Swift](https://github.com/ml-explore/mlx-swift) and [MLXEmbedders](https://github.com/PicoMLX/mlx-swift-lm), and rank using [Accelerate](https://developer.apple.com/documentation/accelerate) BLAS. Laya uses the request as shared state. Multiple choice scores bounded groups of tool identifiers and full descriptions, keeps the best five per group, and repeats with the surviving identifiers until one final group can rank all finalists together. Boolean asks one relevance question per tool about its described capability (falling back to the tool name for an empty description). PicoDecisions processes questions in GPU batches of 16 in both modes.
3. **Rank** scores and show the top five. Equal scores retain catalog order. No relevance threshold or single-tool decision is applied.

Multiple-choice cards show **Choice probability**, normalized over the final candidate set and an explicit no-match option. Raw probabilities from separate groups are never merged. Eliminated tools do not re-enter the shortlist through zero-score ties. Laya's tournament can eliminate a useful candidate early. Nemotron and Flash compare every tool in one group.

Boolean cards show **Relevance**, the probability the tool is useful, and **Confidence**, certainty in either relevance or irrelevance (`max(p, 1 - p)`). Only relevance controls Boolean ranking. Neither mode provides a calibrated accuracy guarantee, and scores from different backends or choice candidate sets are not directly comparable.

The displayed search latency covers completed scoring and result conversion, including every choice round, excluding model loading and queued GPU waiting. Laya evaluates every tool in its first round for each request; its full-catalog timing is not comparable to the earlier one-question routing benchmark. Editing or clearing a request and changing backend, precision, or scoring mode cancel obsolete searches; stale results are discarded.

## Models & quantization

The app downloads the selected model from the [Hugging Face Hub](https://huggingface.co/) on first use and caches it locally. For Embedding and ColBERT, a **Precision** toggle picks the on-device weights. The bf16 checkpoints are ~680–690 MB each. We ran a quant-aware retrieval eval to choose the quantized ship precisions:

| Retriever | Quantized | Size | NDCG@10 retention vs bf16 |
|---|---|---|---|
| **Embedding-350M** | int4 | **195 MB** (3.5× smaller) | **100.0%** |
| **ColBERT-350M** | int8 | **363 MB** (1.9× smaller) | **100.0%** |
| ColBERT-350M | int4 | ~195 MB (3.5× smaller) | 98.7% |

Retention is NDCG@10 against the bf16 baseline, measured over **NanoBEIR** (English) plus **MIRACL** dev judged pools (Spanish / German / Japanese / Arabic).

- **Embedding tolerates int4 losslessly** — CLS pooling averages out quantization noise, so int4 is the recommended precision (3.5× smaller, no measurable retrieval loss, even on Japanese and Arabic).
- **ColBERT's per-token MaxSim is more quant-sensitive** — int8 is lossless and the safe default; int4 retains 98.7% (loss concentrated in English NQ, ~95%) and is the aggressive option when size-bound.

> A useful gotcha from the eval: raw embedding cosine drifts more under int4 (~0.96 vs bf16), but rank metrics ignore those small magnitude shifts — which is why retrieval stays ~lossless. Always measure quantization impact on the task metric (retrieval), not on vector cosine.

## Requirements

- Apple Silicon Mac running macOS 26.4+, or a physical iOS 26.4+ device
- Xcode 26.6+ with Swift 6.3+; development builds also use Xcode 27

## Build & run

1. Open `SmartToolSelection.xcodeproj`.
2. Select the **SmartToolSelection** scheme and run.
3. On first launch the app downloads the selected model from Hugging Face into `~/Library/Application Support/SmartToolSelection/models/` (the full path is printed to the console). Later launches load from that cache.

Choose a backend at the top of the window. Embedding and ColBERT offer bf16, int8, and int4. Laya offers FP16 and FP32. Nemotron and Flash each use one fixed 4-bit checkpoint. Switching models reruns the current request.

The PicoDecisions dependency pins commit `7b94c97695c4592d5067d50a8bd8982a6a26536e`, which includes prompt-truncation diagnostics from [PicoDecisions PR #6](https://github.com/PicoMLX/PicoDecisions/pull/6). That PR is merged; the commit remains pinned for reproducible builds.

## Use Nemotron and Flash

Select **Nemotron** or **Flash** to download its checkpoint into `SmartToolSelection/models/<repository>/<revision>/` under Application Support. The download sizes include the tokenizer and decision files. Inference needs additional working memory.

| Backend | MLX checkpoint | Download |
|---|---|---:|
| Nemotron | [pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit](https://huggingface.co/pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit/tree/3aee4c192048f2037b9acad984ced5619d25fbd2) | 4.79 GB |
| Flash | [kamikaze-san/pplx-decider-flash-v1.3-mlx](https://huggingface.co/kamikaze-san/pplx-decider-flash-v1.3-mlx/tree/873be3c04ef31a0bde480d9773db562bcd77d4bb) | 2.39 GB |

**Multiple choice** compares all 151 tool identifiers and descriptions plus a no-match option. Only tools appear in the top five. **Boolean** asks about each capability independently in groups of up to 16. Flash packs each group into a single input. Nemotron processes each question separately, so a full Boolean search requires 151 evaluations. Both modes run directly on the catalog and reuse the loaded weights.

The project uses [PicoMLX/mlx-swift-lm](https://github.com/PicoMLX/mlx-swift-lm/tree/d708024dd92437821a6d0d24e4c1b7ae62ad6361) for MLXDecisions and MLXEmbedders. A workspace SwiftPM mirror directs PicoDecisions' MLX dependency to the same PicoMLX fork. Keep the workspace configuration and `Package.resolved` together.

## Use Laya

Select **Laya** in the backend picker. FP16 is the default; FP32 is also available. The first use downloads approximately 648 MB from [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) at the validated revision `052592a15d198d9ad47da779604259b10b47b7aa`. Later uses load the cached checkpoint. FP16 and FP32 use the same downloaded files, with the selected precision applied when loading.

Use **Multiple choice / Boolean** below the Laya picker to compare scoring methods. Multiple choice is the default. Switching methods reuses the loaded weights and searches the current request again.

Choice groups contain at most 20 tools plus no match. They usually contain fewer: the checkpoint reserves only 256 tokens for instructions and options. The app counts tokens using the checkpoint tokenizer during loading and sizes groups to preserve the complete descriptions. Later rounds use the surviving tool identifiers, which include domain and function name. Choice inputs that exceed the 48-token per-option limit or unexpectedly lose prompt text produce a capacity error instead of a silently shortened ranking. This demo uses a fixed catalog; supporting longer custom tool descriptions would require a different input strategy.

The cache is inside the app's Application Support directory under:

```text
SmartToolSelection/models/convaiinnovations/laya-multilingual/
  052592a15d198d9ad47da779604259b10b47b7aa/
    model.safetensors
    encoder/config.json
    rl_agent_config.json
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
```

The console prints the full device-specific path. Keep the nested directories intact if you inspect or copy the checkpoint.

Expand a tool card and **Prompt details** to inspect retained/original token counts. A warning appears if Boolean prompt text was shortened. Multiple choice rejects shortened prompts. Overlong request state is rejected rather than silently shortened. Search errors leave the model available to retry with another request.

## Test on a physical device

Physical-device correctness, memory, and performance still require measurement.

1. Open `SmartToolSelection.xcodeproj`, select the **SmartToolSelection** scheme, and configure the signing team for your connected device.
2. Select **Laya** and wait for its checkpoint to download and load.
3. Try an ordinary request, a negated request such as `Find my order; do not cancel it`, and a multi-tool request such as `Find a flight, book it, and add it to my calendar`. Compare the top five against Embedding and ColBERT. Missing arguments should not automatically exclude a useful capability.
4. Compare Multiple choice and Boolean. Inspect choice probabilities separately from Boolean relevance and confidence. Try unrelated and long requests, and inspect any prompt-shortening warning. Every successful search still returns five candidates, including when no match dominates or all scores are low.
5. Record full-catalog search latency, model-load time, and Xcode's process-memory gauge in FP16 and FP32. Clear or edit the request during inference and switch backends to check that obsolete results do not reappear.

The deterministic tests inject fake search and decision models and do not download weights. Set `SMART_TOOL_SELECTION_SKIP_MODEL_LOAD=1` in the scheme's Test environment, or pass `TEST_RUNNER_SMART_TOOL_SELECTION_SKIP_MODEL_LOAD=1` to `xcodebuild test`, to keep the app test host offline. Retrieval tests skip incomplete caches. To supply an isolated cache containing `mlx-community/<model>/` directories, set `TEST_RUNNER_SMART_TOOL_SELECTION_RETRIEVERS` to its root. Actual inference needs Apple silicon GPU access. Opt-in full-catalog Laya smoke tests use a local checkpoint directory supplied as `SMART_TOOL_SELECTION_LAYA_MODEL` (or `TEST_RUNNER_SMART_TOOL_SELECTION_LAYA_MODEL` with `xcodebuild`). Run this suite separately from the cached retriever tests to avoid concurrent GPU execution across suites:

```sh
TEST_RUNNER_SMART_TOOL_SELECTION_SKIP_MODEL_LOAD=1 \
TEST_RUNNER_SMART_TOOL_SELECTION_LAYA_MODEL=/absolute/path/to/laya-multilingual \
xcodebuild test -project SmartToolSelection.xcodeproj -scheme SmartToolSelection \
  -destination 'platform=macOS,arch=arm64' \
  -only-testing:SmartToolSelectionTests/LayaCatalogSmokeTests \
  -parallel-testing-enabled NO
```

The smoke suite above retains the Boolean baseline. To run the paired multiple-choice/Boolean comparison, set `TEST_RUNNER_SMART_TOOL_SELECTION_LAYA_BENCHMARK` to the same local checkpoint path and select `SmartToolSelectionTests/LayaChoiceBenchmarkTests` instead. It warms both methods and alternates their order across three measured rounds for ten development requests. The test prints per-request latency, top-five IDs, round question counts, and prompt diagnostics, and writes `/tmp/smarttool-laya-choice-benchmark.json`. No weights are downloaded. Its manually listed expected tools are smoke checks, not exhaustive relevance judgments or held-out accuracy evidence.

### Check Nemotron and Flash with local weights

Point the test runner to the app’s `SmartToolSelection/models/` cache after loading both models once. Each test checks a full-catalog flight search and a two-tool Boolean comparison. These tests skip by default and never download weights.

```sh
TEST_RUNNER_SMART_TOOL_SELECTION_SKIP_MODEL_LOAD=1 \
TEST_RUNNER_SMART_TOOL_SELECTION_MLX_MODELS=/absolute/path/to/models \
xcodebuild test -project SmartToolSelection.xcodeproj -scheme SmartToolSelection \
  -destination 'platform=macOS,arch=arm64' \
  -only-testing:SmartToolSelectionTests/MLXDecisionSmokeTests \
  -parallel-testing-enabled NO
```

## Development validation

The initial Boolean integration passed the macOS test suite, cached ColBERT inference checks, and an unsigned iOS device build using Xcode 27 on October 7, 2026. A separate live FP16 Laya test completed all 151 Boolean questions for each of three requests, with finite relevance/confidence values and zero truncated questions. The Debug full-catalog scoring times were 720, 835, and 821 ms on the development Mac; this three-request smoke run is not a Release latency benchmark.

The capability prompt was selected using these same development examples, not held-out data. It included `search_products` in the top five for the chair request and ranked `book_flight` first for the flight request. However, `Find my order; do not cancel it` ranked unrelated pharmacy/medical tools with probabilities above 0.99. This is a working comparison harness, not evidence that independent Laya relevance scores outperform retrieval or that high confidence establishes correctness. Representative candidate-recall and downstream tool-calling evaluation remain outstanding.

The grouped multiple-choice implementation passed 28 macOS test functions, including choice capacity/output validation, a shared final ranking, zero-probability ties, cancellation, and switching scoring methods without reloading weights. The opt-in GPU suites and uncached embedding test skip in this normal run; the cached ColBERT tests pass.

A paired FP16 Debug comparison on the Apple M5 Max used ten development requests and three timed samples per method/request, after warmup. Median completed scoring plus ranking was **331 ms for multiple choice** and **849 ms for Boolean**, approximately **2.6× faster**. The choice path used **13 first-round questions, 4 intermediate questions, and 1 final question**, with zero truncated prompts. Of eleven manually listed expected tools, the first sample for each request included eight in the choice top five and four in the Boolean top five. All three samples returned the same top-five IDs for each method/request. See [raw timings, outputs, and methodology](Docs/LayaChoiceBenchmark-2026-10-07.json).

These examples were also used while developing the prompts and grouping strategy; this is not a held-out accuracy comparison. Choice still missed shipment tracking for the negated order request, transaction disputes for the charge request, and flight search in the combined flight request. Several returned candidates were irrelevant. Later rounds use only tool identifiers, and early selection can remove useful tools. The measured latency improvement makes this a useful experiment, while quality and physical-device evaluation remain unfinished.

## Credits

- **Models** — [LiquidAI](https://huggingface.co/LiquidAI) LFM2.5-Embedding-350M and LFM2.5-ColBERT-350M, converted to MLX ([model repositories](https://huggingface.co/mlx-community)).
- **Original demo** — LiquidAI's [ColBERT Tool Selection Space](https://huggingface.co/spaces/LiquidAI/colbert-tool-selection).
- **On-device inference** — [MLX-Swift](https://github.com/ml-explore/mlx-swift) and [mlx-swift-lm](https://github.com/PicoMLX/mlx-swift-lm).
- **Laya retrieval** — [PicoDecisions](https://github.com/PicoMLX/PicoDecisions), using Convai Innovations' [multilingual Laya checkpoint](https://huggingface.co/convaiinnovations/laya-multilingual).
