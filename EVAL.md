# Evaluation

**Result:** question-planned retrieval achieved **48/50 correct answers**, versus **36/50** for the untuned BM25 + Qwen hybrid. Evidence coverage improved, with additional latency and model usage. Component ablations below separate the effects of late interaction, reranking and planning.

## 1. Benchmark and subset

We evaluate on **MultiHop-RAG**, with its fixed **609-article real-news corpus**, reference answers and source-specific supporting facts.

- **Upstream:** [yixuantt/MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG), revision `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`; ODC-BY licence.
- **Local evaluation:** all 609 articles, with 50 selected questions from the public 2,556. The corpus was not reduced.

| Question type | Count | Labelled articles per answerable case |
| --- | ---: | --- |
| Entity identification | 18 | Six cases each with 2, 3 and 4 articles |
| Comparison | 12 | Six cases each with 2 and 3 articles |
| Temporal | 12 | Six cases each with 2 and 3 articles |
| Insufficient information | 8 | No labelled evidence |

Selection used wording, labels and sources, not model performance. It covers six news categories, 19 late-evidence cases and nine long-article cases. An audit corrected **22 cases**, preserving answers, article sets and the corpus.

This is a **derived development subset**, not an official split or a representative public-benchmark score. Labels are gathering targets; they do not establish that every article is indispensable or exhaust alternative evidence.

[Selection](benchmarking-engine/MultihopRAG_50/SELECTION.md) · [Audit](benchmarking-engine/MultihopRAG_50/AUDIT.md) · [Exact repairs](benchmarking-engine/MultihopRAG_50/data/repairs.json) · [Dataset hashes](benchmarking-engine/MultihopRAG_50/data/manifest.json).

### Benchmark comparison and selection

We prioritised multi-document evidence gathering, a fixed shared corpus, usable evidence labels, public data, affordable iteration and room to improve.

| Candidate | Fit for our evaluation | Why not the initial choice? |
| --- | --- | --- |
| BrowseComp-Plus | Fixed web corpus and challenging investigative retrieval | Much larger corpus; a valid reduced collection needs additional preparation |
| FRAMES | Diverse questions spanning Wikipedia articles | Source collection must be frozen; article links lack precise supporting-fact labels |
| **MultiHop-RAG** | **Complete small corpus, source-specific facts and varied gathering tasks** | **Selected** |
| MuSiQue | Carefully constructed questions with supporting paragraphs | Standard reading packs need adaptation into a validated shared search collection |
| HotpotQA | Supporting sentences and a full-Wikipedia retrieval setting | Full corpus is expensive for laptop iteration; reduction needs validation |
| 2WikiMultihopQA | Supporting sentences and reasoning relationships | Shared-corpus retrieval setup needs additional preparation and validation |
| EnterpriseRAG-Bench | Broader enterprise sources and multi-document tasks | Much larger corpus; annotations differ across task types |
| Harvey Firm Knowledge | Rich multi-document gathering tasks | Large, legal-specific collection with task rubrics rather than uniform fact labels |

**Why MultiHop-RAG:**

- **Direct evidence measurements:** article identities and supporting facts allow source and fact coverage checks alongside answer accuracy.
- **Fast, complete-corpus experiments:** retain all 609 articles while reducing only the question count, avoiding corpus-reduction work.
- **Useful variety and headroom:** source-specific comparisons, temporal questions, late evidence and abstentions expose different retrieval behaviours.

The decisive combination was **usable evidence labels plus affordable iteration**. [DESIGN.md](DESIGN.md#1-defining-the-scope) explains the scope and constraints behind these priorities; the local label audit establishes which version we evaluated.

## 2. Protocol and metrics

Every method searches the same collection. The answerer receives the question and selected source passages with metadata and locations. Reference answers and labels stay outside retrieval; there is no answer-guided follow-up search.

**Controls:** the answering prompt, question/label files and answer/judge settings are fixed. The recorded served model snapshot is `gpt-6-luna-2026-09-22`, with an answering output cap of 4,096 tokens. Neural retrieval runs locally on the Mac GPU. Flat-passage comparisons use **128-word passages, 32-word overlap, sixteen results and at most six passages per article**, except for the untuned reference. Hierarchical section retrieval has a different context allowance, reported separately below.

| Measurement | Calculation and interpretation |
| --- | --- |
| **Answer accuracy** | Correct conclusions / 50. A judge compares question, answer and reference meaning; abstentions and malformed output are handled deterministically. The judge does not assess grounding. |
| **Source coverage** | Labelled article URLs represented in the supplied context / expected article URLs. |
| **Fact coverage** | Labelled facts present in context from their correct source / expected facts. Matching preserves wording, case and punctuation, normalising whitespace; adjacent or overlapping verified spans may jointly contain a fact. |
| **Retrieval time** | Planning, search, ranking and passage selection. Excludes preparation, answering and scoring. |
| **Answering input tokens** | Entire answering request: instructions, question, passages and metadata. It is not pure context size or model output tokens. Planner usage is reported separately. |
| **Citation diagnostics** | Integrity: valid, used mappings / unique citation targets; missing and unused mappings fail. Document count: unique article URLs among valid, used citations. These check pointers and diversity, not semantic claim support. |

Only **context actually sent to the answerer** counts, not the candidate pool. Text, metadata, fingerprint and character range are verified against the corpus. Source/fact coverage averages per-question fractions over **42 answerable cases**; accuracy includes all 50. Citation integrity averages applicable question rates; document-count means exclude abstentions. Malformed responses remain unknown. [Scoring implementation](benchmarking-engine/MultihopRAG_50/scoring.py).

## 3. Baselines and results

Baselines cover word matching (**BM25**), single-vector semantic matching (**Qwen3-Embedding-0.6B**), rank fusion and **Qwen3-Reranker-0.6B** selection. **mLateOn** supplies token-level late-interaction matching.

| Method — linked saved report | Correct | Source coverage | Fact coverage | Mean retrieval | Mean answering input |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Untuned BM25 + Qwen](data/benchmark_runs/MultihopRAG_50-20261206T201402402147Z-f7edd830/report.md) | 36/50 | 79.76% | 68.45% | 0.123 s | 5,276.51* |
| [Optimised BM25](data/benchmark_runs/MultihopRAG_50-20261205T165324765831Z-a98c42e7/report.md) | 40/50 | 87.70% | 71.63% | 0.055 s | 6,965.28 |
| [Qwen dense](data/benchmark_runs/MultihopRAG_50-20261205T181428939104Z-cbd667b1/report.md) | 37/50 | 78.77% | 60.32% | 0.144 s | 6,915.86 |
| [Tuned BM25 + Qwen](data/benchmark_runs/MultihopRAG_50-20261205T223947017474Z-7cb1d6b5/report.md) | 42/50 | 90.48% | 75.00% | 0.140 s | 6,945.56 |
| [mLateOn alone](data/benchmark_runs/MultihopRAG_50-20261206T111049076705Z-5a0b5a36/report.md) | 40/50 | 88.29% | 69.64% | 0.515 s | 6,916.24 |
| [BM25 + mLateOn](data/benchmark_runs/MultihopRAG_50-20261206T114014464802Z-c516eb33/report.md) | 43/50 | 92.06% | 77.18% | 0.413 s | 6,947.96 |
| [BM25 + mLateOn + reranker](data/benchmark_runs/MultihopRAG_50-20261206T190521708841Z-1063fea3/report.md) | 45/50 | 92.26% | **84.33%** | 11.720 s | 6,928.32 |
| [Final: question-planned hybrid](data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/report.md) | **48/50** | **96.63%** | 83.53% | 7.948 s | 6,916.20 |

The untuned reference uses 256-word passages, overlap 32, eight results, no article cap and equal-weight reciprocal-rank fusion with constant 60. It is not a matched-budget ablation. *Its token mean covers 49 recorded responses; one malformed answer and one gateway rejection count as incorrect.*

### 3.1 How the improvements developed

This follows the reasoning rather than execution order; the untuned reference was collected later. The recurring challenge was gathering specific conditions from the requested sources, beyond finding related articles.

1. **Tune word search:** BM25 tuning moved **35 → 40/50** by balancing passage slots and article concentration. We retained 128 words for **27.8% fewer input tokens** than 256 words at sixteen results; long articles needed targeted regions.
2. **Test dense independently:** Qwen scored **37/50**, below BM25's 40, but recovered two answers BM25 missed. Complementary successes motivated combining them.
3. **Tune fusion:** equal weighting scored **38/50**; favouring word matches and high-ranked passages reached **42/50**. We retained **2:1 BM25:semantic weights, constant 10 and 100 candidates per branch**.
4. **Match individual tokens:** mLateOn reached **40/50 alone and 43/50 with BM25**, versus Qwen's 37 and 42. Hybrid source/fact coverage also improved.
5. **Rerank candidates:** joint question/passage scoring raised correctness **43 → 45/50** and fact coverage **77.18% → 84.33%**, with similar answering input, but **11.720 s** retrieval.
6. **Plan evidence needs:** up to six source-linked searches, plus the original query and allocation across result lists, reached **48/50**. Q50 gained a previously absent article; Q49 recovered a deep paragraph. Planning addresses discovery as well as selection, and is used without reranking.

### 3.2 Alternative representations and selection methods

We tested article/section organisation as another way to expose evidence. Candidate inspection then found facts available upstream but missing from context, motivating collective selection across the retrieved material.

| Method — linked report | Correct | Source coverage | Fact coverage | Mean answering input |
| --- | ---: | ---: | ---: | ---: |
| Flat BM25 + mLateOn reference | **43/50** | **92.06%** | 77.18% | 6,947.96 |
| [Model-free article/section hierarchy](data/benchmark_runs/MultihopRAG_50-20261206T143849587380Z-ac3b6f47/report.md) | 41/50 | 87.50% | **80.56%** | 8,292.30 |
| [Hierarchy + mLateOn](data/benchmark_runs/MultihopRAG_50-20261206T155240980497Z-737c1d7d/report.md) | 40/50 | 86.11% | 79.37% | 8,272.30 |
| [Collective selection](data/benchmark_runs/MultihopRAG_50-20261206T172233183338Z-8e61f661/report.md) | 39/50 | 86.71% | 61.71% | 6,821.30 |

**Hierarchy:** article directories and expanded sections found more labelled facts but lost sources and used more input. Q46 selected six TechCrunch articles, missing the required Verge/Engadget accounts. More text from chosen articles could not replace missing ones. The combined run also had two malformed answers.

**Collective selection:** maximising additional question-word coverage increased article diversity but lost conditions. Q22 selected related intensive-work language without establishing the Epic Games account. Word coverage did not reliably identify complementary evidence.

**Hierarchy plus reranking:** [stopped after eleven responses](data/benchmark_runs/MultihopRAG_50-20261206T182325186086Z-7f456476/report.md). Mean retrieval was **52.33 s** after the first call; there is no completed accuracy result. Candidate fact availability did not justify that latency.

<details>
<summary>Other tested variants and why we did not retain them</summary>

- **Smaller BM25 overlap:** 32 → 16 words reduced fact coverage **71.63% → 69.64%**, without demonstrated input savings. Kept 32; retrieval-only test.
- **[Lower dense article caps](data/benchmark_runs/MultihopRAG_50-20261205T184751561452Z-dense-caps-eba4b660/report.md):** caps three/four improved breadth but recovered **53.17% / 54.56%** of facts, versus **60.32%** at six. Multiple passages per article mattered; retrieval-only test.
- **[Metadata-enriched embeddings](data/benchmark_runs/MultihopRAG_50-20261205T190030486085Z-dense-metadata-f42cd395/report.md):** title/publisher/date prefixes reduced fact coverage **60.32% → 55.75%**; [fresh paired answers](data/benchmark_runs/MultihopRAG_50-20261205T204140895297Z-paired-answers-9851badb/report.md) scored **35 → 34/50**. Broader checking still lost source breadth. Repeated article identity may reduce passage specificity; individual fields were not isolated.
- **[Question-embedding instruction](data/benchmark_runs/MultihopRAG_50-20261205T211927898426Z-evidence-query-ef8b64e2/report.md):** coverage gains did not persist across 2,213 other answerable questions; fresh paired correctness was **38 → 37/50**. Kept the original instruction.
- **[Field-aware word search](data/benchmark_runs/MultihopRAG_50-field-hybrid-coverage-20261206T120642595456Z-54f36c56/coverage_comparison.md):** title/publisher matching raised fact coverage to **79.76%** but reduced sources **92.06% → 86.90%**; Q17 concentrated on one publisher. Coverage gate failed; no answering run.
- **[Reranker shortlist size](data/benchmark_runs/MultihopRAG_50-20261205T234256549642Z-5d03254a/report.md):** on the Qwen hybrid, increasing candidates **50 → 100** improved correctness **42 → 45/50**, but mean retrieval rose **5.898 → 11.574 s**. Broader selection improved quality at substantial compute cost.
- **[Reranker instruction](data/benchmark_runs/MultihopRAG_50-20261206T000108001538Z-1e33cdd2/report.md):** on Qwen-hybrid candidates, facts rose **84.33% → 85.32%**, but answers fell **45 → 43/50** after decisive evidence was dropped. Kept the original instruction.

</details>

### 3.3 How the final method works

**The final method is BM25 + mLateOn guided by one question-planning LLM call.** Instead of relying on one ranking for a long, compound question, it searches for each evidence need separately, then shares the context allowance across those searches.

```mermaid
flowchart TD
    Q[Original question] --> P[One planning LLM call<br/>Question + publisher names only]
    Q --> O[Whole-question hybrid search]
    P --> R[Up to six requirement searches<br/>Publisher filter when explicitly requested]
    O --> H[Each search uses BM25 + mLateOn<br/>Fuse their candidate rankings]
    R --> H
    H --> S[Take turns across ranked lists<br/>Up to 16 passages total, at most 6 per article]
    S --> C[Original passage text<br/>Source metadata + exact location]
    C --> A[One answering LLM call<br/>Original question + selected evidence]
    A --> F[Answer with citation markers<br/>Citations map to passage metadata]
```

1. **Prepare reusable passage indexes.** Article bodies are split into **128-word passages with 32-word overlap**. BM25 indexes their words; mLateOn stores local token-level embeddings to match related meaning. These are the existing hybrid indexes: planning requires no new document embeddings or LLM-generated summaries.

2. **Identify what evidence the question needs.** The planner receives the question and publisher names drawn from the ingested metadata. It returns up to **six requirements**, each with a search query, an exact supporting span from the question and an optional publisher. It sees no article bodies, reference answers or benchmark evidence labels. Publisher restrictions are allowed only for explicit, unambiguous associations in the question; dates are left for the answerer to interpret.

3. **Search the whole question and each requirement.** Every search retrieves up to **100 BM25 candidates and 100 mLateOn candidates**, then combines their ranks using **2:1 weighted reciprocal-rank fusion, constant 10**. An explicit publisher restriction applies before taking the candidate limits. The original whole-question search remains unrestricted, preserving a route for evidence the plan overlooks.

4. **Allocate sixteen passage slots across the searches.** Take the best eligible passage from the original-question list, then one from each requirement list, and repeat. Skip duplicate article/range pairs and enforce **at most six passages per article**. The allowance is **sixteen total**, not sixteen per search. This preserves the original search route but does not reserve all sixteen passages it would have selected alone.

5. **Answer from the selected originals.** Retrieve each selected passage's exact source text, original metadata, document fingerprint and character offsets. The answerer receives these passages with the original question and is instructed to return a structured answer with citation markers mapped to passage metadata. The plan itself is not evidence. There is **no reranker and no answer-guided follow-up search**.

**Illustrative example:** for “Did Publisher A and Publisher B report the same revenue for Company X?”, the plan creates separate A/revenue and B/revenue searches. Their publisher filters prevent a strong A match from filling B's evidence list. Selection alternates between the whole-question, A and B lists, giving both accounts a route into context. It does not guarantee that every selected passage establishes its requirement; coverage and answer scoring test the outcome.

If the planning call fails or returns an invalid/incomplete plan, retrieval falls back to the original-question hybrid without a repair call or retry. [Planner](agent/answering/retrieval/planned_hybrid/planning.py) · [Search and allocation](agent/answering/retrieval/planned_hybrid/search.py) · [Method entry point](agent/answering/retrieval/planned_hybrid/__init__.py).

### 3.4 Final choice and model-call cost

**Trade-off:** planning has the highest observed accuracy; reranking has slightly higher literal fact coverage, and unplanned retrieval is much faster. Planning adds **1,084.86 input / 603.72 output tokens** per question. Total agent input becomes **8,001.06 tokens**, **15.2% above** the unplanned hybrid. Planning's 7.175-second mean is already inside retrieval time.

**Planning-call latency:** the LLM request accounts for **7.175 of 7.948 seconds**, about **90%**. A faster API or a fast, accurate local planner could substantially reduce it; this remains unmeasured. Our eight-question **Qwen3-4B four-bit pilot** took **8.45 s versus 8.05 s** for matched API requests. Parser acceptance was **6/8 versus 8/8**, with source-association errors even in accepted plans. We retained API planning. This was planning-only, with no answer benchmark. [Pilot](data/benchmark_runs/MultihopRAG_50-local-planning-pilot-20261206T193747749620Z-dd769772/report.md).

Final citation diagnostics are **99.39% mean integrity**, with **40/41 non-abstaining answers** citing at least two verified articles. One citation in Q10 contained a mistyped document hash, which the checker flagged. [Citation audit](data/benchmark_runs/MultihopRAG_50-citation-audit-20261206T233634116648Z/report.md) · [Source-level case analysis](data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/audit.md).

## 4. Ablation studies

All three comparisons keep the **609 articles, 50 questions, 128/32 passage windows, sixteen-result allowance, six-per-article cap, answering prompt/model and scorer** fixed. They use saved runs. Reranking and planning are alternative additions to the same hybrid; the final method uses planning **without reranking**.

### 4.1 With and without mLateOn

| Configuration | Correct | Source coverage | Fact coverage | Mean retrieval |
| --- | ---: | ---: | ---: | ---: |
| BM25 only | 40/50 | 87.70% | 71.63% | 0.055 s |
| BM25 + mLateOn | **43/50** | **92.06%** | **77.18%** | 0.413 s |

**Change:** add the body-only late-interaction branch and fuse it with BM25. It gains three correct answers and improves both coverage measures, supporting complementary matching beyond word search. Separately, replacing Qwen with mLateOn in the tuned hybrid improves 42/50 to 43/50; that is an encoder-replacement comparison rather than a branch-removal ablation.

### 4.2 With and without reranking

| Configuration | Correct | Source coverage | Fact coverage | Mean retrieval |
| --- | ---: | ---: | ---: | ---: |
| BM25 + mLateOn | 43/50 | 92.06% | 77.18% | 0.413 s |
| Same hybrid + reranker | **45/50** | **92.26%** | **84.33%** | 11.720 s |

**Change:** rerank a 100-candidate hybrid shortlist before choosing the final sixteen. Two more answers are correct and fact coverage improves substantially, but query-passage model computation adds considerable retrieval time. This became a quality reference rather than part of the final method.

### 4.3 With and without planning

| Configuration | Correct | Source coverage | Fact coverage | Mean retrieval |
| --- | ---: | ---: | ---: | ---: |
| BM25 + mLateOn | 43/50 | 92.06% | 77.18% | 0.413 s |
| Same hybrid + planned retrieval | **48/50** | **96.63%** | **83.53%** | 7.948 s |

**Change:** add the planner, requirement-specific searches, publisher restrictions and allocation across requirement lists. Planning gains Q26, Q41, Q45, Q49 and Q50, with no answer losses against the saved unplanned run.

This tests the **complete planning-guided stage**; it does not isolate decomposition from extra searches, filtering or allocation. Passage allowance is matched, while model usage and latency increase. [Saved comparison and controls](data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/comparison.md).

## 5. Reproduce the evidence

### Offline: rebuild saved results

From the repository root, using **Python 3.11+ only**:

```sh
python3 benchmarking-engine/MultihopRAG_50/reproduce.py
```

The [bundle](benchmarking-engine/MultihopRAG_50/reproducibility/README.md) contains raw answers, contexts, judge replies and configurations. The command verifies hashes, restores missing artifacts, recalculates metrics for **24 complete runs** and rebuilds the **26-run citation audit**. Existing files are never overwritten; mismatches fail. This also restores the historical report links above.

Open `comparison.md` in the printed `data/benchmark_runs/MultihopRAG_50-reproduced-<timestamp>/` directory. Per-run reports are under `recomputed/`; verification is in `reproduction.json`.

A clean-checkout test on Python 3.12.14 passed without dependencies, credentials, models or existing results: **804 cached judge replies**, **121.5 seconds**, no network/model calls or benchmark reruns. Timings and correctness decisions remain historical, not fresh evaluations. [Verification](benchmarking-engine/MultihopRAG_50/reproducibility/clean-checkout-verification.json).

### Fresh: run the agent again

With the project environment, local mLateOn assets, supported Mac GPU and LLM credentials configured:

```sh
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py
# Or reuse an instance containing exactly the benchmark corpus:
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py --instance INSTANCE_ID
```

This makes live model requests; the saved final trial used **50 planner, 50 answering and 41 judge calls**. Fresh generations or different models may change results. [Setup and benchmark guide](benchmarking-engine/MultihopRAG_50/README.md).
