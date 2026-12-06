# Hierarchical lexical search + mLateOn

Replace the flat BM25 branch of the saved hybrid with hierarchical lexical
discovery. This is a separate experiment; the default, previous implementations,
source records and saved results stay intact.

```text
Original articles / paragraph sections / short leaves
       → lexical section ranks ─────────────────┐
                                              ├─ section RRF 2:1, k=10
Existing mLateOn body-passage vectors          │
       → question encoding → parent ranks ────┘
                  ↓
Direct article ranks + best fused-section article ranks
                  ↓
Up to six articles / five whole sections per article
                  ↓
Original evidence within the input allowance → unchanged answerer
```

## Why this experiment

The standalone lexical hierarchy lost some required sources. Existing mLateOn
vectors provide another discovery route without generating descriptions or
re-embedding documents. Larger original sections retain surrounding evidence.
This tests the combined surface, not hierarchy as an isolated causal change.

## Preparation and common candidate unit

- Reuse the model-free hierarchy (512-word target, 768-word ceiling, 128/32
  child windows) and the existing body-only mLateOn index (flat 128/32 windows).
- Missing or incompatible semantic data is rejected; document encoding is
  never started by this method. It does not require the flat BM25 index.
- The old semantic windows and new hierarchy leaves have different boundaries.
  Map a semantic hit to **every canonical section it overlaps**. A crossing hit
  nominates the larger intersection first, with earlier source position as a
  tie-break. Both sides can become candidates, subject to the section limit;
  this does not establish which side supplied the semantic relevance.
- Repeated hits from one section give it one compressed rank. Both branches
  provide up to **100 distinct sections**; the semantic branch scans its full
  passage ranking to obtain them. No document-vector regeneration is required.

## Ranking and evidence selection

1. Rank the lexical hierarchy's sections using its existing direct-section and
   best-leaf fusion. Rank semantic parent sections using one mLateOn question
   encoding and the unchanged exact MaxSim scorer.
2. Fuse the two section lists with **2:1 lexical:semantic weights, constant 10**.
3. Retain the hierarchy's direct article route, including original metadata.
   Nominate eight articles from each route (direct article and fused sections),
   fuse article ranks equally, and keep six. Semantic discovery can nominate an
   article independently. The extra direct lexical route means **2:1 is the
   section-fusion weight, not an end-to-end influence ratio**.
   Only articles represented in the fused section candidates enter allocation.
4. Try one best original section per selected article, then more sections in
   global order, with at most five per article. Reuse the existing whole-section
   selection and exact source metadata/character locations.

The practical input allowance is 11,000 **local proxy tokens**, including the
shared prompt and metadata. The comparison run uses the same per-question local
upper bounds as the standalone hierarchy. These estimates are not the answering
model's tokenizer; the existing benchmark reports actual API input tokens.

The agent and benchmark APIs, answering prompt, judge and scoring stay unchanged.
Preparation makes no generation/document-embedding calls. Retrieval encodes each
question locally once. Results are recorded after the authorized fifty-question
run; saved reference methods are not rerun or rescored.

Unlike the standalone hierarchy's full matching-section order, this hybrid
uses a hundred-section candidate ceiling per branch. Projection, candidate
limits and semantic fusion change together; the comparison tests this complete
method rather than one isolated ranking parameter.

## Fifty-question result

| Measurement | Saved flat hybrid | Standalone hierarchy | Hierarchy + mLateOn |
| --- | ---: | ---: | ---: |
| Correct answers | **43/50 (86%)** | 41/50 (82%) | 40/50 (80%) |
| Source coverage | **92.06%** | 87.50% | 86.11% |
| Labelled-fact coverage | 77.18% | **80.56%** | 79.37% |
| Mean retrieval | 0.413 s | **0.258 s** | 0.602 s |
| Mean actual answering input | **6,948 tokens** | 8,292 tokens | 8,272 tokens |
| Invalid responses | 0 | 0 | 2 |

The new hybrid does not justify replacing the saved flat hybrid. Its actual
input usage is **19.06% higher**, despite the matched local-token upper bounds.
Source coverage falls, and fact coverage also falls versus the standalone
hierarchy. No per-question source/fact coverage improves against that hierarchy.

- Against the flat hybrid, Q50 becomes correct; Q5/Q46 become incorrect
  abstentions, and Q23/Q47 fail the existing JSON-format check. Both formatting
  failures ended normally without output-limit truncation. They were preserved
  without repair, retries or rescoring.
- Q50 receives entity-answer credit but still lacks some requested source
  evidence. It is not demonstrated recovery of a complete evidence chain.
- Q5's Meta article reaches fused section rank 8 but article rank 7, outside
  the six-article allowance. Its Amazon and AI Office articles miss both
  top-eight article nominations. For Q46, the expected Engadget section reaches
  fused rank 17, but its article is not nominated; the required Verge article
  ranks much lower. Semantic matching alone does not resolve this allocation.

All 50 live contexts matched the coverage check (413 canonical sections).
There were **50 answer calls, 34 judge calls and zero judge errors**. Local query
encoding ran fifty times for coverage and fifty times for answering; document
encoding and preparation generation remained zero. All 218 protected files
were unchanged. The 37 focused tests passed before the run. The selected default
remains the original BM25 + mLateOn hybrid.

[Full report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T155240980497Z-737c1d7d/report.md) ·
[Comparison with all saved references](../../../../data/benchmark_runs/MultihopRAG_50-20261206T155240980497Z-737c1d7d/comparison.md) ·
[Coverage and selection audit](../../../../data/benchmark_runs/MultihopRAG_50-hybrid-hierarchical-mlateon-coverage-20261206T155155246949Z-db3eb81a/coverageaudit.md).
