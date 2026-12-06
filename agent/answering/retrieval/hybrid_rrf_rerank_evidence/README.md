# Rerank for evidence covering individual question conditions

This final targeted variant changes **only the reranking instruction** in the
preserved hundred-candidate method. The question, candidate pool and model remain
the same.

## Reason for the experiment

The official instruction asks for passages that answer the query. In development
inspection, directly useful passages about an individual condition sometimes
received low scores and were excluded. A multi-document question may require
combining several such passages: no one passage has to answer the whole question.

The hypothesis is that an explicit partial-evidence instruction can better retain
those passages. It may also admit weaker matches or repeated evidence, so improved
coverage or accuracy is not assumed. Earlier run records remain unchanged even if
this experiment performs worse.

## The instruction

> Retrieve passages that help verify or refute any specific factual condition in the question. A passage can be useful even when it covers only one condition and cannot answer the whole question. Prefer direct factual evidence over general discussion of the topic.

This is a generic instruction. Retrieval receives no benchmark question IDs,
reference answers or evidence labels. It was motivated by development results;
success on those questions would still require broader validation before a claim
of general improvement.

## What remains fixed?

- The same **100** fused candidates from BM25 top 100 and dense top 100.
- RRF **BM25:dense 2:1**, constant **10**, with no article cap before reranking.
- The same local Qwen3-Reranker-0.6B weights and body-only scoring input.
- Original question text and embedding instruction; no query splitting or rewriting.
- Original source text/metadata/locations, **128-word passages / 32-word overlap**.
- Final **16 passages, six per article**, with the same score/tie selection.
- Existing answering prompt, answering model settings and benchmark scorer.

The instruction belongs to the reranker, not the embedding model or answerer.
Scoring candidates independently still does not guarantee complete coverage of
all conditions, and missing candidates remain unrecoverable.

## API and storage

- `prepare(instance_path)` reuses existing validation and model preparation,
  then copies the record to identify this instruction experiment.
- `retrieve(question, instance_path)` passes the explicit instruction to the
  existing scorer, then calls the same final passage selector.
- No new model, paid retrieval API call, source ingestion, passage embedding build,
  index, baseline edit or change to the workflow's selected default is added.
