# Evidence audit and repairs

**The existing `MultihopRAG_50` was corrected in place.** There is one active benchmark, at the same path and with the same command. The audit covered all 50 selected questions and all 115 original evidence labels against the fixed 609-article corpus. Every original quotation and all six source-metadata fields matched that corpus. The problems concerned evidence selection, context, and question wording.

The repair changes **22 cases** and leaves the others intact. The active file has **116 fact labels**: Q25 gains one companion fact connecting GLP-1 medications to the risks discussed. All reference answers, question types, and article sets are retained.

For the exact edits, use [data/repairs.json](data/repairs.json). It records the original public position, complete before/after record, and reasons for each changed case. It is provenance, not a second runtime question format.

## What was repaired

| Problem | Resolution |
| --- | --- |
| Future staffing plans described as current activity; conditional expansion presented as actual expansion | Preserve the source's tense and certainty in Q05 and Q20. |
| September chair recruitment presented as concurrent with December reporting after a successor was appointed | Distinguish the two reporting periods in Q38. |
| Ambiguous comparisons of narratives or perspectives | Ask about report-specific content and objective original publication order using the same source sets. |
| Later content in a rolling article treated as present on its initial publication date | Q26 explicitly tests original publication order, not when later testimony first appeared. |
| A disputed individual's allegation attributed to a publication | Preserve Megan Gray's attribution and the disputed status in Q44. |
| A broad medical comparison could imply rarity of serious influenza outcomes without adequate support | Q25 asks about serious influenza complications and separately rare but concerning GLP-1 complications; it does not assert a shared rarity rate. |
| True quotations targeting a weaker or different condition than the question asks | Use direct source passages for the trial charges, app-store/payment fees, and formal X investigation. |
| Incomplete antecedents or extracted sentences | Add useful source context where needed; complete Q45's sentence after “No.” |

The repairs retain the same 50 case identities, reference answers, original article sets, and question-type counts. Rather than silently dropping third sources from Q35/Q49, their repaired questions explicitly cover all three reports. This preserves the declared two-, three-, and four-article coverage.

## What the audit does not claim

- A labelled quote is a retrieval target, not proof that it is the only useful passage. Other text in the same article can establish the same fact.
- Source metadata and the other facts in a question count as context. A pronoun does not automatically make a label defective.
- Some entity questions reveal the answer from one distinctive clue. Some negative comparisons can be refuted by one false clause. Recovering all labelled conditions remains a gathering target; label count is not proven reasoning depth.
- The eight null labels remain under the source-only policy. Targeted corpus and publisher searches support them; this is not an exhaustive semantic proof of absence or a claim that the real-world question has no answer.
- An exact-quote match is not an independent fact-check of the newspaper's claim. Allegations, uncertainty, and conditional language must retain their attribution.

The intentionally false clauses in Q13, Q36, Q37, and Q45 remain false, with their negative answers preserved. No agent, prompt, retrieval, or scoring behavior was changed to make a method score better.

## Comparison rule

The full public benchmark and existing runs are retained. The corrected questions are the active contents of `MultihopRAG_50`; there is no separately named benchmark to select.

Use the same question and evidence files for every strategy comparison. Rewritten questions require fresh answers; old responses must not be relabelled as answers to the revised questions. Label-only changes can be checked against saved passages, with the corrections made clear in the results. Never regenerate a historical report using the current reference file; the repair log's before records reconstruct the original references.
