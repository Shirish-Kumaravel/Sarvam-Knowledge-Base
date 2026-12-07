# Interactive CLI walkthrough

Use two terminal tabs: **a new local-file instance** and **the prepared benchmark
instance**. Open the two sample files in an editor so the audience can see where
each part of the answer comes from. Their Kaveri project data is fictional.

## 1. Ingest two local files, then combine their information

Start from the project root:

```sh
cd /Users/shirikum/Projects/Sarvam/knowledge-agent
.venv/bin/python -m agent.cli
```

At `Instance [new]:`, press **Enter** to create an empty instance.

At `ingest>`, enter these paths, one at a time:

```text
demo/pilot-policy.md
demo/site-assessment.md
/ask
```

The first file supplies the eligibility rules and budget. The second supplies
the three sites' circumstances. Each ingestion should add one document; the
instance should contain **two documents**. Wait for preparation to finish.

At `ask>`, paste:

```text
Based on Kaveri's release policy and site assessment, which site meets the participant and accessibility requirements, how much budget headroom does it have, and what still prevents its launch? Cite both files.
```

Expected conclusion:

- **Chennai:** 28 confirmed participants and a completed accessibility review.
- **INR 12,000 headroom:** INR 120,000 ceiling minus INR 108,000 estimated cost.
- **Launch blocked:** Operations safety sign-off is pending.

Point out the two citation entries: one identifies the policy file, the other
the assessment file. Each displays its file URL and character range; complete
document hashes remain in the saved JSON record. The local-file rehearsal
produced the correct conclusion and both citations.

## 2. Ask a multi-source benchmark question

In the second terminal tab, start the same CLI. Select the menu number for:

```text
20261205T132432138317Z-da669141   (609 documents)
```

This is currently **choice 3**. Match the instance ID if the menu changes.
The other 609-document instance does not have the prepared default indexes.
This instance ID belongs to the demo laptop. Instances and generated indexes
are not committed; on another machine, first create a benchmark instance using
the [benchmark instructions](../README.md#4-run-a-fresh-benchmark).

Enter `/ask` and wait for preparation. You can do this before the presentation
and leave this tab ready at `ask>`. It reuses the existing indexes.

Paste this exact benchmark question (Q40):

```text
Did Polygon report on the Bluetooth connectivity of the Microsoft Xbox controller before Engadget discussed the Bluetooth functionality improvements in the Steam Deck OLED?
```

Expected conclusion: **No.** Polygon's article was published on **17 November
2023**, after Engadget's article on **9 November 2023**.

The two source articles are:

1. Polygon — *The best controllers for PC gaming*.
2. Engadget — *Steam Deck OLED review: It's just better*.

Show the answer's inline markers, then their citation entries: publisher,
publication date, original article URL and exact passage location. Both articles
are required for the comparison. A live CLI rehearsal returned the correct
answer with both citations.

An optional second benchmark question (Q42):

```text
Which platform is favored by Keira Megan for fan engagement and authenticity, and has also been in the news on TechCrunch for altering its revenue split to focus more on ad revenue?
```

Expected answer: **Twitch**, supported by a Polygon article about Keira Megan
and a TechCrunch article about Twitch's revenue split. This backup has a
successful saved benchmark result; it was not rerun for this rehearsal.

For the four-article example used in the walkthrough, paste Q14 instead:

```text
Which company is at the center of an antitrust lawsuit, as reported by The Verge and TechCrunch, where it is accused of engaging in anticompetitive behavior within the app distribution and payment processing markets, and has also been portrayed as spending billions to maintain its default search engine status while allegedly harming news publishers' bottom lines through content and revenue siphoning?
```

Expected answer: **Google**. The saved final run cited **four distinct articles**,
tied for the highest citation count in that run. A fresh response may vary;
this example was checked against saved results, not rerun during the rehearsal.

## During the walkthrough

- The CLI starts in **ingest mode**, including for an existing instance. Enter
  `/ask` before pasting a question.
- First preparation can take longer because the local encoder and indexes must
  load. The benchmark's documents do not need re-ingestion.
- Keep the benchmark instance unchanged; use the new instance for file ingestion.
- Replies show separate **Answer**, **Citations** and **Statistics** blocks.
  Source entries include their metadata and passage locations. The printed
  `Record:` path retains the original JSON, full request and retrieved passages.
- The spinner shows **Preparing...**, **Searching...** and **Answering...** as
  those stages run. Search includes the question-planning call.
- Every question is independent. Enter `/exit` when finished.

## Rehearsal check

Both main examples were run through the actual CLI on 7 December 2026. Each
returned two distinct cited documents, and all citations passed the existing
deterministic metadata/location checker. Ask time was about **12 seconds** for
each, after preparation. Allow extra time for the first model/index load;
the two-file preparation took about **18 seconds** on this laptop.
