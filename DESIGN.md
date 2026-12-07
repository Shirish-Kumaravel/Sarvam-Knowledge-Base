# Design: a knowledge base as a context layer

## 1. Defining the scope

### What problem are we solving?

The assignment asks for a knowledge base that assembles information across sources into context for grounded answers with precise citations. The collection may be too large to include in every model request.

We therefore defined the central task as:

> Given source documents and a question, assemble the evidence needed to answer, together with its sources and exact locations.

```text
Source documents + Question
             ↓
    Context-building system
             ↓
Required evidence + Sources + Locations
```

**Relevant text is not necessarily sufficient evidence.** A question comparing two reports needs the relevant information from both; several passages about the right topic may still leave one side missing.

We pass that context to an answering model to produce the required answer and citations. Our research variable is **how we build the context**. Keeping the answering model and prompt fixed helps isolate retrieval improvements; direct evidence measurements distinguish missing context from answerer mistakes.

### One context-building phase per question

We chose an **open-loop workflow**:

```text
Question → Build context → Answering model → Answer with citations
```

A closed-loop agent could inspect results and repeatedly search, also testing the model's investigation and stopping decisions. We focused on the evidence assembled for the given input.

**One phase can contain planning, several searches, ranking and selection.** The boundary is that no model reviews partial search results and requests follow-up searches. Each question is independent; conversation history is excluded. The trade-off is no answer-guided recovery when evidence is missing.

### Text-first scope and practical constraints

We support document records and UTF-8 `.txt`, `.md` and `.jsonl` files. Starting with text let us investigate evidence gathering and provenance in depth without mixing retrieval errors with OCR, transcription or layout extraction failures.

- **Compute:** one laptop; local encoders and representations must fit its resources.
- **Spending:** minimal API use, with no paid embedding service.
- **Iteration:** preparation and evaluation must be practical to repeat.

These constraints favoured **MultiHop-RAG's complete 609-article corpus**, with 50 selected questions for development. Its source-specific fact labels let us evaluate context directly. Selection, label corrections, comparisons and measured results are in [EVAL.md](EVAL.md).

## 2. Architecture and code structure

### Components and their boundaries

There are three main components:

| Component | Responsibility |
| --- | --- |
| **Agent** | Manage document collections, ingest sources, prepare/search representations and answer questions. |
| **Benchmarking engine** | Supply documents and questions, collect agent results, then score and report. Reference answers and evidence labels stay here. |
| **LLM provider** | Expose `call_llm()` for planning, answering and judging. Read model/API settings from its ignored `.env`; keep credentials out of agent logic. |

The interactive CLI and benchmark runner both use the **same agent Python API**. There is no HTTP service. Local retrieval encoders are separate from the generation API provider.

```mermaid
flowchart TB
    subgraph ENTRY["Entry points"]
        CLI["Interactive CLI"]
        BENCH["Benchmark runner + scorer"]
    end
    CLI <-->|"Calls / results"| API["Agent API + selected instance handle"]
    BENCH <-->|"Calls / results"| API
    API <-->|"Create / list / open"| INST["Instance management"]
    API -->|"Ingest"| ING["Ingestion workflow"]
    API <-->|"Ask / response"| ANS["Answering workflow"]
    ING --> DB[("SQLite source records")]
    ANS <-->|"Question / passages"| RET["Selected retrieval method"]
    RET -->|"Read originals"| DB
    RET <-->|"Build / search"| IDX[("Search representations")]
    ANS <-->|"Answering"| LLM["Shared LLM provider"]
    RET <-->|"Question planning"| LLM
    BENCH -.->|"Correctness judging"| LLM
```

### Code map

The folder structure follows those responsibilities. Each retrieval experiment has its own folder; only the final method and its reusable hybrid are named below.

```text
agent/
├── api.py                         Public API; dispatch work and record results
├── cli.py                         Select an instance; /ingest and /ask modes
├── instances/
│   ├── manager.py                 Create, list and reopen instance directories
│   ├── storage.py                 Source database, identities and batches
│   └── records.py                 Shared event and query logging
├── ingestion/
│   ├── readers.py                 Read files; validate body + metadata
│   └── workflow.py                Commit one source-ingestion batch
├── answering/
│   ├── workflow.py                Prepare → retrieve → build request → answer
│   ├── context.py / prompts.py    Package evidence and answering instructions
│   └── retrieval/
│       ├── passages.py            Common source-passage/location contract
│       ├── planned_hybrid/        Final planner, searches and passage allocation
│       ├── hybrid_bm25_mlateon/    Reusable fusion of word and token matching
│       └── <other methods>/       Preserved baselines and experiments
└── tests/                         Agent, CLI and retrieval tests
llm_provider/                      Shared call_llm(), adapters, config and tests
benchmarking-engine/
├── MultiHopRAG/                   Full benchmark, including data and tests
└── MultihopRAG_50/
    ├── data/                      Corpus, questions and documented label repairs
    ├── dataset.py / run.py         Load data; orchestrate agent calls
    ├── scoring.py / judge.py       Metrics and correctness judging
    ├── provenance.py / report.py   Verify evidence; write readable reports
    ├── citation_audit.py           Audit saved citations offline
    ├── reproduce.py               Recalculate saved results offline
    └── reproducibility/ / tests/   Frozen evidence bundle and tests
data/                              Runtime instances, models and benchmark runs
```

Benchmark definitions and datasets travel with the code. Instance state and generated run outputs live under `data/`, separately from benchmark definitions.

### Public APIs

The [agent API](agent/api.py) returns a `KnowledgeAgent` handle for the selected instance. Its operations are:

| API | Action and returned result |
| --- | --- |
| `create_instance()` | Create an empty collection; return its handle. |
| `list_instances()` | Return saved instance IDs, locations and source summaries. |
| `open_instance(instance_id)` | Validate and reopen a collection; return its handle. |
| `instance.ingest(records)` | Store a batch; return its identity, document IDs and added/reused counts. |
| `instance.ingest_file(path)` | Read a supported file, then return the same ingestion result. |
| `instance.prepare_search()` | Build/reuse representations; return preparation settings, counts and timing. |
| `instance.ask(question)` | Return raw model text, context/messages, diagnostics, statistics and log location. |
| `instance.matches_corpus(records)` | Return whether the instance contains exactly the supplied document identities. |
| `instance.close()` | Close this handle; return nothing and retain saved data. |

The **benchmark API**, `run_benchmark(instance_id=None)`, is separate. It creates and ingests a new instance, or verifies and reuses an existing one without ingestion. It prepares search, collects answers, then scores and writes the report under `data/benchmark_runs/<benchmark>-<run-id>/`. See the [runner API and CLI](benchmarking-engine/MultihopRAG_50/README.md).

## 3. Instances and management

An **instance is one persistent document library**, not a conversation. One instance might hold the benchmark articles; another might hold personal notes. Their sources, representations and logs are isolated.

```text
data/instances/<instance-id>/
├── instance.json     Identity and creation time
├── source.sqlite3    Original documents and ingestion batches
├── retrieval/        Method-specific prepared representations
└── logs/             Events and individual query records
```

**Lifecycle:** create a new instance or select one from `list_instances()` → obtain its handle → ingest or ask through that handle → close and reopen later. Creation/opening does not load models or require API credentials. The `retrieval/` artifacts are created during preparation.

The benchmark uses `matches_corpus()` before reuse. This compares document content/metadata identities, ignoring internal IDs, input order and ingestion history. A mismatch stops the run before model calls.

Code: [manager.py](agent/instances/manager.py) owns lifecycle, [storage.py](agent/instances/storage.py) owns source persistence, and [records.py](agent/instances/records.py) owns shared logging. Logs never become evidence for subsequent questions.

## 4. Ingestion flow

**Input:** document records containing a text `body` and optional JSON-object `metadata`, such as title, publisher, date and URL. UTF-8 text/Markdown files become one record with a file URL; each JSONL line is one record.

```text
ingest_file(path) → ingestion/readers.py: read file
                                      ↓
ingest(records) → ingestion/workflow.py: validate complete batch
                                      ↓
                 instances/storage.py: hash, reuse/add, commit batch
                                      ↓
                 instances/records.py: log event → return batch result
```

### Source model and identity

```text
documents: docid | body | metadata | document_sha256
batches:   batch_id | ingested_at | document_ids (JSON list)
```

Every successful ingestion creates a **batch ID and timestamp**, even for one document. The instance assigns internal document IDs; supplier IDs are discarded. **SHA-256 over exact body plus consistently serialised metadata** determines identity; metadata key order does not matter.

- **New identity:** add a document and include its ID in the batch.
- **Identical body and metadata:** reuse the document ID and link it to the new batch.
- **Changed body or metadata:** add a new document; retain the old one.

The complete batch commits atomically. Batch membership lists each resulting document once; a document can belong to many batches. There is no automatic latest-version policy.

**Output:** batch details, document identities, added/reused counts and collection summary. Ingestion ends at source storage: it makes no model calls and builds no search index. SQLite provides transactions without a database service; separate source storage lets representations change without re-ingestion. [Ingestion code](agent/ingestion/workflow.py).

## 5. Answering flow

**Input:** `instance.ask(question)`. Each question starts with fresh context, using only that instance's documents.

```mermaid
flowchart TD
    Q["ask(question)"] --> P["Prepare or reuse search representations"]
    P --> R["Selected retrieval method<br/>Plan → search → select evidence"]
    R --> C["Package question + located passages"]
    C --> L["One answering LLM call"]
    L --> LOG["Save query, context, reply and statistics"]
    LOG --> OUT["Return result through agent API"]
```

### 5.1 Prepare representations

In the CLI, switching **`/ingest` → `/ask`** runs `prepare_search()` with a **Preparing…** spinner; failure leaves ingest mode active. Benchmarks prepare explicitly, and direct `ask()` checks freshness too. Compatible sources, settings and encoder identity allow reuse.

The final method prepares **128-word body passages with 32-word overlap**, an FTS5 BM25 index and local mLateOn token vectors. It searches those vectors directly, without a vector database. This is practical for 609 articles; larger-scale behaviour is untested. Preparation is recorded separately from retrieval latency.

### 5.2 Retrieve: the final question-planned hybrid

1. **Plan once:** an LLM receives the question and stored publisher names, not documents or benchmark labels. It proposes up to six evidence requirements with exact question spans and optional explicit publisher associations. Failed or invalid/incomplete plans fall back to whole-question search without retry.
2. **Search each requirement and the original question:** each search retrieves up to **100 BM25 and 100 mLateOn candidates**. BM25 matches words; mLateOn matches query tokens against passage tokens. Weighted reciprocal-rank fusion combines their ranks with **2:1 BM25:mLateOn weights and constant 10**. Publisher restrictions apply before candidate limits; date interpretation stays with the answerer.
3. **Allocate sixteen slots:** take the best eligible passage from the original-question list, then each requirement list, repeatedly. Skip duplicate article/range pairs and enforce **six passages per article**. Sixteen is the shared total. This preserves the original search route, not all passages it would select alone.

**Why:** a single ranking can over-focus on one clause. Comparing Publisher A's and B's figures creates separate source-bound searches, giving both accounts a route into context. There are no handwritten question-splitting rules. Structural plan checks do not guarantee correct interpretation. [Final method](agent/answering/retrieval/planned_hybrid/__init__.py).

### 5.3 Build context, answer and return

Selected passages use the shared [passage contract](agent/answering/retrieval/passages.py):

```text
text: exact original body slice
metadata:
  source: original document metadata
  location: document_sha256, start_char, end_char
```

Offsets are zero-based Unicode positions, start inclusive and end exclusive. Internal IDs stay out of model context; metadata and locations are citation targets. Hashes identify source versions, not truth.

The [answering workflow](agent/answering/workflow.py) calls [context.py](agent/answering/context.py) and [prompts.py](agent/answering/prompts.py), then the shared provider. The answerer receives the original question and selected evidence, not the plan. Instructions require source-only answering, abstention when evidence is insufficient, and JSON `answer` plus inline-marker `citations` mapped to complete passage metadata. Different locations need distinct markers. `search` labels evidence inside the request content, not an API transport role.

**Output:** raw model text, exact context/messages, planner diagnostics, statistics and log location. Logs retain the same information. Retrieval time includes planning/search/selection; answering tokens and planner usage are recorded separately. The benchmark parses and scores after return. The final method uses **no reranker or answer-guided follow-up search**.

#### Example CLI response

The CLI presents the answer, numbered citations and statistics separately. Each citation identifies an original source and its exact passage range; the API and query log retain the raw JSON response.

<details>
<summary>View a live answer with three source citations and timings</summary>

```text
ask> Which company is at the center of an antitrust lawsuit, as reported by The Verge and TechCrunch, where it is accused of engaging in anticompetitive behavior within the app distribution and payment processing markets, and has also been portrayed as spending billions to maintain its default search engine status while allegedly harming news publishers' bottom lines through content and revenue siphoning?

Answer
------
The company is Google: The Verge describes Epic’s antitrust claims concerning Android app distribution and
in-app payment processing,[1] TechCrunch reports Google paid $26.3 billion in 2021 to be the default search
engine across platforms,[2] and TechCrunch reports that a news publisher’s lawsuit accuses Google of siphoning
publishers’ content, readers, and ad revenue.[3]

Citations
---------
[1] Epic v. Google, explained
    Author: Sean Hollister
    Category: technology
    Published at: 2023-11-05T11:00:00+00:00
    Source: The Verge
    URL: https://www.theverge.com/23944251/epic-google-antitrust-trial-explainer-monopoly
    Passage: characters 4022–4785 (end exclusive)

[2] 5 things we learned so far about the Google antitrust case
    Author: Rebecca Bellan
    Category: technology
    Published at: 2023-10-31T02:30:32+00:00
    Source: TechCrunch
    URL: https://techcrunch.com/2023/10/30/5-things-we-learned-so-far-about-the-google-antitrust-case/
    Passage: characters 642–1459 (end exclusive)

[3] News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line
    Author: Sarah Perez
    Category: technology
    Published at: 2023-12-15T17:56:02+00:00
    Source: TechCrunch
    URL:
    https://techcrunch.com/2023/12/15/news-publisher-files-class-action-antitrust-suit-against-google-citing-ais-harms-to-their-bottom-line/
    Passage: characters 0–847 (end exclusive)

Statistics
----------
Model: gpt-6-luna-2026-09-22
Answer tokens: 6749 input / 776 output
Search: 9.81s | Answering: 10.62s | Total: 20.46s
Record: /Users/shirikum/Projects/Sarvam/knowledge-agent/data/instances/20261205T132432138317Z-da669141/logs/20261207T050755242426Z-71c10ca8.json
```

Search includes question planning and retrieval. These timings describe this individual live query; aggregate benchmark results are in [EVAL.md](EVAL.md).

</details>

### 5.4 Plug in another retrieval method

A separate method folder exposes `prepare(instance_path)` and `retrieve(question, instance_path)`; `retrieve_with_details()` can additionally return diagnostics. Select those hooks and component preparation in `answering/workflow.py`. Preserve the passage contract, and ingestion, answering and scoring remain unchanged. Compatible indexes can be shared; earlier methods and saved results remain available for comparison.

## 6. Decisions and limitations

| Decision | Evidence and trade-off |
| --- | --- |
| Keep word and late-interaction matching | Their complementary retrieval reached 43/50 answers, versus 40/50 for either alone. |
| Add question planning | Reached **48/50**, versus **36/50** for untuned BM25 + Qwen; matched unplanned hybrid scored 43/50. |
| Bound passage size and count | Retained 128/32 windows and sixteen slots to balance coverage and input; working settings, not universal optima. |
| Exclude reranking from the final method | Reranking reached 45/50 with slightly higher fact coverage, but 11.720 s mean retrieval versus planning's 7.948 s. |

Planning accounts for about **7.2 s** of retrieval and adds about **1.1k input tokens** per question. A faster planner is a possible improvement; our local-model pilot did not establish one. [EVAL.md](EVAL.md) contains comparisons, unsuccessful experiments and offline reproduction.

The benchmark verifies returned text, metadata, hashes and offsets against the frozen corpus, measures source/fact coverage, checks citations and counts distinct cited articles. Answer correctness is judged separately. Citation integrity and multiple cited articles show traceability and diversity, **not complete semantic claim support**. Source-only answering is prompted, not guaranteed; source text is treated as evidence rather than instructions.

The two answer failures were **missing evidence** (Q22) and **incorrect interpretation despite complete labelled evidence** (Q13). Logs preserve the originals; outputs are not silently repaired.

## 7. Next steps: understand more of the sources before questions arrive

### Main direction: richer prepared representations

Most experiments improved passage matching, question planning and evidence selection. The main unfinished direction is **how we organise and expose the source collection itself**. Rather than doing most interpretation at query time, prepare reusable structure once and search it across many questions.

Original ingestion records would remain unchanged. The selected retrieval method's **`prepare()` stage** would build these derived views, each linked back to original evidence:

| Direction | What we would build | Why it could help |
| --- | --- | --- |
| **Structure-aware parsing** | Sections that preserve headings, paragraphs, lists and text-table relationships. | Keep a claim with its subject, date and qualifications instead of splitting them across fixed word windows. |
| **Summary hierarchies** | Section → article → topic summaries, with links to underlying passages. | Find the relevant area through a compact overview, then retrieve its original evidence. |
| **Cross-source knowledge trees** | Topic/entity/event branches grouping related accounts from different articles. | Bring complementary reports together instead of discovering every account through independent passage rankings. |
| **Entity and event graphs** | Relationships between entities/events, retaining publisher, date and supporting passage links. | Follow connections across sources while preserving conflicting or time-specific accounts. |

**Suggested sequence:** improve parsing first, test a source-linked summary hierarchy, then evaluate a tree or graph where failure analysis shows relationships are being missed. These are alternative or combinable context-building methods; they need not remain an add-on to hybrid search. Summaries and extracted relationships would guide retrieval, while final citations would resolve to original passages.

### Why this work was deferred

Richer model-assisted preparation must read substantial document text, generate representations and verify their source links. Corpus-wide API token usage conflicted with minimal spending; local generation still required processing and validation time on the laptop. We prioritised a working, measured pipeline within the experiment-turnaround constraint.

This is an unexplored direction, not an established improvement. Our model-free hierarchy did not improve accuracy; that result does not settle whether richer, source-grounded representations would help. Parsing and hierarchy construction also do not always require an LLM.
