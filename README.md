# KnowledgePilot

**Research-Paper QA & Evaluation Platform**

KnowledgePilot is an end-to-end retrieval-augmented generation (RAG) system for question answering over scientific research papers.

The platform combines asynchronous document ingestion, OCR-assisted text extraction, hybrid BM25 and dense retrieval, LangGraph-based orchestration, answer validation, and an authenticated React interface.

Evaluated using a corpus of 1,000 arXiv papers and 99,631 indexed chunks, KnowledgePilot improved evidence Recall@4 from 52.6% to 61.0% through hybrid retrieval across 570 benchmark questions. Controlled ablations characterized the accuracy and cost trade-offs of hybrid retrieval, answer validation, and agentic orchestration.

KnowledgePilot is a research and engineering prototype with local execution support. It is not currently publicly hosted.

> **Model retirement, January 14, 2027.** This release answers questions with OpenAI's `gpt-4o-mini`, which OpenAI [has announced](https://developers.openai.com/api/docs/deprecations) it will shut down on that date. From then on, expect question answering to fail until the model is changed. No replacement has been tested with this code. See [model lifecycle](docs/setup.md#model-lifecycle).

## What it does

- Ingests PDF, DOCX, TXT, Markdown and HTML files, with indexing done by a separate worker through a queue.
- Uses Amazon Textract to read text in scanned pages and in pictures on text pages. It does not interpret figures or charts.
- Answers questions with a LangGraph pipeline: a rule gate, an optional planner, hybrid search, an answer step, and a validator with up to two rewrites.
- Shows progress while working. The answer is sent over server-sent events only after validation; if it does not pass, a fixed fallback message is sent. Model tokens are not streamed live.
- Signs users in with Amazon Cognito (PKCE). Records, retrieval, and the answer and retrieval caches are filtered by owner in application code. The embedding cache is shared, and storage services are not separated per tenant. This is covered by offline tests and has not been verified on a hosted system.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
      F[Upload] --> S3[(S3)] --> Q[[SQS]] --> W[Worker: text extraction and OCR]
      W --> C["Chunk 1000/200 and embed"] --> OS[(OpenSearch)]
    end
    subgraph Serving
      UI[React + TypeScript] --> API[Flask] --> G{Rule gate}
      G -->|routed| P[Planner] --> H1[Search and sub-answer per sub-question] --> M[Merge]
      G -->|not routed| H2["BM25 + vector, rank fusion, top 4"] --> A[Answer]
      M --> V[Validator]
      A --> V --> UI
    end
    H1 --> OS
    H2 --> OS
```

More detail and known limits: [docs/architecture.md](docs/architecture.md).

## Evaluation results

Settings and limits are in [docs/evaluation-numbers.md](docs/evaluation-numbers.md). Answers are graded by a strict AI judge. These are not field results.

| Question | Result | Setting |
|---|---|---|
| Does hybrid beat vector-only retrieval? | Evidence Recall@4 52.6% to 61.0%, **+8.4 points** (95% CI +5.5 to +11.4) | 570 benchmark questions from a held-out set that an earlier test had used; retrieval only |
| Does each component improve answers? | Correct: vector-only 71.6%, plus hybrid 72.4%, plus validator 73.2%, app defaults 70.8%. Defaults minus vector-only **-0.8** (-6.0 to +4.5): not detectable. Cost per answer rose from $0.00025 to $0.00060 | 250 held-out benchmark questions, one preregistered run |
| Adopt the MinerU extractor? | **No**: neither deciding measure reached the 5-point gain set in advance | Held-out test, with a reranker the app does not use by default |
| Does the judge agree with a person? | 27 of 30 in a human spot-check | One rater, small sample; not a comprehensive validation of the judge |

## What I learned

- Hybrid retrieval helped retrieval, but judged answers barely moved (+0.8 points for hybrid alone, not detectable). The full pipeline cost about 2.4 times as much per answer as vector-only search without a detectable gain.
- The planner ran on only 24 of those 250 questions, so that test says little about it. On 100 development questions, consulting it on every question scored 67 and 68 correct against 83 and 80 for one search (two runs), at about three times the cost of the app default.
- Image-labelled questions scored lower than text questions (52.2% to 59.7% against 77.9% to 81.8% across the four arms; post hoc). This fits text-only extraction but does not prove it.

## Engineering decisions

| Decision | Why | Trade-off |
|---|---|---|
| Asynchronous indexing through SQS | Embedding can take minutes | Status is eventually consistent, so the UI polls |
| Hybrid search | Dense search alone missed exact names | Two searches per query |
| Send answers only after validation | A rejected draft is never shown or cached | A longer wait before the answer appears |
| Semantic caches for answers and retrieved chunks | Repeated questions can skip work | A similar but different question can hit the cache |
| Planner behind a rule gate | Consulting it on every question scored lower and cost more | The gate misses some multi-part questions |

## Run locally

You need an OpenAI API key, OpenSearch, MySQL, Redis, an S3 bucket and an SQS queue, plus a Cognito user pool and public app client. All are required. For local development, OpenSearch, MySQL and Redis can run in Docker and a local emulator can stand in for S3 and SQS. Start those first, using the commands in [docs/setup.md](docs/setup.md#local-services).

```bash
cd backend
cp .env.example .env          # fill in keys and URLs
pip install -r requirements.txt
python scripts/setup_local_aws.py   # local emulator only: creates the bucket and queues
python scripts/init_db.py     # create the database and job table
python run.py                 # API on 127.0.0.1:5050
python worker.py              # second terminal
```

```bash
cd frontend                   # third terminal
cp .env.example .env.local
npm install
npm run dev
```

Installation, the offline tests and local startup were checked from a clean copy on macOS (ARM64) with Python 3.12.

One local functional smoke test used real Amazon Cognito authentication and OpenAI APIs. A synthetic Markdown document was uploaded, asynchronously indexed, and queried successfully. Both a factual question and a question about information explicitly unavailable in the document were handled as expected. It covered one document and two questions, with OCR and web search off and S3 and SQS emulated locally. It did not test other file formats or isolation between users, and supports no conclusion about accuracy, reliability or production readiness. Details are in the [software test record](docs/evaluation-numbers.md#software-test-record).

## Tests

```bash
cd backend
SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest discover -s tests -v
cd ../frontend && npm run test:auth
```

Backend tests use fakes for external services. Recorded results and their scope are in [docs/evaluation-numbers.md](docs/evaluation-numbers.md#software-test-record).

## Limitations

- No external web search: answers draw on uploaded documents only. The web-search code is switched off in this release.
- Benchmark and constructed questions only; no real users or field testing.
- Figures and plotted values are mostly not read.
- The rule gate caught 23 of 40 model-written multi-part questions, and the planner asks for up to 5 sub-questions while only 4 run.
- The experiments cannot be reproduced from this repository alone: scripts and run outputs are kept privately.

## License

Code is under the [MIT License](LICENSE). Benchmark data is not included or redistributed.

## Author

Sam Jiang · [GitHub](https://github.com/sammmj596) · [LinkedIn](https://www.linkedin.com/in/sam-jiang-b7b079287)
