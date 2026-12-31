# Architecture: detailed flows

This document expands on the overview in the [README](../README.md). It covers the chat path (synchronous, delivered over server-sent events) and the document path (asynchronous ingestion).

## 1. Chat path

```mermaid
flowchart TD
    U[Browser] -->|POST /api/chat/stream| API[Flask API]
    API --> SC{"Semantic response cache hit? (similarity ≥ 0.92)"}
    SC -->|yes| OUT[Send cached answer]
    SC -->|no| PLAN

    subgraph AG[LangGraph agent]
        PLAN["plan (LLM): simple or complex?"]
        PLAN -->|simple| RET["retrieve: retrieval cache (≥ 0.85), else hybrid search"]
        RET --> GEN["generate (LLM)"]
        PLAN -->|complex| EXE["execute: sub-questions in parallel (retrieve + LLM each)"]
        EXE --> MRG["merge (LLM)"]
        GEN --> VAL
        MRG --> VAL{"validate (LLM judge)"}
        VAL -->|FAIL, retries left| REF["refine (LLM)"]
        REF --> VAL
    end

    VAL -->|PASS or retries used| FIN["PASS: cache and send answer. Otherwise: send fallback"]
    FIN --> OUT
    RET --- OS[(OpenSearch: vectors + BM25)]
    EXE --- OS
```

- **LLM calls:** one to plan, one to write the answer (`generate`, or one per sub-question plus `merge` for complex questions), one to validate, and up to a configurable number to refine.
- **Semantic caches:** a cached result is used only when the query's embedding similarity passes a threshold (0.92 for final answers, 0.85 for retrieved chunks). Every lookup embeds the query, and those embeddings are cached in Redis.
- **Hybrid search:** dense k-NN and BM25 results are merged with reciprocal rank fusion.
- **Web search** is disabled in this release, and answers come from uploaded documents only. The code for a Tavily connection over MCP remains but is switched off, because the synchronous graph cannot call its asynchronous tools.
- **Delivery:** model tokens are not exposed. After validation, the accepted answer or a fixed fallback is sent in chunks, then `done`. See [validated answer delivery](validated-answer-delivery.md).

## 2. Document path

```mermaid
flowchart LR
    U[Browser] -->|1. upload| API[Flask API]
    API -->|file| S3[(S3)]
    API -->|job: uploaded| DB[(MySQL job table)]
    U -->|2. index| API
    API -->|job_id message, returns 202| Q[[SQS queue]]
    Q -->|long poll| W[Worker container]
    W -->|download| S3
    W -->|status: chunking| DB
    W --> X[extract text]
    X --> C[split into chunks]
    C --> P["prefix each chunk with [Source: name]"]
    P --> E["embed (OpenAI, Redis-cached) and write"]
    E --> OS[(OpenSearch)]
    W -->|status: chunked| DB
    U -.->|polls job status| API
```

- The API only stores the file and queues a message, so it returns immediately.
- The `[Source: …]` prefix makes the document's name searchable, since a chunk's own text often doesn't contain it.
- The worker is idempotent: it skips finished jobs, and a job stuck in `chunking` for over 10 minutes is retried. A failed message reappears on the queue after the visibility timeout.

## Known limits

- **Owner scoping is logical:** records, retrieval and the answer and retrieval caches are filtered by owner in application code. The Redis embedding cache is shared, and storage services are not separated per tenant. This is covered by offline tests and has not been verified on a hosted system.
- **Text only:** OCR reads printed text in scanned pages and embedded pictures. Charts drawn as vector graphics, plotted values, labels drawn as shapes and what a picture shows are not captured. Handwriting is not read reliably. The picture-size and repeat thresholds are not calibrated on real documents.
- **Sign-in:** tokens cannot be revoked before they expire, and there is no automatic refresh.
- **Scale:** the earlier deployment, now shut down, was a single small instance without autoscaling.
- **Citations:** an experimental citation mode is not part of this release, and the interface does not display supporting passages.
