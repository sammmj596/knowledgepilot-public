# Local setup

This guide covers running KnowledgePilot on your own machine. The main [README](../README.md) has the short version.

## Prerequisites

- Python 3.12 and Node.js (for the frontend).
- An OpenAI API key.
- OpenSearch, a MySQL database, a Redis server, an S3 bucket, and an SQS queue. All are required. For local development, see [Local services](#local-services).
- A Cognito user pool and app client. There is no offline sign-in bypass; see [Sign-in](#sign-in-cognito).
- For the OCR fallback: AWS credentials with `textract:DetectDocumentText`.

## Model lifecycle

OpenAI [has announced](https://developers.openai.com/api/docs/deprecations) that `gpt-4o-mini` and its snapshot `gpt-4o-mini-2024-07-18` shut down on **January 14, 2027**. This release uses `gpt-4o-mini` for every language-model step: planning, answering, merging, validation and rewriting. The name is fixed in `backend/app/graph.py`; there is no setting for it.

From that date, expect question answering to fail until the code is changed. OpenAI lists `gpt-6-luna` as the recommended replacement, but it has not been tested with this code, and results recorded with `gpt-4o-mini` do not carry over to another model. The embedding model, `text-embedding-3-small`, is not listed in that notice.

## Environment variables

Copy `backend/.env.example` to `backend/.env` and fill in the values. The variables below were checked against the code.

| Variable | Purpose | Required |
|---|---|---|
| `OPENAI_API_KEY` | Embeddings and the LLM | Yes |
| `COGNITO_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_CLIENT_ID` | Sign-in and token verification. Without valid values the app still starts, but protected routes stay closed: a request without a token gets 401, a request with a token gets 503, and only `/api/health` is public. | Yes (authenticated app) |
| `OPENSEARCH_URL`, `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD` | Vector search, BM25, and caches | Yes |
| `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` | Job tracking. `MYSQL_PASSWORD` has no built-in default; set it in `.env`. | Yes |
| `S3_BUCKET`, `S3_REGION` | Uploaded files. `S3_BUCKET` has no default; `S3_REGION` defaults to `us-east-1`. | `S3_BUCKET` yes |
| `SQS_QUEUE_URL`, `SQS_REGION` | Ingestion queue | Yes |
| `SQS_DLQ_URL` | Dead-letter queue, for the sweep script | For the sweep script |
| `INGEST_MAX_RECEIVES` | Attempts before a job is marked failed (default 5) | No |
| `REDIS_URL` | Embedding cache. A reachable Redis server is required; the URL defaults to `redis://localhost:6379`. | Server yes, variable no |
| `OCR_ENABLED`, `OCR_REGION`, `OCR_MAX_PAGES`, `MIN_PICTURE_PIXELS` | OCR fallback | No (defaults in `config.py`) |
| `RAG_RETRIEVAL_K`, `RAG_MAX_RETRIES`, `RAG_SUB_QUESTION_WORKERS`, `RAG_MAX_SUB_QUESTIONS`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | Pipeline tuning | No |
| `TAVILY_API_KEY`, `MCP_ENABLED_TOOLS` | Not used: external web search is disabled in this release | No |

Notes:
- Installation, the offline tests and local startup were checked from a clean copy on macOS (ARM64) with Python 3.12. One local functional smoke test used real Amazon Cognito authentication and OpenAI APIs. A synthetic Markdown document was uploaded, asynchronously indexed, and queried successfully. Both a factual question and a question about information explicitly unavailable in the document were handled as expected. It covered one document and two questions, with OCR and web search off and S3 and SQS emulated locally. It did not test other file formats or isolation between users, and supports no conclusion about accuracy, reliability or production readiness. See the [software test record](evaluation-numbers.md#software-test-record).
- `CHROMA_COLLECTION` is read as the OpenSearch index name (`production_rag_docs` by default). The name is a leftover from the Chroma version.
- AWS access uses the default credential chain. On EC2 that's the instance role. To use real AWS from your machine, configure an AWS profile. The local emulator below needs no AWS account.

## Local services

Run these from the `backend` directory, with Docker running and the Python dependencies installed in your environment (`pip install -r requirements.txt`). First copy `.env.example` to `.env`.

1. Start OpenSearch (`127.0.0.1:9200`) and the Moto S3/SQS emulator (`127.0.0.1:5001`):

   ```bash
   docker compose -f docker-compose.local.yml up -d
   ```

   The OpenSearch security plugin is disabled, so keep this container for local development only.

2. Start MySQL and Redis. The Compose file does not include them. Port 13306 matches the default `MYSQL_PORT`; choose your own password.

   ```bash
   docker run -d --name knowledgepilot-mysql -p 127.0.0.1:13306:3306 -e MYSQL_ROOT_PASSWORD='<local-password>' mysql:latest
   docker run -d --name knowledgepilot-redis -p 127.0.0.1:6379:6379 redis:7-alpine
   ```

3. In `backend/.env`, set:

   ```dotenv
   OPENSEARCH_URL=http://127.0.0.1:9200
   OPENSEARCH_USER=
   OPENSEARCH_PASSWORD=
   MYSQL_PASSWORD=<local-password>
   OCR_ENABLED=0
   ```

   The emulator does not provide Textract, so leave OCR off. With OCR off, scanned pages and text in pictures are not read.

4. Create the emulated bucket and queues:

   ```bash
   python scripts/setup_local_aws.py
   ```

   The script talks only to `127.0.0.1:5001` with placeholder credentials. It writes the local endpoints, bucket, queue URLs and placeholder AWS credentials into `backend/.env`, replacing any values already there. The emulator keeps data in memory, so run the script again after recreating its container.

5. Create the database on the empty MySQL server. The schema creates a database named `rag`, so keep `MYSQL_DATABASE=rag`.

   ```bash
   python scripts/init_db.py
   ```

`OPENAI_API_KEY` must be a real key to index documents or answer questions, and those calls are billed.

## Sign-in (Cognito)

The app uses an Amazon Cognito user pool and a public app client. Create both in the Cognito console (`us-west-1`), then:

- Put the region, user pool ID, and app client ID in `backend/.env` (the `COGNITO_*` variables above).
- Copy `frontend/.env.example` to `frontend/.env.local` and set `VITE_COGNITO_DOMAIN` (the hosted UI domain) and `VITE_COGNITO_CLIENT_ID` (the same app client ID).
- On the app client, use a public single-page app client with no client secret. Enable the authorization code grant, PKCE (S256), and the `openid` scope. Turn off the implicit grant. A 15-minute access-token lifetime is a reasonable starting point.
- Add these exact callback and sign-out URLs. They must match Cognito exactly:
  - `https://example.com/`
  - `http://localhost:5173/` (development only)

The full steps and the verification checklist are in [docs/auth-rollout.md](auth-rollout.md).

## Run the backend, worker, and frontend

```bash
cd backend
pip install -r requirements.txt
python scripts/init_db.py     # once, on an empty database
python run.py                 # API on port 5050
python worker.py              # second terminal: ingestion worker

cd ../frontend
npm install
npm run dev                   # Vite dev server; proxies /api to port 5050
```

The Vite server proxies `/api` to `127.0.0.1:5050`, so the backend must be running.

## Tests

```bash
cd backend
SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest discover -s tests -v
```
