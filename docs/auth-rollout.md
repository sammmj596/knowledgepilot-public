# Cognito and private workspaces

This guide covers Cognito sign-in and per-owner scoping of documents, retrieval
and caches. It has not been deployed.

## Cognito setup

Use your own values: user pool `us-west-1_REPLACE`, public SPA app client
`REPLACE`, and domain `https://REPLACE.auth.us-west-1.amazoncognito.com`.

Create a user pool in us-west-1, using email sign-in and Cognito-managed passwords.
Start with invitation-only accounts and create two separate test users. Enable
email verification and use Cognito's managed login domain.

Create a **Single-page application / public app client with no client secret**.
Enable authorization code grant, PKCE S256, and the `openid` scope. Disable the
implicit grant. Use a short access-token lifetime (15 minutes is a reasonable
starting point). Configure these exact callback and sign-out URLs:

- `https://example.com/`
- `http://localhost:5173/` (development only)

The backend uses the access token, not the ID token. Verification checks RS256,
Cognito's JWKS signature, expiry, issuer, token_use=access, client_id, and subject.
The issuer comes from operator configuration, never the token's URL claims.
Keys are cached and refreshed by PyJWT. Missing configuration denies API access;
there is no authentication-disable flag.

Set backend environment variables (all are identifiers, not secrets):

```dotenv
COGNITO_REGION=us-west-1
COGNITO_USER_POOL_ID=us-west-1_REPLACE
COGNITO_CLIENT_ID=REPLACE
```

Set frontend build variables in `.env.local`:

```dotenv
VITE_COGNITO_DOMAIN=https://REPLACE.auth.us-west-1.amazoncognito.com
VITE_COGNITO_CLIENT_ID=REPLACE
```

Backend and frontend client IDs must match. Never place a client secret in Vite
variables. Callback URLs use the current browser origin plus `/` and must match
Cognito exactly. Both production and development API requests are same-origin
(the Vite proxy is used locally); wildcard Flask CORS was removed.

## Privacy boundaries

- Every `/api` route requires a verified bearer token except `/api/health`.
- MySQL owner_id is authoritative. Clients cannot choose it through upload fields,
  query parameters, filenames, or job IDs.
- Job listing and lookup include the owner in SQL. Missing and foreign jobs both
  produce 404. Only an owned job can be queued or downloaded.
- SQS still contains only job_id. The trusted worker loads ownership from MySQL,
  overwrites any conflicting metadata owner, and refuses unowned jobs before S3
  access or embedding calls.
- S3 keys remain `<job_id>/<filename>`. A new authenticated file route retrieves
  only the pointer from an owned job and sends an attachment with no-store.
  Before deployment, verify S3 Block Public Access, private object ACLs/bucket
  policy, and that Nginx serves no local uploaded-file directory. Object key
  secrecy alone is not an access control.
- LangGraph state explicitly carries owner_id into retrieval, including parallel
  sub-questions; there is no shared current-user global or thread-local identity.
- Vector and BM25 searches filter on `metadata.owner_id.keyword` before ranking.
  Both semantic caches apply the same owner filter and tag writes with owner_id;
  retrieval-cache chunks also have their owner checked. Owner-scoped invalidation
  runs after successful document writes. Unowned legacy entries are never hits.
- API responses use Cache-Control: no-store.

The frontend uses random OAuth state and PKCE, expires incomplete logins after
10 minutes, removes callback codes from browser history, and avoids duplicate
exchanges under React StrictMode. Access tokens live in per-tab sessionStorage;
refresh/ID tokens are not persisted. A 401 or expiry signs the UI out and unmounts
chat and upload state. No automatic refresh is implemented yet. Protect against
XSS: scripts on this origin can read sessionStorage. Logout clears the browser
session and Cognito's hosted session; offline JWT validation still accepts an
already-issued access token until expiry. Immediate server-side revocation is
not implemented.

## Migration and legacy documents

Do **not** deploy only the login UI and call the existing public API private.
Use a maintenance window to stop old workers and replace the API and frontend
as one rollout after the following preparations:

1. Back up the database and verify recovery settings.
2. Apply migration 004 (`backend/sql/migrations/004_add_owner_id.sql`) once.
   Migration 003 must already be applied. Legacy owner_id values stay NULL;
   existing records are deliberately inaccessible to all users.
3. Inspect mappings for all three OpenSearch indices.
   `metadata.owner_id` must be a text field with an exact `.keyword` multifield,
   with values indexed without truncation. This matches the existing dynamic
   mapping convention; do not silently substitute an analyzed match query.
   If mappings differ, migrate them or use a new correctly mapped index first.
4. Have the owner review explicit job IDs and assign each to the intended
   Cognito **sub** (not an email or client ID). There is no first-login claim-all
   feature. Use an administrative transaction conditioned on owner_id IS NULL.
5. Backfill matching OpenSearch chunks by those job IDs with the same owner_id,
   or re-ingest assigned jobs. Updating the SQL row alone does not make existing
   chunks searchable. Verify no chunks are reassigned across owners. S3 keys do
   not need renaming. Do not copy legacy cache contents into owned namespaces.
6. Old queue messages for unowned jobs will be refused and may ultimately be
   marked failed; reconcile those before restarting workers.
7. Install backend requirements including PyJWT[crypto], rebuild the image, and
   build the frontend with the real public client settings. Keep files and images
   backed up; a rollback to the old public API reopens access and must not be
   treated as a safe privacy rollback. Keep the service in maintenance instead.
8. Run the two-user checklist below before inviting users.

No production owner migration, legacy owner backfill, or live deployment of
sign-in has been performed.

## Verification

The dated records below come from an earlier version of the code. They have not
been repeated on the current version.

### Manual local verification — November 6, 2026

Both test users can sign in, and real Cognito access tokens return HTTP 200 from
Flask's `/api/me` with distinct owner IDs. Each user sees only their own local
MySQL test record in Documents.

| Browser identity | Request | Result |
| --- | --- | --- |
| B | GET A's job `/file` | 404 |
| B | POST A's job `/vectorize` | 404 |
| A | GET B's job `/file` | 404 |
| A | POST B's job `/vectorize` | 404 |
| Signed out, no bearer token | GET `/api/me` | 401 |
| Signed out, no bearer token | GET `/api/ingest/jobs` | 401 |
| Signed out, no bearer token | GET A's job `/file` | 401 |
| Signed out, no bearer token | POST A's job `/vectorize` | 401 |

Fixture job IDs: A is `aaaaaaaa-1111-4000-8000-000000000001`; B is
`bbbbbbbb-2222-4000-8000-000000000002`. The signed-out requests were made without
an Authorization header and with `credentials: "omit"`.

These results verify local API authentication and SQL ownership checks. They do
not prove successful owner downloads from S3 or isolation of actual uploads,
OpenSearch indexing, retrieval, and either cache tier. Those end-to-end checks
remain pending before production release.

Offline validation: 64 backend tests, 8 frontend auth tests, and the frontend
TypeScript/Vite production build pass.

### Local OpenSearch integration verification — November 6, 2026

OpenSearch 3.7.0 runs through `backend/docker-compose.local.yml`, with a
persistent data volume, 512 MiB Java heap, and a 1.5 GiB container memory limit.
Security is disabled only for this development container; its port binds to
`127.0.0.1:9200`. AWS endpoints continue to use HTTPS. The three application
OpenSearch clients now choose SSL according to the configured URL scheme.

The ignored local backend `.env` uses:

```dotenv
OPENSEARCH_URL=http://127.0.0.1:9200
OPENSEARCH_USER=
OPENSEARCH_PASSWORD=
```

From the `backend` directory:

```bash
docker compose -f docker-compose.local.yml up -d
python scripts/check_local_opensearch.py
# Stop when finished; the data volume is retained.
docker compose -f docker-compose.local.yml stop
```

The integration script passed against the real container and OpenAI embeddings:

- Text ingestion and hybrid vector/BM25 retrieval returned only each test owner's chunks.
- Both semantic response and retrieval caches rejected the other owner's results
  for the same question.
- Clearing A's caches preserved B's cached results.

It creates unique synthetic owners and removes their indexed test data afterward.
It refuses non-local OpenSearch hosts and does not call S3 or SQS. Embeddings
require a valid OpenAI API key and may incur API usage charges. The 64 offline
backend tests also passed after the SSL configuration change.

### Local processing flow verification — November 6, 2026

The same Compose file also starts Moto on `127.0.0.1:5001` to emulate S3 and
SQS. From the `backend` directory, prepare the local resources:

```bash
docker compose -f docker-compose.local.yml up -d
python scripts/setup_local_aws.py
```

The setup script configures the ignored backend `.env` with local S3/SQS
endpoints and dummy AWS credentials. Restart Flask after setup and run the worker
in a separate terminal:

```bash
python worker.py
```

With MySQL, Redis, OpenSearch and the worker running, run:

```bash
python scripts/check_local_flow.py
```

This integration test passed with real MySQL, Redis, OpenSearch, OpenAI
embeddings and generated answers, plus emulated S3/SQS:

- Two distinct owners uploaded text files, downloaded identical bytes, and
  queued ingestion; the separate worker completed both jobs with indexed chunks.
- Each owner's job list contained only their own file. Cross-owner download and
  indexing requests returned 404 in both directions.
- Requests without a token returned 401 for identity, job listing, download,
  indexing, chat and streaming chat routes.
- Both owners asked the same question and received their own private launch
  code, with the other owner's code absent. Repeated requests hit the response
  cache and preserved isolation.
- After clearing each owner's caches, both generated streaming responses
  completed with token events and only the correct owner's code.
- The script removed its synthetic SQL rows, stored files, chunks and caches.

Identity is injected only into this script's Flask test client. The running
Flask server continues to verify Cognito tokens normally; earlier manual browser
checks cover Cognito login separately. This test does not verify the entire
browser flow, complex queries, or production AWS integration. OpenAI calls incur
normal API usage. Moto storage is ephemeral: recreating its container loses
local files and queues, while MySQL and OpenSearch data may remain.

### Browser flow verification — November 6, 2026

The user reported completing the full manual browser procedure successfully at
`http://localhost:5173/` with Cognito test accounts A and B:

- Sign in, upload each account's test file, index it, and wait for completion.
- Ask for the launch code and location and receive the values from that
  account's document; repeat the question.
- Sign out and switch accounts. Each account sees only its own document, and
  account B cannot retrieve account A's private answer before uploading its own
  document.
- Switch back to account A and confirm its document and answer remain separate.

These are user-reported browser results, supplementing the automated local
integration checks above. Repeating an answer in the browser alone does not
establish a cache hit; the automated checks verify that separately. Production
AWS integration and complex, multi-question retrieval remain to be validated.

Administrative inspection and dataset tools now require an explicit `--owner-id`:
`python scripts/inspect_chroma.py --owner-id YOUR_COGNITO_SUB` and
`python -m app.golden_dataset_builder --owner-id YOUR_COGNITO_SUB`.
Keep each owner's evaluation examples in a separate working directory.

From backend, with dependencies installed:

```bash
SQS_QUEUE_URL=x OPENAI_API_KEY=x AWS_ACCESS_KEY_ID=offline AWS_SECRET_ACCESS_KEY=offline AWS_EC2_METADATA_DISABLED=true python -m unittest discover -s tests -v
```

These tests use local RSA keys, fake APIs/services, and SQLite for compatible
SQL statements. They exercise owner filters but do not prove real MySQL migration
compatibility or OpenSearch mappings/FAISS behavior. No AWS credentials are needed.

From frontend:

```bash
npm run test:auth
npm run build
```

Before production release, sign in as users A and B in separate browser profiles.
Upload and index distinctive documents for each; ask the same question to exercise
both cache tiers. Each user's answers must cite only their document. B must not see
A's jobs and must receive 404 when queuing/downloading A's known job ID. Verify
streaming and complex queries too. Verify legacy unowned documents stay hidden,
expired/wrong-pool/wrong-client tokens fail, and logout removes displayed content.
