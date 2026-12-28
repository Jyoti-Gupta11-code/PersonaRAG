# PersonaRAG

A personal knowledge assistant that answers questions from reviewed documents,
cites the supporting passages and declines unsupported or private requests.
The command-line client supports single questions and interactive sessions.
Each turn is independent. FastAPI exposes the same RAG pipeline through POST /chat.

## Architecture

1. Load Markdown, text or PDF files, clean text and split recursively with source metadata.
2. Encode chunks with MiniLM and incrementally synchronize deterministic IDs to local ChromaDB.
3. Combine dense and BM25 ranks using weighted reciprocal rank fusion. MMR and a local cross-encoder are available.
4. Screen questions and evidence, deduplicate passages and enforce a context budget.
5. Run a LangChain prompt and ChatGroq structured generation chain, then validate claims, quotes and citations with Pydantic and application checks.

## Roadmap and current status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Setup and configuration | Complete |
| 2 | Document processing | Complete |
| 3 | Embeddings and persistence | Complete |
| 4 | Retrieval and evaluation | Complete |
| 5 | Grounded generation | Implemented, live personal evaluation pending |
| 6 | FastAPI chat | Implemented |
| 7 | React and Tailwind | Local chat interface implemented |
| 8 | History and streaming | Local history, follow-ups and progress streaming |
| 9 | Evaluation, security and optimization | Offline baseline and chat limits implemented |
| 10 | Deployment | Planned |

## Known limitations

Windows Smart App Control blocked the cygrpc native module from grpcio 1.86.1 on
the development machine. An official grpcio 1.86.0 wheel was verified in the
native Windows virtual environment. No private documents, model weights, index or evaluation
datasets are distributed. Measurements below describe earlier local experiments.
Privacy and citation checks are heuristic. Review every source before enabling live generation.

## Project guide

```text
PersonaRAG/
  .gitignore              Keeps secrets, local data and dependencies out of Git
  README.md               Setup and verification guide
  backend/
    .venv/                Local Python environment (ignored)
    .env.example          Safe template for local settings
    requirements.txt      Python dependency ranges
    app/
      __init__.py         Marks app as a Python package
      main.py             FastAPI application, chat, health and readiness
      config.py           Pydantic Settings and backend-relative paths
      api/                Future route modules
      core/               Future shared application logic
      services/           Processing, indexing, retrieval and generation
      utils/              Text normalization
    scripts/
      test_groq.py        Manual connection check
    tests/
      test_setup.py       Route and configuration tests
      test_groq_check.py  Offline error handling tests
    knowledge_base/       Private source documents (ignored)
    vector_db/            Local Chroma data (ignored)
  frontend/               React chat interface, Tailwind styling and browser tests
```

Each __init__.py marks a Python package. Empty .gitkeep files let Git track
otherwise empty directories. Keep personal files inside backend/knowledge_base/
and review git status before committing.

## Stack

Python venv isolates dependencies. FastAPI runs under Uvicorn. Pydantic Settings
uses python-dotenv to read local configuration. LangChain's dedicated
langchain-groq package calls Groq. Pytest and HTTPX support offline testing.
Phase 2 uses PDF loaders and LangChain text splitters. Phase 3 uses Hugging Face Sentence
Transformers and ChromaDB. The requested [langchain-community](https://pypi.org/project/langchain-community/)
package is being retired. Its loader imports are isolated in document_loader.py.

## Windows setup

Use PowerShell with 64-bit Python 3.13 and Git. Start in the folder containing
PersonaRAG. Skip environment creation and installation if already set up.

```powershell
cd PersonaRAG\backend
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Using the environment's Python directly avoids PowerShell activation restrictions.
Run the remaining commands from backend.

## Configuration

### Run the React frontend on Windows

Use Node.js 22.12 or newer. In the ignored `backend/.env`, set
`CORS_ALLOWED_ORIGINS=["http://127.0.0.1:5173"]`. Save any other origins you
still need in the same JSON array. Start or restart FastAPI with the Windows
command below so it reads the setting.

In a second PowerShell terminal, starting at the project root, run

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Open [PersonaRAG chat](http://127.0.0.1:5173). Select an example or type a
question, then send it to see the reply and citations. By default the app calls
the local FastAPI server at port 8000. To change the address, copy
`frontend/.env.example` to `frontend/.env`, set `VITE_API_BASE_URL` and
restart Vite. Frontend environment variables are public to the browser.

Run `npm.cmd run build` for the TypeScript and production build checks.
Run `npm.cmd test` with Microsoft Edge installed to check desktop and mobile
chat interactions against mocked responses.

### Conversation history and follow-ups

Start FastAPI and the React frontend using the two PowerShell commands below
and above, respectively. Restart both services after upgrading from Phase 7.
The chat page saves one conversation in browser storage on the current device.
Reloading restores the conversation and its citations. Interrupted requests are
retryable. **New chat** starts over and **Clear history** removes the saved
conversation after confirmation. Avoid entering sensitive information on a
shared device. Recognizable credentials and privacy-refused turns are excluded
from saved history.

For example, ask “What is Sample Atlas?” and then “Which technologies did that
project use?” The UI sends up to four recent answered questions. The backend
uses a clearly named topic to resolve references and retrieves fresh evidence.
If it cannot identify one topic, it asks for clarification.

The legacy `POST /chat` request with just a question still works.
`POST /chat/stream` accepts the same JSON body with an optional `history` array
of prior user questions. It emits a server-sent `progress` event, then a single
validated `answer` event or a sanitized `error` event. Progress streams
before the complete answer and citations arrive. Cancel closes the browser
request and prevents a completed reply from being saved. Work already
running in a synchronous provider call can continue until it returns.

### Run the chat API on Windows

From the project root in PowerShell, use the existing Python 3.13 environment.
Chat startup requires a configured Groq key, a compatible existing Chroma index
and cached local models. The server loads the RAG service once per process.

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). Expand **POST /chat**, select
**Try it out**, enter a request and select **Execute**.

```json
{"question":"What language does the sample project use?"}
```

Live chat can send a screened question and reviewed passages to Groq. Use
synthetic or approved evidence for a live smoke test. The API reuses the existing
answer, status, citations, unsupported parts and warnings schema. Abstentions
and privacy refusals return HTTP 200. Invalid requests return 422, failed RAG
operations return 502, unavailable startup returns 503 and unexpected failures
return 500. GET /health checks liveness. GET /ready checks successful local
initialization without calling Groq. Readiness does not verify provider access.

Cross-origin browser requests are disabled by default. For a local React client,
set `CORS_ALLOWED_ORIGINS=["http://127.0.0.1:5173"]` in the ignored backend .env.
Keep the server bound to localhost for local development. CORS controls browser
access and the API currently has no authentication.

### Phase 9 offline evaluation and benchmarks

From the project root in PowerShell, use an existing compatible index, cached
models and private evaluation labels. The audit without live flags measures
evidence and local behavior with zero provider calls. The timing benchmark
uses a mock generator that returns a structured abstention, so its validation
timings cover that response shape.

```powershell
Set-Location backend
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:ANONYMIZED_TELEMETRY = 'False'
$env:OMP_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -B -m scripts.benchmark_retrieval --repeats 1
.\.venv\Scripts\python.exe -B -m evaluation.evaluate_answers
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase9 --repeats 3
```

Generated JSON under `backend/evaluation` is private and Git-ignored. The
retrieval benchmark evaluates hit rate, precision, recall, complete evidence,
MRR, MAP, nDCG and rejection across cutoffs and dataset splits. In the Phase 9
run, all retrieval metrics matched before and after the ID-only freshness check.

| Held set at 5 | Hit rate | Recall | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: |
| Dense similarity | 0.912 | 0.868 | 0.740 | 0.751 |
| BM25 | 0.971 | 0.917 | 0.829 | 0.833 |
| Hybrid | 0.912 | 0.873 | 0.868 | 0.851 |

The 84-case answer audit had full evidence for 50 of 60 labeled cases, including
8 of 9 held cases. It found at least some evidence for 56 of 60. There were no
audit errors or provider calls. This measures evidence coverage and local
outcomes. Live answer correctness and provider latency remain unmeasured.

The paired benchmark alternated old and new freshness checks on the same
loaded retriever over 61 queries and three repeats. The optimization requests
IDs only and still detects same-size replacements. Shared startup took
17.04 seconds in one observation. Treat it as a single sample.

| Stage | Samples per mode | Median ms, before → after | p95 ms, before → after |
| --- | ---: | ---: | ---: |
| Snapshot check | 183 | 3.362 → 1.882 | 4.859 → 2.723 |
| Retrieval | 177 | 16.762 → 14.957 | 20.879 → 19.515 |
| Mock generation | 162 | 0.010 → 0.010 | 0.018 → 0.018 |
| Validation of mock draft | 162 | 0.028 → 0.028 | 0.047 → 0.043 |
| Total local pipeline | 183 | 21.791 → 20.115 | 27.680 → 26.296 |

Both chat routes default to a 65,536-byte body limit, four admitted requests
per process, and a 10-second total body read deadline. Set
`CHAT_MAX_BODY_BYTES`, `CHAT_MAX_REQUESTS`, or `CHAT_BODY_TIMEOUT_SECONDS` to
adjust them. A separate per-process gate permits one RAG generation at a time.
Oversized or slow request bodies receive 413 or 408. Busy requests receive
429 before streaming starts, or a streaming error event carrying 429 if the
stream has already started. The question and history field limits still apply.

These limits apply per process. A public deployment still needs authentication,
deployment-level rate limits, and resource monitoring. Browser storage keeps
displayed history on the device, so avoid entering sensitive data on shared
devices. Credential detection is heuristic. Clear history removes the saved
conversation. Cancellation may leave an already-started provider call running
until it returns.

- GROQ_API_KEY is needed for the manual check and live generation. Create a [Groq key](https://console.groq.com/keys)
  and paste it after the equals sign in .env. Never put it in .env.example or Git.
- GROQ_MODEL defaults to openai/gpt-oss-20b. See [Groq models](https://console.groq.com/docs/models) for alternatives.
- EMBEDDING_MODEL selects the local sentence encoder.
- CHROMA_DB_PATH defaults to vector_db.
- KNOWLEDGE_BASE_PATH defaults to knowledge_base.

Relative paths start at backend. Environment variables override .env values.

## Run and verify

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/ for the API greeting or /docs for interactive
documentation. In another PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expect status ok. This checks the API process only. Stop Uvicorn with Ctrl+C.
Run offline tests in the first window.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Test Groq

After configuring the key, run

```powershell
.\.venv\Scripts\python.exe -m scripts.test_groq
```

This sends one short prompt to Groq and may consume API quota. It sends no
documents. A successful response prints the model name. A failure prints a
diagnostic and exits with code 1.


## Phase 2 - local document inspection

From backend, refresh the environment once and run the inspector.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.inspect_documents
.\.venv\Scripts\python.exe -m scripts.inspect_documents --preview
.\.venv\Scripts\python.exe -m pytest -q
```

Place resume.pdf, about_me.txt, skills.txt, projects.md, experience.txt or
achievements.txt under backend/knowledge_base. Subfolders work too. Save text
as UTF-8 and use one heading per topic. This directory is ignored by Git.
If you change KNOWLEDGE_BASE_PATH, check Git exclusions for the new location.

The default report shows relative filenames, lengths and metadata. Keep the
terminal private. Only --preview prints text (up to 200 characters of the first
chunk). No service call, model download or persistent index is involved.

Optional .env settings CHUNK_SIZE=500 and CHUNK_OVERLAP=100 count characters.
Overlap must be nonnegative and smaller than size. Empty or unsupported files
are skipped. Exit 1 means a file failed, 2 means setup or argument errors.
PyMuPDFLoader is preferred. If its native library cannot import, PyPDFLoader
uses pypdf locally. Neither path performs OCR. Scans need a text version.

See the [Phase 2 mentoring guide](docs/phase_02_learning.md) for code,
architecture, interview practice and exercises.


## Phase 3 - persistent local vector index

Phase 2 chunks -> SHA-256 IDs -> compare stored IDs -> MiniLM CPU batches
for new or changed content -> Chroma upsert -> verify -> delete stale IDs.
The diagnostic reads the same collection in a separate process.

Run from backend in PowerShell with Python 3.13. Use the existing environment.
Install on first setup or after a requirements change. Only use --download
for the initial model cache fill. It uses synthetic text and the public Hub.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.inspect_embeddings --download
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m scripts.inspect_embeddings
.\.venv\Scripts\python.exe -m scripts.index_knowledge_base
.\.venv\Scripts\python.exe -m scripts.index_knowledge_base
.\.venv\Scripts\python.exe -m scripts.inspect_vector_store
.\.venv\Scripts\python.exe -m pytest -q
```

The default model is already cached on the development machine. In a shell
with HF_HUB_OFFLINE=1, open a fresh shell before downloading again.
The second index run should report all chunks unchanged. Search prints raw
cosine distance (lower is closer). Only add --preview on a private screen.

Optional backend/.env values, with defaults shown

```dotenv
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=32
NORMALIZE_EMBEDDINGS=true
CHROMA_DB_PATH=vector_db
CHROMA_COLLECTION_NAME=persona_rag
```

Paths are relative to backend. Use one writer with a stable source folder.
Run indexing after edits. Missing, empty, skipped or failed input stops the
sync. Check scripts.inspect_documents first. For incompatible settings,
pick a fresh collection name, for example persona_rag_v2, index and check
it before switching consumers. No automatic reset. Only symmetric
384-dimensional encoders are supported. A revision change requires a new
collection even if the model name stays the same.

If imports fail on Windows, check pip check and the tested scikit-learn
pin. Keep Windows protections on. A symlink warning may mean the cache uses
extra disk space. If weights are missing, rerun the synthetic download step.
The database contains original text. Protect its folder and backups like the
knowledge base, especially if changing paths. No Groq key is needed here.

Read the [Phase 3 learning guide](docs/phase_03_learning.md) for design,
limitations, worked examples, diagnostic results and practice questions.

## Phase 4 - retrieval and evaluation

Existing Chroma snapshot -> local title/heading enrichment -> dense and BM25S
candidates -> reciprocal rank fusion -> optional cross-encoder -> attributed
context. This phase never generates answers. Re-run Phase 3 indexing after
editing sources. New service instances read committed rows and rebuild
in-memory variants. The original collection stays intact.

Use PowerShell from backend, after the Phase 3 cache setup.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --query "What programming languages does the candidate know?"
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --strategy hybrid --k 3
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --strategy mmr
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --strategy bm25 --source sample_project.md --query Haversine
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --strategy similarity --threshold 0.19181049 --query "What is the weather in London?"
.\.venv\Scripts\python.exe -m scripts.benchmark_retrieval
.\.venv\Scripts\python.exe -m pytest -q
```

Optional CPU reranking requires cached [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
Already cached on this machine. On a fresh install use a network-enabled
shell for the public model download only, without HF_HUB_OFFLINE set.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', allow_patterns=['*.json','model.safetensors','vocab.txt'], ignore_patterns=['onnx/*','openvino/*'])"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m scripts.inspect_retrieval --strategy rerank --query "Explain Sample Project duplicate detection."
.\.venv\Scripts\python.exe -m scripts.benchmark_retrieval --rerank --repeats 3
```

RETRIEVAL_STRATEGY accepts baseline (original), enriched (all contextual
chunks), similarity (contextual evidence only), bm25, mmr, hybrid and rerank.
The hybrid default uses equal weights and RRF_CONSTANT=60. It improved
held MRR@5 over the original dense method without the second model's cost.
BM25 alone was faster and had higher recall. Set RETRIEVAL_TOP_K=5,
RERANKER_TOP_N=10 and RETRIEVAL_FETCH_K=15 in ascending order.
MMR_LAMBDA_MULT=0.5, BM25_K1=1.5 and BM25_B=0.75 are experiment settings.
See .env.example for optional weights, lengths and ENABLE_RERANKING.
MAX_CONTEXT_CHUNKS=5 and MAX_CONTEXT_TOKENS=1500 limit estimated context.
MIN_COSINE and MIN_RERANK_SCORE are optional. Leave them unset until
calibrated. The CLI also accepts --rerank-floor and --preview.

### Local measurements

Held-out answerable macro averages and separate out-of-domain rejection.
P and R mean precision and recall. Hit counts queries with any gold chunk.
MRR rewards the first hit, MAP and NDCG reward ranking multiple positives.
Multi all requires every labeled chunk on multi-topic questions.
Latency is warm top-ten time over 183 local calls per method. Gate rows
reuse the same predictions. Lower distance is closer. No score is a
correctness percentage.

| Strategy @5 | P | R | Hit | MRR | MAP | NDCG | Multi all | Reject | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.218 | 0.868 | 0.912 | 0.760 | 0.716 | 0.766 | 0.600 | 0.000 | 12.09 | 14.13 |
| enriched | 0.212 | 0.853 | 0.912 | 0.725 | 0.670 | 0.731 | 0.400 | 0.000 | 10.65 | 11.95 |
| similarity | 0.218 | 0.868 | 0.912 | 0.740 | 0.695 | 0.751 | 0.600 | 0.000 | 11.56 | 14.29 |
| similarity_gate | 0.212 | 0.838 | 0.882 | 0.725 | 0.680 | 0.732 | 0.600 | 0.167 | 11.56 | 14.29 |
| bm25 | 0.224 | 0.917 | 0.971 | 0.829 | 0.790 | 0.833 | 0.600 | 0.000 | 2.40 | 3.39 |
| mmr | 0.159 | 0.618 | 0.706 | 0.647 | 0.569 | 0.600 | 0.200 | 0.000 | 13.15 | 15.83 |
| hybrid | 0.218 | 0.873 | 0.912 | 0.868 | 0.829 | 0.851 | 0.600 | 0.000 | 11.15 | 12.65 |
| rerank | 0.235 | 0.961 | 1.000 | 0.985 | 0.939 | 0.956 | 0.600 | 0.000 | 147.23 | 192.98 |
| rerank_gate | 0.129 | 0.529 | 0.559 | 0.559 | 0.522 | 0.532 | 0.200 | 1.000 | 147.23 | 192.98 |

The diagnostic CLI prints the query and filenames. Use synthetic questions
on shared terminals. Keep evaluation/*.json private. These include labels,
passages and derived results. They are ignored by Git and must be supplied
locally on another checkout. A changed index may require relabeling.
A missing model requires the download step. An empty index requires a
successful Phase 3 run. No gate establishes answerability or security.
Treat retrieved material as untrusted input. This workflow assumes stable
local data and one writer, with no production concurrency or access control.

See [Phase 4 learning guide](docs/phase_04_learning.md) for all cutoffs,
failure analysis, worked examples and practice.

Evaluation caveat: inspecting the held YOLOv8 query prompted a variant-token fix. BM25 held MRR@5 moved from 0.800 to 0.829. Hybrid MRR@5 stayed at 0.868. Treat these as development measurements, not an independent blind test.

## Phase 5 - grounded answers through Groq

Read the [Phase 5 guide](docs/phase_05_learning.md) for the architecture,
source walkthrough, benchmark limitations, 65 interview questions and 15 exercises.

**Remote data disclosure.** Embedding, retrieval, filtering and optional
reranking run locally. Live generation sends the screened question, prompt,
structured output contract and selected passage text to Groq. The command
line is single-turn even in interactive mode. Do not paste secrets into it.
Arguments may appear in shell history. Only use authorized source content.

From backend in PowerShell, use the same Python 3.13 venv and indexed
collection. Keep GROQ_API_KEY in backend/.env. First inspect locally.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.ask_personarag --local-only --question "What programming languages does the candidate know?" --timing
.\.venv\Scripts\python.exe -m evaluation.evaluate_answers
.\.venv\Scripts\python.exe -m evaluation.evaluate_answers --variant rerank
.\.venv\Scripts\python.exe -m pytest -q
```

Live commands send evidence to Groq and may incur usage charges.

```powershell
.\.venv\Scripts\python.exe -m scripts.ask_personarag --question "What programming languages does the candidate know?" --json --timing
.\.venv\Scripts\python.exe -m scripts.ask_personarag --interactive
```

Use exit, quit or Ctrl+C. Each question starts with a fresh citation map.
Timing diagnostics go to stderr. The CLI does not store conversation history.

### Pipeline and configuration

Question -> privacy and injection checks -> Phase 4 hybrid -> approved
evidence -> context budget -> JSON evidence records -> ChatPromptTemplate
and ChatGroq -> typed claims -> quote, number, safety and citation checks.
Local code resolves [S1] to a filename, title, section, original ID and optional
page. It does not rely on model-generated filenames. The answer may be
answered, partially_answered, insufficient_evidence or privacy_restricted.
An operational failure returns an error separately.

Defaults use openai/gpt-oss-20b, LLM_TEMPERATURE=0, LLM_MAX_OUTPUT_TOKENS=700,
LLM_TIMEOUT_SECONDS=30, LLM_MAX_RETRIES=2, LLM_OUTPUT_METHOD=json_schema
and RAG_INPUT_BUDGET=8192. JSON mode is available as json_mode.
Existing MAX_CONTEXT_TOKENS, MAX_CONTEXT_CHUNKS and ENABLE_RERANKING apply.
The default allowlist contains only technical_skills.md. Set RAG_SOURCES in backend/.env to your reviewed filenames.
Review new files before extending RAG_SOURCES as a JSON array. Do not add
private identity documents. Privacy checks and citation validation stay on.

### Evaluation and measured results

The ignored evaluation/answer_dataset.json contains 84 local judgments.
The offline audit recovered all labeled evidence for 50/60 hybrid questions
and 54/60 reranked questions. It made zero Groq calls. A synthetic cube
question passed both output modes with a valid citation. Strict used 598
tokens and took 821 ms, JSON mode used 496 and took 601 ms. These are
individual smoke tests. Personal answer correctness remains unmeasured.

A live evaluation requires --live, a positive row limit and typing SEND.
Run the offline estimate first. The initial hybrid audit planned 62 calls
and approximately 92,350 input tokens plus at most 43,400 output tokens.
The hard request cap is the number of selected rows with no retries.
Groq account limits and charges may apply. --review displays evidence on
screen for private human scoring. Generated reports under evaluation are ignored.

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_answers --variant strict --live --limit 1 --review
```

Use variants json, strict or rerank. No variant removes safety checks.
Retrieve-only tests do not verify model behavior. An exact excerpt and
valid ID still cannot prove the whole assertion. The privacy and injection
heuristics can miss attacks or reject legitimate text. Estimates are not
exact model token counts. Never expose application debug logs or raw prompts.

If initialization fails, check the local model cache, index, approved files
and settings. Check the key and model access on an authentication error.
Wait on rate limits. A malformed or unsupported reply is withheld. Inspect
local sources and model parameters before retrying. The earlier Windows
wheel and PDF fallback instructions still apply. No web chat endpoint,
memory, streaming or UI is added in this phase.
