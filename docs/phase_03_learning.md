# Phase 3 | From a paragraph to a persistent vector

## What runs today

Python 3.13, local MiniLM inference, deterministic incremental indexing and
five diagnostic searches run today. Keyword models, training, exact search,
distributed services, reranking and answer generation below are teaching
examples only. No Groq call is involved.

```text
15 private files -> Phase 2 validation, cleaning and splitting
                 -> 43 Documents with text and source coordinates
                 -> SHA-256 identity map <---- existing collection metadata
                      | unchanged -> keep without encoding
                      | added or changed -> local tokenizer -> PyTorch
                      |                  -> mean pooling -> normalized 384 floats
                      |                  -> upsert in batches of at most 32
                      -> verify desired IDs exist -> remove obsolete IDs
                      -> verify final ID set and count -> persistent local Chroma

synthetic question -> same local encoder -> cosine top 3 -> sources and distances
```

Read each section as a design question. The alternatives explain which
problems the implementation solves and which costs remain.

## 1. How can a computer compare text?

A scalar is one number, such as a score. A vector is an ordered list of
numbers. Its dimension is the number of coordinates. Imagine a city map
where two coordinates locate an address. A learned embedding space has
many more axes. Their combined pattern represents features of the text.
There is no guaranteed single coordinate for a concept like education.

Consider a vocabulary [python, developer, weather]. One-hot encoding maps
developer to [0,1,0]. Bag of Words adds token counts, so "python python
developer" becomes [2,1,0]. Word order disappears. TF-IDF multiplies a
term's frequency by a rarity weight such as log(N/df). If python occurs
in 2 of 10 documents its unsmoothed IDF is log(5). A very common term
gets little weight. A sparse vector stores mainly nonzero coordinates,
useful for large vocabularies and exact product codes. A dense vector
uses most coordinates, trading transparent word counts for patterns learned
across examples.

Word2Vec learns static word vectors from neighboring words, for example by
predicting nearby words from a center word. One vector for "bank" mixes
finance and rivers. A contextual encoder computes a different representation
from the surrounding sentence. A sentence embedding summarizes the sequence
so entire passages can be compared. Keyword matching excels at identifiers.
Semantic matching can find "writes software" for "developer" but can miss
negation or exact numeric conditions.

Without LangChain, use collections.Counter for counts, a TF-IDF vectorizer
for sparse weights or SentenceTransformer.encode for dense representations.
PersonaRAG uses LangChain's Embeddings interface to let Chroma request the
dense representations. A product catalog might keep exact SKU lookup
separate from a semantic description search. Only dense search runs here.

**Interview takeaway** — Word counts represent lexical overlap. Sentence
vectors can represent paraphrases, but closeness alone cannot verify a fact.

## 2. What happens inside MiniLM?

Hugging Face hosts model repositories and provides libraries for loading
tokenizers and networks. Transformers are neural architectures that process
relationships among tokens. Sentence Transformers provides trained encoders
and pooling routines for comparing texts. PyTorch supplies the tensor
arithmetic for the backend we use. An embedding model returns coordinates.
A generative LLM predicts successive tokens to write a response. A recruiter
question needs only a vector for this diagnostic.

Think of a meeting where each participant weighs what others said before
forming an opinion. Tokenization divides text into vocabulary pieces and
adds special tokens. Each piece starts with a learned representation plus
position information. Self-attention projects each token into queries,
keys and values. A query compared with keys gives weights for mixing values.

```text
attention(Q,K,V) = softmax(Q K^T / sqrt(key_width)) V
```

For example, weights [0.8,0.2] on values [1,0] and [0,1] give [0.8,0.2].
Multiple heads learn different relationships. Feed-forward layers transform
individual positions. Residual connections and normalization help carry
information through the encoder. Full attention compares pairs of positions,
so longer sequences increase work roughly quadratically in the attention step.

A base BERT-style encoder produces contextual token states. Training for
sentence comparisons and pooling makes independent sentence vectors useful
for fast comparisons. This avoids jointly encoding every question with every
passage. It sacrifices some detailed token-to-token comparison.

The downloaded all-MiniLM-L6-v2 configuration specifies six layers, twelve
attention heads and hidden width 384. Mean pooling averages the unmasked
token rows column by column. A matrix of shape [T,384] becomes [384].
Padding is excluded. The width comes from the network, independent of the
number of documents or characters. The Sentence Transformers limit is
256 token positions including special tokens. Extra tokens can be truncated.
A 500-character splitter cannot guarantee compliance. The measured maximum
on these 43 chunks was 135 tokens using the cached tokenizer.

Native usage for a cached model, followed by the equivalent LangChain call

```python
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings

name = "sentence-transformers/all-MiniLM-L6-v2"
native = SentenceTransformer(name, device="cpu", local_files_only=True)
vectors = native.encode(["a sample"], normalize_embeddings=True)
adapter = HuggingFaceEmbeddings(
    model_name=name,
    model_kwargs={"device": "cpu", "local_files_only": True},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
)
documents = adapter.embed_documents(["a sample"])
question = adapter.embed_query("an example")
```

The comparison loads two models for illustration. The application shares
one encoder per service. Some retrieval models require different query and
passage prompts. This symmetric model uses identical processing for both.
An enterprise help center can encode articles once and encode each question
on demand. Reusing vectors and model weights keeps latency down.

**Interview takeaway** — MiniLM contextualizes tokens and pools them into
a fixed-size sentence vector. Matching uses compatible coordinates on both
sides, without requiring a generative model.

## 3. How do we measure closeness?

A compass distinguishes direction from distance traveled. For a=[3,4] and
b=[4,3], magnitudes are sqrt(9+16)=5. Their dot product is 3×4+4×3=24.
Cosine similarity divides the dot product by both lengths, giving 24/25=0.96.
Cosine distance is 1−0.96=0.04. Euclidean distance is the straight-line
length of a−b, here sqrt(2). Unit normalization divides by magnitude, so a
becomes [0.6,0.8]. A zero vector has no direction.

For unit vectors the dot product equals cosine similarity and squared
Euclidean distance is 2−2cosine. They give the same exact ranking in that
case. Raw dot products otherwise favor large norms. Normalization discards
magnitude, helpful when direction matters but inappropriate if vector length
itself represents evidence. Disabling the adapter's normalization flag does
not undo any normalization inside a model.

Without a framework use math.sumprod and math.hypot as in the smoke test.
With LangChain, similarity_search returns Documents and
similarity_search_with_score returns pairs. Our Chroma configuration returns
cosine distance, nominally 0 to 2 with small floating point deviations.
Lower is closer. Similarity is higher when closer. A mapped relevance score
depends on the adapter and metric. None of these numbers is a calibrated
probability or percentage of correctness.

Measured on CPU with "I am a Python developer." as the query

| Comparison | Cosine similarity |
|---|---:|
| I develop applications using Python. | 0.889356 |
| The weather is sunny today. | 0.023728 |

The two development statements share meaning despite wording differences.
This is a smoke test, not a statistical accuracy estimate.

**Interview takeaway** — Ask which metric and score direction a store
returns before sorting or choosing a threshold.

## 4. Why a vector index?

A traditional database can look up a candidate by ID with a conventional
index. A vector database is designed to find nearby points when there is
no known ID. Many relational databases also support vector extensions.
Chroma is convenient here because it runs embedded in Python and stores
the text, numeric vectors and source metadata in one persistent collection.
Treat a collection like a named shelf of cards using one coordinate system.

Exact nearest neighbor search compares every vector and keeps the best K.
For 43 vectors this is practical. At millions of items, scanning every
coordinate per query costs more. Approximate nearest neighbor methods trade
some recall for speed. HNSW (Hierarchical Navigable Small World) maintains
a layered graph. Sparse upper layers make long jumps like express trains.
At lower layers search explores more nearby stations. More graph edges and
larger candidate queues can increase recall, memory or latency. A small
collection may use a brute-force buffer before graph indexing. We verified
the HNSW space configuration, not the internal path of each query.

Native Chroma uses PersistentClient, create_collection, upsert, get, query,
count and delete. The caller can provide embeddings directly. LangChain's
Chroma adapter accepts Documents and calls our encoder. Example equivalents
for an isolated practice collection with matching dimensions

```python
collection.upsert(ids=["a"], documents=["cat"], embeddings=[v],
                  metadatas=[{"source": "pets.md"}])
collection.query(query_embeddings=[q], n_results=1)
# With the LangChain wrapper and an attached encoder
db.add_documents([Document(page_content="cat", metadata={"source": "pets.md"})],
                 ids=["a"])
db.similarity_search("kitten", k=1)
db.similarity_search_with_score("kitten", k=1)
```

Create, read, update and delete are CRUD. Upsert inserts a missing ID or
updates an existing one. The current integration persists automatically.
Reopening the same directory and collection is the restart test. The
SQLite file alone may not be a complete backup. Preserve the whole directory
while the writer is stopped. For a larger multi-user service, benchmark
concurrency and access controls before choosing embedded storage.

**Interview takeaway** — Top-K means the K closest results the algorithm
returns. It does not guarantee K useful passages.

## 5. Why a deterministic ID?

Imagine a library assigning a new barcode each time the same book is scanned.
Random UUIDs such as UUID4 need a durable lookup to avoid duplicate inserts.
A deterministic ID repeats when its inputs repeat. UUID5 is another
deterministic option. We use SHA-256, a one-way fingerprint with 256 output
bits, shown as 64 hexadecimal characters.

```python
key = json.dumps([*position(doc.metadata), doc.page_content], ensure_ascii=False)
return sha256(key.encode("utf-8")).hexdigest()
```

1. position selects the relative source path, one-based PDF page or zero,
   and the zero-based chunk index. Together they define a logical slot.
2. The star expands that tuple into a JSON array. JSON keeps fields separate
   even if text contains a delimiter. Exact cleaned text participates.
3. UTF-8 turns the array into bytes. SHA-256 fingerprints those bytes.
4. hexdigest supplies a portable text key for Chroma. The content is part of
   the hash, so even a small edit normally changes the ID.

A hash is neither reversible encryption nor a semantic vector. Near-identical
texts can have unrelated hashes. Two files saying "cat" retain separate IDs
and citations. A rename behaves like removal plus insertion. Moving a sentence
can change later chunk boundaries and trigger more writes.

Native Python sets find differences. LangChain passes explicit IDs to Chroma.
Suppose the old slots are A0 and B0 and the new slots are edited A0 and C0.
There is one update, one removal and one insertion. The old A0 ID is deleted
after its replacement is stored. Idempotency means running the same complete
snapshot again leaves the same state. It still scans files and compares IDs.
An incremental catalog import saves model time while requiring reconciliation
logic and stable identity rules.

**Interview takeaway** — Hashes identify exact chunk versions, positions
explain updates, embeddings serve similarity and encryption protects secrets.

## 6. Operations and failure boundaries

Model files on disk are like a cookbook on a shelf. A loaded encoder is the
cook at work. A new process loads weights again. cached_property reuses the
loaded model inside a service, and an unchanged run never requests it. One
measured smoke run spent 8.091 seconds loading and 0.029 seconds encoding
three sentences. These measurements vary by machine and cache state.

Hugging Face downloads model files on the synthetic --download path.
The cached default snapshot is pinned in REVISIONS. Private indexing and
diagnostics use local_files_only. CPU execution avoids accelerator setup.
A GPU can process many matrix operations in parallel but introduces memory,
driver and transfer costs. Only CPU was tested. Batching combines work to
improve throughput. Oversized batches can exhaust memory and long examples
can waste padding. With 43 new chunks and batch size 32 the writer sends
32 then 11. Start small and measure actual latency and memory.

Environment variables separate deployment choices from source. Settings
reads backend/.env and validates types before clients open. EMBEDDING_MODEL
selects the coordinate system, EMBEDDING_DEVICE selects hardware,
EMBEDDING_BATCH_SIZE accepts 1–1024 and NORMALIZE_EMBEDDINGS controls explicit
unit scaling. CHROMA_DB_PATH resolves from backend and CHROMA_COLLECTION_NAME
chooses the collection. Keep secrets out of command output. Changing model
name, normalization, source root, schema or metric requires a separate index.
A different encoder can have the same dimension and incompatible meanings.
For revisions under an unchanged name, manually select a fresh collection
and bump the schema when changing the pinned model's behavior. Custom
model revisions are not automatically fingerprinted.

Rebuild practice: set CHROMA_COLLECTION_NAME to persona_rag_v2 in the current
PowerShell process, index, inspect and compare results. Keep the old name
available for rollback. No collection reset is automated. Use only a trusted,
symmetric, 384-dimensional local encoder. Batch size changes alone do not
alter document identity.

Without LangChain you must wire together model lifetime, tensor conversion,
metadata and storage. With LangChain you still own validation, versioning
and failure handling. Here the service boundary lets a deterministic fake
replace the model while tests exercise real temporary Chroma persistence.
A service is a focused unit of behavior. It need not be a separate server.

**Interview takeaway** — Reuse expensive resources, make incompatible
settings fail early and test recovery independently of a network.

## 7. Follow the code from input to output

Paths start at backend. The shell programs return a nonzero status on
exceptions and show error categories instead of raw settings or payloads.

| File and function | Input, decision and output |
|---|---|
| app/config.py, Settings.validate_collection | Text name to validated name. Rejects IP-like names, consecutive periods and unsafe formats. Existing resolve_path anchors paths at backend. |
| app/services/document_loader.py, discover_files | Path to sorted visible files. Recursive iterdir propagates unreadable directory failures so incomplete scans cannot silently prune those branches. Links and junctions are excluded. |
| app/services/document_processor.py, process_documents | Existing Settings to ProcessingResult. For example one tiny pets.md gives one Document with source, file_name, file_type and chunk_index. |
| app/services/embedding_service.py, EmbeddingService.__init__ | Remember Settings and download permission without loading weights. |
| model | First access constructs HuggingFaceEmbeddings with device, pinned default revision, local policy, batch and normalization settings. Subsequent reads reuse it. |
| embed_documents | List of nonblank strings to a list of 384-float lists. Rejects wrong count, zero, nonfinite, wrong width and unexpected non-unit norms. |
| embed_text and embed_query | One string to one vector. Wrap as a one-element batch and take row zero for the symmetric encoder. |
| scripts/inspect_embeddings.py, cosine and main | Two vectors to scalar similarity. main times loading and encoding separately and prints five coordinates. |
| app/services/vector_store.py, VectorStore.__init__ | Settings and optional encoder to a persistent client, native collection and LangChain wrapper. An injected fake is only for temporary tests. create=False requires an existing collection. |
| records | Returns an ID-to-metadata dictionary without fetching every text or vector. |
| add and remove | One batch of Documents and IDs to upserts, or specific obsolete IDs to deletes. Both return None. |
| count and dimension | Return row count and the measured width of one stored row, or zero for an empty collection. |
| search | Query and k to ordered Document-distance pairs. Example: a synthetic cat query in tests matches pets.md with distance zero. |
| app/services/indexing_service.py, position and chunk_id | Convert metadata to a slot and a Document to its SHA-256 key, as explained above. |
| index_knowledge_base | Settings plus optional test encoder to a verified statistics dictionary. |
| scripts/index_knowledge_base.py, main | Measures elapsed processing and prints counts, path and collection. No text preview. |
| scripts/inspect_vector_store.py, main | Reopens the collection, runs five questions and reports rank, source, chunk index and raw distance. --preview adds up to 120 characters per result. |
| tests/test_embeddings.py | Invalid settings, missing input, reuse, batch shapes and incorrect outputs with a mocked encoder. |
| tests/test_indexing.py | FakeEncoder.embed_query returns one of two orthogonal unit vectors. embed_documents counts calls. The settings fixture creates two disposable source files. Tests cover metadata, edits, moves between chunk boundaries, deletion, search, compatibility and failed ingestion. |

### Reconciliation, line by line

```python
current = {chunk_id(doc): doc for doc in result.chunks}
old = store.records()
locations = {position(meta) for meta in old.values()}
pending = sorted(current.keys() - old.keys())
stale = old.keys() - current.keys()
updated = sum(position(current[key].metadata) in locations for key in pending)
```

1. Build a map from desired ID to original Document after checking the scan.
2. Read old IDs and metadata. The real code also checks that input keys are unique.
3. Collect old logical slots so replacements are counted separately.
4. Select keys missing from storage. Sorting gives repeatable batch order.
5. Select old keys missing from today's snapshot. These include old versions.
6. Count pending keys in previously occupied slots. New = pending minus
   updated. Removed = stale minus updated. Unchanged = current minus pending.

The next loop uses itertools.batched, sends Documents and matching IDs, then
reads back IDs and checks width before cleanup. Only then does it delete
obsolete batches and compare the final ID set and count. The ordering
protects existing data if an encoder fails. This is not a transaction across
batches. A crash can leave extra rows until the next successful run. Use
one writer, keep sources stable and rerun after correcting a failure.

### Reliability, privacy and observations

- Missing roots, a wholly empty snapshot, failed files and skipped files
  abort synchronization. This deliberately blocks even an unsupported file.
  A partially readable PDF can still produce some usable pages, so inspect
  Phase 2 warnings. A valid partial source folder can look like intentional
  deletion. Keep backups and avoid indexing during synchronization.
- Settings, API keys and article bodies stay out of routine reports. Names
  and paths can still identify people. Chroma holds plaintext and embeddings.
  Vectors retain information and are not encryption. Git exclusions prevent
  accidental tracking, not unauthorized access. Limit filesystem permissions,
  protect backups and never publish vector_db. No model API receives text.
- Track scanned, failed, changed and stored counts, duration, latency and
  known-answer hit rates. A production job should alert on sudden count
  drops and record model versions without storing queries in logs by default.
- Use pip check for declared dependency conflicts and a real smoke test for
  native imports. Windows blocked scikit-learn 1.10.0 here. The 1.7.2 wheel
  passed. PyMuPDF retains its existing fallback. Chroma 1.5.9 warns about
  a legacy embedding-function configuration when reading a collection with
  no native encoder. LangChain supplies the actual vectors. The Community
  loader warning is inherited from Phase 2.
- The snapshot and metadata map fit in memory for a personal corpus.
  Concurrent writers, external modifications, bulk scale, access-controlled
  APIs and quality tuning are outside this phase.

### What the diagnostics showed

The first write took 10.138 s. A fresh process found all 43 rows unchanged
in 0.238 s. A separate audit compared all texts, metadata, dimensions and
norms. The language question ranked technical_skills.md first. Duplicate
detection ranked its dedicated file second. The education query returned
a source-only fragment first. The sample application question found the project
first. The limitations question missed its dedicated file in the first three.
A source filename match can overstate answer quality. Evaluate whether the
returned passage actually answers the question. No retriever tuning was done.

## 8. Interview practice

1. **What is an embedding?** A learned mapping from an input to a numeric representation.
2. **Why use one-hot encoding?** It represents category identity exactly with one active coordinate.
3. **What does Bag of Words lose?** Order and much of the context.
4. **Why use IDF?** Common words get less discriminative weight.
5. **When prefer sparse search?** Exact identifiers and rare error strings often benefit.
6. **What did Word2Vec add?** Dense word coordinates learned from context prediction.
7. **Why contextual embeddings?** A word's meaning changes with its surroundings.
8. **What is a token?** A unit chosen by a tokenizer, often part of a word.
9. **Why can a short string exceed a token limit?** Unusual sequences can fragment into many pieces.
10. **What is attention?** A learned weighted combination of value vectors selected by query-key comparisons.
11. **Why several attention heads?** They can learn different interaction patterns.
12. **What is pooling?** Combining multiple token representations into one vector.
13. **Why ignore padding?** Batch filler should not change sentence meaning.
14. **Why 384?** The selected encoder's hidden width survives mean pooling.
15. **Is an embedding a generated answer?** No. It supports comparison and downstream decisions.
16. **Why use the same encoder?** The query and corpus need compatible coordinates.
17. **When are query and passage encodings different?** Asymmetric models can use different prompts or towers.
18. **Why batch?** It amortizes overhead and improves hardware utilization.
19. **Why limit batch size?** Padding and intermediate tensors consume memory.
20. **What is a cold start?** Loading libraries and weights before the first useful inference.
21. **Why choose CPU?** This small corpus is feasible without accelerator setup.
22. **What is magnitude?** Euclidean length, the square root of summed squared coordinates.
23. **What does cosine compare?** Vector direction.
24. **Why reject zero vectors?** Their cosine denominator is zero.
25. **When does dot equal cosine?** When both vectors have unit length.
26. **Is cosine distance 0.3 a confidence of 70%?** No. It implies similarity 0.7 without calibration.
27. **Why top three?** A small diagnostic list exposes both the first hit and close alternatives.
28. **Why approximate search?** Fewer comparisons at the cost of possible misses.
29. **How does HNSW navigate?** Long jumps on sparse layers followed by local exploration.
30. **What is a collection?** A named group of records with shared index settings.
31. **Why store source metadata?** To trace evidence and distinguish repeated text.
32. **What is an upsert?** Write an existing ID or create a missing one.
33. **Why avoid random IDs here?** Unchanged data would look new without a separate mapping.
34. **Does SHA-256 preserve meaning?** No. It fingerprints exact bytes.
35. **Why include a page number?** Chunk numbering can restart on each PDF page.
36. **What is idempotency?** Repeating the same successful operation preserves final state.
37. **Why defer deletion?** A failed write should not remove the previous content first.
38. **How can a rename affect cost?** New path means new identities and re-encoding.
39. **Why re-index after changing encoders?** Equal widths do not imply equal vector spaces.
40. **How do you verify persistence?** Open another process and verify stored rows and searches.
41. **Why use fake embeddings?** Cheap offline tests isolate indexing logic from learned behavior.
42. **What can a fake miss?** Model download, native imports, semantic quality and tokenizer behavior.
43. **Why protect the database?** It includes original content and revealing metadata.
44. **Why can a successful search be wrong?** A close vector can point to a citation or unrelated passage.
45. **What would you monitor?** Latency, failures, index size, drift and labeled retrieval quality.

## 9. Ten coding exercises

Use temporary paths and synthetic text throughout. Never point experiments at persona_rag.

1. Build a Counter for two sentences and demonstrate loss of word order.
2. Implement cosine with sumprod and hypot. Reject [0,0] and verify 0.96 above.
3. Normalize [3,4] and test its length within a tolerance.
4. Measure the cached tokenizer on 500 repeated punctuation marks versus prose.
5. Add a test where a mocked encoder returns NaN or the wrong norm.
6. Verify identical text on two pages yields distinct keys and identical reruns do not.
7. Compare FakeEncoder.calls for batch sizes one and two on three files.
8. Raise an exception on the second batch. Verify old IDs survive and rerunning converges.
9. Compare exact cosine ranking on a small synthetic matrix with Chroma top three.
10. Create five labeled questions and calculate hit@3 by checking the actual evidence text.

Common mistakes include sorting distances backwards, treating a matching
filename as an answer, storing API keys in fixtures, printing entire vectors,
using an empty scan as permission to wipe data, and tuning on the same five
questions used for a final quality claim.

