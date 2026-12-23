# PersonaRAG | Phase 4 retrieval lab

## Read this first

The question for this phase is whether the returned passage contains the evidence a person needs. A correct filename, fluent language and a high vector score each fall short of this test. The program stops at evidence. It never asks Groq to generate an answer.

```text
Phase 3 persistent Chroma (read only) ──> A: original dense baseline
      │
      ├─ ordered text and metadata ──> title/section tracking
      │                                │
      │                            versioned inputs
      │                                ├─ B: ephemeral Chroma, all 43
      │                                ├─ C: same collection, 39 eligible
      │                                └─ BM25S, 39 eligible
      │
query ─> validate ─> equality filters ─> dense candidates ──┐
                                     └─ keyword ranking ───┴─> weighted RRF
          alternative: Chroma MMR                              │
                                                optional cross-encoder
                                                               │
                         original text + provenance <─ ranked Hits
                                   │
                      deduplication and token estimate
                                   │
                       structured context, no LLM
```

The classes below separate data access, ranking and context selection. This is the strategy pattern in a small form. The caller chooses a named algorithm and receives the same Hit structure. The trade-off is that some fields, such as raw distance, are unavailable for some methods.

## 1. Evidence before algorithms

Think of a librarian locating the page with the answer. The book's cover is useful for identifying the subject but it cannot answer every question in the book. Information retrieval ranks records from a collection for a request. Candidate generation seeks plausible evidence. Top-K limits the output to K records, even if there are fewer than K useful records.

We inspected 43 unique chunks. Four were standalone PDF source lines (profile, education, commerce and duplicate detection). Twenty-eight chunks lacked the document's level-one Markdown heading. Many retained a local heading. There were no exact duplicate chunk texts. For example, the manuscript title and publication-status passages share a section. Such overlap can consume two context slots. Only exact identities are collapsed at rank fusion. Near duplication is checked later.

Original diagnostic evidence ranks from a full 43-row search, using zero-based chunk indices and one-based ranks

| Intent | Expected section and chunk indices | Original ranks | Hypothesis and intervention |
|---|---|---|---|
| Languages | Technical skills 0 | 1 | Direct vocabulary already worked. Protect this as a regression case. |
| Duplicate detection | Reference search 0, scoring 1, reliability policy 2 | 2, 7, 14 | Limitations also discuss incident identity. Distinguish a match on the topic from coverage of the calculation. Fuse and rerank candidates. |
| Education | Education 0 | 8 | Chunk 1 was only a citation. Filtering removes that distraction but leaves competing biography text. Lexical normalization also connects educational to education. |
| Shopping stack | sample application 0 | 1 | The project title already identifies the passage. Keep project text intact. |
| Research limitations | Incident, field, visual, operational limitations 0–3 | 6, 14, 24, 18 | The shared project vocabulary occurs in several manuscript sections. Restoring parent headings supplies the missing topic for later sections. |

The five original top-three cosine distances were respectively
[0.492482, 0.502901, 0.537972], [0.376724, 0.379592, 0.405514],
[0.479150, 0.505571, 0.530688], [0.389345, 0.620335, 0.709577]
and [0.438489, 0.498902, 0.508365]. Reproduction differed by at most about 0.000001.
These experiments test changes to outcomes. They cannot isolate the internal cause of any single model score.

### Representation experiment

Metadata resembles a library catalog entry. The encoder sees only its actual input string. A separate metadata title will not influence a vector unless included in that string. A detached paragraph such as "Uses a retry key" can gain meaning from a parent heading such as "Incident reporting". That extra text can also dilute a specific fact or repeat a generic project name.

Without LangChain, concatenate a missing title or section, encode it, and associate the resulting array with the unchanged original paragraph. Here refresh calls the Phase 3 encoder, writes those vectors alongside original documents into transient Chroma and exposes them through LangChain's Chroma adapter. Version v1, encoder name, normalization, original ID and exact augmented string participate in a SHA-256 fingerprint. Separate disposable collections prevent stale representation reuse. The random collection name is an isolation mechanism. The per-chunk ID is deterministic. Ground truth always uses the original immutable ID via original_id.

Only a single-line Source or Sources entry containing a PDF reference is suppressed in C. Original files and Phase 3 records remain available. Body text with inline citations stays eligible. This heuristic needs review for new citation styles. Title inference assumes ordered Markdown, not a general Markdown parser. A chunk containing multiple headings has no single section label. A production manual could use parser-derived section paths and explicit parent links.

**Interview answer** — Improve the text the model encodes while keeping the evidence and provenance unchanged. Validate the change with an ablation holding questions and labels constant.

## 2. Query handling and structured retrieval

Think of looking up C++ in a catalog. Removing punctuation converts it to C, which is a different request. normalize validates the raw character limit, type and malformed characters, then collapses whitespace. The dense query keeps wording and stop words. terms uses case folding and a technical-token expression for both sides of BM25. Tokens retain C++, C#, Node.js, ResNet50, YOLOv8, JWT and SHA-256. A narrow alphabetic suffix rule maps words ending in tional to tion. It helped the education diagnostic in development. It can conflate words in other domains.

The lexical index retains model variants such as YOLOv8n and also indexes the YOLOv8 family. MobileNetV3 matches a standalone occurrence but BM25 alone misses the hyphenated MobileNetV3-Small occurrence.

Query expansion would add synonyms, while rewriting would reformulate the request. Neither is implemented. Keeping the dense input faithful avoids changing intent. A production technical-support index would test hyphenated product codes and version strings explicitly.

Filters are structured constraints such as source, file_name, file_type, page_number, chunk_index, title or section. Every provided equality must match. A wrong filter can eliminate the only evidence. Plain Python can test all predicates on a dictionary. The service turns matching records into candidate IDs before the Chroma query. BM25 computes corpus-wide scores and restricts candidates before taking K. MMR uses an original_id metadata condition because the installed wrapper drops extra ID arguments. Filtering only after taking K can return an empty list even with valid evidence farther down.

Example from backend, after loading the local cache

```python
from app.config import Settings
from app.services.retriever_service import Retriever
from app.services.context_builder import build_context

service = Retriever(Settings())
hits = service.search("Haversine", "hybrid", 3,
                      filters={"source": "sample_project.md"})
context = build_context(hits, service.s)
```

**Interview answer** — Structured predicates constrain the search universe. Tokenization and semantic encoding rank the evidence remaining inside it. A filter is not an authorization system.

## 3. LangChain and dense search

A vector store maintains vectors, metadata and persistence. A retriever is a request-to-documents interface. LangChain BaseRetriever implements the Runnable contract. VectorStoreRetriever adapts a store. invoke executes one input, returning a list of Documents. A custom BaseRetriever could implement its retrieval hook and reuse Runnable composition. This project uses the built-in adapter and a separate typed service because a Document list alone loses score semantics.

```python
retriever = service.db.as_retriever(
    search_type="similarity", search_kwargs={"k": 5, "filter": {"evidence": True}}
)
documents = retriever.invoke("Which languages are listed?")
```

1. as_retriever binds a strategy to the vector store.
2. search_type selects similarity, similarity_score_threshold or mmr.
3. search_kwargs supplies K and structured options passed to the selected method.
4. invoke embeds the query, searches and returns document content and metadata.
5. For inspection, similarity_search_with_score retains the raw distances instead.

A bi-encoder computes independent vectors. Like placing books and questions on one map, it allows precomputation. Native Python could rank normalized rows by descending matrix-vector dot product. LangChain calls our existing MiniLM adapter and Chroma. Dense similarity can match paraphrases cheaply but shared subject words can swamp exact details. The geometry does not prove that an answer is present.

### Thresholds and abstention

For nonzero vectors, cosine = dot(q,d) / (norm(q) norm(d)). Cosine distance is 1 minus cosine. Lower distance is closer. In this installed adapter the relevance conversion is exactly 1 minus distance. On the language probe the three converted scores were 0.507518, 0.497099 and 0.462028. The standard threshold retriever at 0.5 kept just one. Because cosine can be negative, the service uses the explicit conversion and compares in cosine units. These are not probabilities.

A false positive admits an unsupported question. A false negative rejects an answerable one. A higher floor can improve precision while lowering recall. The calibration routine examines midpoints between sorted tuning scores and maximizes the sum of positive acceptance and negative rejection rates, breaking ties toward the smaller floor. It learns answerability, not factual entailment. For dense search the floor removes individual low-scoring hits. When applied to other strategies a cosine floor restricts them to surviving dense candidates. A cross-encoder floor rejects the entire query when its best raw logit falls short. These are distinct scales. Neither is enabled by default.

**Interview answer** — A threshold can abstain on weak matches. A confident match about a person does not mean their private identifier is known or may be disclosed.

## 4. Diversity, sparse scoring and fusion

### Maximum Marginal Relevance

A reading list should include useful new information. MMR greedily favors candidates close to the query and different from previously selected items. For selected set S, maximize

```text
lambda * sim(query, candidate) - (1-lambda) * max(sim(candidate, s) for s in S)
```

At lambda 0.5 a passage with relevance 0.9 and redundancy 0.8 scores 0.05. One with 0.8 and 0.2 scores 0.30 and can win. Higher lambda favors relevance. With too much diversity an unrelated record can displace a second required fact. A native implementation maintains the running maximum redundancy. We use as_retriever with search_type mmr, fetch_k 15 and lambda_mult 0.5. The adapter returns chosen items in candidate order without their selection objective. Smaller K values are therefore evaluated by calling MMR again. A support desk might use MMR for multi-part troubleshooting.

### Sparse retrieval with BM25S

An inverted index resembles the back of a textbook. Each term points to matching documents. Sparse retrieval rewards shared tokens, especially rare ones. Term frequency (tf) counts occurrences. Inverse document frequency (IDF) rewards rare terms. A common BM25 formulation sums this term over query tokens

```text
IDF = log(1 + (N - df + 0.5) / (df + 0.5))
IDF * tf * (k1+1) / (tf + k1 * (1-b + b * length/average_length))
```

At average length and k1=1.5, tf=1 contributes one IDF unit, tf=3 about 1.67. Repeating the word three times does not triple its value. b=0 ignores length and b=1 uses full relative length. BM25S Lucene scoring omits the common k1+1 factor. Equivalent ranking need not imply identical score magnitudes. Traditional raw TF-IDF has no such saturation by default.

Native code can build postings and sum contributions. BM25S builds a sparse matrix of term impacts. Its get_scores returns one score per document. We use this maintained backend directly alongside LangChain, avoiding a new dependency on Community's rank-bm25 wrapper. Full rebuild on a changed committed ID set suits 43 rows. A large catalog would need versioned snapshots and incremental postings. A rare model identifier may rank well with BM25 while an unseen synonym has no lexical match.

### Hybrid search

Two judges use different scales. RRF combines their placements. For one-based ranks with c=60 and weights 0.5 each, a chunk ranked first and third earns 0.5/61 + 0.5/63 ≈ 0.01613. A singleton at first earns about 0.00820. Absent items contribute zero. A high c compresses rank differences. A larger dense weight gives semantic results more influence. The formula discards score gaps, so a weak result appearing twice can outrank a strong single match.

The native fuse loop removes duplicate IDs within each list, accumulates weight/(c+rank), then breaks ties by stable ID. The LangChain dense branch and direct BM25 branch supply the two rankings. Score fusion would require explicit calibration of incomparable scales. Summing a distance where lower wins with a BM25 score where higher wins has no coherent meaning.

**Interview answer** — Sparse retrieval protects exact terms, dense retrieval finds related meanings and RRF combines ordering without requiring common units.

## 5. Reranking and context

A bi-encoder is a fast independent catalog lookup. A cross-encoder reads the question and candidate together like a reviewer checking the shortlist. Joint attention can match individual details. Every pair needs a forward pass. Reranking all N records is costly, so the implementation passes ten hybrid candidates to a local CPU CrossEncoder.predict call. It sorts raw model scores in descending order. There is no LangChain model call requirement. A LangChain application can send retrieved Documents into the same adapter. No candidate generator can be repaired by a reranker if the evidence never reaches its shortlist.

The optional cross-encoder/ms-marco-MiniLM-L6-v2 uses the public Apache-2.0 model card. Only cached weights are loaded by this service. Model outputs are ranking logits, not cosine scores. Compare the cold setup and warmed measurements separately. A production search endpoint should monitor tail latency and have an explicit fallback policy for missing weights. This CLI fails clearly rather than silently switching methods.

### Context selection

A future model has a finite token window shared by instructions, history, sources and output. Treat the available evidence budget like a packing limit. The builder keeps rank order, skips repeated IDs, merges citations for identical text when space allows and suppresses near copies. It divides the number of shared consecutive word triples by the smaller triple-set size. At least five triples and 85% containment trigger suppression. This is a heuristic. Highly similar passages can contain different numbers. No automatic factual equivalence is assumed.

The estimated cost charges one unit per three UTF-8 bytes of text and citation representations plus small framing allowances. This English-language heuristic can undercount token-dense code or overcount plain prose. A one-byte estimate dropped the third education result during inspection. It is not an exact token guarantee. Replace it with the actual future generator tokenizer and serialized prompt measurement before generation. Do not assume MiniLM tokens equal generator tokens. Context precision is the useful fraction of selected material. Context recall is coverage of required evidence after budgeting. Raw retrieval metrics precede this step. Long contexts can bury relevant evidence in the middle, and adding more passages can distract the model.

Without LangChain a list of dictionaries is enough. The service maps LangChain documents to typed Hits, then returns original text and attributed sources. An empty list is a valid outcome. Future integrations must treat every passage as untrusted data. A passage can contain instructions. Retrieval filters do not prevent prompt injection or enforce privacy.

## 6. Evaluation as an engineering experiment

Ground truth is an explicit judgment about a particular request and passage. The ignored retrieval_dataset.json stores 61 authored questions. Each positive evidence item carries its complete expected passage, source metadata, original ID and binary grade 1. Unlisted chunks are treated as nonrelevant. Empty lists identify unanswerable questions. These judgments are based on this corpus, not independently validated by recruiters. They cover 36 distinct chunk IDs. Phase 4 variants map back to the same evidence keys. Editing files or changing chunk boundaries requires reviewing labels. Expired evidence IDs cause a benchmark failure.

Questions comprise 24 direct, 11 paraphrased, 6 exact terms, 6 multi-topic, 4 broad and 10 unanswerable. The tuning partition has 17 answerable and four unsupported questions, including the original diagnostics. The held partition contains 34 answerable and six unsupported questions. Intent and document overlap between splits makes this a small within-corpus evaluation. Thresholds use tuning rows only. We inspected results during development and selected a default after comparison, so a new blind test is still needed. Never use a tuning win as a production accuracy claim.

### Metrics from first principles

For a relevant set {A,B} and a ranked result [X,A,B] at K=3

| Metric | Calculation | Meaning |
|---|---|---|
| Precision@3 | 2/3 | How many slots contain evidence? |
| Recall@3 | 2/2 | How much required evidence was found? |
| Hit@3 | 1 | Was at least one relevant passage present? |
| Reciprocal rank | 1/2 | How early was the first hit? |
| Average precision | (1/2 + 2/3)/2 = 0.5833 | Mean precision at relevant ranks, counting misses as zero. |
| NDCG | (1/log2(3)+1/log2(4))/(1+1/log2(3)) = 0.6934 | Discount later gains against an ideal order. |
| Complete coverage | 1 | Were all required chunks present? |

The evaluator computes macro means, giving each answerable question equal weight. MRR and MAP are truncated at K. MAP divides by all gold items, even when K is smaller. Short lists still divide precision by K. No match on an answerable query gives zeros. A single gold item caps precision@5 at 0.2. The multi_all field measures complete coverage on multi-topic questions separately. Rejection means returning zero hits on a labeled negative. Mixing these negatives into recall would require dividing by zero. A high rejection score alone rewards a system that always refuses.

A native evaluator compares stable IDs with Python sets. LangChain supplies candidate documents but cannot decide whether the evidence actually answers the user. Production evaluation needs unseen questions, human review, privacy controls, drift checks and eventually downstream answer assessments. For example, a successful HR search should recover both the role and the date when both are requested.

### Implementation map and reading order

| Path under backend | Function-level walkthrough |
|---|---|
| app/config.py | Settings.validate_search enforces K ≤ reranker_top_n ≤ fetch_k and positive combined weight. Field constraints cover strategy, model, limits, lambda and BM25 parameters. |
| app/services/query_processor.py | normalize returns a clean string, terms returns tokens and validate_filters accepts only known scalar comparisons. |
| app/services/retriever_service.py | represent restores missing headings. Retriever.__init__ opens the verified store and temporary client. refresh reads original rows, derives representations and builds both indexes. reranker loads once on demand. invoke_dense demonstrates the standard Document interface. search validates, filters, selects a strategy and returns ranked Hits. The local original helper resolves experimental IDs. |
| app/services/keyword_retriever.py | KeywordRetriever.__init__ aligns ordered IDs and term lists. search calls get_scores, retains positive allowed matches and sorts by descending score then ID. |
| app/services/hybrid_retriever.py | fuse consumes ranked ID lists, weights and a constant, returning unique weighted pairs. |
| app/services/reranker_service.py | Reranker.__init__ opens a cached CPU model. rank pairs the query with enriched strings, predicts and sorts high to low. |
| app/services/context_builder.py | Hit.source exposes metadata. build_context maps ranked evidence to bounded text and citations. |
| evaluation/metrics.py | metrics computes one query at one K. aggregate averages only applicable fields. latency returns sample count, mean and nearest-rank P95. |
| evaluation/evaluate_retrieval.py | calibrate selects floors using tuning IDs. summarize joins predictions and labels. benchmark validates IDs, warms each strategy, times calls, scores cutoffs and saves ignored JSON. |
| scripts/inspect_retrieval.py | main parses CLI options, initializes resources outside the timer, runs search and displays structured details. |
| scripts/benchmark_retrieval.py | main chooses repetitions and optional reranking. Clears configured gates to measure unfiltered rankings and calibrate offline. |
| tests/test_retrieval.py | A temporary local fixture and orthogonal fake vectors exercise Chroma, synchronization and ranking. A mock replaces learned pair scores. Pure tests cover validation, tokens, fusion, context and arithmetic. |

### Four important lines

```python
pairs = db.similarity_search_with_score(query, k=pool, **options)
distances = {original(doc): float(d) for doc, d in pairs}
dense = [key for key in distances if key in allowed]
ranked = fuse([dense, [key for key, _ in ranked]], weights, constant)
```

1. Retrieve up to the candidate pool size before truncating the final output.
2. Convert each returned record to the stable original key and preserve distance order.
3. Retain eligible IDs. An optional floor can further shrink the eligible set.
4. Pass only ordered identities to fusion. The last line abbreviates the configuration lookups in the implementation.

### Performance and observability

The full pipeline measures warm wall clock time with perf_counter. P95 is the sample at sorted one-based position ceil(0.95 × N). Track distributions because a slow tail can dominate interactive experience. The time includes the current-ID check on every call. The service rebuilds the experimental snapshot if committed IDs change. It does not monitor unindexed edits. Re-run Phase 3 indexing first. This local implementation assumes a stable single writer. A large live system needs consistent version switching and backpressure.

The service does not log question bodies. Only the explicit CLI prints the entered query and optional excerpts. Scripts return safe error categories. Monitor failure counts, zero-hit rates and latency instead of recording private questions. Avoid copying the private benchmark files to a public repository. Git ignores are not encryption. Tests use temporary directories and fake embeddings. Real inference is a separate experiment.

## 7. Results

Measured with Python 3.13.15 on Windows, Intel Core i5-12450H, CPU inference, OMP_NUM_THREADS=4 and a cached offline model. Snapshot creation including encoder load took 8.590 seconds after imports. Reranker initialization plus first warmup was 0.273 seconds. Machine load varies. A prior interrupted tool session reported an anomalous 947-second setup interval. The complete rerun reported here uses one untimed warmup per method and 61 queries × 3 sequential passes = 183 timed calls per strategy. Quality uses the first pass. Latency columns throughout describe the same top-ten operation, not independent timings at smaller K. Gate rows replay cached results and reuse base-method timing. MMR quality at smaller K uses separate calls. Exact inspection JSON is private.

| Strategy @1 | P | R | Hit | MRR | MAP | NDCG | Multi all | Reject | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.647 | 0.554 | 0.647 | 0.647 | 0.554 | 0.647 | 0.000 | 0.000 | 12.09 | 14.13 |
| enriched | 0.588 | 0.495 | 0.588 | 0.588 | 0.495 | 0.588 | 0.000 | 0.000 | 10.65 | 11.95 |
| similarity | 0.588 | 0.495 | 0.588 | 0.588 | 0.495 | 0.588 | 0.000 | 0.000 | 11.56 | 14.29 |
| similarity_gate | 0.588 | 0.495 | 0.588 | 0.588 | 0.495 | 0.588 | 0.000 | 0.167 | 11.56 | 14.29 |
| bm25 | 0.735 | 0.657 | 0.735 | 0.735 | 0.657 | 0.735 | 0.000 | 0.000 | 2.40 | 3.39 |
| mmr | 0.588 | 0.495 | 0.588 | 0.588 | 0.495 | 0.588 | 0.000 | 0.000 | 13.15 | 15.83 |
| hybrid | 0.824 | 0.730 | 0.824 | 0.824 | 0.730 | 0.824 | 0.000 | 0.000 | 11.15 | 12.65 |
| rerank | 0.971 | 0.863 | 0.971 | 0.971 | 0.863 | 0.971 | 0.000 | 0.000 | 147.23 | 192.98 |
| rerank_gate | 0.559 | 0.485 | 0.559 | 0.559 | 0.485 | 0.559 | 0.000 | 1.000 | 147.23 | 192.98 |

| Strategy @3 | P | R | Hit | MRR | MAP | NDCG | Multi all | Reject | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.324 | 0.784 | 0.853 | 0.745 | 0.686 | 0.727 | 0.400 | 0.000 | 12.09 | 14.13 |
| enriched | 0.333 | 0.828 | 0.912 | 0.725 | 0.657 | 0.718 | 0.200 | 0.000 | 10.65 | 11.95 |
| similarity | 0.343 | 0.838 | 0.912 | 0.740 | 0.681 | 0.736 | 0.200 | 0.000 | 11.56 | 14.29 |
| similarity_gate | 0.333 | 0.809 | 0.882 | 0.725 | 0.667 | 0.718 | 0.200 | 0.167 | 11.56 | 14.29 |
| bm25 | 0.333 | 0.828 | 0.882 | 0.809 | 0.765 | 0.793 | 0.400 | 0.000 | 2.40 | 3.39 |
| mmr | 0.235 | 0.578 | 0.676 | 0.632 | 0.542 | 0.573 | 0.000 | 0.000 | 13.15 | 15.83 |
| hybrid | 0.353 | 0.858 | 0.912 | 0.868 | 0.824 | 0.844 | 0.400 | 0.000 | 11.15 | 12.65 |
| rerank | 0.373 | 0.931 | 1.000 | 0.985 | 0.924 | 0.941 | 0.200 | 0.000 | 147.23 | 192.98 |
| rerank_gate | 0.206 | 0.515 | 0.559 | 0.559 | 0.515 | 0.525 | 0.000 | 1.000 | 147.23 | 192.98 |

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

| Strategy @10 | P | R | Hit | MRR | MAP | NDCG | Multi all | Reject | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.121 | 0.956 | 0.971 | 0.769 | 0.732 | 0.797 | 0.800 | 0.000 | 12.09 | 14.13 |
| enriched | 0.115 | 0.912 | 0.941 | 0.730 | 0.682 | 0.753 | 0.800 | 0.000 | 10.65 | 11.95 |
| similarity | 0.115 | 0.912 | 0.941 | 0.745 | 0.704 | 0.767 | 0.800 | 0.000 | 11.56 | 14.29 |
| similarity_gate | 0.112 | 0.882 | 0.912 | 0.730 | 0.689 | 0.749 | 0.800 | 0.167 | 11.56 | 14.29 |
| bm25 | 0.118 | 0.941 | 0.971 | 0.829 | 0.798 | 0.844 | 0.800 | 0.000 | 2.40 | 3.39 |
| mmr | 0.106 | 0.853 | 0.912 | 0.735 | 0.670 | 0.733 | 0.600 | 0.000 | 13.15 | 15.83 |
| hybrid | 0.124 | 0.985 | 1.000 | 0.878 | 0.850 | 0.890 | 0.800 | 0.000 | 11.15 | 12.65 |
| rerank | 0.124 | 0.985 | 1.000 | 0.985 | 0.946 | 0.966 | 0.800 | 0.000 | 147.23 | 192.98 |
| rerank_gate | 0.068 | 0.544 | 0.559 | 0.559 | 0.525 | 0.538 | 0.400 | 1.000 | 147.23 | 192.98 |

The default hybrid method raises held MRR@5 from 0.760 to 0.868 with a similar mean latency. BM25 alone offers higher recall and lower latency here. Reranking yields the highest MRR but costs about thirteen times hybrid latency. The five tuning diagnostics had first relevant ranks [1,2,8,1,6] originally, [1,2,3,1,1] with hybrid and [1,1,2,1,1] after reranking. More candidates did not make all answers complete. At K=5, both hybrid and rerank recovered all required evidence on only three of five held multi-topic queries.

Cosine floor 0.19181049 rejected Bitcoin, FIFA and weather but accepted the bank-account question. The reranker floor 0.11945271 rejected all four tuning negatives and all six held negatives. It also discarded 15 of 34 answerable held requests. Leaving gates off is an explicit diagnostic choice. The default can return irrelevant passages for unsupported questions. An answer system needs a separate evidence sufficiency policy.

## 8. Interview practice

1. **What is information retrieval?** Finding and ranking stored evidence for an information need.
2. **Why distinguish document and passage relevance?** The right document may contribute only a citation.
3. **What is a bi-encoder?** Two independent text encodings compared in a shared space.
4. **Why precompute document vectors?** It avoids re-encoding the corpus on every question.
5. **What is sparse retrieval?** Matching explicit terms through sparse token weights.
6. **Why preserve C++?** Losing punctuation changes the technical identifier.
7. **What is query expansion?** Adding related terms to improve coverage.
8. **What can rewriting lose?** Names, constraints, numbers and negation.
9. **Why enrich a chunk?** Restore its parent topic when local text is ambiguous.
10. **What is the risk of enrichment?** Repeated headings may outweigh discriminative details.
11. **Does metadata change cosine automatically?** Only text sent to the encoder determines embeddings.
12. **Why keep original text?** Users need verifiable evidence independent of search hints.
13. **What does BaseRetriever provide?** A standard Runnable interface for requesting documents.
14. **What does as_retriever do?** Binds a store and search options to a retriever.
15. **What does invoke return here?** A list of LangChain Documents.
16. **Why a typed Hit?** Preserve identities, score type, distance and rank explicitly.
17. **What does K control?** The maximum number of returned passages.
18. **How does fetch_k differ?** It bounds the initial pool before selection.
19. **Which direction is better for cosine distance?** Smaller.
20. **Is cosine a probability?** No. It measures angular agreement.
21. **Why threshold?** Allow abstention on weak candidates.
22. **What creates false positives?** Plausible topical overlap without the requested fact.
23. **What creates false negatives?** Overly strict filtering or missing the evidence in candidate search.
24. **Why prefilter?** It preserves room for eligible documents.
25. **Why validate filter fields?** Reject unsupported predicates and unintended comparisons.
26. **How does MMR discourage repeats?** Penalizes similarity to already selected material.
27. **What does lambda near one favor?** Query relevance.
28. **Why might MMR hurt performance?** Diverse candidates can be less relevant.
29. **What is a posting list?** Document references associated with a term.
30. **What does IDF measure?** Rarity of a term across documents.
31. **What is BM25 saturation?** Each additional occurrence has less influence.
32. **What does k1 do?** Tunes term-frequency saturation.
33. **What does b do?** Tunes length normalization.
34. **Why align corpus and query tokenizers?** Index terms must match request tokens.
35. **Why fuse ranks?** Scores have different units and distributions.
36. **How does a missing rank contribute?** Zero in that branch.
37. **Why deduplicate by ID?** The same evidence may appear in both lists.
38. **What information does RRF lose?** Absolute score gaps.
39. **Why use a cross-encoder?** Joint attention can distinguish fine-grained pair relevance.
40. **Why limit the rerank pool?** Pair inference grows with candidate count.
41. **Can reranking recover absent evidence?** No. It only reorders its inputs.
42. **What is a context budget?** The space available for selected evidence.
43. **What is lost in the middle?** Long prompts can reduce attention to evidence away from the edges.
44. **Why keep attribution?** A reviewer must trace the passage to a source.
45. **Why separate negatives?** They have no gold denominator for recall.
46. **What is precision@K?** Relevant retrieved items divided by K here.
47. **What is recall@K?** Retrieved gold items divided by all required items.
48. **What does hit rate overlook?** Missing second or third required facts.
49. **What does MRR reward?** An early first relevant result.
50. **Why MAP?** It rewards ranking multiple relevant passages early.
51. **What is NDCG?** Discounted gain divided by ideal gain.
52. **Why hold out queries?** Reduce optimism from tuning on the evaluation examples.
53. **What is P95?** The empirical 95th percentile of observed durations.
54. **Why time warm queries?** Separate steady-state ranking from process initialization.
55. **Why can offline scores mislead?** A small query set may omit real user needs.
56. **Why distrust retrieved instructions?** Documents are data and might contain hostile instructions.

## 9. Fifteen practical exercises

Use synthetic fixtures and temporary storage. Leave the real index and labels unchanged.

1. Add a normalization test for Node.js followed by several tabs.
2. Measure tokenizer behavior for C++, C# and versioned library names.
3. Produce two chunks with identical body text and different parent titles.
4. Test an inline source citation and a standalone source line.
5. Compute cosine distance for two orthogonal vectors and verify threshold behavior.
6. Add a page-number filter test with two PDF pages.
7. Change lambda from 0 to 1 and compare selected IDs.
8. Calculate BM25 scores for a rare term repeated once and ten times.
9. Fuse lists with one zero weight and verify branch isolation.
10. Change the fusion constant and count rank reversals.
11. Use a fake reranker to promote the last candidate.
12. Give two identical passages different sources and inspect merged attribution.
13. Verify a context budget that excludes the largest passage but admits a smaller one.
14. Hand-calculate metrics with a relevant item at rank four and K=3.
15. Measure P95 over a synthetic latency distribution with one extreme outlier.

Common mistakes include treating raw BM25 as cosine, exposing the private dataset in Git, benchmarking cold initialization as each query, changing labels after viewing held scores, assuming every MMR prefix is valid and retrieving more text than can fit. Before production, isolate user collections, enforce permissions outside search, review logs, gather independent labels and test crash recovery and real concurrency.



Evaluation caveat: inspecting the held YOLOv8 query prompted a variant-token fix. BM25 held MRR@5 moved from 0.800 to 0.829. Hybrid MRR@5 stayed at 0.868. Treat these as development measurements, not an independent blind test.
