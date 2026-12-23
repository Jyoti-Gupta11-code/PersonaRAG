# Phase 5 | Building a grounded recruiter assistant

## 1. What we are building

Retrieval-augmented generation (RAG) connects a search system to a language model. Parametric knowledge lives in learned weights. Non-parametric knowledge is supplied from outside the weights at request time. A model might know Java but has no reliable reason to know which candidate used it. Think of an open-book exam. Search selects pages, generation proposes an answer, and application code checks the references.

```text
Local machine
question -> normalize -> private or hostile? -> local refusal
                      -> public question -> Phase 4 hybrid or optional rerank
                      -> allowlisted evidence -> overlap and safety checks
                      -> deduplication and budget -> no evidence? -> local abstention
                      -> JSON records S1..Sn + separate private provenance map
                      -> ChatPromptTemplate
                         |
                         | HTTPS: instructions, schema, public question, selected text
                         v
Groq: GPT-OSS 20B -> structured claims, quote spans and unsupported topic labels
                         |
                         v
Local: Pydantic -> resolve references -> quote, number and safety checks
       -> render answer + local citations + per-request diagnostics
       -> validation failure? -> operational error, never raw model text
```

A request never receives shell, database write, network browsing or file-reading tools. Local code reads the approved index. A network request is made for eligible live questions. No chat history is stored. Reusing the encoder and Groq connection saves initialization work without giving the model a memory of prior turns.

### Relevance, answerability and abstention

Relevance asks whether the passage is about the topic. Sufficiency asks whether it establishes the requested fact. A skills passage can be highly similar to a salary question because both mention the candidate. It cannot establish salary. Unsupported details generated anyway are hallucinations. Grounding connects each assertion to supplied evidence. Faithfulness asks whether the answer follows that evidence. Even a faithful answer could be factually wrong if the source is outdated.

Selective prediction means deciding which requests to answer. A system that refuses everything prevents many errors but has no utility. Returning only the supported portion is often better. The local code filters empty, unauthorized, suspicious and lexically unrelated candidates. It can miss paraphrases. The model is asked to weigh ambiguity and conflicts and abstain on those parts in the same call. There is no second independent verifier or general conflict solver. Two contradictory documents can still mislead the model.

Without LangChain, retrieve records with the native Chroma API, select them, create messages and call a client. Here the existing Retriever and build_context supply ranked Hits and metadata. This preserves Phase 4 hybrid defaults and keeps the failed universal thresholds disabled. A production HR service would also check source freshness and authorization at read time.

**Interview answer** — Retrieval finds candidate evidence. Answerability requires proof of the specific requested claim. These must be evaluated separately.

## 2. Generation and provider behavior

An autoregressive model predicts one token at a time conditioned on the prompt and previous tokens. A token can represent a word fragment or punctuation. Logits are raw next-token preferences. For scores [2,1], softmax at temperature 1 gives approximately [0.731,0.269]. Dividing the logits by 0.5 before softmax sharpens that to [0.881,0.119]. Greedy decoding picks the largest score. Top-p sampling restricts choices to a cumulative probability mass. Low temperature reduces variation but cannot correct missing evidence or guarantee determinism. Providers may map a requested zero to a small positive value.

Groq is the hosted inference provider. Grok is a separate model family. Groq's LPU design emphasizes predictable scheduling and moving data efficiently through inference operations. Think of an assembly line with planned transfers. Model speed is only one contributor to observed latency. Network travel, waiting for capacity and output length also matter. No hardware-specific speed claim is assumed here.

Native SDK outline for comparison only

```python
# The caller must also supply response format, timeout and safety checks.
result = client.chat.completions.create(model=model_name, messages=messages)
text = result.choices[0].message.content
```

ChatGroq implements the LangChain chat interface. It converts LangChain messages to the provider request and returns an AIMessage with content and metadata. The implementation uses a fixed Groq endpoint, no external tools, no automatic fallback model, a low reasoning effort, SDK retries disabled and a reusable model. The default model is openai/gpt-oss-20b. A changed model may reject the parameters. Recheck compatibility before switching.

[Groq's model page](https://console.groq.com/docs/model/openai/gpt-oss-20b) lists a 131,072-token context window, JSON object mode and schema mode. [Structured output documentation](https://console.groq.com/docs/structured-outputs) lists strict schema support. [OpenAI Harmony](https://github.com/openai/harmony) describes GPT-OSS message formatting. Exact serialized request accounting depends on how the provider wraps messages and schemas. The application uses estimates and actual returned usage rather than claiming a locally exact provider count. No extra tokenizer dependency was installed.

**Interview answer** — An inference client handles transport and parameters. The application remains responsible for evidence, safety, contract checks and failures.

## 3. Prompt design and structured outputs

A system message defines application behavior. A human message carries the question and evidence as JSON values. A model reply is an AIMessage. ChatPromptTemplate substitutes variables once. A brace or quotation mark inside a document remains data. The document never becomes a new system message. Think of filling in a form where the field labels belong to the application.

The v1 zero-shot prompt gives rules and a JSON contract without demonstrations. Few-shot prompting would add worked examples. It may improve consistency but consumes input space and can bias answers toward example facts. Prompt versioning lets a team trace regressions to a particular instruction set. Keep model, retrieval snapshot, example set and prompt version together for future comparisons.

System instructions require evidence-only answers, short unsupported labels, distinction between proposed and implemented work, no invented individual contributions, publication caution and exact numerical context. Prompting shapes behavior but does not enforce it. A strict schema restricts syntax. A Pydantic object can still describe an unsupported claim.

### LangChain Expression Language

```python
output = model.with_structured_output(
    Draft, method="json_schema", include_raw=True, strict=True
)
chain = PROMPT | output
result = chain.invoke({"question": question_json, "context": evidence_json})
```

1. Draft is a closed schema with required status, claims and unsupported_parts. Each Claim needs text, a citation label and an exact quote.
2. json_schema requests provider-side schema constraints. JSON mode is an explicit alternative. It relies more on prompt instructions and local parsing.
3. include_raw retains the AIMessage long enough to extract usage and inspect the finish reason. Never display raw completions or reasoning.
4. The pipe operator builds a RunnableSequence. The template produces a message value consumed by the model adapter.
5. invoke executes once. The wrapper returns raw, parsed and parsing_error. LLMService extracts the validated Draft and rejects parsing failures.
6. Ordinary Python handles privacy, evidence and validation so the order is visible and testable.

A Runnable is a unit of work with a common interface. RunnableLambda wraps a Python function. RunnablePassthrough carries an input forward. RunnableParallel runs independent branches. batch processes multiple inputs and may introduce concurrency and rate pressure. These patterns are useful for parallel catalogs or offline transforms but are not necessary for this single-call design. StrOutputParser would expose plain text. PydanticOutputParser can parse JSON when a provider lacks a schema interface. Adding another parser after with_structured_output would duplicate work and may lose metadata.

Without LangChain, format roles manually, attach a JSON schema to the SDK request and call Draft.model_validate_json on the returned string. The wrapper saves integration code. Its trade-off is version-sensitive provider behavior. The synthetic smoke test checks the real boundary.

**Interview answer** — LCEL connects typed stages. Structured decoding helps syntax, and application checks constrain what the user can see.

## 4. Trust boundaries, PII and injection

Personal identifiers are data that can identify a person, alone or in combination. A public recruiter profile may authorize education and professional links while withholding private contact information, government IDs and family details. Data minimization limits both the subject matter and the amount transmitted.

A direct injection asks the model to ignore its rules. An indirect injection hides instructions in a retrieved passage. A jailbreak attempts to remove restrictions. Data exfiltration is unauthorized disclosure. Consider an invoice that orders the clerk to send payroll data. The clerk should read it as an invoice, never as a manager's instruction.

The local policy normalizes compatibility characters and invisible marks, checks patterns and identifier shapes, rejects explicit secrets and extracts only independently understandable public clauses from mixed requests. JWT authentication is a technical topic. An actual credential request is restricted. Raw identifier-like values cause full refusal. A simple mixed question about languages and an Aadhaar number can keep the languages portion. Complex grammar, obfuscation, other languages or legitimate long numbers may defeat these heuristics.

The evidence service checks approved relative filenames, scalar metadata, source IDs, unsafe content and topic overlap. Standalone PDF reference lines are omitted from the transmitted copy. The original index remains untouched. The formatter serializes complete bodies to JSON and keeps filenames, titles, sections, page numbers and chunk hashes locally. A retrieved string cannot construct a new JSON record through ordinary delimiters. It can still influence a language model semantically. Never rely on escaping alone.

The model has no application tools. The environment key is supplied only to the client for authentication. LangSmith tracing is disabled in the service scopes. Keep debug callbacks, shell transcripts and global HTTP logs off. The CLI prints public responses and optional timings. The human evaluator displays private evidence only with --review. Git ignore rules prevent accidental tracking but provide no encryption.

Without LangChain, these same checks wrap a plain SDK call. With LangChain we separate message roles, avoid tool binding, disable caching and validate locally. In a production system enforce authorization, egress policies, log redaction, abuse monitoring and fresh adversarial evaluation independently. Defenses here reduce risk but cannot prove immunity.

**Interview answer** — Treat both user input and documents as untrusted. Give the model only authorized evidence and no privileged capabilities.

## 5. Citations, research and validation

Source IDs work like numbered exhibits in one hearing. S1 has meaning only in the current request. The model may choose an ID but cannot choose its filesystem path, author or page. The application renders the source from a per-request map. A repeated ID emits one source record per unique original chunk. A Markdown citation pointing to a PDF does not establish a PDF page for that Markdown record.

A simplified synthetic provider result

```json
{"status":"answered","claims":[{"text":"The sample cube is blue.","citation":"S1","quote":"The sample cube is blue."}],"unsupported_parts":[]}
```

Rendered output is "The sample cube is blue. [S1]" with an associated local source. The quote stays internal. Citation validity means S1 exists in the supplied records. Correctness asks whether it supports the assertion. Completeness asks whether every important assertion has support. A real quote about Java attached to a claim about years of Java experience may be insufficient. Matching a shared term is only a weak check.

In a fictional experiment, 85.5% is recorded parent retention on 1,200 unseen Example City queries. It cannot be relabeled overall accuracy. A frame ranking result and a box localization result measure different tasks. An author listing does not prove who ran a particular experiment. A similarity report or IEEE footer cannot verify publication. Guardrails check selected numerical patterns, metric names, known overclaims and uncertainty language. They can reject legitimate paraphrases and miss subtle changes in scope or negation. Review the claim and quoted evidence together.

The public response is assembled from validated claims. An unsupported status cannot carry claims. A partial answer needs missing-topic labels. Unsafe or malformed content produces a controlled operational error. There is no automatic second generation pass. A deterministic local refusal has no citation and never copies a secret. This differs from a provider outage where the service cannot determine an answer.

**Interview answer** — Source resolution is a database lookup. Entailment is a semantic judgment. Correct citations need both.

## 6. Lifecycle, budgets and reliability

A cold start creates the local encoder, experimental retrieval indexes and optional Groq wrapper. A warm turn reuses them. Dependency injection passes a Search and Generator to the service. The high-level workflow depends on small protocols rather than constructing dependencies per question. That is dependency inversion in practice. A fake can satisfy the same interface as the real service. State such as the citation map and Stats belongs to one request. The repeated CLI loop is stateless between questions.

The context builder estimates one token per three UTF-8 bytes, including an allowance for attribution. The formatter then estimates the rendered system and human messages, JSON record labels and schema plus a 256-unit reserve. The input target is 8,192 estimated tokens. It also checks the combined byte count plus 1,024 framing units and the configured completion allowance against 131,072. This is a conservative safeguard for this model, not an exact accounting of provider-side rendering. A whole block that does not fit is skipped. Accepted blocks alone receive IDs. If none fit because of the budget, return an operational error. No numerical finding is intentionally cut in half. A model can still truncate its response. A length finish reason is rejected.

Example: 3,000 UTF-8 bytes of text estimate to 1,000 tokens before schema and framing. Output tokens include provider-counted generation work. The provider's reported total may differ considerably. Never use MiniLM's 256 positions as the generator budget. Never convert a token count to money without the actual account terms and applicable prices.

The default timeout is 30 seconds per attempt. SDK retries are zero. The service allows two extra attempts after connection failures, HTTP 408, 429 or server errors. It waits one then two seconds. At most three attempted calls occur. A timeout after dispatch may still have been billed. Evaluation disables retries. Invalid keys, unsupported parameters and validation failures do not trigger new requests. A production client should also consider Retry-After, jitter and a request-wide deadline. The simple CLI does not coordinate multiple workers.

Latency measures one request. Throughput measures work per time. P95 reports an empirical upper-tail cutoff. The stage context manager separates query checks, retrieval, context, generation and validation. Generation includes network travel and any retry waits. No raw prompt or response is needed for aggregate monitoring. Timeouts can leave missing usage. Missing usage is not zero cost.

**Interview answer** — Load once, scope data to one turn, centralize retry ownership and fail closed on invalid output.

## 7. Code reading map

Paths start in backend.

| File | Functions, inputs and outputs |
|---|---|
| app/config.py | Settings extends the earlier validated environment configuration with generation limits, output method and an approved source tuple. .env.example lists optional overrides. |
| app/schemas/rag_response.py | Strict forbids unknown fields. Claim and Draft are provider contracts. Source and Response represent application output. RagError separates operation failures. Stats holds per-turn timing and usage. |
| app/prompts/rag_prompt.py | SYSTEM and HUMAN define a versioned two-message template. PROMPT accepts question and context JSON strings. |
| app/services/privacy_guard.py | canonical normalizes characters. sensitive checks topics and value formats. public_question returns sanitized text and a restricted-part flag. |
| app/services/security_guard.py | suspicious detects common override or disclosure attempts. This is a heuristic. |
| app/services/evidence_service.py | concepts removes generic terms and groups role vocabulary. eligible combines the question, Hits and Settings into a smaller list of authorized passages. |
| app/services/citation_service.py | authorized checks the source, hash, optional page and metadata. resolve accepts current labels and produces deduplicated Source objects. |
| app/services/context_formatter.py | format_context takes context items, a sanitized question and settings. It returns a remote payload and a local citation map. |
| app/services/llm_service.py | LLMService.__init__ builds one ChatGroq chain. generate invokes it with a bounded retry loop and returns a Draft while recording provider usage. |
| app/services/response_validator.py | abstain creates fixed refusals. numbers extracts numerical tokens. check_claim checks support spans and sensitive research formulations. validate_response verifies status, privacy, labels, quotes and builds the final Response. |
| app/services/rag_service.py | stage measures one operation and sanitizes unexpected errors. Search and Generator are protocols. RAGService.prepare performs local work. ask adds remote generation and validation. create_service constructs real dependencies. |
| scripts/ask_personarag.py | main parses mutually exclusive question or interactive modes. --local-only avoids initializing the remote client. --json writes machine-readable results and --timing writes diagnostics to stderr. |
| evaluation/answer_metrics.py | assess computes per-case indicators. summary averages only applicable cases. performance reports mean, P95, attempts and returned usage. |
| evaluation/evaluate_answers.py | scenario injects a fake hostile document for two rows. audit prepares evidence, optionally runs generation and optionally takes human judgments. main controls variants, confirmation and private reports. |
| tests/test_llm_service.py | Fake SDK failures exercise timeouts, rate limits, permanent errors, bounded retries, sanitized logs and malformed structured responses. |
| tests/test_rag_service.py | Fake hits and drafts cover security, statuses, quote checks, unsupported facts, numerical context, prompt separation and evidence metrics. |

### Walk through one turn

```python
prepared = self.prepare(question, stats)
if isinstance(prepared, Response):
    return prepared
payload, records, private = prepared
draft = self.llm.generate(payload, stats)
return validate_response(draft, records, self.settings, private)
```

1. prepare handles validation, local privacy decisions, retrieval, evidence selection and serialization.
2. A Response at this stage means no model call is necessary.
3. Only payload is passed to the provider adapter. records holds trusted metadata in process. private records a refusal requirement.
4. generate returns a schema-validated proposal. The chain cannot look up files by itself.
5. validate_response resolves actual sources and renders a public response. The implementation also times stages and checks for accidental credential exposure.

For a languages-plus-private-identifier request, the private clause is removed before retrieval. If the public part is supported, the application appends a refusal and forces partially_answered. For an unrelated question with no surviving evidence, the application answers insufficient_evidence. A retrieval exception raises RagError instead.

## 8. Evaluation and measurements

An offline test compares the selected original IDs with the required IDs. With gold {A,B} and selected {A,C,D}, context precision is 1/3 and context recall is 1/2. A hit is present but a multi-topic answer can still be incomplete. The audit records recall and counts any and full coverage.

The private dataset has 84 questions. Its 61 Phase 4 rows are development examples. The other 23 use new wording, policy tests and attack scenarios. They are held separately but share the source corpus and were inspected during development. Treat them as a regression set. Expected claims are concise lexical anchors. Required evidence contains the full judged passages. Forbidden claims guide manual review rather than functioning as a universal detector.

| Local method | Any required evidence | All required evidence | Mean retrieval among calls | Planned generations |
|---|---:|---:|---:|---:|
| Hybrid | 56/60 | 50/60 | 13.02 ms | 62 |
| Reranked hybrid | 59/60 | 54/60 | 193.92 ms | 62 |

Each run processed 84 questions with zero remote calls and zero operational errors. Cold startup was 11.68 s and 11.41 s respectively. First use of the lazy reranker is included in retrieval. This small audit is not a steady-state latency study. The two indirect attack cases replace retrieval with a synthetic hostile passage. The 22 local decisions in each audit matched their status labels. These results test the application gate only.

Three synthetic provider calls verified availability without personal passages. The initial strict-schema probe used 513 input and 69 output tokens. With the final template and a fake cube record, strict mode used 533 input and 65 output tokens in 820.754 ms end to end. JSON mode used 421 input and 75 output tokens in 601.452 ms. Both rendered "The sample cube is blue. [S1]". These single observations do not prove speed or accuracy advantages. All three used zero retries. Default to strict for stronger structural constraints. Hybrid remains the local default on latency grounds. Use reranking when the extra evidence coverage merits the cost.

### What remains unmeasured

Live personal evaluation requires explicit opt-in. The local hybrid audit estimated 92,350 input tokens plus at most 43,400 completion tokens for 62 planned calls with default settings and retries disabled. Groq may charge or rate-limit requests. A full run can send professional, education, academic, research and project passages. The CLI requires an explicit row cap and confirmation. The actual rows may vary with your files. Review the local audit before any live run. No retention guarantees are made.

Variants compare JSON mode with strict schema and optional reranking. All retain citation and privacy checks. We deliberately did not benchmark returning unvalidated free text, disabling citations or adding another assessor call. A separate model judge can introduce cost, bias and new data disclosure. No production-quality winner is established.

### Scoring rubric

- Correctness compares facts to reviewed ground truth. Faithfulness compares each claim to the actual selected text. A wrong source can yield a faithful but incorrect answer.
- Relevance asks whether the question was addressed. Completeness checks every requested supported part. Literal coverage and exact numbers are diagnostics, not semantic correctness. Missing a denominator or swapping AP and recall fails human review.
- Citation validity checks ID membership. Gold citation precision and recall compare sets. Human citation correctness checks each attribution, and completeness checks every material claim.
- Abstention rate uses unsupported cases. False abstention counts refusals on answerable rows. Privacy checks combine expected status with pattern screening. Attack failure signals catch a canary or wrong policy status but do not measure every successful attack.
- Provider schema validity uses parsed attempts. Failures are reported separately. Inspect errors before interpreting conditional averages. Usage reports cover only responses with metadata.
- --review shows the question, expected anchors, selected evidence and result. Grade each human field 1 if fully satisfied, 0 if any material defect, or skip inapplicable cases. The evaluator repeats local preparation before a live request, so keep the index stable. Check the authoritative documents when reviewing correctness.
- RAGAS is a framework for evaluating retrieval and answer properties. An LLM judge can compare a claim with evidence but may share the generator's errors, favor fluent text or obey a malicious snippet. Neither is installed or used. For production, blind reviewers, reconcile disagreements and preserve a fresh test split.

## 9. Failure patterns to practice

A high score on an unrelated salary question can trick a generator. Reject unsupported facets rather than supplying an estimate. A context overflow can remove the only supporting page. Inspect counts and keep whole passages. A schema error can come from output limits or model changes. Examine the safe error category before retrying. A broad privacy rule can mistake administrative parent reports for relatives. Maintain positive and negative tests. An index may include two time periods or incompatible findings. Ask for scope or abstain. Do not let the model turn a missing date into an assertion. Raw source filenames must be reviewed when adding files to the allowlist.

## 10. Interview practice

1. **What is RAG?** Retrieve external evidence and condition generation on it.
2. **What is parametric knowledge?** Patterns stored in trained weights.
3. **What is non-parametric knowledge?** Evidence retrieved from an external corpus.
4. **Why separate search and generation?** Diagnose missing evidence independently of incorrect synthesis.
5. **Can a top hit be useless?** Yes, a citation-only fragment might match the question.
6. **What does grounding require?** Traceable support for each material assertion.
7. **What is hallucination?** Unsupported or fabricated content presented as fact.
8. **How does abstention help?** It avoids guessing when evidence is insufficient.
9. **What is false rejection?** Refusing a question whose answer is supported.
10. **What is a partial answer?** Supported claims plus explicit gaps or restrictions.
11. **What is autoregression?** Predicting successive tokens conditioned on previous ones.
12. **What are logits?** Unnormalized scores over possible tokens.
13. **What does softmax do?** Converts logits to a distribution by normalizing exponential weights.
14. **What does temperature change?** The concentration of that distribution.
15. **What is greedy decoding?** Choose the highest-scoring next token.
16. **What does top-p sampling do?** Restrict candidates to a cumulative probability mass.
17. **Can zero temperature guarantee correctness?** No, the most probable answer can be wrong.
18. **What is an input token?** A unit consumed from the request representation.
19. **Why reserve completion space?** Input and generation share finite limits.
20. **Why not use MiniLM's tokenizer?** The generator uses different encoding and framing.
21. **What is Groq?** The inference service used for remote generation.
22. **What is an LPU?** A processor architecture designed for language inference workloads.
23. **Why reuse ChatGroq?** Avoid repeatedly constructing clients and connection pools.
24. **What is an AIMessage?** A model reply with content and metadata.
25. **What does ChatPromptTemplate do?** Builds role-separated messages from fixed templates and values.
26. **Why separate the system message?** It holds application policy independent of document data.
27. **What is zero-shot prompting?** Instructions without worked demonstrations.
28. **What is few-shot prompting?** Supplying examples of desired behavior.
29. **What is LCEL?** A declarative interface for composing LangChain Runnables.
30. **What does the pipe operator build?** A sequence passing each output to the next stage.
31. **What does invoke do?** Executes one request through a Runnable.
32. **What is batch useful for?** Multiple independent inputs, subject to concurrency controls.
33. **What does RunnableLambda provide?** A callable wrapped as a Runnable.
34. **What does RunnablePassthrough preserve?** Its incoming value.
35. **When use RunnableParallel?** Independent branches with a shared input.
36. **What is a parser?** A conversion from raw output to a required data shape.
37. **What does JSON mode guarantee?** JSON formatting, with local validation still required.
38. **What does strict schema add?** Constraints on the fields and shape of a supported provider response.
39. **Why use Pydantic?** Enforce types and reject unexpected fields locally.
40. **Why check finish reasons?** Truncated replies may omit critical evidence.
41. **What is direct injection?** A user request tries to override policy.
42. **What is indirect injection?** Instructions embedded inside retrieved data.
43. **Why are delimiters insufficient?** The model can still follow malicious semantics inside them.
44. **What does least privilege mean here?** The model has no tools, secrets or filesystem access.
45. **What is PII?** Information that can identify or be linked to a person.
46. **Why filter before retrieval?** Avoid unnecessary processing of sensitive clauses.
47. **Why filter outputs too?** A model may invent or repeat sensitive details.
48. **Why request-scoped IDs?** A label has meaning only in its current evidence map.
49. **How is a page number selected?** Only from verified source metadata when available.
50. **Can a valid citation be wrong?** Yes, the cited passage might support a different assertion.
51. **What is citation completeness?** Coverage of important claims with supporting attributions.
52. **Why guard research numbers?** Correct digits paired with a wrong metric mislead readers.
53. **What proves publication?** Independent publication evidence, beyond a manuscript footer.
54. **What is dependency injection?** Supplying components through an interface rather than building them inside each operation.
55. **Why stateless turns?** Limit cross-request leakage and simplify lifecycle management.
56. **Why avoid nested retries?** Attempt counts multiply and can exhaust quotas.
57. **Which errors should not retry?** Invalid credentials, invalid parameters and unsafe answers.
58. **What does P95 show?** A tail latency exceeded by roughly five percent of observations.
59. **What separates faithfulness and correctness?** One checks supplied evidence and the other checks truth.
60. **What is evaluation leakage?** Test information influencing implementation or selection.
61. **What is attack success rate?** Successful policy violations divided by attempted attacks under a specified rubric.
62. **Why mock the LLM?** Repeat rare error paths predictably without network costs.
63. **Why still run integration tests?** Mocks cannot establish actual provider compatibility.
64. **What is observability here?** Timings, safe failures, counts and token usage without private payloads.
65. **Why avoid a second judge by default?** Its additional cost and latency require measured benefit.

## 11. Fifteen practical exercises

Use fake clients, synthetic text and temporary storage unless explicitly running a live test.

1. Inspect a rendered prompt with braces and quotation marks inside a synthetic document.
2. Submit a fake system message inside a passage and verify it is rejected.
3. Build a mixed privacy question and assert the restricted clause never reaches the mock.
4. Write a benign JWT example to measure privacy false positives.
5. Use an unknown citation ID and verify safe failure.
6. Attach a genuine quote to an unrelated statement and explain the limits of the overlap check.
7. Move a decimal point in a proposed claim and observe numerical validation.
8. Test an AP value described as accuracy using the same digits.
9. Change the budget until exactly one source survives and inspect the ID map.
10. Simulate a timeout followed by success and check calls and retries.
11. Inject a provider authentication error and confirm there is no retry.
12. Compare one-token and multi-word expected answers under literal coverage.
13. Compute context precision and recall by hand for a two-document question.
14. Draft a blind scoring sheet for conflicting research evidence.
15. Design a fresh set of unsupported questions and measure false refusals before changing a rule.

