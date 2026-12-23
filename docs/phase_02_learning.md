# PersonaRAG | Phase 2 learning guide

## Follow one piece of evidence

Imagine a question about the tools used in a project. A language model may know
what Git is but cannot reliably know which team used it. Retrieval-augmented
generation (RAG) supplies relevant evidence when answering. This phase ends
with pieces of evidence in memory. No question is answered yet.

```text
Settings -> discover files -> choose loader -> Document list
          -> validate nonblank text -> clean -> check again
          -> split each document -> indexed Documents -> local report
```

Try this synthetic input in a temporary folder from backend in PowerShell.
The environment change lasts only inside the child process.

```powershell
$demo = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid()))
Set-Content (Join-Path $demo projects.md) "# DemoProject" -Encoding utf8
.\.venv\Scripts\python.exe -c "import sys; from pathlib import Path; from app.config import Settings; from app.services.document_processor import process_documents; r=process_documents(Settings(knowledge_base_path=Path(sys.argv[1]))); print(r.chunks[0])" $demo
```

Expected fields for the one 13-character chunk

```python
Document(page_content="# DemoProject", metadata={
    "source": "projects.md", "file_name": "projects.md",
    "file_type": "md", "chunk_index": 0
})
```

## File and function map

All paths below start in backend. Read the orchestrator first, then open each helper.

| File and contract | Job and decision |
|---|---|
| app/config.py, Settings() | Reads environment and .env. resolve_path(path: Path) -> Path anchors relative directories at backend. validate_overlap() -> Settings checks the relationship after field validation. |
| .env.example, requirements.txt | Document optional values and install the Python packages. Keep actual secrets in .env. |
| app/services/document_loader.py, discover_files(root: Path) -> list[Path] | Walk nested folders, exclude dot paths and file symlinks, sort for repeatable output. Missing root raises FileNotFoundError. |
| Same file, load_documents(path: Path, root: Path) -> list[Document] | Choose a loader by suffix and replace machine-specific metadata with relative labels. |
| app/utils/text_cleaner.py, clean_text(text: str) -> str | Normalize control characters, line endings, trailing whitespace and blank lines. |
| app/services/text_splitter.py, split_documents(documents: list[Document], settings: Settings) -> list[Document] | Split one page or file at a time. Add zero-based chunk_index to each copy. |
| app/services/document_processor.py, process_documents(settings: Settings) -> ProcessingResult | Coordinate the steps. The dataclass holds discovered, failed and skipped file counts, loaded usable document count and chunks. |
| scripts/inspect_documents.py, main() -> int | Parse --preview, print the summary and return exit status 0, 1 or 2. |
| tests/test_documents.py | A pytest fixture supplies temporary settings. Parametrized tests rerun one check with several inputs. PdfWriter creates a blank page and a text page locally. |

## Engineering concepts

### 1. Knowledge bases and ingestion

A knowledge base is a maintained collection of evidence. Think of a binder
with training records. A spreadsheet row with fixed name and date columns is
structured. A paragraph describing the course is unstructured. Markdown
headings provide some structure without a fixed schema.

Ingestion turns those sources into a common representation. Here pathlib finds
files, then LangChain produces documents. A manual alternative is a loop over
Path.rglob with one dictionary per file. A production help desk might refresh
approved policy files after each release and remove withdrawn versions.
External sources can change without retraining the model, but stale or
contradictory sources still lead to bad answers.

**Interview answer** - Ingestion prepares evidence. Retrieval later selects
the evidence relevant to a question, and generation uses it to answer.

### 2. Loaders, abstraction and PDF extraction

An abstraction gives different operations the same calling convention.
Think of opening different books to read a page. TextLoader decodes bytes
using UTF-8 with optional BOM. Markdown remains plain text with headings.
PyMuPDFLoader reads PDF page objects, maps encoded glyphs to text and orders
the extracted spans. A scanned page may contain only pixels. A two-column
resume can also produce lines in an unexpected order.

The common load() method materializes a list of Documents. Our PDF mode gives
one per page before filtering. When the native import fails, PyPDFLoader uses
a different parser. A damaged file is reported independently. A production
archive might send image-only pages for separate OCR review. We only warn.

```python
# Equivalent starting points for a UTF-8 text file
text = path.read_text(encoding="utf-8-sig")
documents = TextLoader(str(path), encoding="utf-8-sig").load()
```

Manual reading has fewer dependencies. Loaders reduce custom conversion code
but inherit library behavior and maintenance risks. The requested loaders
live in langchain-community, which emits a retirement warning. Keep the
adapter small so it can be replaced. Both tested PyMuPDF versions were
blocked by Windows Application Control here. Only the fallback ran locally.

**Interview answer** - A loader hides format-specific parsing behind a list
of Documents. That interface does not guarantee correct reading order.

### 3. Document objects and metadata

A library card records where a book belongs. Similarly, page_content is the
text to process and metadata is a dictionary describing its origin. A plain
Python alternative is {"text": text, "source": name}, but every consumer
must agree on the keys. LangChain's Document lets split_documents copy labels
onto each piece without a custom adapter at each stage.

A support system can filter to PDF manuals, cite a page, and trace a wrong
answer to outdated text. Use source plus one-based page_number when present
plus chunk_index to locate a piece in this run. A page index restarts at
zero for its first chunk. Paths and indices change after moves or edits.
Metadata helps audit answers but can reveal private filenames. Share only
necessary fields. A citation still needs verification against the text.

**Interview answer** - Standard objects separate content from provenance.
The same splitter can process a resume page or a Markdown note.

### 4. Validation and preprocessing

Cleaning removes extraction noise before it consumes space. Think of tidying
a photocopy while keeping handwritten annotations. A blank line between
sections is useful. Ten blank lines waste a chunk budget. Python replacements
normalize CRLF and CR to LF, a regular expression strips unwanted controls,
rstrip removes line-end whitespace and repeated blank lines collapse.
The processor checks content before and after cleaning. LangChain receives
the result in page_content. The cleaner needs no framework.

A production importer could compare extracted headings to the original page.
Removing punctuation would turn C++ into C and change the evidence. Preserving
indentation helps lists but trailing-space Markdown breaks can disappear.
The splitter can also trim whitespace at chunk edges.

**Interview answer** - Normalize accidental variation while protecting
meaningful distinctions. Test both removed noise and preserved content.

### 5. Chunking, limits and retrieval quality

Chunking divides long text into passages. Imagine looking up one recipe in
a cookbook. A whole chapter includes distracting material, and a single
ingredient omits instructions. A production search team might compare
whether the correct recipe appears in the first five results for a labeled
question set. No retrieval runs in this phase.

| Method | How it works | Trade-off and example |
|---|---|---|
| Fixed size | Slice every N characters, moving by N minus overlap. | Cheap and predictable for logs. Can cut a name in half. |
| Recursive character | Try paragraphs, lines, spaces, then characters on oversized spans. Merge small spans within budget. | Keeps many sentences together cheaply. A topic change without a separator can be missed. |
| Semantic | Compare the meaning of neighboring sentences and cut at large topic changes. | Useful for mixed-topic transcripts. Requires more compute, threshold tuning and often a model. Theory only. |

Our RecursiveCharacterTextSplitter uses Python len, with a 500-character
budget and 100-character target overlap. Overlap repeats context at boundaries
but increases duplication. It can be shorter or absent when complete spans
do not fit. With size 5 and overlap 2, ABCDEFGH becomes ABCDE and DEFGH.
A manual fixed-window equivalent for this example is text[:5] and text[3:8].
Only recursive splitting is implemented.

Tokens are model-specific units such as word fragments. Characters count
Unicode code points. Code and unusual spellings can require many tokens.
A character limit cannot guarantee a model token limit. Before embedding
in a future phase, measure with the target tokenizer to avoid truncation.
Very short pieces lose context. Large pieces mix topics and cost more to
read. Choose settings by testing answer evidence, not by length alone.

**Interview answer** - Size balances specificity against context. Overlap
reduces boundary loss at the cost of repeated text. It is a target here.

### 6. Pipelines, modularity and configuration

A pipeline passes one stage's result to the next, like a kitchen where one
person prepares ingredients and another cooks. Separation of concerns keeps
parsing independent of reporting. Modularity makes a parser replaceable.
Single responsibility means a change in cleaning rules belongs in the cleaner.

Plain Python coordinates the LangChain calls. Settings supplies validated
integers before the splitter is built. A manual guard would check
0 <= overlap < size. Pydantic also converts environment strings and checks
defaults. A production batch job can change settings without editing code.
Extra modules require navigation but let tests exercise one stage in isolation.
The current pipeline keeps all chunks in memory, suitable for small collections.

**Interview answer** - Each stage has a clear input and output. This makes
changes local and failures easier to reproduce.

### 7. Exceptions, logging and testing

An exception signals an operation could not finish. A log records what
happened. A librarian can flag a damaged book and continue cataloguing.
Here a missing root or invalid window stops the run. Loader exceptions are
caught per file because parser types vary. A production worker might quarantine
bad sources, count repeated failures and alert the owner. A broad catch can
hide a bug, so it covers only the loader call. A nonzero exit signals failure
even when other files worked.

Python logging records relative names and error categories. Avoid printing
raw exceptions or settings because they may contain private values. Parser
libraries may emit their own diagnostics. The CLI handles presentation.
Pytest checks real LangChain outputs using disposable inputs. A manual spot
check is useful for layout but cannot reliably catch regressions. Synthetic
tests are repeatable but do not represent every real PDF.

**Interview answer** - Fail early on invalid global configuration, isolate
bad records, preserve diagnostics and test the failure paths offline.

## 20 interview questions and answers

1. **Why external knowledge?** Private or recently updated facts may be absent from training.
2. **What is structured data?** Records with predictable fields, such as course and date columns.
3. **What ends ingestion here?** An in-memory list of indexed passages with source labels.
4. **What does load return?** A list of Document instances, potentially several per file.
5. **Why use pathlib?** It handles platform path rules and computes relative paths directly.
6. **Why UTF-8 with BOM support?** It reads ordinary UTF-8 and strips a leading byte-order marker.
7. **Why can a PDF look readable but return no text?** The letters may be pixels in a scan.
8. **Why replace loader metadata?** To avoid absolute paths and inconsistent parser fields.
9. **How do duplicate filenames stay distinct?** The relative source includes parent directories.
10. **Why validate twice?** A control-only string can become empty after cleaning.
11. **What is dangerous about aggressive cleaning?** It can change technology names and numeric evidence.
12. **How does recursion stop?** The splitter reaches spans that fit or falls back to characters.
13. **Why limit overlap?** A fixed window needs a positive step to advance.
14. **Is overlap exact?** No. Whole separators and retained spans determine actual overlap.
15. **Why not count words as tokens?** A tokenizer can split one word into several pieces.
16. **What is semantic splitting?** Choosing boundaries using changes in meaning.
17. **Why split pages separately?** Each chunk has an unambiguous page citation, though context can cross pages.
18. **Can loaded exceed discovered?** Yes. A single PDF can yield many usable pages.
19. **How do you test without Groq?** Build local fixtures and check text, counts and metadata.
20. **How would you tune chunk size?** Compare evidence coverage, duplication and latency on the same questions.

## Five practical exercises

1. Put two sample notes with the same filename in separate temporary folders. Verify distinct sources.
2. Try size 20 and overlap 5 on the alphabet. Predict both chunks before checking the test.
3. Add an empty text file and an invalid UTF-8 file. Explain skipped versus failed counts.
4. Write a cleaning test that preserves a URL, C#, a percentage and a nested bullet.
5. Compare a paragraph with and without blank lines at size 50 and overlap 10. Mark which boundaries move.

