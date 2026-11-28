# Tests and Coverage

Test files and coverage areas for the MCPS Model Context Protocol server. #tests #testing #python

## Test Organization

Tests located in `/work/tests/` directory using pytest framework.

## Unit Tests

### [tests/test_search_agent.py](../tests/test_search_agent.py)
Tests for agentic search functionality including query rewriting and search parameter estimation.

**Coverage**:
- Query rewriting with LLM integration
- File path search parameter estimation
- Tag search parameter estimation
- Combined file and tag parameter estimation
- Error handling for LLM failures

**Key Test Cases**:
- `test_rewrite_query_success` - LLM query rewriting happy path
- `test_rewrite_query_llm_error` - LLM error handling
- `test_estimate_search_params_files_only` - File path extraction
- `test_estimate_search_params_tags_only` - Tag extraction
- `test_estimate_search_params_mixed` - Combined file and tag extraction

### [tests/test_embedding_service.py](../tests/test_embedding_service.py)
Tests for LangChain-backed embedding service.

**Coverage**:
- Empty input without model calls
- Document embedding order preservation
- Query vs document embedding modes
- Configured dimension reporting

### [tests/test_document_processing.py](../tests/test_document_processing.py)
Tests for document processing, file traversal, markdown parsing, and chunking.

**Coverage**:
- File traversal and discovery
- Skip pattern filtering
- Markdown frontmatter parsing
- Wikilink extraction
- Hashtag extraction
- Document ID generation
- Semantic chunking with header splitting
- Chunk size management

**Key Test Cases**:
- `TestMarkdownFileTraversal` - File system traversal tests
- `TestMarkdownProcessor` - Document parsing and metadata extraction
- `TestSemanticChunker` - Text chunking strategies

### [tests/test_lancedb_store.py](../tests/test_lancedb_store.py)
Tests for LanceDB vector store implementation.

**Coverage**:
- Vector storage operations
- Hybrid search (vector + full-text)
- Tag filtering
- Path filtering
- Reranking strategies
- Index creation and management
- Chunk retrieval and deletion

### [tests/test_chunk.py](../tests/test_chunk.py)
Tests for chunk data models and validation.

**Coverage**:
- Chunk model creation
- Field validation
- Metadata handling
- Serialization and deserialization

### [tests/test_relevance_selector.py](../tests/test_relevance_selector.py)
Contract tests for the shared relevance selection component, with a scripted chat model.

**Coverage**:
- Positions in model order, without duplicates, cut to the limit
- Empty and unknown model replies that cause a new model call
- `SelectionError` after all attempts fail, and for model errors
- Alias generation

### [tests/test_selector_reranker.py](../tests/test_selector_reranker.py)
Tests for `SelectorReranker` with a real `LlmSelector` and a scripted chat model.

**Coverage**:
- Chunk rendering and mapping of positions back to chunks
- `SelectionError` instead of an empty result

### [tests/test_relevance_selector_integration.py](../tests/test_relevance_selector_integration.py)
Live tests of relevance selection against the model router. The tests read `ROUTER_*` and the model names from `.env`, and skip if the router is not set. They use the models in `RAG_INFER_MODEL` and `RESEARCH_FAST_MODEL`. Pytest deselects them by default. To run them, use `uv run pytest -m integration tests/test_relevance_selector_integration.py`.

**Coverage**:
- Each data case runs once per model: vault notes, a limit of 1, a pool of 30 candidates, web triage, and no matching candidate
- The first model reply must be a valid selection, because the tests make one attempt and do not retry
- A valid selection is non-empty, has no duplicates, stays inside the limit, and puts a relevant candidate first
- `SelectorReranker` with real vault chunks

### [tests/selection_fakes.py](../tests/selection_fakes.py)
Scripted chat model that validates replies against the schema that the code under test requests. Search and triage tests use it.

### [tests/test_config.py](../tests/test_config.py)
Tests for `ServerConfig` creation, environment variable reading, defaults, empty values, `.env` precedence, CLI overrides, invalid values that raise `ValidationError`, and the router warnings.

### [tests/test_deep_research.py](../tests/test_deep_research.py)
Contract tests for the LangGraph deep research agent with mocked models and HTTP calls.

### [tests/test_fetch_combinators.py](../tests/test_fetch_combinators.py)
Contract tests for `FetchResult` (`ok`, `is_retryable`) and the combinators `Filtered`, `Fallback`, `UrlSelector`, `FilterSelector`, `FilterChain`, `Blocked`, `Truncate`, using recording stubs. `Truncate` cases cover syntax-safe Markdown fences/tables/reference definitions, orphan-heading avoidance, and plain-text word boundaries.

### [tests/test_research_tools.py](../tests/test_research_tools.py)
Contract tests for search parsing (Google, Yahoo: captured-page parsing, redirect unwrapping, retry with backoff, Google-or-Yahoo tool selection), the composed `create_fetch` (routing, restricted domains, escalation, truncation, concurrency), per-source status mapping and native mime/text preservation (HTML, Markdown, other textual types, raw PDF text), and exceptions becoming `UNSUPPORTED` results (HTTP mocked with pytest-httpx). Large HTML and PDF fixtures make sure that start/middle/end evidence survives composed local filtering, and that distant unselected windows are dropped.

### [tests/test_research_fallback_fetchers.py](../tests/test_research_fallback_fetchers.py)
Contract tests for the browser (fake crawl4ai crawler), Scrape.do and Bright Data fallbacks: request shape, target vs. provider status mapping, the Bright Data failure log (response body excerpt and `x-brd-*` headers, no API key), provider selection from `ServerConfig`, crawler connection lifetime (single open/close, startup failure yielding no crawler), the session pool (tab reuse, concurrency cap, tab reset after each fetch, session kill, crawler drop), connection-loss recovery (shared recovery, retries, late failures), and exit ordering.

### [tests/test_markdown_chunker.py](../tests/test_markdown_chunker.py), [tests/test_html_markdown.py](../tests/test_html_markdown.py), [tests/test_relevance_filter.py](../tests/test_relevance_filter.py), [tests/test_bm25_ranker.py](../tests/test_bm25_ranker.py)
Contract tests for the filter pipeline units: `MarkdownChunker` (windows that target `max_chars`, snap to nearby headings and lines after blank lines, overlap neighbors, keep exact source slices, advance with maximal overlap, and reject invalid sizes, plus `merge`: shared overlap once, touching and gapped ranges, order, duplicates, contained fragments), `HtmlToMarkdown` (conversion, links kept, selector pass-through, error mapping), `RelevanceFilter` with fake chunker and ranker (guards, blank query, empty selection, split/merge hand-off, document order, failure mapping for split, ranker and merge), and `Bm25Ranker`.

### [tests/test_browser_crawl4ai_contract.py](../tests/test_browser_crawl4ai_contract.py), [tests/test_browser_live.py](../tests/test_browser_live.py)
Contract tests of the crawl4ai internals the browser fetcher uses, run against the real `BrowserManager`: required internals exist, disabled expiry keeps a pooled session, default expiry closes a stale one, and the session store layout. The live test fetches a page twice through a real CDP browser. It runs only when `MCPS_LIVE_CDP_URL` is set.

### [tests/test_browser_runtime.py](../tests/test_browser_runtime.py)
Tests for `create_browser_fetch` (configured, unset, and unreachable CDP), the lifespan enabling/disabling only the research tools (`web_research` and `web_research_status`), and the research lifespan owning one browser crawler (reused across fetches, closed on exit).

### [tests/test_research_jobs.py](../tests/test_research_jobs.py), [tests/test_research_job_tools.py](../tests/test_research_job_tools.py)
Contract tests for background research jobs. `test_research_jobs.py` covers `ResearchJobs` and `InMemoryJobStore` with `FakeResearcher` and `FakeClock` from [tests/research_fakes.py](../tests/research_fakes.py): completed and running results, job names, progress forwarding and last-message storage, failures, unknown ids, store-only waiting, expiry, cancel and close. `test_research_job_tools.py` calls `web_research` and `web_research_status` through a FastMCP `Client`: completion, job then status, unknown job error, progress notifications, cancelling an abandoned first call (and keeping the job after an abandoned status call), and tool listing.

### [tests/conftest.py](../tests/conftest.py)
Stops the test session with setup instructions when the NLTK data used by the BM25 ranker is missing. Run tests with `NLTK_DATA="${XDG_CACHE_HOME:-$HOME/.cache}/nltk_data"` exported.

### [tests/test_web_fetch_evaluation.py](../tests/test_web_fetch_evaluation.py)
Contract tests for `load_cases`, `summarize`, and `run_cases` of the fetch evaluation script, including loading the shipped case files. The `run_cases` tests cover parallel fetches within a batch, sequential batches, the peak count of calls in flight, row order, per-batch reporting, and batch size validation.

### [tests/test_llm_reranker.py](../tests/test_llm_reranker.py)
Integration tests for `LlmReranker` with different model pairs and embedding fusion.

### [tests/test_obsidian_vault_lifespan.py](../tests/test_obsidian_vault_lifespan.py)
Test that the Obsidian lifespan starts the index scheduler, exposes it to the tools, and stops it on exit.

### [tests/test_index_scheduler.py](../tests/test_index_scheduler.py)
Contract tests for `IndexScheduler` with a controllable vault double: startup and periodic updates, updates that start after a request, one shared update for concurrent requests, timeouts that do not cancel the update, failed updates, and a scheduler that is not running.

### [tests/test_obsidian_vault_tools.py](../tests/test_obsidian_vault_tools.py)
Tests verifying registrations, execution, and error handling of Obsidian tool definitions, including per-document search-result consolidation, gap markers, typed links/backlinks, and the 25,000-character response budget. It also covers the index refresh before search, read, and traversal calls. A read call must find a note that a client created after the last update.

### [tests/test_proxy_reranker.py](../tests/test_proxy_reranker.py)
Integration tests for `ProxyReranker` with OpenAI-compatible rerank endpoints.

### [tests/test_search.py](../tests/test_search.py)
Tests for `SemanticSearchEngine` querying, filtering, and field restrictions.

### [tests/test_summarization.py](../tests/test_summarization.py)
Tests for the LangChain-based document summary generator.

### [tests/test_vault.py](../tests/test_vault.py)
Tests for high-level `Vault` initialization, indexing, updates, and searching.

### [tests/test_vault_search_engine.py](../tests/test_vault_search_engine.py)
Tests for search engine instantiation logic and semantic search model selection.

### [tests/test_vault_summary_chunks.py](../tests/test_vault_summary_chunks.py)
Tests verifying document summary chunk injection during document processing.

### [tests/test_vault_summary_wiring.py](../tests/test_vault_summary_wiring.py)
Tests ensuring proper wiring and optional fallback of document summary generation in the vault.

### [tests/test_evaluation_scoring.py](../tests/test_evaluation_scoring.py)
Tests for DRACO rubric scoring (positive/negative weights, normalization).

### [tests/test_evaluation_runner.py](../tests/test_evaluation_runner.py)
Tests for DRACO evaluation summary aggregation (averages, errors, per-domain scores).

### [tests/test_evaluation_judge_integration.py](../tests/test_evaluation_judge_integration.py)
Integration tests for the DRACO LLM criterion judge against a real router model. Skipped unless `ROUTER_API_BASE` and `ROUTER_API_KEY` are set.

## Evaluation Scripts

### [tests/web_research_evaluation.py](../tests/web_research_evaluation.py)
DRACO benchmark (`perplexity-ai/draco`, Technology + Academic domains) for the deep-research agent behind `web_research`. Each rubric criterion is scored by an LLM judge (`RESEARCH_EVAL_MODEL`, falling back to `RESEARCH_INFER_MODEL`). Support package: [tests/evaluation/](../tests/evaluation/).

**Run**: `uv run python tests/web_research_evaluation.py` from the repository root. Log and HTML report are written to `tmp/`.

### [tests/web_fetch_evaluation.py](../tests/web_fetch_evaluation.py)
Replays JSONL fetch cases through the production `fetch(url, query)` and prints failure counts (restricted domains are not failures) and mean response size versus the saved baseline. Cases: `tests/evaluation/data/fetch-cases-smoke.jsonl` (8, default) and `fetch-cases-baseline.jsonl` (279).

**Run**: `uv run tests/web_fetch_evaluation.py --output tmp/fetch-smoke.jsonl [--cases tests/evaluation/data/fetch-cases-baseline.jsonl] [--batch-size N]`. Requires a reachable CDP browser (`BROWSER_CDP_URL`). The cases run in batches, and the fetches of one batch run in parallel. The default batch size is `BROWSER_POOL_SIZE`, and `--batch-size 1` runs the cases one by one. The summary reports `batch_size` and `peak_in_flight`, the most fetch calls that ran at once.

### [tests/vault_evaluation.py](../tests/vault_evaluation.py)
Comprehensive evaluation test for vault search functionality measuring precision, recall, and F-score.

**Coverage**:
- Search result quality metrics
- Expected word presence validation
- Unwanted word absence validation
- Multi-query test scenarios
- Performance benchmarking

**Evaluation Metrics**:
- Precision: percentage of expected words found
- Recall: percentage of unwanted words not found
- F-score: harmonic mean of precision and recall

**Test Scenarios**:
- AI/ML topic searches
- Programming language searches
- Project-specific searches
- Personal knowledge management queries

## Test Configuration

**pytest Configuration** [pyproject.toml:54-63](../pyproject.toml#L54-L63):
- Log CLI enabled at INFO level
- Import mode: importlib with durations
- Tests marked `integration` (live network) are deselected by default (`-m "not integration"` in `addopts`); select them with `pytest -m integration`
- Test paths: `tests` directory
- Python path: `src` directory
- Asyncio mode: auto
- Asyncio fixture scope: function

## Test Fixtures

### Mock Fixtures
Tests use pytest fixtures for mocking external dependencies:
- `vector_store_mock` - Mock IVectorStore implementation
- `llm_mock` - Mock LLM client for testing agentic features
- `embedding_service_mock` - Mock embedding service

### Data Fixtures
Helper functions create test data:
- `_make_chunk()` - Create valid Chunk instances
- `_make_document()` - Create valid Document instances

## Test Dependencies

**Development Dependencies** [pyproject.toml:41-47](../pyproject.toml#L41-L47):
- pytest == 8.3.4
- pytest-asyncio == 0.25.3
- pytest-httpx >= 0.35.0
- datasets >= 4.5.0

## Coverage Areas

### Core Functionality
- Document processing and chunking
- Vector storage and retrieval
- Hybrid search operations
- Embedding generation
- Result reranking

### Integration Points
- LanceDB database operations
- Shared `httpx.AsyncClient` injection
- LangGraph deep research agent workflow
- Vault lifespan and index scheduling

### Error Handling
- API failure scenarios
- Invalid input handling
- Missing file handling
- Configuration validation

### Performance
- Batch processing
- Search performance metrics
- Indexing efficiency

## Test Execution

Tests run using pytest with asyncio support for async function testing.

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_search_agent.py

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov=src/mcps

# Run live network tests (skipped by default), e.g. the real Yahoo search
pytest -m integration
```
