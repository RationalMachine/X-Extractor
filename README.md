# X Reference Extractor MVP

A cost-disciplined X (Twitter) account reference extraction system that detects books, articles, external links, author/title/source mentions, and references found in quoted tweets and reply threads.

## Purpose

This system processes X account content and produces structured reference records. It is designed to be:
- **Cost-conscious**: Hard caps on API calls, OCR, and LLM usage
- **Modular**: Clean separation between fetch, expansion, gating, and extraction
- **Typed**: Strict Pydantic models for all data contracts
- **Testable**: Comprehensive fixtures and unit tests

## Current Implemented Scope

This MVP includes:

- **Typed Models** (`src/app/models.py`):
  - `RawTweet`: Normalized X API post representation
  - `QuotedTweetRef`: Lightweight quoted tweet reference
  - `ExpandedThread`: Bounded conversation unit
  - `CandidateDecision`: Gating decision for processing
  - `MediaCandidate`: OCR candidate with scoring
  - `ReferenceExtraction`: Final structured extraction
  - `RunMetrics`: Per-run operational metrics
  - Enums: `ReferenceType`, `ConfidenceTier`

- **Configuration Layer** (`src/app/config.py`):
  - Pydantic-settings based
  - Environment-driven with sensible defaults
  - Hard caps for cost control
  - Cue words and domain allowlists

- **X API Client** (`src/app/x_client.py`):
  - User lookup by handle
  - Latest tweets fetching
  - Single tweet fetch by ID
  - Explicit error handling
  - Configurable timeouts

- **Normalization Layer** (`src/app/normalize.py`):
  - Transforms X API responses to `RawTweet` models
  - Extracts media, URLs, metrics, references
  - Preserves raw source for debugging

- **Thread Expansion** (`src/app/thread_expander.py`):
  - Groups tweets by `conversation_id`
  - Bounded same-author conversation expansion
  - Quoted tweet expansion with hard caps
  - `ExpandedThread` assembly with metadata

- **Candidate Filtering** (`src/app/candidate_filter.py`):
  - Weighted heuristic scoring for thread candidacy
  - URL classification (external vs X internal)
  - Cue word detection (book, article, author, etc.)
  - Transparent decision reasons

- **Media Gating** (`src/app/media_gate.py`):
  - OCR candidacy scoring for media items
  - Conservative decisions when image features unavailable
  - Document cue detection in tweet text
  - Ready for future image feature enrichment

- **CLI Entrypoint** (`src/app/main.py`):
  - `show-settings`: Display sanitized configuration
  - `validate-fixtures`: Validate test fixtures against models
  - `fetch-latest`: Fetch and normalize tweets for a handle
  - `expand-threads`: Fetch, group, expand threads, and expand quoted tweets

- **Test Suite**:
  - Model validation tests
  - Configuration tests
  - Normalization tests
  - Thread expansion tests
  - JSON fixtures for all major models

## What Is NOT Implemented Yet

The following components are planned but NOT yet implemented:

- Actual OCR execution (gating/scoring exists, but no OCR processing)
- URL HEAD requests for validation
- Text extraction and combination from threads
- Rule-engine reference extraction (title/author detection)
- LLM fallback extraction
- Deduplication logic
- Database storage layer
- Deduplication logic
- Storage/persistence layer (database)
- Metrics reporting pipeline

## Setup

### Prerequisites

- Python 3.11+
- uv (recommended) or pip
- X API v2 Bearer Token (get from https://developer.twitter.com/en/portal/dashboard)

### Installation

```bash
cd x_ref_extractor

# Using uv
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or using pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Configuration

Copy `.env.example` to `.env` and customize:

```bash
cp .env.example .env
```

Edit `.env` with your settings:
```
X_API_BEARER_TOKEN=your_token_here
MISTRAL_API_KEY=your_mistral_api_key_here
MAX_LATEST_TWEETS=150
MAX_THREAD_DEPTH=6
MAX_QUOTED_EXPANSIONS_PER_RUN=25
```

**Required for fetch/expand commands:**
- `X_API_BEARER_TOKEN` - Your X API v2 bearer token
- `MISTRAL_API_KEY` - Your Mistral API key for OCR (optional)

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=term-missing

# Run specific test files
pytest tests/test_models.py
pytest tests/test_config.py
pytest tests/test_normalize.py
pytest tests/test_thread_expander.py
pytest tests/test_candidate_filter.py
pytest tests/test_media_gate.py
```

## CLI Usage

### Configuration Commands

```bash
# Show current settings (sanitized)
x-ref show-settings

# Validate all test fixtures
x-ref validate-fixtures
```

### Fetch Latest Tweets

```bash
# Fetch latest tweets for a handle
x-ref fetch-latest geopolitics_wonk

# Fetch with custom limit (capped by max_latest_tweets setting)
x-ref fetch-latest geopolitics_wonk --limit 50

# Custom output directory
x-ref fetch-latest geopolitics_wonk --output-dir ./my_data

# Skip saving raw API responses
x-ref fetch-latest geopolitics_wonk --no-save-raw
```

The `fetch-latest` command will:
1. Resolve the handle to a user ID
2. Fetch the latest tweets (up to the limit/max_latest_tweets)
3. Normalize them into `RawTweet` models
4. Save outputs to `output/<handle>/<timestamp>/`:
   - `raw_user.json` - User metadata
   - `raw_tweets.json` - Raw API response (if --save-raw)
   - `normalized_tweets.json` - Normalized RawTweet models
   - `run_metadata.json` - Run summary

### Expand Threads

```bash
# Fetch tweets and expand threads with bounded expansion
x-ref expand-threads geopolitics_wonk

# With custom limit
x-ref expand-threads geopolitics_wonk --limit 100

# Skip quoted tweet expansion
x-ref expand-threads geopolitics_wonk --no-expand-quotes

# Custom output directory
x-ref expand-threads geopolitics_wonk --output-dir ./expanded_data
```

The `expand-threads` command will:
1. Fetch latest tweets for the handle
2. Group tweets by `conversation_id`
3. Expand each conversation with same-author tweets (bounded by `max_thread_depth`)
4. Expand quoted tweets (bounded by `max_quoted_expansions_per_run`)
5. Save outputs to `output/<handle>/<timestamp>/`:
   - `normalized_tweets.json` - Initial normalized tweets
   - `expanded_threads.json` - Expanded thread units with metadata
   - `run_metadata.json` - Run summary with expansion stats

### Filter Candidates

```bash
# Run full pipeline with candidate filtering and media gating
x-ref filter-candidates geopolitics_wonk

# With custom limit
x-ref filter-candidates geopolitics_wonk --limit 100

# Skip quoted tweet expansion
x-ref filter-candidates geopolitics_wonk --no-expand-quotes
```

The `filter-candidates` command runs the full pipeline:
1. Fetches latest tweets
2. Normalizes and expands threads
3. Scores threads for candidacy using weighted heuristics:
   - External URLs (+2.0 each)
   - Media presence (+1.5)
   - Quoted tweets (+1.0)
   - Cue words: book, article, author, etc. (+0.5 each)
   - Multi-tweet threads (+1.0)
   - Retweet penalties (-1.5)
4. Creates and gates media candidates for OCR
5. Saves outputs to `output/<handle>/<timestamp>/`:
   - `normalized_tweets.json` - Initial normalized tweets
   - `expanded_threads.json` - Expanded thread units
   - `candidate_decisions.json` - Thread scoring decisions
   - `media_candidates.json` - Media OCR gating decisions
   - `run_metadata.json` - Full pipeline stats

### Error Handling

The CLI handles these error cases gracefully:
- **Missing bearer token**: Clear error message with setup instructions
- **Invalid/nonexistent handle**: "User not found" message
- **Rate limiting**: "Rate limit exceeded" with retry suggestion
- **Empty tweet response**: Clean exit with informative message
- **Quoted tweet fetch fails**: Continues with other tweets, records failures
- **API errors**: HTTP status code and error details

## Configuration Reference

| Setting | Default | Description |
|---------|---------|-------------|
| `X_API_BEARER_TOKEN` | None | X API v2 bearer token |
| `X_API_BASE_URL` | https://api.x.com/2 | X API base URL |
| `HTTP_TIMEOUT_SECONDS` | 30 | HTTP request timeout |
| `MAX_LATEST_TWEETS` | 150 | Max tweets to fetch per run |
| `MAX_THREAD_DEPTH` | 6 | Max depth for thread expansion |
| `MAX_QUOTED_EXPANSIONS_PER_RUN` | 25 | Quoted tweet fetch limit |
| `MAX_MEDIA_OCR_PER_RUN` | 50 | OCR operation cap |
| `MAX_LLM_FALLBACKS_PER_RUN` | 15 | LLM call limit |
| `MISTRAL_API_KEY` | None | Mistral API key for OCR |
| `MISTRAL_OCR_MODEL` | mistral-ocr-latest | Mistral OCR model |
| `CUE_WORDS` | (see config) | Words indicating references |
| `ALLOWED_LINK_DOMAINS` | (see config) | Trusted source domains |
| `LOG_LEVEL` | INFO | Logging level |

## Hard Caps Rationale

The configuration includes hard caps to prevent runaway costs:

- **Thread depth (6)**: Prevents infinite recursion on viral threads
- **Quoted expansions (25)**: Quoted tweets require separate API calls
- **OCR per run (50)**: Vision API calls are expensive; only high-confidence candidates
- **LLM fallbacks (15)**: LLM calls are the most expensive; reserved for high-value candidates

## Next Step

**Next step: implement candidate gating and reference extraction.**

This will include:
1. Heuristics to score and filter tweets/threads worth processing
2. Text combination from thread parts
3. Rule-based reference extraction
4. Optional LLM fallback for complex cases
5. Deduplication of extracted references

## Project Structure

```
x_ref_extractor/
├── pyproject.toml
├── README.md
├── .env.example
├── src/
│   └── app/
│       ├── __init__.py
│       ├── main.py          # CLI entrypoint
│       ├── config.py        # Settings
│       ├── models.py        # Pydantic models
│       ├── x_client.py      # X API client
│       ├── normalize.py     # API response normalization
│       └── thread_expander.py  # Thread grouping and expansion
└── tests/
    ├── test_models.py
    ├── test_config.py
    ├── test_normalize.py
    ├── test_thread_expander.py
    └── fixtures/
        ├── raw_tweet_sample.json
        ├── normalized_tweet_sample.json
        ├── expanded_thread_sample.json
        ├── candidate_decision_sample.json
        ├── reference_extraction_sample.json
        ├── x_api_tweet_response.json
        ├── thread_group_input.json
        ├── quoted_tweet_api_response.json
        └── conversation_expansion_response.json
```

## License

MIT
