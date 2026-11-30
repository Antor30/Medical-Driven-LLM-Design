# LLMs for decision support of venous thromboembolism cases

Implementation of "Medical-Driven LLM Design: A Methodology for Empowering Constrained Models for Decision Support" by Antoine Richer *et al*, submitted in Nature. We show how scale gap can be closed with Retrieval-Augmented Generation, matching Gemma 4 26B A4B performance (86.0%) to GPT-5.6 Sol (85.9%) performance.

Code contributors are Antoine Richer ([@Antor30](https://github.com/Antor30)), Thomas Pélissié de Montémont ([@ThomasPDM](https://github.com/ThomasPDM)), and Antoine Desjardins ([@boumpteryx](https://github.com/boumpteryx)).

## Installation

Requires Python 3.10+ (developed on 3.12). Use a virtual environment:

```bash
pip install -r requirements.txt
```

`requirements.txt` is for CPU and macOS (Metal) machines. On an NVIDIA GPU, install `requirements-cuda.txt` instead (llama-cpp-python is rebuilt from source with CUDA enabled):

```bash
pip install -r requirements-cuda.txt
```

## Configuration

Create a `.env` file from the template:

```bash
cp .env-template .env
```

| Variable | Role |
|---|---|
| `LLM_API_KEY` | API key for external providers (not needed for `local`/loopback servers) |
| `LLM_MODEL` | GGUF path (`models/model.GGUF`) for `local`, or model name for API providers |
| `LLM_PROVIDER` | `local` (GGUF via llama-cpp-python) or `api` (OpenAI-compatible HTTP) |
| `LLM_API_BASE_URL` | Base URL of the `/chat/completions` endpoint (e.g. `https://api.deepseek.com`) |
| `LLM_SERVICE_TIER` | Optional service tier, e.g. `auto` or `flex` (leave empty to disable) |

All llama.cpp, sampling, reasoning, and RAG settings live in `config.json`:

- **llama.cpp init** (`n_ctx`, `n_gpu_layers`, `flash_attn`, `chat_format`, ...) and **sampling** (`temperature`, `top_p`, `repeat_penalty`, ...) parameters.
- **Reasoning**: `enable_thinking` and `reasoning_effort`; agents have their own `agent_max_tokens` and `agent_reasoning_effort`.
- **RAG** section: `embedding_model`, `top_k`, `hybrid_search`, `reranker`, `multi_query`, `rrf_k`, `retrieval_k_factor`, `rerank_min_score`.
- `seed` can be a single integer or a list; a list runs one batched run per seed (outputs are suffixed `_<seed>`).

Model/provider values set in `.env` take precedence over `config.json`.

## Data

`scripts/download_data.py` downloads and extracts the dataset into a single `data/` directory:

```bash
python3 scripts/download_data.py        # fails if data/ already exists
python3 scripts/download_data.py --remove   # wipe existing data/ and re-download
```

> NOTE: the script currently ships public smoke-test data only; the real experiment data is not yet available.

Expected layout after download:

```
data/
├── docs/
│   └── sample/            # one folder per doc set (--doc-set <name>)
│       └── *.pdf
└── parsed_outputs/
    ├── X_main_analysis.csv    # patient features + english_vignette
    └── Y_main_analysis.csv    # ground-truth labels
```

## Usage

Two batch scripts score every row of `data/parsed_outputs/X_main_analysis.csv`:

- **`predict_all_rows_no_rag.py`** — sends only the base clinical prompt, no retrieval.
- **`predict_all_rows_with_rag.py`** — builds/loads a Chroma index over `data/docs/<doc-set>/` and augments prompts with retrieved guideline excerpts.

```bash
# No-RAG batch, single prompt
python3 scripts/predict_all_rows_no_rag.py

# No-RAG batch with the agent debate pipeline
python3 scripts/predict_all_rows_no_rag.py --pre-agents

# RAG batch on the sample doc set
python3 scripts/predict_all_rows_with_rag.py --doc-set sample

# Inspect retrieval while debugging a doc set / config
python3 scripts/predict_all_rows_with_rag.py --doc-set sample --diagnostic

# Rebuild the index after changing documents before running
python3 scripts/predict_all_rows_with_rag.py --doc-set sample --force-rebuild
```

### Prompting strategy (`--pre-agents`)

- default — one prompt is sent and the model produces the final answer directly.
- `--pre-agents` — two upstream "debater" agents argue (optimist = low-risk bias, pessimist = high-risk bias) using role-specific retrieved context; a final "arbiter" prompt then decides.

With RAG, `--supplement` adds an extra role-biased retrieval per debater (only effective with `--pre-agents`).

### Outputs

- Predictions CSV + JSON at the `--output-csv` path (default `out/runs/`). The JSON keeps full metadata, raw output, explanation, refs, and retrieved documents.
- Raw per-case answer (and reasoning when available) saved to `out/temp_raw/case_###.txt`.
- A `.checkpoint.json` is written next to the output during a run so completed cases are skipped on restart; it is deleted once the run finishes.

## Evaluating results

`scripts/evaluate_runs.py` scores model runs against the ground truth and produces a text report per run plus an Excel comparison across all runs.

```bash
# Evaluate all runs under out/runs/ against the default ground truth
python3 scripts/evaluate_runs.py out/runs

# Only list the run leaves without processing
python3 scripts/evaluate_runs.py out/runs --dry-run

# Use a specific ground-truth file and write the Excel elsewhere
python3 scripts/evaluate_runs.py out/runs \
    --y-file Y_main_analysis.csv --output-dir out/batch_results

# Reuse already-reformatted CSVs instead of re-parsing the JSONs
python3 scripts/evaluate_runs.py out/runs --skip-reformat
```

- `<root>` is the directory holding your runs. Any layout works; results are grouped by path components as `<model>/<rag>/<agents>/<thinking>`. Each "leaf" directory (one containing `.json` run files) is evaluated independently.
- `--y-dir` / `--y-file` point at the ground-truth file (default `data/parsed_outputs/Y_main_analysis.csv`).
- `--output-dir` sets where the summary Excel (default `<root>/../batch_results/`) goes.
- `--skip-reformat` reuses previously written CSVs instead of re-parsing the JSONs.
- `--dry-run` only lists the run leaves without processing.

For each run leaf the pipeline: (1) reformats the JSON run outputs into cleaned CSVs, (2) aggregates them into probability + majority-vote tables, (3) scores the majority prediction against the ground truth, and (4) computes per-run scores and statistics. Outputs land in a `_aggregated/` subfolder next to the run files; the final `resultats.xlsx` groups runs by `<model>/<rag>` rows and `<agents>/<thinking>` columns into per-category sheets.

Scoring follows the weight-based scheme: risk and duration are scored against the ground-truth value, while molecule and dosage only count when the reference says treatment continues (duration = `continue`); molecule is excluded from the total.

## CLI reference

### `predict_all_rows_no_rag.py`

| Flag | Default | Description |
|---|---|---|
| `--provider` | from `config.json` (fallback `api`) | `api` or `local` |
| `--model` | from `config.json` (fallback `gpt-5.4-nano`) | Model name sent to `/chat/completions` |
| `--temperature` | `0.0` | Sampling temperature |
| `--seed` | from `config.json` (fallback `42`) | Base seed for per-row generation |
| `--top-p` | model default | Sampling top-p |
| `--max-tokens` | model default | Maximum tokens in the response |
| `--enable-thinking` | from `config.json` | `true`/`false`; reasoning tokens for local models |
| `--reasoning-effort` | from `config.json` | `none`, `low`, `medium`, `high`, `max` (API o-series/DeepSeek) |
| `--timeout-sec` | `300.0` | HTTP timeout per LLM request |
| `--output-csv`, `--output` | `out/runs/main_analysis_no_rag.csv` | Predictions CSV destination |
| `--limit` | unlimited | Cap on the number of rows to process |
| `--pre-agents` | off | Run the debater prompts before the arbiter prompt |

### `predict_all_rows_with_rag.py`

| Flag | Default | Description |
|---|---|---|
| `--provider` | from `config.json` (fallback `api`) | `api` or `local` |
| `--llm-model` | from `config.json` (fallback `gpt-5.4-nano`) | Model for generation and query rewrite |
| `--temperature` | `0.0` | Sampling temperature |
| `--seed` | from `config.json` (fallback `42`) | Base seed for per-row generation |
| `--doc-set` | `sample` | Doc set folder under `data/docs/<doc-set>/` |
| `--top-k` | `rag.top_k` in `config.json` (`5`), fallback `12` | Number of distinct documents retrieved |
| `--max-chars` | `1200` | Max chars per retrieved excerpt in the prompt |
| `--force-rebuild` | off | Force rebuilding the Chroma collection for this doc set |
| `--rewrite-query` | off | Rewrite the retrieval query with the LLM before retrieval |
| `--hybrid-search` / `--no-hybrid-search` | `rag.hybrid_search` in `config.json` | Toggle hybrid search (BM25 + dense) |
| `--reranker` / `--no-reranker` | `rag.reranker` in `config.json` | Toggle cross-encoder reranker |
| `--multi-query` / `--no-multi-query` | `rag.multi_query` in `config.json` | One query per clinical dimension vs a single deterministic query |
| `--supplement` / `--no-supplement` | off | [Agents mode] Role-biased supplementary retrieval per debater |
| `--diagnostic` | off | Print full retrieval diagnostics per case |
| `--query-cache-dir` | `data/rag_query_cache/` | Directory for the rewritten-query cache |
| `--no-query-cache` | off | Disable the rewritten-query cache |
| `--refresh-query-cache` | off | Force refreshing the rewritten-query cache entry |
| `--enable-thinking` | from `config.json` | `true`/`false`; reasoning tokens for local models |
| `--reasoning-effort` | from `config.json` | `none`, `low`, `medium`, `high`, `max` (API o-series/DeepSeek) |
| `--agent-max-tokens` | `agent_max_tokens` in `config.json` (`8192`) | Max output tokens for the debater agents |
| `--agent-reasoning-effort` | `agent_reasoning_effort` in `config.json` (`max`) | Reasoning effort for the debater agents only |
| `--timeout-sec` | `300.0` | HTTP timeout per LLM request |
| `--output-csv`, `--output` | `out/runs/main_analysis_rag.csv` | Predictions CSV destination |
| `--limit` | unlimited | Cap on the number of rows to process |
| `--pre-agents` | off | Run the debater prompts before the arbiter prompt |
