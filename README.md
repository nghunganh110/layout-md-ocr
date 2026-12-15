# layout-md-ocr (`img2md-vlm-ocr` v2.0)

Production-ready, two-stage **Layout-Aware Document OCR, Multi-Page PDF Conversion & Grounded Structured Extraction** service combining **YOLOv8 (DocLayNet)** region detection with a stateless async **OpenAI-compatible Vision-Language Model** (`vLLM`, `Ollama`, or `OpenAI`).

## Key Production Capabilities

- **Stateless Async VLM Engine (`AsyncOpenAI`)**: Zero shared prompt state across requests (eliminating memory leaks & race conditions), configurable timeouts, exponential backoff retries on `429`/`5xx`/network errors, and structured JSON output (`json_schema` with graceful fallback to `json_object`).
- **Block-Specialized Prompting**: Dedicated OCR instructions for `table` (lossless GFM Markdown or HTML for merged cells), `formula` (exact LaTeX), `title`/`section-header`, `list-item`, and body `text`.
- **High-Throughput Concurrency**: `asyncio.to_thread()` offloads YOLOv8 inference and PDF rendering off the event loop; `asyncio.gather()` + `asyncio.Semaphore(MAX_VLM_CONCURRENCY)` runs per-block and multi-page VLM OCR in parallel.
- **Layout NMS & Reading Order**: Configurable `conf`/`iou` filtering, nested duplicate suppression, and horizontal-band + X-projection column clustering for accurate 1-column, 2-column, and mixed-layout reading order.
- **Product APIs**:
  - `POST /api/objects`: Single-image layout detection + concurrent Markdown OCR.
  - `POST /api/pdf`: Multi-page PDF rendering (with page & file-size limits), concurrent page/block OCR, and merged document Markdown.
  - `POST /api/extract`: Structured JSON extraction from images or PDFs using built-in presets (`invoice`, `receipt`, `form`, `id_document`) or custom JSON Schema, validated with **Pydantic** and grounded back to source `bbox` coordinates.
- **Observability & Hardening**: FastAPI `lifespan` model preloading, `GET /health` & `GET /ready` probes, env-configurable CORS, strict `400`/`413`/`422`/`502` error semantics with zero raw tracebacks or header secret leaks, and structured JSON logs with `request_id`, step latencies (`render_ms`, `segmentation_ms`, `vlm_ms`, `total_ms`), block counts, and token usage.

## Architecture

```mermaid
flowchart LR
    Client["Client / React UI / Batch CLI"] --> API["FastAPI Gateway\n(X-Request-ID, CORS, Validation, JSON Logs)"]

    API -->|/health & /ready| Probes["Liveness & Readiness Probes"]
    API -->|/api/objects| ImgVal["Image Validator\n(400 / 413)"]
    API -->|/api/pdf| PdfRender["PDF Renderer\n(asyncio.to_thread: poppler / pypdfium2)"]
    API -->|/api/extract| ExtractOrch["Schema Resolver\n(Presets / Dynamic Pydantic)"]

    ImgVal --> Seg
    PdfRender -->|Page Semaphore| Seg
    ExtractOrch --> Seg

    Seg["YOLOv8 DocLayNet\n(Preloaded in lifespan, asyncio.to_thread)\n+ NMS + Reading-Order Sorter"] --> Crop["28px Patch-Aligned Cropper"]
    Crop -->|asyncio.gather + VLM Semaphore| VLM["Stateless AsyncOpenAI VLMService\n(Block Prompts, JSON Schema, Retry/Backoff)"]

    VLM --> Backend["vLLM (Qwen2.5-VL / Qwen3-VL)\nOllama / OpenAI API"]
    VLM --> Assemble["Markdown Assembler & Token/Latency Telemetry"]
    VLM --> Ground["Pydantic Validator & Bbox Grounder\n(vlm_block_ref + text_grounding)"]

    Assemble --> Client
    Ground --> Client
```

## Quick Start (1-Command Docker)

Copy `.env.dist` to `.env` and adjust your VLM credentials if needed:

```bash
cp .env.dist .env
```

### Mode A: External OpenAI-Compatible API (OpenAI / Ollama / Remote vLLM)

```bash
OPENAI_API_KEY="sk-your-key" \
OPENAI_BASE_URL="https://api.openai.com/v1" \
OPENAI_API_MODEL="gpt-4o-mini" \
docker compose up --build
```

For local Ollama on the host machine:

```bash
OPENAI_API_KEY="ollama" \
OPENAI_BASE_URL="http://host.docker.internal:11434/v1" \
OPENAI_API_MODEL="qwen2.5vl:7b" \
docker compose up --build
```

### Mode B: Local GPU vLLM Profile (`--profile vllm`)

Launch local **vLLM** (`Qwen/Qwen2.5-VL-7B-Instruct` or `Qwen/Qwen3-VL-8B-Instruct`) alongside the FastAPI server, React UI, and Swagger UI in one command:

```bash
OPENAI_API_KEY="local-vllm" \
OPENAI_BASE_URL="http://vllm:8000/v1" \
OPENAI_API_MODEL="Qwen/Qwen2.5-VL-7B-Instruct" \
VLLM_MODEL="Qwen/Qwen2.5-VL-7B-Instruct" \
docker compose --profile vllm up --build
```

Services started:
- **API**: `http://localhost:8000` (`/docs`, `/health`, `/ready`)
- **React UI**: `http://localhost:3000`
- **Swagger UI**: `http://localhost:8080`
- **vLLM Server** (when `--profile vllm` is active): `http://localhost:8001/v1`

### Local Development (without Docker)

```bash
pip install -e ".[dev]"
export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"
export OPENAI_API_MODEL="qwen2.5vl:7b"
PYTHONPATH=src uvicorn layout_md_ocr.main:app --reload --port 8000
```

## API Usage Examples (`curl`)

### 1. Health & Readiness Probes

```bash
# Liveness probe (200 OK)
curl -s http://localhost:8000/health

# Readiness probe (200 OK when YOLOv8 is loaded, 503 otherwise)
curl -s -i http://localhost:8000/ready
```

### 2. Single Image Layout & Markdown OCR (`POST /api/objects`)

```bash
# Full layout segmentation + concurrent VLM OCR
curl -s -X POST "http://localhost:8000/api/objects" \
  -H "X-Request-ID: demo-img-001" \
  -F "file=@eval/dataset/doc_01_two_column.png" | jq .

# Bounding boxes only (no VLM call)
curl -s -X POST "http://localhost:8000/api/objects?bbox_only=true" \
  -F "file=@eval/dataset/doc_01_two_column.png" | jq .
```

### 3. Multi-Page PDF Conversion (`POST /api/pdf`)

```bash
# Convert all pages concurrently and return per-page JSON + merged Markdown
curl -s -X POST "http://localhost:8000/api/pdf?dpi=150" \
  -F "file=@eval/dataset/doc_05_multipage.pdf" | jq '{page_count, metadata, markdown}'

# Process a specific page range
curl -s -X POST "http://localhost:8000/api/pdf?pages=1-2&dpi=150" \
  -F "file=@eval/dataset/doc_05_multipage.pdf" | jq .
```

### 4. Grounded Structured Extraction (`POST /api/extract`)

```bash
# Built-in preset schema (invoice | receipt | form | id_document) with source bbox grounding
curl -s -X POST "http://localhost:8000/api/extract" \
  -F "file=@eval/dataset/doc_03_vn_invoice.png" \
  -F "preset=invoice" | jq '{validation_status, data, fields, metadata}'

# Custom JSON Schema on a PDF or image (dynamically validated via Pydantic)
curl -s -X POST "http://localhost:8000/api/extract" \
  -F "file=@eval/dataset/doc_05_multipage.pdf" \
  -F 'schema_json={"type":"object","properties":{"invoice_number":{"type":"string"},"total_amount":{"type":"number"}},"required":["invoice_number","total_amount"]}' | jq .
```

## Testing & CI

All 30 automated tests run offline with zero API keys or model downloads required:

```bash
ruff check src tests eval
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) automatically runs `ruff check` and `pytest -v` across Python 3.11 and 3.12 on every push and pull request.

## Quantitative Evaluation & Benchmark (`eval/`)

Reproduce the full evaluation report (dataset generation + OCR CER/WER + `/api/extract` Field F1/Exact Match/Bbox Grounding + sequential vs. async concurrency latency benchmark + 5-concurrent-request memory stability test):

```bash
# Offline reproducible pipeline benchmark (120 ms simulated VLM latency per block)
PYTHONPATH=src python eval/run_eval.py --mode benchmark --vlm-latency-ms 120 --repeats 3

# Live evaluation against a running API + VLM server
PYTHONPATH=src python eval/run_eval.py --mode live --base-url http://localhost:8000
```

### Measured Benchmark Results (`eval/results/report.json`)

Executed with `PYTHONPATH=src python eval/run_eval.py --mode benchmark --vlm-latency-ms 120 --repeats 3` across the real FastAPI ASGI pipeline (real Pillow cropping/28px padding, real NMS & 2-column reading-order sorting on shuffled + noisy boxes, real PDF rendering, and real Pydantic validation & bbox grounding):

#### 1. Latency & Throughput: Sequential vs. Async Concurrency

| Mode | Concurrency (VLM / Page) | Single-Page p50 (ms) | Single-Page p95 (ms) | Throughput (pages/s) | 3-Page PDF (ms) | PDF Throughput (pages/s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sequential Baseline | `1 / 1` | 873.44 | 1001.67 | 1.14 | 2841.36 | 1.06 |
| **Async Concurrent** | **`8 / 4`** | **150.65** | **161.12** | **6.62** | **474.21** | **6.33** |
| **Improvement** | — | **5.80x faster** | **6.22x faster** | **5.81x higher** | **5.99x faster** | **5.97x higher** |

#### 2. Pipeline OCR & Reading-Order Accuracy (Multilingual / Vietnamese Benchmark Set)

| Document | Category | Blocks (Det / Exp) | CER | WER |
| --- | --- | :---: | :---: | :---: |
| `doc_01_two_column` | Two-column Vietnamese + LaTeX formula | 8 / 8 | 0.0000 | 0.0000 |
| `doc_02_table_report` | Financial report + Markdown table | 6 / 6 | 0.0000 | 0.0000 |
| `doc_03_vn_invoice` | Vietnamese VAT Invoice (`Hóa đơn GTGT`) | 8 / 8 | 0.0000 | 0.0000 |
| `doc_04_vn_form` | Vietnamese Admin Form (`Đơn đăng ký`) | 6 / 6 | 0.0000 | 0.0000 |
| **Macro Average** | — | — | **0.0000** | **0.0000** |

#### 3. Structured Extraction & Bbox Grounding (`/api/extract`)

| Document | Preset | Precision | Recall | Field F1 | Exact Match | Bbox Grounding (IoU ≥ 0.5) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `doc_03_vn_invoice` | `invoice` (18 fields) | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 |
| `doc_04_vn_form` | `form` (7 fields) | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 |

#### 4. Concurrency & Memory Stability (5 Simultaneous `/api/objects` Requests)

- **Workload**: 5 concurrent requests × 3 rounds (15 total requests, 8 blocks/page)
- **Errors / Race Conditions**: `0` (100% isolated `X-Request-ID` & responses)
- **Traced Memory Delta**: `+0.732 MB` (peak: `1.872 MB`)

> **Note on Live VLM Accuracy**: The table above reflects deterministic `--mode benchmark` pipeline verification (isolating reading-order, NMS, Pydantic validation, bbox grounding, and async concurrency speedup). To measure end-to-end live VLM OCR accuracy (e.g. Qwen2.5-VL-7B vs. GPT-4o), run `eval/run_eval.py --mode live --base-url http://localhost:8000` against your active VLM backend.

## Project Structure

```text
layout-md-ocr/
├── .github/workflows/ci.yml           # GitHub Actions CI (ruff + pytest on Python 3.11 & 3.12)
├── Dockerfile                         # Python 3.12-slim + poppler-utils + libgl1 + healthcheck
├── docker-compose.yaml                # Full stack + optional `--profile vllm` GPU service
├── openapi.yaml                       # OpenAPI 3.1 spec synced with FastAPI
├── pyproject.toml / requirements.txt  # AsyncOpenAI + FastAPI + YOLOv8 + PDF deps (no guidance)
├── src/layout_md_ocr/
│   ├── main.py                        # Lifespan preload, CORS, X-Request-ID middleware, /health, /ready
│   ├── settings.py                    # Env-driven production configuration
│   ├── logging_utils.py               # Structured JSON logger with request_id & secret redaction
│   ├── api/
│   │   ├── objects.py                 # POST /api/objects
│   │   ├── pdf.py                     # POST /api/pdf
│   │   └── extract.py                 # POST /api/extract
│   ├── schemas/
│   │   ├── response.py                # ObjectBlock, ObjectsResponse, PDFResponse, ProcessingMetadata
│   │   └── extract.py                 # Preset & dynamic JSON Schema Pydantic models + FieldGrounding
│   ├── services/
│   │   ├── vlm.py                     # Stateless AsyncOpenAI client, block prompts, JSON mode, retry/backoff
│   │   ├── segmentator.py             # Thread-safe YOLOv8 loader, NMS, 1/2-col reading order
│   │   └── pipeline.py                # Shared async page/block concurrency pipeline
│   └── utils/
│       ├── image.py                   # 28px patch padding
│       └── pdf.py                     # PDF validation & multi-backend renderer
├── eval/
│   ├── generate_dataset.py            # Multilingual Vietnamese + English benchmark dataset generator
│   ├── metrics.py                     # CER, WER, Field F1, Exact Match, Bbox IoU, p50/p95
│   ├── run_eval.py                    # Reproducible benchmark & live evaluation runner
│   └── results/                       # Generated report.json & report.md
├── tests/                             # 30 offline pytest unit, contract & concurrency tests
└── ui/                                # React 19 + TailwindCSS web UI
```
