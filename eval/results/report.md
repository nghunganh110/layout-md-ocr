# layout-md-ocr Quantitative Evaluation & Benchmark Report

- **Mode**: `benchmark`
- **Simulated per-block VLM latency**: `120.0 ms` (full FastAPI ASGI pipeline, real Pillow cropping/28px padding, real NMS + reading-order sorting, real PDF rendering, real Pydantic validation & bbox grounding)

## 1. OCR & Reading-Order Evaluation (CER / WER)

| Document | Category | Blocks (Det/Exp) | CER | WER |
| --- | --- | :---: | :---: | :---: |
| `doc_01_two_column` | two_column_vietnamese_formula | 8/8 | 0.0000 | 0.0000 |
| `doc_02_table_report` | table_financial_vietnamese | 6/6 | 0.0000 | 0.0000 |
| `doc_03_vn_invoice` | vietnamese_vat_invoice | 8/8 | 0.0000 | 0.0000 |
| `doc_04_vn_form` | vietnamese_admin_form | 6/6 | 0.0000 | 0.0000 |
| **Macro Average** | — | — | **0.0000** | **0.0000** |

## 2. Structured Extraction Evaluation (`/api/extract`)

| Document | Preset | Precision | Recall | Field F1 | Exact Match | Bbox Grounding |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `doc_03_vn_invoice` | `invoice` | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 |
| `doc_04_vn_form` | `form` | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 |

## 3. Latency & Throughput Benchmark (Sequential vs Async Concurrency)

| Mode | Concurrency (VLM/Page) | Single-Page p50 (ms) | Single-Page p95 (ms) | Throughput (pages/s) | 3-Page PDF (ms) | PDF Throughput (pages/s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sequential Baseline | 1 / 1 | 873.44 | 1001.67 | 1.14 | 2841.36 | 1.06 |
| **Async Concurrent** | **8 / 4** | **150.65** | **161.12** | **6.62** | **474.21** | **6.33** |

- **Single-page p50 speedup**: **5.8x**
- **3-page PDF speedup**: **5.99x**

## 4. Concurrent Stability & Memory Check (5 Simultaneous `/api/objects` Requests)

- **Batch size**: 5 concurrent requests x 3 rounds (15 total)
- **Errors / Race conditions**: 0
- **Traced memory delta**: 0.732 MB (peak: 1.872 MB)
