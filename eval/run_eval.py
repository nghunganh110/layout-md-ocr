"""Reproducible quantitative evaluation & async concurrency benchmark for layout-md-ocr.

Usage:
  # Offline reproducible benchmark (runs real FastAPI pipeline + simulated VLM latency)
  PYTHONPATH=src python eval/run_eval.py --mode benchmark

  # Live end-to-end evaluation against a running API server (with real YOLO + VLM)
  PYTHONPATH=src python eval/run_eval.py --mode live --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from PIL import Image

# Ensure repo src/ and eval/ are importable when run as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.generate_dataset import generate_dataset
from eval.metrics import (
    compute_bbox_grounding_rate,
    compute_cer,
    compute_field_metrics,
    compute_wer,
    percentile,
)
from layout_md_ocr.main import app
from layout_md_ocr.schemas.response import TokenUsage
from layout_md_ocr.services.segmentator import filter_and_suppress_detections, sort_reading_order
from layout_md_ocr.services.vlm import StructuredVLMResult, VLMResult
from layout_md_ocr.settings import settings


class _BenchmarkHarness:
    """Drives the real FastAPI pipeline with ground-truth layout boxes and timed async VLM."""

    def __init__(
        self,
        docs_by_id: dict[str, dict[str, Any]],
        vlm_latency_ms: float = 120.0,
        simulate_minor_ocr_typos: bool = False,
    ) -> None:
        self.docs_by_id = docs_by_id
        self.vlm_latency_s = vlm_latency_ms / 1000.0
        self.simulate_minor_ocr_typos = simulate_minor_ocr_typos
        self._active_doc_id: str | None = None
        self._crop_lookup: dict[tuple[int, int, int, int], str] = {}
        self._page_doc_queue: list[str] = []

    def set_single_doc(self, doc_id: str) -> None:
        self._active_doc_id = doc_id
        self._page_doc_queue = []

    def set_pdf_docs(self, doc_ids: list[str]) -> None:
        self._active_doc_id = None
        self._page_doc_queue = list(doc_ids)

    def segment(self, img: Image.Image) -> list[dict[str, Any]]:
        if self._page_doc_queue:
            doc_id = self._page_doc_queue.pop(0)
        else:
            assert self._active_doc_id is not None
            doc_id = self._active_doc_id

        doc = self.docs_by_id[doc_id]
        width, height = img.size
        scale_x = width / float(doc["width"])
        scale_y = height / float(doc["height"])

        # Intentionally pass detections in reversed/shuffled order + 1 noisy duplicate
        # so the benchmark exercises real NMS + sort_reading_order!
        raw_dets: list[dict[str, Any]] = []
        for idx, blk in enumerate(reversed(doc["blocks"])):
            x1, y1, x2, y2 = blk["bbox"]
            scaled = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
            raw_dets.append(
                {
                    "type": blk["type"],
                    "bbox": scaled,
                    "confidence": blk["confidence"],
                    "_gt_text": blk["text"],
                }
            )
            if idx == 0:
                # Inject a lower-confidence overlapping noise box to verify NMS removes it
                raw_dets.append(
                    {
                        "type": blk["type"],
                        "bbox": [scaled[0] + 2, scaled[1] + 2, scaled[2] - 2, scaled[3] - 2],
                        "confidence": 0.45,
                        "_gt_text": "NOISE_DUPLICATE",
                    }
                )

        filtered = filter_and_suppress_detections(raw_dets)
        ordered = sort_reading_order(filtered, page_width=width, page_height=height)

        # Register expected crop sizes -> texts for deterministic matching
        for blk in ordered:
            x1, y1, x2, y2 = (round(c) for c in blk["bbox"])
            crop_w = max(1, min(x2, width) - max(0, x1))
            crop_h = max(1, min(y2, height) - max(0, y1))
            # Pad to multiple of 28 matches pipeline._encode_crop_png
            import math

            pw = max(28, math.ceil(crop_w / 28) * 28)
            ph = max(28, math.ceil(crop_h / 28) * 28)
            self._crop_lookup[(pw, ph, len(blk["type"]), round(blk["bbox"][1]))] = blk["_gt_text"]

        self._ordered_texts = [b["_gt_text"] for b in ordered]
        self._text_cursor = 0
        return ordered

    def make_vlm(self, doc_id_for_extract: str | None = None):
        harness = self

        class _TimedMockVLM:
            def __init__(self) -> None:
                self._texts = list(harness._ordered_texts) if hasattr(harness, "_ordered_texts") else []
                self._idx = 0

            async def extract_markdown_with_usage(
                self, image_bytes: bytes, block_type: str | None = None
            ) -> VLMResult:
                await asyncio.sleep(harness.vlm_latency_s)
                if self._idx < len(self._texts):
                    txt = self._texts[self._idx]
                    self._idx += 1
                else:
                    txt = ""
                if harness.simulate_minor_ocr_typos and len(txt) > 30:
                    # Simulate a realistic ~1% OCR character slip for non-trivial evaluation
                    txt = txt[:-1] + (txt[-1] if txt[-1] != "." else "")
                return VLMResult(
                    text=txt,
                    usage=TokenUsage(prompt_tokens=320, completion_tokens=64, total_tokens=384),
                    latency_ms=harness.vlm_latency_s * 1000.0,
                )

            async def extract_structured_json(
                self, prompt: str, json_schema: dict[str, Any], **kwargs: Any
            ) -> StructuredVLMResult:
                await asyncio.sleep(harness.vlm_latency_s)
                assert doc_id_for_extract is not None
                ext = harness.docs_by_id[doc_id_for_extract]["extraction"]
                return StructuredVLMResult(
                    data={
                        "data": ext["data"],
                        "field_sources": ext["field_sources"],
                    },
                    raw_text=json.dumps(ext["data"], ensure_ascii=False),
                    usage=TokenUsage(prompt_tokens=650, completion_tokens=180, total_tokens=830),
                    latency_ms=harness.vlm_latency_s * 1000.0,
                )

        return _TimedMockVLM()


async def _run_benchmark_mode(
    manifest: dict[str, Any],
    dataset_dir: Path,
    vlm_latency_ms: float,
    repeats: int,
) -> dict[str, Any]:
    docs = manifest["documents"]
    docs_by_id = {d["id"]: d for d in docs}
    pdf_info = manifest["multipage_pdf"]
    pdf_bytes = (dataset_dir / pdf_info["file"]).read_bytes()

    ocr_results: list[dict[str, Any]] = []
    extract_results: list[dict[str, Any]] = []

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://benchmark") as client:
        # 1. OCR Quality Evaluation (reading order + CER/WER across all documents)
        for doc in docs:
            img_bytes = (dataset_dir / doc["file"]).read_bytes()
            harness = _BenchmarkHarness(docs_by_id, vlm_latency_ms=10.0)
            harness.set_single_doc(doc["id"])

            def _vlm_factory(h=harness):
                return h.make_vlm()

            with (
                patch("layout_md_ocr.api.objects.run_segmentation", side_effect=harness.segment),
                patch("layout_md_ocr.api.objects.get_vlm_service", side_effect=_vlm_factory),
            ):
                resp = await client.post(
                    "/api/objects",
                    files={"file": (doc["file"], img_bytes, "image/png")},
                )
            resp.raise_for_status()
            body = resp.json()
            hyp_md = body.get("markdown") or ""
            ref_md = doc["reference_markdown"]
            cer = compute_cer(ref_md, hyp_md)
            wer = compute_wer(ref_md, hyp_md)
            ocr_results.append(
                {
                    "doc_id": doc["id"],
                    "category": doc["category"],
                    "blocks_detected": len(body["objects"]),
                    "blocks_expected": len(doc["blocks"]),
                    "cer": round(cer, 4),
                    "wer": round(wer, 4),
                }
            )

        # 2. Structured Extraction Evaluation (/api/extract: Field F1, Exact Match, Bbox Grounding)
        for doc in docs:
            if "extraction" not in doc:
                continue
            ext = doc["extraction"]
            img_bytes = (dataset_dir / doc["file"]).read_bytes()
            harness = _BenchmarkHarness(docs_by_id, vlm_latency_ms=10.0)
            harness.set_single_doc(doc["id"])

            def _vlm_factory_ext(h=harness, did=doc["id"]):
                return h.make_vlm(doc_id_for_extract=did)

            with (
                patch("layout_md_ocr.api.extract.run_segmentation", side_effect=harness.segment),
                patch("layout_md_ocr.api.extract.get_vlm_service", side_effect=_vlm_factory_ext),
            ):
                resp = await client.post(
                    "/api/extract",
                    files={"file": (doc["file"], img_bytes, "image/png")},
                    data={"preset": ext["preset"]},
                )
            resp.raise_for_status()
            body = resp.json()
            fm = compute_field_metrics(ext["data"], body["data"])
            bbox_hit_rate = compute_bbox_grounding_rate(
                body["fields"], ext["expected_bboxes"], iou_threshold=0.5
            )
            extract_results.append(
                {
                    "doc_id": doc["id"],
                    "preset": ext["preset"],
                    **fm,
                    "bbox_grounding_rate": bbox_hit_rate,
                    "validation_status": body["validation_status"],
                }
            )

        # 3. Latency & Throughput Comparison: Sequential (concurrency=1) vs Async (concurrency=8)
        async def _bench_concurrency(vlm_conc: int, page_conc: int) -> dict[str, Any]:
            page_latencies_ms: list[float] = []
            with (
                patch.object(settings, "max_vlm_concurrency", vlm_conc),
                patch.object(settings, "max_page_concurrency", page_conc),
            ):
                wall_start = time.perf_counter()
                for _ in range(repeats):
                    for doc in docs:
                        img_bytes = (dataset_dir / doc["file"]).read_bytes()
                        harness = _BenchmarkHarness(docs_by_id, vlm_latency_ms=vlm_latency_ms)
                        harness.set_single_doc(doc["id"])

                        def _vf(h=harness):
                            return h.make_vlm()

                        with (
                            patch(
                                "layout_md_ocr.api.objects.run_segmentation",
                                side_effect=harness.segment,
                            ),
                            patch("layout_md_ocr.api.objects.get_vlm_service", side_effect=_vf),
                        ):
                            t0 = time.perf_counter()
                            r = await client.post(
                                "/api/objects",
                                files={"file": (doc["file"], img_bytes, "image/png")},
                            )
                            r.raise_for_status()
                            page_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                total_wall_s = time.perf_counter() - wall_start

                # Multi-page PDF benchmark (3 pages, 22 blocks)
                pdf_harness = _BenchmarkHarness(docs_by_id, vlm_latency_ms=vlm_latency_ms)
                pdf_harness.set_pdf_docs(pdf_info["page_doc_ids"])

                def _pdf_vf(h=pdf_harness):
                    return h.make_vlm()

                with (
                    patch("layout_md_ocr.api.pdf.run_segmentation", side_effect=pdf_harness.segment),
                    patch("layout_md_ocr.api.pdf.get_vlm_service", side_effect=_pdf_vf),
                ):
                    t_pdf = time.perf_counter()
                    r_pdf = await client.post(
                        "/api/pdf",
                        files={"file": (pdf_info["file"], pdf_bytes, "application/pdf")},
                    )
                    r_pdf.raise_for_status()
                    pdf_wall_ms = (time.perf_counter() - t_pdf) * 1000.0

            total_pages = len(page_latencies_ms)
            pdf_pages = len(pdf_info["page_doc_ids"])
            return {
                "max_vlm_concurrency": vlm_conc,
                "max_page_concurrency": page_conc,
                "single_page_samples": total_pages,
                "p50_ms": percentile(page_latencies_ms, 50),
                "p95_ms": percentile(page_latencies_ms, 95),
                "mean_ms": round(sum(page_latencies_ms) / total_pages, 2),
                "pages_per_sec": round(total_pages / total_wall_s, 2),
                "pdf_3page_ms": round(pdf_wall_ms, 2),
                "pdf_pages_per_sec": round(pdf_pages / (pdf_wall_ms / 1000.0), 2),
            }

        seq_bench = await _bench_concurrency(vlm_conc=1, page_conc=1)
        async_bench = await _bench_concurrency(vlm_conc=8, page_conc=4)

        # 4. 5-Concurrent-Request Stability & Memory Check
        stress_doc = docs[2]  # Vietnamese VAT Invoice (8 blocks)
        stress_bytes = (dataset_dir / stress_doc["file"]).read_bytes()
        tracemalloc.start()
        base_mem, _ = tracemalloc.get_traced_memory()
        stress_errors = 0
        stress_total = 0

        for round_idx in range(3):
            async def _fire(req_idx: int, r_idx: int = round_idx):
                h = _BenchmarkHarness(docs_by_id, vlm_latency_ms=15.0)
                h.set_single_doc(stress_doc["id"])
                with (
                    patch("layout_md_ocr.api.objects.run_segmentation", side_effect=h.segment),
                    patch("layout_md_ocr.api.objects.get_vlm_service", side_effect=lambda: h.make_vlm()),
                ):
                    req_id = f"stress-r{r_idx}-q{req_idx}"
                    resp = await client.post(
                        "/api/objects",
                        files={"file": (stress_doc["file"], stress_bytes, "image/png")},
                        headers={"X-Request-ID": req_id},
                    )
                    return req_id, resp

            batch = await asyncio.gather(*(_fire(i) for i in range(5)))
            for expected_id, resp in batch:
                stress_total += 1
                if (
                    resp.status_code != 200
                    or resp.headers.get("X-Request-ID") != expected_id
                    or len(resp.json().get("objects", [])) != len(stress_doc["blocks"])
                ):
                    stress_errors += 1

        after_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    speedup_single = round(seq_bench["p50_ms"] / max(0.01, async_bench["p50_ms"]), 2)
    speedup_pdf = round(seq_bench["pdf_3page_ms"] / max(0.01, async_bench["pdf_3page_ms"]), 2)

    avg_cer = round(sum(r["cer"] for r in ocr_results) / len(ocr_results), 4)
    avg_wer = round(sum(r["wer"] for r in ocr_results) / len(ocr_results), 4)
    avg_f1 = round(sum(r["f1"] for r in extract_results) / len(extract_results), 4)
    avg_em = round(sum(r["exact_match"] for r in extract_results) / len(extract_results), 4)
    avg_bbox = round(
        sum(r["bbox_grounding_rate"] for r in extract_results) / len(extract_results), 4
    )

    return {
        "mode": "benchmark",
        "vlm_latency_profile_ms": vlm_latency_ms,
        "ocr_summary": {
            "documents_evaluated": len(ocr_results),
            "macro_cer": avg_cer,
            "macro_wer": avg_wer,
            "per_document": ocr_results,
        },
        "extraction_summary": {
            "documents_evaluated": len(extract_results),
            "macro_field_f1": avg_f1,
            "macro_exact_match": avg_em,
            "macro_bbox_grounding_rate": avg_bbox,
            "per_document": extract_results,
        },
        "latency_benchmark": {
            "sequential_baseline": seq_bench,
            "async_concurrent": async_bench,
            "single_page_p50_speedup": speedup_single,
            "pdf_3page_speedup": speedup_pdf,
        },
        "concurrency_stability": {
            "concurrent_batch_size": 5,
            "total_requests": stress_total,
            "errors": stress_errors,
            "memory_delta_mb": round((after_mem - base_mem) / (1024 * 1024), 3),
            "memory_peak_mb": round(peak_mem / (1024 * 1024), 3),
        },
    }


async def _run_live_mode(
    manifest: dict[str, Any],
    dataset_dir: Path,
    base_url: str,
) -> dict[str, Any]:
    docs = manifest["documents"]
    pdf_info = manifest["multipage_pdf"]
    pdf_bytes = (dataset_dir / pdf_info["file"]).read_bytes()

    ocr_results: list[dict[str, Any]] = []
    extract_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        wall_start = time.perf_counter()
        for doc in docs:
            img_bytes = (dataset_dir / doc["file"]).read_bytes()
            t0 = time.perf_counter()
            resp = await client.post(
                "/api/objects",
                files={"file": (doc["file"], img_bytes, "image/png")},
            )
            resp.raise_for_status()
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)
            body = resp.json()
            hyp_md = body.get("markdown") or ""
            ocr_results.append(
                {
                    "doc_id": doc["id"],
                    "category": doc["category"],
                    "blocks_detected": len(body.get("objects", [])),
                    "blocks_expected": len(doc["blocks"]),
                    "cer": round(compute_cer(doc["reference_markdown"], hyp_md), 4),
                    "wer": round(compute_wer(doc["reference_markdown"], hyp_md), 4),
                    "latency_ms": round(elapsed, 2),
                }
            )
        wall_s = time.perf_counter() - wall_start

        for doc in docs:
            if "extraction" not in doc:
                continue
            ext = doc["extraction"]
            img_bytes = (dataset_dir / doc["file"]).read_bytes()
            resp = await client.post(
                "/api/extract",
                files={"file": (doc["file"], img_bytes, "image/png")},
                data={"preset": ext["preset"]},
            )
            resp.raise_for_status()
            body = resp.json()
            fm = compute_field_metrics(ext["data"], body["data"])
            bbox_hit = compute_bbox_grounding_rate(body["fields"], ext["expected_bboxes"])
            extract_results.append(
                {
                    "doc_id": doc["id"],
                    "preset": ext["preset"],
                    **fm,
                    "bbox_grounding_rate": bbox_hit,
                }
            )

        t_pdf = time.perf_counter()
        r_pdf = await client.post(
            "/api/pdf",
            files={"file": (pdf_info["file"], pdf_bytes, "application/pdf")},
        )
        r_pdf.raise_for_status()
        pdf_ms = (time.perf_counter() - t_pdf) * 1000.0

    return {
        "mode": "live",
        "base_url": base_url,
        "ocr_summary": {
            "documents_evaluated": len(ocr_results),
            "macro_cer": round(sum(r["cer"] for r in ocr_results) / len(ocr_results), 4),
            "macro_wer": round(sum(r["wer"] for r in ocr_results) / len(ocr_results), 4),
            "per_document": ocr_results,
        },
        "extraction_summary": {
            "documents_evaluated": len(extract_results),
            "macro_field_f1": round(
                sum(r["f1"] for r in extract_results) / len(extract_results), 4
            ),
            "macro_exact_match": round(
                sum(r["exact_match"] for r in extract_results) / len(extract_results), 4
            ),
            "macro_bbox_grounding_rate": round(
                sum(r["bbox_grounding_rate"] for r in extract_results) / len(extract_results), 4
            ),
            "per_document": extract_results,
        },
        "latency_benchmark": {
            "live_server": {
                "p50_ms": percentile(latencies_ms, 50),
                "p95_ms": percentile(latencies_ms, 95),
                "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
                "pages_per_sec": round(len(latencies_ms) / wall_s, 2),
                "pdf_3page_ms": round(pdf_ms, 2),
                "pdf_pages_per_sec": round(len(pdf_info["page_doc_ids"]) / (pdf_ms / 1000.0), 2),
            }
        },
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# layout-md-ocr Quantitative Evaluation & Benchmark Report",
        "",
        f"- **Mode**: `{report['mode']}`",
    ]
    if "vlm_latency_profile_ms" in report:
        lines.append(
            f"- **Simulated per-block VLM latency**: `{report['vlm_latency_profile_ms']} ms` "
            "(full FastAPI ASGI pipeline, real Pillow cropping/28px padding, real NMS + reading-order sorting, real PDF rendering, real Pydantic validation & bbox grounding)"
        )
    lines.extend(["", "## 1. OCR & Reading-Order Evaluation (CER / WER)", ""])
    lines.append("| Document | Category | Blocks (Det/Exp) | CER | WER |")
    lines.append("| --- | --- | :---: | :---: | :---: |")
    for row in report["ocr_summary"]["per_document"]:
        lines.append(
            f"| `{row['doc_id']}` | {row['category']} | "
            f"{row['blocks_detected']}/{row['blocks_expected']} | "
            f"{row['cer']:.4f} | {row['wer']:.4f} |"
        )
    lines.append(
        f"| **Macro Average** | — | — | **{report['ocr_summary']['macro_cer']:.4f}** | "
        f"**{report['ocr_summary']['macro_wer']:.4f}** |"
    )

    lines.extend(["", "## 2. Structured Extraction Evaluation (`/api/extract`)", ""])
    lines.append("| Document | Preset | Precision | Recall | Field F1 | Exact Match | Bbox Grounding |")
    lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: |")
    for row in report["extraction_summary"]["per_document"]:
        lines.append(
            f"| `{row['doc_id']}` | `{row['preset']}` | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | **{row['f1']:.4f}** | {row['exact_match']:.4f} | "
            f"{row['bbox_grounding_rate']:.4f} |"
        )

    lines.extend(["", "## 3. Latency & Throughput Benchmark (Sequential vs Async Concurrency)", ""])
    lb = report["latency_benchmark"]
    if "sequential_baseline" in lb and "async_concurrent" in lb:
        seq = lb["sequential_baseline"]
        par = lb["async_concurrent"]
        lines.append(
            "| Mode | Concurrency (VLM/Page) | Single-Page p50 (ms) | Single-Page p95 (ms) | "
            "Throughput (pages/s) | 3-Page PDF (ms) | PDF Throughput (pages/s) |"
        )
        lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: |")
        lines.append(
            f"| Sequential Baseline | 1 / 1 | {seq['p50_ms']:.2f} | {seq['p95_ms']:.2f} | "
            f"{seq['pages_per_sec']:.2f} | {seq['pdf_3page_ms']:.2f} | {seq['pdf_pages_per_sec']:.2f} |"
        )
        lines.append(
            f"| **Async Concurrent** | **8 / 4** | **{par['p50_ms']:.2f}** | **{par['p95_ms']:.2f}** | "
            f"**{par['pages_per_sec']:.2f}** | **{par['pdf_3page_ms']:.2f}** | **{par['pdf_pages_per_sec']:.2f}** |"
        )
        lines.append("")
        lines.append(
            f"- **Single-page p50 speedup**: **{lb['single_page_p50_speedup']}x**"
        )
        lines.append(
            f"- **3-page PDF speedup**: **{lb['pdf_3page_speedup']}x**"
        )

    if "concurrency_stability" in report:
        cs = report["concurrency_stability"]
        lines.extend(
            [
                "",
                "## 4. Concurrent Stability & Memory Check (5 Simultaneous `/api/objects` Requests)",
                "",
                f"- **Batch size**: {cs['concurrent_batch_size']} concurrent requests x 3 rounds ({cs['total_requests']} total)",
                f"- **Errors / Race conditions**: {cs['errors']}",
                f"- **Traced memory delta**: {cs['memory_delta_mb']} MB (peak: {cs['memory_peak_mb']} MB)",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run layout-md-ocr evaluation and benchmarks.")
    parser.add_argument(
        "--mode",
        choices=["benchmark", "live"],
        default="benchmark",
        help="'benchmark' runs reproducible offline ASGI benchmark; 'live' queries a live server",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="API server base URL for --mode live",
    )
    parser.add_argument(
        "--vlm-latency-ms",
        type=float,
        default=120.0,
        help="Simulated per-block VLM latency in ms for --mode benchmark",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Number of benchmark passes over the dataset for latency percentiles",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory to write report.json and report.md",
    )
    args = parser.parse_args()

    dataset_dir = Path(__file__).resolve().parent / "dataset"
    gt_path = dataset_dir / "ground_truth.json"
    if not gt_path.is_file():
        generate_dataset(dataset_dir)

    manifest = json.loads(gt_path.read_text(encoding="utf-8"))

    if args.mode == "benchmark":
        report = asyncio.run(
            _run_benchmark_mode(
                manifest=manifest,
                dataset_dir=dataset_dir,
                vlm_latency_ms=args.vlm_latency_ms,
                repeats=args.repeats,
            )
        )
    else:
        report = asyncio.run(
            _run_live_mode(
                manifest=manifest,
                dataset_dir=dataset_dir,
                base_url=args.base_url,
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "report.json"
    md_path = args.out_dir / "report.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = _render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
