"""Tests for stateless AsyncOpenAI VLMService: prompts, retries, fallback, and concurrency."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIStatusError, RateLimitError

from layout_md_ocr.services.vlm import (
    FORMULA_PROMPT,
    HEADER_PROMPT,
    LIST_ITEM_PROMPT,
    TABLE_PROMPT,
    TEXT_PROMPT,
    VLMService,
    get_prompt_for_block_type,
)
from layout_md_ocr.settings import Settings


def _make_completion(content: str, prompt_tokens: int = 100, completion_tokens: int = 25):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _make_api_error(exc_cls, status_code: int, message: str):
    req = httpx.Request("POST", "http://mock-vlm.local/v1/chat/completions")
    resp = httpx.Response(status_code=status_code, request=req)
    return exc_cls(message=message, response=resp, body={"error": {"message": message}})


def test_block_type_specialized_prompts() -> None:
    assert get_prompt_for_block_type("Table") == TABLE_PROMPT
    assert get_prompt_for_block_type("formula") == FORMULA_PROMPT
    assert get_prompt_for_block_type("Title") == HEADER_PROMPT
    assert get_prompt_for_block_type("Section-header") == HEADER_PROMPT
    assert get_prompt_for_block_type("List-item") == LIST_ITEM_PROMPT
    assert get_prompt_for_block_type("Text") == TEXT_PROMPT
    assert get_prompt_for_block_type("unknown-type") == TEXT_PROMPT


def test_vlm_retries_on_429_and_5xx_with_backoff() -> None:
    async def _run() -> None:
        fake_create = AsyncMock(
            side_effect=[
                _make_api_error(RateLimitError, 429, "rate limited"),
                _make_api_error(APIStatusError, 503, "service unavailable"),
                _make_completion(json.dumps({"markdown": "| A | B |\n| --- | --- |\n| 1 | 2 |"})),
            ]
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
            close=AsyncMock(),
        )
        cfg = Settings(
            _env_file=None,
            vlm_max_retries=3,
            vlm_retry_base_delay=0.001,
            vlm_retry_max_delay=0.005,
        )
        service = VLMService(cfg=cfg, client=fake_client)
        res = await service.extract_markdown_with_usage(b"fake-png", block_type="table")

        assert fake_create.await_count == 3
        assert "| A | B |" in res.text
        assert res.usage.total_tokens == 125

    asyncio.run(_run())


def test_vlm_does_not_retry_non_retryable_400_and_falls_back_from_json_schema() -> None:
    async def _run() -> None:
        fake_create = AsyncMock(
            side_effect=[
                _make_api_error(
                    APIStatusError, 400, "response_format json_schema is unsupported"
                ),
                _make_completion(json.dumps({"markdown": "$$E = mc^2$$"}), 80, 15),
            ]
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
            close=AsyncMock(),
        )
        cfg = Settings(_env_file=None, vlm_max_retries=2, vlm_retry_base_delay=0.001)
        service = VLMService(cfg=cfg, client=fake_client)
        res = await service.extract_markdown_with_usage(b"fake-png", block_type="formula")

        assert fake_create.await_count == 2
        first_call_rf = fake_create.await_args_list[0].kwargs["response_format"]
        second_call_rf = fake_create.await_args_list[1].kwargs["response_format"]
        assert first_call_rf["type"] == "json_schema"
        assert second_call_rf["type"] == "json_object"
        assert res.text == "$$E = mc^2$$"
        assert res.usage.total_tokens == 95

    asyncio.run(_run())


def test_vlm_non_format_400_raises_without_retry() -> None:
    async def _run() -> None:
        fake_create = AsyncMock(
            side_effect=_make_api_error(APIStatusError, 400, "invalid image payload")
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
            close=AsyncMock(),
        )
        cfg = Settings(_env_file=None, vlm_max_retries=3, vlm_retry_base_delay=0.001)
        service = VLMService(cfg=cfg, client=fake_client)

        with pytest.raises(APIStatusError):
            await service.extract_markdown_with_usage(b"bad-bytes", block_type="text")

        assert fake_create.await_count == 1

    asyncio.run(_run())


def test_vlm_stateless_parallel_calls_do_not_leak_context() -> None:
    """Verify multiple concurrent calls on the same VLMService send fresh 2-message contexts."""

    async def _run() -> None:
        seen_message_lengths: list[int] = []

        async def _fake_create(**kwargs):
            msgs = kwargs["messages"]
            seen_message_lengths.append(len(msgs))
            await asyncio.sleep(0.01)
            user_text = msgs[1]["content"][0]["text"]
            tag = "table" if "table" in user_text.lower() else "text"
            return _make_completion(json.dumps({"markdown": f"result-{tag}"}))

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=_fake_create))),
            close=AsyncMock(),
        )
        service = VLMService(cfg=Settings(_env_file=None), client=fake_client)
        results = await asyncio.gather(
            service.extract_markdown(b"img-1", block_type="table"),
            service.extract_markdown(b"img-2", block_type="text"),
            service.extract_markdown(b"img-3", block_type="table"),
            service.extract_markdown(b"img-4", block_type="text"),
            service.extract_markdown(b"img-5", block_type="text"),
        )
        assert results == [
            "result-table",
            "result-text",
            "result-table",
            "result-text",
            "result-text",
        ]
        # Every call must have exactly [system, user] — zero accumulated history!
        assert seen_message_lengths == [2, 2, 2, 2, 2]

    asyncio.run(_run())
