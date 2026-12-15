"""Async OpenAI-compatible client wrapper kept for backwards compatibility."""

from __future__ import annotations

import base64
from typing import Any

import httpx
from openai import AsyncOpenAI

from layout_md_ocr.settings import Settings, settings


class OpenAIClient:
    """Thin stateless OpenAI-compatible multimodal client backed by `AsyncOpenAI`."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.settings = cfg or settings
        self.api_key = self.settings.openai_api_key or "not-set"
        self.base_url = self.settings.openai_base_url
        self.model = self.settings.openai_api_model
        self.proxy = self.settings.openai_proxy

        http_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.settings.vlm_timeout_seconds)
        }
        if self.proxy:
            http_kwargs["proxy"] = self.proxy
        self._http_client = httpx.AsyncClient(**http_kwargs)
        self._client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.settings.vlm_timeout_seconds,
            max_retries=0,
            http_client=self._http_client,
        )

    async def predict(
        self,
        image_bytes: bytes,
        prompt: str,
        model: str | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        response = await self._client.chat.completions.create(
            model=model or self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            timeout=timeout or self.settings.vlm_timeout_seconds,
            **kwargs,
        )
        return response.model_dump()

    async def aclose(self) -> None:
        try:
            await self._client.close()
        finally:
            if not self._http_client.is_closed:
                await self._http_client.aclose()
