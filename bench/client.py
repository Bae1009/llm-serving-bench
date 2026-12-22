"""Streaming client for OpenAI-compatible chat completion endpoints (vLLM, SGLang, TGI, ...).

One call = one request. We record wall-clock timestamps for:
  - t_send        : request sent
  - t_first_token : first non-empty content chunk received  (-> TTFT)
  - t_done        : stream finished                          (-> end-to-end latency)
and the number of output tokens (from the server's usage block when available,
otherwise counted from streamed chunks).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from typing import Optional

import httpx


@dataclass
class RequestResult:
    request_id: int
    concurrency: int
    input_tokens: int
    output_tokens: int
    ttft_s: Optional[float]
    e2e_s: float
    ok: bool
    error: str = ""

    @property
    def decode_s(self) -> Optional[float]:
        """Time spent after the first token (decode phase, seen from the client)."""
        if self.ttft_s is None:
            return None
        return max(self.e2e_s - self.ttft_s, 0.0)

    @property
    def tpot_s(self) -> Optional[float]:
        """Time per output token after the first one."""
        if self.ttft_s is None or self.output_tokens <= 1:
            return None
        return self.decode_s / (self.output_tokens - 1)

    @property
    def prefill_share(self) -> Optional[float]:
        """Share of the request time spent before the first token.

        Under load this includes queueing, which is exactly what we want to see:
        if most of the time is spent before the first token, adding batch slots
        for decode will not help much.
        """
        if self.ttft_s is None or self.e2e_s <= 0:
            return None
        return self.ttft_s / self.e2e_s

    def to_row(self) -> dict:
        row = asdict(self)
        row.update(decode_s=self.decode_s, tpot_s=self.tpot_s, prefill_share=self.prefill_share)
        return row


async def send_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    input_tokens: int,
    max_tokens: int,
    request_id: int,
    concurrency: int,
    api_key: str = "EMPTY",
    timeout_s: float = 600.0,
) -> RequestResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # ask the server not to stop early so output length is controlled
        "ignore_eos": True,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    t_send = time.perf_counter()
    t_first = None
    n_chunks = 0
    usage_out = None
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions",
            json=payload, headers=headers, timeout=timeout_s,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")[:200]
                return RequestResult(request_id, concurrency, input_tokens, 0, None,
                                     time.perf_counter() - t_send, False, f"HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage_out = chunk["usage"].get("completion_tokens")
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    text = delta.get("content") or delta.get("reasoning_content")
                    if text:
                        if t_first is None:
                            t_first = time.perf_counter()
                        n_chunks += 1
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return RequestResult(request_id, concurrency, input_tokens, n_chunks,
                             None if t_first is None else t_first - t_send,
                             time.perf_counter() - t_send, False, type(e).__name__)
    t_done = time.perf_counter()
    out_tokens = usage_out if usage_out is not None else n_chunks
    return RequestResult(
        request_id=request_id,
        concurrency=concurrency,
        input_tokens=input_tokens,
        output_tokens=out_tokens,
        ttft_s=None if t_first is None else t_first - t_send,
        e2e_s=t_done - t_send,
        ok=t_first is not None,
        error="" if t_first is not None else "no tokens received",
    )
