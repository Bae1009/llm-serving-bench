"""Closed-loop load generator: keep exactly C requests in flight.

For each concurrency level C we start C workers; each worker sends a request,
waits for it to finish, and immediately sends the next one until the level has
run for `duration_s` (or `requests_per_level` requests are done). This models
"C users who each wait for their answer", which is how most chat/RAG traffic
behaves and makes saturation easy to see.
"""
from __future__ import annotations

import asyncio
import time
from typing import List

import httpx

from .client import RequestResult, send_chat
from .workload import make_prompt


async def run_level(
    base_url: str,
    model: str,
    concurrency: int,
    input_tokens: int,
    output_tokens: int,
    duration_s: float,
    max_requests: int,
    shared_prefix: bool = False,
    api_key: str = "EMPTY",
    warmup: int = 1,
) -> tuple[List[RequestResult], float]:
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(limits=limits, timeout=None) as client:
        # warm-up requests are not recorded (graph capture, cache allocation, ...)
        for i in range(warmup):
            await send_chat(client, base_url, model, make_prompt(input_tokens, -1 - i),
                            input_tokens, min(output_tokens, 16), -1 - i, concurrency, api_key)

        results: List[RequestResult] = []
        counter = 0
        start = time.perf_counter()
        deadline = start + duration_s

        async def worker() -> None:
            nonlocal counter
            while time.perf_counter() < deadline and counter < max_requests:
                rid = counter
                counter += 1
                prompt = make_prompt(input_tokens, rid, shared_prefix)
                res = await send_chat(client, base_url, model, prompt, input_tokens,
                                      output_tokens, rid, concurrency, api_key)
                results.append(res)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - start
    return results, wall
