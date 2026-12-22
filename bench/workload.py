"""Synthetic prompts with a controlled input length.

Real traffic is messy, but for capacity planning you want to vary one thing at a
time. We build prompts out of numbered filler sentences so the token count is
roughly proportional to the requested length, and add a request id so a prefix
cache cannot make every request free (use --shared-prefix to test that case).
"""
from __future__ import annotations

import random

_FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures latency. "
)
# ~16 tokens per filler sentence for common BPE tokenizers (rough, calibrate per model)
TOKENS_PER_FILLER = 16


def make_prompt(target_tokens: int, request_id: int, shared_prefix: bool = False, seed: int = 0) -> str:
    n = max(1, target_tokens // TOKENS_PER_FILLER)
    rng = random.Random(seed + (0 if shared_prefix else request_id))
    parts = [f"[{i}:{rng.randint(0, 9999)}] {_FILLER}" for i in range(n)]
    head = "" if shared_prefix else f"Request {request_id}. "
    tail = "\nSummarize the text above in one long paragraph."
    if shared_prefix:
        tail += f" (request {request_id})"
    return head + "".join(parts) + tail
