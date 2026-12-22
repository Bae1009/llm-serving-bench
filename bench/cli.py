"""Command line entry point.

Example (vLLM running on localhost:8000):

    python -m bench.cli --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B \
        --concurrency 1 4 8 16 32 64 --input-tokens 2000 --output-tokens 256 \
        --duration 120 --label "TP1 x4" --out results/tp1x4
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from .report import plot, summarize, to_markdown
from .runner import run_level


def main() -> None:
    ap = argparse.ArgumentParser(description="Concurrency sweep for OpenAI-compatible LLM servers")
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--input-tokens", type=int, default=1000)
    ap.add_argument("--output-tokens", type=int, default=256)
    ap.add_argument("--duration", type=float, default=60.0, help="seconds per concurrency level")
    ap.add_argument("--max-requests", type=int, default=10_000, help="cap per level")
    ap.add_argument("--shared-prefix", action="store_true", help="same long prefix for every request (prefix-cache test)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, walls = [], {}
    for c in args.concurrency:
        res, wall = asyncio.run(run_level(
            args.base_url, args.model, c, args.input_tokens, args.output_tokens,
            args.duration, args.max_requests, args.shared_prefix, args.api_key))
        walls[c] = wall
        rows += [r.to_row() for r in res]
        ok = sum(r.ok for r in res)
        print(f"[C={c:>4}] {ok}/{len(res)} ok in {wall:.1f}s")

    pd.DataFrame(rows).to_csv(out / "requests.csv", index=False)
    summary = summarize(rows, walls)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    plot([(args.label, summary)], out / "summary.png")
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
