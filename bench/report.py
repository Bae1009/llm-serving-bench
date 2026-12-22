"""Aggregate per-request rows into per-concurrency summaries and charts."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd


def summarize(rows: Iterable[dict], walls: dict[int, float]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    out = []
    for c, g in df.groupby("concurrency"):
        ok = g[g.ok]
        wall = walls[c]
        out.append({
            "concurrency": c,
            "requests": len(g),
            "success_rate": len(ok) / len(g) if len(g) else 0.0,
            "req_per_s": len(ok) / wall,
            "output_tok_per_s": ok.output_tokens.sum() / wall,
            "ttft_p50_s": ok.ttft_s.quantile(0.5),
            "ttft_p95_s": ok.ttft_s.quantile(0.95),
            "e2e_p50_s": ok.e2e_s.quantile(0.5),
            "e2e_p95_s": ok.e2e_s.quantile(0.95),
            "tpot_p50_ms": ok.tpot_s.quantile(0.5) * 1000,
            "prefill_share_p50": ok.prefill_share.quantile(0.5),
        })
    return pd.DataFrame(out).sort_values("concurrency")


def to_markdown(summary: pd.DataFrame) -> str:
    cols = ["concurrency", "success_rate", "req_per_s", "output_tok_per_s",
            "ttft_p50_s", "ttft_p95_s", "e2e_p95_s", "tpot_p50_ms", "prefill_share_p50"]
    s = summary[cols].copy()
    s["success_rate"] = (s.success_rate * 100).round(1).astype(str) + "%"
    s["prefill_share_p50"] = (s.prefill_share_p50 * 100).round(0).astype(int).astype(str) + "%"
    return s.round(2).to_markdown(index=False)


def plot(summaries: List[tuple[str, pd.DataFrame]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for label, s in summaries:
        axes[0].plot(s.concurrency, s.output_tok_per_s, marker="o", label=label)
        axes[1].plot(s.concurrency, s.ttft_p95_s, marker="o", label=label)
        axes[2].plot(s.concurrency, s.prefill_share_p50 * 100, marker="o", label=label)
    axes[0].set(title="Throughput (output tok/s)", xlabel="concurrent users")
    axes[1].set(title="TTFT p95 (s)", xlabel="concurrent users")
    axes[2].set(title="Time before first token (% of request, p50)", xlabel="concurrent users", ylim=(0, 100))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xscale("log")
    axes[0].legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
