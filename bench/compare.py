"""Overlay several runs (e.g. TP4 x1 vs TP1 x4) on one chart.

    python -m bench.compare results/tp4x1 results/tp1x4 --out results/compare.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .report import plot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/compare.png")
    args = ap.parse_args()
    series = []
    for r in args.runs:
        p = Path(r)
        label = json.loads((p / "config.json").read_text(encoding="utf-8")).get("label", p.name)
        series.append((label, pd.read_csv(p / "summary.csv")))
    plot(series, Path(args.out))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
