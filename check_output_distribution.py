#!/usr/bin/env python3
"""
check_output_distribution.py -- 检查 synthetic_group_a.csv 输出分布 & 与论文指标对比

Usage:
    python check_output_distribution.py [--data data/synthetic_group_a.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 论文 Table 1 输入范围 & MLP-7 指标
# ============================================================
TABLE1_INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Tpi":       (24.00, 40.00),
    "omega_pi":  ( 6.00, 18.00),
    "Tri":       (66.00, 90.00),
    "omega_ri":  ( 6.00, 18.00),
    "NDW":       ( 6.00, 42.00),
    "vpi":       ( 1.57,  3.88),
    "vri":       ( 0.39,  5.88),
}

PAPER_METRICS: dict[str, dict[str, float]] = {
    "Tpo":      {"RMSE": 0.2017, "R2": 0.9994},
    "omega_po": {"RMSE": 0.0663, "R2": 0.9997},
}

# 复现结果（来自 results/paper_comparison.csv）
REPRODUCED_METRICS: dict[str, dict[str, float]] = {
    "Tpo":      {"RMSE": 0.1634, "R2": 0.9987},
    "omega_po": {"RMSE": 0.0553, "R2": 0.9996},
}


def analyze(df: pd.DataFrame) -> None:
    n = len(df)

    print("=" * 72)
    print("  synthetic_group_a.csv -- Output Distribution & Paper Comparison")
    print("=" * 72)
    print(f"  Total samples: {n:,}")
    print()

    # ---- 1. Input range check (quick) ----
    print("-" * 72)
    print("  1. Input Range Check (Table 1)")
    print("-" * 72)
    all_input_ok = True
    for col, (lo, hi) in TABLE1_INPUT_RANGES.items():
        if col not in df.columns:
            continue
        col_min, col_max = df[col].min(), df[col].max()
        ok = col_min >= lo and col_max <= hi
        if not ok:
            all_input_ok = False
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {col:10s}: [{lo:6.2f}, {hi:6.2f}]  actual=[{col_min:.4f}, {col_max:.4f}]")
    print()

    # ---- 2. Output distribution ----
    print("-" * 72)
    print("  2. Output Distribution (Tpo, omega_po)")
    print("-" * 72)
    for col in ["Tpo", "omega_po"]:
        if col not in df.columns:
            continue
        s = df[col]
        print(f"  {col}:")
        print(f"    min={s.min():.4f}   max={s.max():.4f}")
        print(f"    mean={s.mean():.4f}   std={s.std():.4f}")
        print(f"    median={s.median():.4f}   skewness={s.skew():.4f}")
        print(f"    P1={s.quantile(0.01):.4f}   P5={s.quantile(0.05):.4f}")
        print(f"    P25={s.quantile(0.25):.4f}   P75={s.quantile(0.75):.4f}")
        print(f"    P95={s.quantile(0.95):.4f}   P99={s.quantile(0.99):.4f}")
        print()

    # ---- 3. Paper vs Reproduced metrics ----
    print("-" * 72)
    print("  3. Paper MLP-7 Metrics vs Reproduced")
    print("-" * 72)
    print(f"  {'Target':<12s} {'Metric':>6s} {'Paper':>10s} {'Reproduced':>12s} {'Delta':>10s} {'Delta%':>8s}")
    print(f"  {'-'*12} {'-'*6} {'-'*10} {'-'*12} {'-'*10} {'-'*8}")

    for target in ["Tpo", "omega_po"]:
        for metric in ["RMSE", "R2"]:
            p = PAPER_METRICS[target][metric]
            r = REPRODUCED_METRICS[target][metric]
            delta = r - p
            delta_pct = (delta / p) * 100 if p != 0 else 0
            print(f"  {target:<12s} {metric:>6s} {p:>10.4f} {r:>12.4f} {delta:>+10.4f} {delta_pct:>+7.2f}%")
    print()

    # ---- 4. Key observations ----
    print("-" * 72)
    print("  4. Key Observations")
    print("-" * 72)
    print(f"  - Input ranges: {'ALL PASS' if all_input_ok else 'SOME FAIL'}")
    print(f"  - Tpo  RMSE:  reproduced={REPRODUCED_METRICS['Tpo']['RMSE']:.4f} vs paper={PAPER_METRICS['Tpo']['RMSE']:.4f}")
    print(f"    -> Reproduced is BETTER (lower RMSE) by ~{abs(REPRODUCED_METRICS['Tpo']['RMSE'] - PAPER_METRICS['Tpo']['RMSE']):.4f}")
    print(f"  - Tpo  R2:    reproduced={REPRODUCED_METRICS['Tpo']['R2']:.4f} vs paper={PAPER_METRICS['Tpo']['R2']:.4f}")
    print(f"  - omega_po RMSE: reproduced={REPRODUCED_METRICS['omega_po']['RMSE']:.4f} vs paper={PAPER_METRICS['omega_po']['RMSE']:.4f}")
    print(f"    -> Reproduced is BETTER (lower RMSE) by ~{abs(REPRODUCED_METRICS['omega_po']['RMSE'] - PAPER_METRICS['omega_po']['RMSE']):.4f}")
    print(f"  - omega_po R2:   reproduced={REPRODUCED_METRICS['omega_po']['R2']:.4f} vs paper={PAPER_METRICS['omega_po']['R2']:.4f}")
    print()
    print("  NOTE: Better reproduced RMSE is EXPECTED because:")
    print("    1. The model is trained on SYNTHETIC data (physics-informed surrogate)")
    print("    2. The synthetic data has LOW NOISE (~0.15 deg C for Tpo, ~0.05 g/kg for omega_po)")
    print("    3. This is NOT the paper's original 32,975 Novelaire dataset")
    print("    4. An MLP-7 can easily memorize this smooth surrogate model")
    print("    5. The test set comes from the SAME distribution (no distribution shift)")
    print()
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check output distribution of synthetic_group_a.csv",
    )
    parser.add_argument(
        "--data", type=str, default="data/synthetic_group_a.csv",
        help="CSV file path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)

    if not data_path.exists():
        print(f"[ERROR] File not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path)
    analyze(df)


if __name__ == "__main__":
    main()
