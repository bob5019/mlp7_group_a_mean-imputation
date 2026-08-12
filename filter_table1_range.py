#!/usr/bin/env python3
"""
filter_table1_range.py — 过滤数据，仅保留 Table 1 范围内的行

Usage:
    python filter_table1_range.py --input data/Tp_out_data.xlsx --output data/Tp_out_data1.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# 论文 Table 1 输入变量范围
TABLE1_RANGES: dict[str, tuple[float, float]] = {
    "Tpi":       (24.00, 40.00),
    "omega_pi":  ( 6.00, 18.00),
    "Tri":       (66.00, 90.00),
    "omega_ri":  ( 6.00, 18.00),
    "NDW":       ( 6.00, 42.00),
    "vpi":       ( 1.57,  3.88),
    "vri":       ( 0.39,  5.88),
}

INPUT_COLS = list(TABLE1_RANGES.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="过滤 CSV/XLSX 数据，仅保留 Table 1 范围内的行",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="输入文件路径 (.csv 或 .xlsx)",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="输出文件路径 (.csv 或 .xlsx)",
    )
    return parser.parse_args()


def filter_table1_range(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    过滤 DataFrame，仅保留所有输入变量都在 Table 1 范围内的行。

    Returns:
        (filtered_df, stats_dict)
    """
    total = len(df)
    stats = {"total": total}

    # 检查必需列是否存在
    missing = [c for c in INPUT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 逐列检查范围
    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in TABLE1_RANGES.items():
        if col not in df.columns:
            continue
        col_ok = (df[col] >= lo) & (df[col] <= hi)
        n_out = (~col_ok).sum()
        stats[col] = {
            "lo": lo, "hi": hi,
            "min": df[col].min(), "max": df[col].max(),
            "n_below": (df[col] < lo).sum(),
            "n_above": (df[col] > hi).sum(),
            "n_out": n_out,
        }
        mask = mask & col_ok

    filtered = df[mask].copy()
    stats["kept"] = len(filtered)
    stats["dropped"] = total - len(filtered)

    return filtered, stats


def print_report(stats: dict) -> None:
    """打印过滤报告。"""
    print(f"\n{'='*60}")
    print(f"  Table 1 Range Filter Report")
    print(f"{'='*60}")
    print(f"  Total rows:     {stats['total']:>8,}")
    print(f"  Kept:           {stats['kept']:>8,}  ({stats['kept']/stats['total']*100:.1f}%)")
    print(f"  Dropped:        {stats['dropped']:>8,}  ({stats['dropped']/stats['total']*100:.1f}%)")
    print()

    print(f"  {'Variable':<12s} {'Table 1 Range':>20s} {'Actual Range':>28s} {'# Below':>8s} {'# Above':>8s} {'Dropped':>8s}")
    print(f"  {'-'*12} {'-'*20} {'-'*28} {'-'*8} {'-'*8} {'-'*8}")
    for col in INPUT_COLS:
        if col not in stats:
            continue
        s = stats[col]
        table_range = f"[{s['lo']:.2f}, {s['hi']:.2f}]"
        actual_range = f"[{s['min']:.4f}, {s['max']:.4f}]"
        print(f"  {col:<12s} {table_range:>20s} {actual_range:>28s} {s['n_below']:>8,} {s['n_above']:>8,} {s['n_out']:>8,}")
    print(f"{'='*60}\n")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    # 读取
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(input_path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(input_path)
    else:
        print(f"[ERROR] Unsupported format: '{suffix}' (use .csv or .xlsx)")
        sys.exit(1)

    print(f"Loaded: {input_path} ({len(df):,} rows x {len(df.columns)} cols)")

    # 过滤
    filtered, stats = filter_table1_range(df)

    # 打印报告
    print_report(stats)

    # 保存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_suffix = output_path.suffix.lower()
    if out_suffix == ".csv":
        filtered.to_csv(output_path, index=False, float_format="%.6f")
    elif out_suffix in (".xlsx", ".xls"):
        filtered.to_excel(output_path, index=False)
    else:
        print(f"[ERROR] Unsupported output format: '{out_suffix}'")
        sys.exit(1)

    print(f"Saved: {output_path} ({len(filtered):,} rows)\n")


if __name__ == "__main__":
    main()
