#!/usr/bin/env python3
"""
check_table1_ranges.py — 检查 synthetic_group_a.csv 是否在论文 Table 1 范围内

论文 Table 1 输入变量范围:
    Tpi:       24.00 – 40.00  °C    (处理空气进口温度)
    omega_pi:   6.00 – 18.00  g/kg   (处理空气进口湿度)
    Tri:       66.00 – 90.00  °C    (再生空气进口温度)
    omega_ri:   6.00 – 18.00  g/kg   (再生空气进口湿度)
    NDW:        6.00 – 42.00  rph    (转轮转速)
    vpi:        1.57 –  3.88  m/s    (处理空气迎面风速)
    vri:        0.39 –  5.88  m/s    (再生空气迎面风速)

Usage:
    python check_table1_ranges.py [--data data/synthetic_group_a.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# ============================================================
# 论文 Table 1 中定义的输入变量范围
# ============================================================
TABLE1_RANGES: dict[str, tuple[float, float]] = {
    "Tpi":       (24.00, 40.00),
    "omega_pi":  ( 6.00, 18.00),
    "Tri":       (66.00, 90.00),
    "omega_ri":  ( 6.00, 18.00),
    "NDW":       ( 6.00, 42.00),
    "vpi":       ( 1.57,  3.88),
    "vri":       ( 0.39,  5.88),
}

# 变量描述（中文）
VAR_DESC: dict[str, str] = {
    "Tpi":       "处理空气进口温度",
    "omega_pi":  "处理空气进口湿度",
    "Tri":       "再生空气进口温度",
    "omega_ri":  "再生空气进口湿度",
    "NDW":       "转轮转速",
    "vpi":       "处理空气迎面风速",
    "vri":       "再生空气迎面风速",
}

# 变量单位
VAR_UNIT: dict[str, str] = {
    "Tpi":       "°C",
    "omega_pi":  "g/kg",
    "Tri":       "°C",
    "omega_ri":  "g/kg",
    "NDW":       "rph",
    "vpi":       "m/s",
    "vri":       "m/s",
}


def check_ranges(df: pd.DataFrame) -> dict:
    """
    检查 DataFrame 中各列是否在 Table 1 范围内。

    Returns:
        dict: {
            "all_pass": bool,
            "columns": { col: { "min", "max", "lo", "hi", "pass", "violations", "violation_indices" } },
            "output_columns": { col: { "min", "max", "mean", "std" } },
        }
    """
    result: dict = {"all_pass": True, "columns": {}, "output_columns": {}}

    for col in TABLE1_RANGES:
        if col not in df.columns:
            print(f"[WARN] 列 '{col}' 不在 CSV 中, 跳过检查")
            continue

        lo, hi = TABLE1_RANGES[col]
        col_min = df[col].min()
        col_max = df[col].max()

        # 找出超出范围的行
        below = df[df[col] < lo]
        above = df[df[col] > hi]
        n_violations = len(below) + len(above)
        passes = n_violations == 0

        if not passes:
            result["all_pass"] = False

        result["columns"][col] = {
            "min": col_min,
            "max": col_max,
            "lo": lo,
            "hi": hi,
            "pass": passes,
            "n_violations": n_violations,
            "n_below": len(below),
            "n_above": len(above),
        }

    # 输出列统计（不在 Table 1 中，仅作参考）
    output_cols = [c for c in df.columns if c not in TABLE1_RANGES]
    for col in output_cols:
        result["output_columns"][col] = {
            "min": df[col].min(),
            "max": df[col].max(),
            "mean": df[col].mean(),
            "std": df[col].std(),
        }

    return result


def print_report(df: pd.DataFrame, result: dict) -> None:
    """打印格式化的检查报告。"""
    n_rows = len(df)
    n_cols = len(df.columns)

    print("=" * 72)
    print("  Table 1 范围检查报告")
    print("=" * 72)
    print(f"  文件行数: {n_rows:,}")
    print(f"  文件列数: {n_cols}")
    print(f"  检查列数: {len(TABLE1_RANGES)} (7 个输入变量)")
    print()

    # ---- 逐列详细结果 ----
    all_pass = True
    for col in TABLE1_RANGES:
        if col not in result["columns"]:
            continue
        info = result["columns"][col]
        lo, hi = info["lo"], info["hi"]
        unit = VAR_UNIT.get(col, "")
        desc = VAR_DESC.get(col, col)

        status = "[PASS]" if info["pass"] else "[FAIL]"
        if not info["pass"]:
            all_pass = False

        print(f"  {status} {col} ({desc})")
        print(f"         Table 1 范围: [{lo:.2f}, {hi:.2f}] {unit}")
        print(f"         CSV 实际范围: [{info['min']:.6f}, {info['max']:.6f}] {unit}")

        if not info["pass"]:
            print(f"         违规行数: {info['n_violations']:,}")
            print(f"           - 低于下限: {info['n_below']:,} 行")
            print(f"           - 高于上限: {info['n_above']:,} 行")
        print()

    # ---- 输出列统计 ----
    if result["output_columns"]:
        print("-" * 72)
        print("  输出变量统计（不在 Table 1 中，仅作参考）")
        print("-" * 72)
        for col, stats in result["output_columns"].items():
            print(f"  {col}:")
            print(f"    min={stats['min']:.6f}  max={stats['max']:.6f}"
                  f"  mean={stats['mean']:.6f}  std={stats['std']:.6f}")
        print()

    # ---- 总结 ----
    print("=" * 72)
    if all_pass:
        print("  [PASS] All 7 input variables are within Table 1 ranges!")
    else:
        print("  [FAIL] Some variables exceed Table 1 ranges, see details above!")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查 CSV 数据是否在论文 Table 1 范围内",
    )
    parser.add_argument(
        "--data", type=str, default="data/synthetic_group_a.csv",
        help="CSV 文件路径 (默认: data/synthetic_group_a.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)

    if not data_path.exists():
        print(f"[ERROR] 文件不存在: {data_path}")
        sys.exit(1)

    # 读取 CSV
    print(f"读取数据: {data_path}")
    df = pd.read_csv(data_path)
    print(f"  读取 {len(df):,} 行 x {len(df.columns)} 列\n")

    # 检查范围
    result = check_ranges(df)

    # 打印报告
    print_report(df, result)

    # 返回码
    if not result["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
