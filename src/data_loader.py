"""
data_loader.py — 数据读取与质量检查
===================================

支持 CSV 和 XLSX 格式的数据文件读取，并进行全面的数据质量检查。
"""
from __future__ import annotations


import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import json
import warnings


# 必需的列名
REQUIRED_INPUT_COLS: list[str] = [
    "Tpi", "omega_pi", "Tri", "omega_ri", "NDW", "vpi", "vri"
]
REQUIRED_TARGET_COLS: list[str] = [
    "Tpo", "omega_po"
]
REQUIRED_COLS: list[str] = REQUIRED_INPUT_COLS + REQUIRED_TARGET_COLS

# 论文规定的变量范围
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Tpi": (24.0, 40.0),
    "omega_pi": (6.0, 18.0),
    "Tri": (66.0, 90.0),
    "omega_ri": (6.0, 18.0),
    "NDW": (6.0, 42.0),
    "vpi": (1.57, 3.88),
    "vri": (0.39, 5.88),
}


def load_data(filepath: str | Path) -> pd.DataFrame:
    """
    加载 CSV 或 XLSX 数据文件。

    Args:
        filepath: 数据文件路径。

    Returns:
        Pandas DataFrame。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件格式不支持。
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"数据文件不存在: {filepath}")

    suffix = filepath.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(filepath)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"不支持的文件格式: '{suffix}'。支持: .csv, .xlsx, .xls。")


def check_data_quality(
    df: pd.DataFrame,
    drop_missing: bool = False,
    drop_duplicates: bool = False,
    drop_out_of_range: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    执行全面的数据质量检查，返回清洗后的数据和报告。

    检查项目：
      - 数据行数和列数
      - 列名是否完整
      - 数据类型是否为数值
      - 缺失值
      - 重复行
      - NaN / ±Inf
      - 非数值数据
      - 输入变量是否超出论文规定范围

    Args:
        df: 原始数据帧。
        drop_missing: 是否删除含缺失值的行。
        drop_duplicates: 是否删除重复行。
        drop_out_of_range: 是否删除超出范围的行。

    Returns:
        (清洗后的 DataFrame, 数据质量报告字典)。

    Raises:
        ValueError: 缺少必需列或包含无法转换的非数值数据。
    """
    report = {
        "original_rows": len(df),
        "original_columns": len(df.columns),
        "columns": list(df.columns),
        "issues": [],
    }

    # 1. 检查必需列
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"缺少必需的列: {missing_cols}。\n"
            f"必需列: {REQUIRED_COLS}"
        )

    # 只保留需要的列（按顺序）
    df = df[REQUIRED_COLS].copy()

    # 2. 检查并转换数据类型
    non_numeric_cols = []
    for col in REQUIRED_COLS:
        if df[col].dtype == object:
            # 尝试转换为数值
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                non_numeric_cols.append(col)

    if non_numeric_cols:
        # 找出具体问题行
        error_details = []
        for col in non_numeric_cols:
            mask = pd.to_numeric(df[col], errors="coerce").isna() & df[col].notna()
            bad_rows = df.index[mask].tolist()
            if bad_rows:
                error_details.append(f"  列 '{col}' 行 {bad_rows[:10]} 包含非数值数据")
        raise ValueError(
            f"以下列包含无法转换为数值的数据:\n" + "\n".join(error_details)
        )

    # 强制所有列为 float
    for col in REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. 检查 NaN
    nan_counts = df.isna().sum()
    total_nan = nan_counts.sum()
    report["nan_counts"] = nan_counts.to_dict()
    report["total_nan"] = int(total_nan)
    if total_nan > 0:
        report["issues"].append(f"发现 {total_nan} 个 NaN 值。")
        if drop_missing:
            before = len(df)
            df = df.dropna()
            report["dropped_nan_rows"] = before - len(df)
        else:
            report["dropped_nan_rows"] = 0

    # 4. 检查 ±Inf
    inf_mask = np.isinf(df.select_dtypes(include=[np.number]))
    inf_count = inf_mask.sum().sum()
    report["inf_count"] = int(inf_count)
    if inf_count > 0:
        inf_cols = inf_mask.sum()[inf_mask.sum() > 0].to_dict()
        report["inf_columns"] = {str(k): int(v) for k, v in inf_cols.items()}
        report["issues"].append(f"发现 {inf_count} 个 ±Inf 值。")
        # 将 Inf 替换为 NaN 然后 drop
        df = df.replace([np.inf, -np.inf], np.nan)
        before = len(df)
        df = df.dropna()
        report["dropped_inf_rows"] = before - len(df)

    # 5. 检查重复行
    dup_count = df.duplicated().sum()
    report["duplicate_rows"] = int(dup_count)
    if dup_count > 0:
        report["issues"].append(f"发现 {dup_count} 个重复行。")
        if drop_duplicates:
            before = len(df)
            df = df.drop_duplicates()
            report["dropped_duplicate_rows"] = before - len(df)
        else:
            report["dropped_duplicate_rows"] = 0

    # 6. 检查输入变量范围
    range_violations = {}
    for col in REQUIRED_INPUT_COLS:
        low, high = INPUT_RANGES[col]
        below = (df[col] < low).sum()
        above = (df[col] > high).sum()
        if below > 0 or above > 0:
            range_violations[col] = {"below_min": int(below), "above_max": int(above)}
            report["issues"].append(
                f"列 '{col}' 有 {below} 行低于最小值 {low}，{above} 行高于最大值 {high}。"
            )

    report["range_violations"] = range_violations

    if range_violations and drop_out_of_range:
        before = len(df)
        for col in REQUIRED_INPUT_COLS:
            low, high = INPUT_RANGES[col]
            df = df[(df[col] >= low) & (df[col] <= high)]
        report["dropped_out_of_range_rows"] = before - len(df)
    else:
        report["dropped_out_of_range_rows"] = 0

    # 7. 最终统计
    report["final_rows"] = len(df)
    report["final_columns"] = len(df.columns)
    report["dtypes"] = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}

    # 基本统计
    report["basic_stats"] = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
        }
        for col in REQUIRED_COLS
    }

    return df, report


def save_data_quality_report(report: dict, filepath: Path) -> None:
    """保存数据质量报告为 JSON 文件。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
