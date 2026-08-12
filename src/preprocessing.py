"""
preprocessing.py — 数据划分与归一化
==================================

复现假设：
  - 数据划分比例 70%/15%/15%（论文未公开）
  - MinMaxScaler 缩放到 [-1, 1]（论文未公开归一化方法）
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Optional
import joblib
import json


def split_data(
    df: pd.DataFrame,
    input_features: list[str],
    target_features: list[str],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> dict:
    """
    按指定比例划分数据集。

    划分顺序：先分出训练集，再将剩余数据分为验证集和测试集。

    复现假设：论文没有公开具体的训练/验证/测试划分方式和比例。

    Args:
        df: 包含全部数据的 DataFrame。
        input_features: 输入特征列名列表。
        target_features: 目标变量列名列表。
        train_ratio: 训练集比例。
        validation_ratio: 验证集比例。
        test_ratio: 测试集比例。
        random_seed: 随机种子。

    Returns:
        包含 X_train, y_train, X_val, y_val, X_test, y_test
        以及对应原始索引的字典。
    """
    total = train_ratio + validation_ratio + test_ratio
    if abs(total - 1.0) > 1e-10:
        raise ValueError(f"划分比例之和必须为 1.0，当前为 {total}。")

    X = df[input_features].values.astype(np.float64)
    y = df[target_features].values.astype(np.float64)
    indices = df.index.values

    # 第一步：划分训练集
    val_test_ratio = validation_ratio + test_ratio
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, indices,
        test_size=val_test_ratio,
        random_state=random_seed,
        shuffle=True,
    )

    # 第二步：将剩余数据划分为验证集和测试集
    val_ratio_in_temp = validation_ratio / val_test_ratio
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp,
        test_size=(1.0 - val_ratio_in_temp),
        random_state=random_seed,
        shuffle=True,
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
    }


def fit_scalers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_range: tuple = (-1.0, 1.0),
) -> tuple[MinMaxScaler, MinMaxScaler]:
    """
    在训练集上拟合并返回独立的输入 scaler 和输出 scaler。

    复现假设：归一化使用 MinMaxScaler 缩放到 [-1, 1]，
    论文未公开其归一化方法。

    Args:
        X_train: 训练集输入数据。
        y_train: 训练集目标数据。
        feature_range: MinMaxScaler 的 feature_range 参数。

    Returns:
        (input_scaler, output_scaler) 元组。
    """
    x_scaler = MinMaxScaler(feature_range=feature_range)
    x_scaler.fit(X_train)

    y_scaler = MinMaxScaler(feature_range=feature_range)
    y_scaler.fit(y_train)

    return x_scaler, y_scaler


def transform_data(
    X: np.ndarray,
    y: Optional[np.ndarray],
    x_scaler: MinMaxScaler,
    y_scaler: MinMaxScaler,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    使用已拟合的 scaler 转换数据。

    Args:
        X: 输入数据。
        y: 目标数据（可为 None，用于仅转换输入的场景）。
        x_scaler: 输入 scaler。
        y_scaler: 输出 scaler。

    Returns:
        (X_scaled, y_scaled) 元组。
    """
    X_scaled = x_scaler.transform(X) if X is not None else None
    y_scaled = y_scaler.transform(y) if y is not None else None
    return X_scaled, y_scaled


def save_scalers(
    x_scaler: MinMaxScaler,
    y_scaler: MinMaxScaler,
    models_dir: Path,
) -> None:
    """保存 scaler 对象。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(x_scaler, models_dir / "input_scaler.joblib")
    joblib.dump(y_scaler, models_dir / "output_scaler.joblib")


def load_scalers(models_dir: Path) -> tuple[MinMaxScaler, MinMaxScaler]:
    """加载 scaler 对象。"""
    x_scaler = joblib.load(models_dir / "input_scaler.joblib")
    y_scaler = joblib.load(models_dir / "output_scaler.joblib")
    return x_scaler, y_scaler


def save_feature_names(
    input_features: list[str],
    target_features: list[str],
    models_dir: Path,
) -> None:
    """保存特征和目标名称。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(input_features, f, indent=2, ensure_ascii=False)
    with open(models_dir / "target_names.json", "w", encoding="utf-8") as f:
        json.dump(target_features, f, indent=2, ensure_ascii=False)


def load_feature_names(models_dir: Path) -> tuple[list[str], list[str]]:
    """加载特征和目标名称。"""
    with open(models_dir / "feature_names.json", "r", encoding="utf-8") as f:
        input_features = json.load(f)
    with open(models_dir / "target_names.json", "r", encoding="utf-8") as f:
        target_features = json.load(f)
    return input_features, target_features


def save_split_indices(
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    filepath: Path,
) -> None:
    """保存划分后的原始行索引。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        filepath,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
    )


def load_split_indices(filepath: Path) -> dict[str, np.ndarray]:
    """
    从 npz 文件加载训练/验证/测试集的原始 DataFrame 行索引。

    包含以下安全检查：
      1. 文件存在性检查；
      2. 必需的键名存在性检查；
      3. 三组索引互斥性检查。

    Args:
        filepath: split_indices.npz 文件路径。

    Returns:
        包含 "idx_train"、"idx_val"、"idx_test" 键的字典，
        每个值均为 numpy 数组（原始 DataFrame 行标签）。

    Raises:
        FileNotFoundError: 文件不存在。
        KeyError: 缺少必需的键。
        ValueError: 三组索引存在重叠。
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"划分索引文件不存在: {filepath}。\n"
            f"请先运行 train.py 生成该文件。"
        )

    data = np.load(filepath, allow_pickle=True)

    required_keys = {"idx_train", "idx_val", "idx_test"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise KeyError(
            f"划分索引文件缺少必需的键: {missing_keys}。\n"
            f"当前包含的键: {list(data.keys())}"
        )

    idx_train = data["idx_train"]
    idx_val = data["idx_val"]
    idx_test = data["idx_test"]

    # 检查三组索引是否存在重叠
    train_set = set(idx_train)
    val_set = set(idx_val)
    test_set = set(idx_test)

    overlap_tv = train_set & val_set
    overlap_tt = train_set & test_set
    overlap_vt = val_set & test_set

    if overlap_tv or overlap_tt or overlap_vt:
        msg_parts = ["划分索引存在重叠:"]
        if overlap_tv:
            msg_parts.append(f"  train ∩ val: {sorted(overlap_tv)}")
        if overlap_tt:
            msg_parts.append(f"  train ∩ test: {sorted(overlap_tt)}")
        if overlap_vt:
            msg_parts.append(f"  val ∩ test: {sorted(overlap_vt)}")
        raise ValueError("\n".join(msg_parts))

    return {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
    }


def validate_split_indices(
    df: "pd.DataFrame",
    split_indices: dict[str, np.ndarray],
) -> None:
    """
    验证从 npz 加载的划分索引与当前 DataFrame 的一致性。

    检查项目：
      1. DataFrame 的 index 必须唯一；
      2. 保存的所有索引必须在当前 DataFrame 中全部存在；
      3. train / val / test 索引不能与当前 DataFrame 的重复索引发生歧义。

    Args:
        df: 当前加载的数据帧。
        split_indices: load_split_indices() 返回的字典。

    Raises:
        ValueError: 索引验证失败。
    """
    # 1. 检查 DataFrame index 唯一性
    if df.index.has_duplicates:
        n_dup = df.index.duplicated().sum()
        raise ValueError(
            f"DataFrame 索引不唯一，存在 {n_dup} 个重复索引。\n"
            f"无法安全地使用 .loc[] 恢复固定划分。"
        )

    # 2. 检查所有保存的索引是否存在于当前 DataFrame
    all_indices = set(df.index)
    for name, idx_array in [
        ("idx_train", split_indices["idx_train"]),
        ("idx_val", split_indices["idx_val"]),
        ("idx_test", split_indices["idx_test"]),
    ]:
        idx_set = set(idx_array)
        missing = idx_set - all_indices
        if missing:
            raise ValueError(
                f"划分索引 '{name}' 中有 {len(missing)} 个索引在当前数据中不存在。\n"
                f"示例缺失索引: {sorted(missing)[:10]}...\n"
                f"当前数据集与生成 split_indices.npz 时的数据版本不一致。"
            )

    print("  ✓ 划分索引验证通过:")
    print(f"    训练集索引: {len(split_indices['idx_train'])} 个")
    print(f"    验证集索引: {len(split_indices['idx_val'])} 个")
    print(f"    测试集索引: {len(split_indices['idx_test'])} 个")
    print(f"    DataFrame 索引唯一，所有保存的索引均可找到。")
