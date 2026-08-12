"""
missingness.py — 输入缺失鲁棒性测试工具模块
============================================

提供构造人工缺失输入的功能，用于测试已训练好的 MLP-7 模型
在输入传感器缺失时的性能退化。

核心设计原则：
  - 不删除输入列（保持 7 维输入形状不变）；
  - 先制造 missing mask，再用插补值替代缺失位置；
  - 插补统计量只能由 X_train 计算；
  - 所有随机缺失由 numpy.random.default_rng(seed) 控制，确保可复现。

函数列表：
  remove_feature       — 对全体样本固定缺失某一特征
  random_missing_one   — 每条样本随机缺失恰好 1 个特征
  random_missing_k     — 每条样本随机缺失恰好 k 个特征
  compute_feature_means — 仅从训练集计算每个特征的均值
  mean_impute          — 使用给定特征均值插补缺失位置
"""
from __future__ import annotations

import numpy as np
from typing import Optional


# ================================================================
# Missingness 生成函数
# ================================================================

def remove_feature(
    X: np.ndarray,
    feature_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    将整个输入数组中指定 feature_idx 对应的传感器标记为缺失。

    缺失位置用 np.nan 填充，以便随后统一插补。
    不删除列，不修改原始数组。

    Args:
        X: 输入数组，shape (n_samples, n_features)。
           必须为二维 float 数组。
        feature_idx: 要标记为缺失的特征列索引，0-based。

    Returns:
        (X_missing, missing_mask) 元组：
          - X_missing: 与 X shape 相同，缺失位置为 np.nan，
            其他位置保留原始值。
          - missing_mask: 与 X shape 相同的 bool 数组，
            True 表示缺失，False 表示观测到。

    Raises:
        ValueError: X 不是二维数组，或 feature_idx 超出范围。
    """
    if X.ndim != 2:
        raise ValueError(
            f"X 必须为二维数组 (n_samples, n_features)，"
            f"当前维度为 {X.ndim}。"
        )

    n_features = X.shape[1]
    if feature_idx < 0 or feature_idx >= n_features:
        raise ValueError(
            f"feature_idx={feature_idx} 超出范围 [0, {n_features - 1}]。"
        )

    X_missing = X.copy().astype(np.float64)
    missing_mask = np.zeros(X.shape, dtype=bool)
    missing_mask[:, feature_idx] = True
    X_missing[missing_mask] = np.nan

    return X_missing, missing_mask


def random_missing_one(
    X: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对每条样本恰好随机选择 1 个输入特征标记为缺失。

    对于 7 输入模型，每条样本丢失 1/7 个输入。
    每条样本的缺失特征独立随机选择（均匀分布）。

    Args:
        X: 输入数组，shape (n_samples, n_features)。
           必须为二维 float 数组。
        seed: 随机种子，用于 numpy.random.default_rng，
            保证相同 seed 产生完全相同的缺失位置。

    Returns:
        (X_missing, missing_mask) 元组：
          - X_missing: 缺失位置为 np.nan 的数组。
          - missing_mask: True=missing 的 bool 数组。

    Raises:
        ValueError: X 不是二维数组。
    """
    if X.ndim != 2:
        raise ValueError(
            f"X 必须为二维数组 (n_samples, n_features)，"
            f"当前维度为 {X.ndim}。"
        )

    n_samples, n_features = X.shape
    rng = np.random.default_rng(seed)

    # 为每条样本随机选择一个缺失特征
    missing_cols = rng.integers(0, n_features, size=n_samples)

    X_missing = X.copy().astype(np.float64)
    missing_mask = np.zeros(X.shape, dtype=bool)

    for i in range(n_samples):
        missing_mask[i, missing_cols[i]] = True

    X_missing[missing_mask] = np.nan

    return X_missing, missing_mask


def random_missing_k(
    X: np.ndarray,
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对每条样本恰好随机缺失 k 个不同的输入特征。

    同一条样本不会重复选择同一个特征。
    当 k=0 时返回完整输入和全 False mask。
    当 k=1 时功能等价于 random_missing_one，但算法实现不同
    （使用 choice 而非 integers）。

    Args:
        X: 输入数组，shape (n_samples, n_features)。
           必须为二维 float 数组。
        k: 每条样本缺失的特征数量。
           0 <= k <= n_features。
        seed: 随机种子，使用 numpy.random.default_rng(seed)。

    Returns:
        (X_missing, missing_mask) 元组。

    Raises:
        ValueError: X 不是二维数组，或 k 超出合法范围。
    """
    if X.ndim != 2:
        raise ValueError(
            f"X 必须为二维数组 (n_samples, n_features)，"
            f"当前维度为 {X.ndim}。"
        )

    n_samples, n_features = X.shape

    if k < 0 or k > n_features:
        raise ValueError(
            f"k={k} 必须满足 0 <= k <= n_features ({n_features})。"
        )

    X_missing = X.copy().astype(np.float64)
    missing_mask = np.zeros(X.shape, dtype=bool)

    if k == 0:
        return X_missing, missing_mask

    rng = np.random.default_rng(seed)

    for i in range(n_samples):
        missing_cols = rng.choice(n_features, size=k, replace=False)
        missing_mask[i, missing_cols] = True

    X_missing[missing_mask] = np.nan

    return X_missing, missing_mask


# ================================================================
# 插补函数
# ================================================================

def compute_feature_means(
    X_train_raw: np.ndarray,
) -> np.ndarray:
    """
    仅根据训练集计算每个输入特征的均值。

    严禁使用 Validation 或 Test 数据调用此函数。
    这是 mean imputation 的统计量来源。

    Args:
        X_train_raw: 训练集输入，shape (n_train, n_features)。

    Returns:
        特征均值数组，shape (n_features,)。

    Raises:
        ValueError: X_train_raw 不是二维数组。
    """
    if X_train_raw.ndim != 2:
        raise ValueError(
            f"X_train_raw 必须为二维数组 (n_samples, n_features)，"
            f"当前维度为 {X_train_raw.ndim}。"
        )

    return np.nanmean(X_train_raw, axis=0)


def mean_impute(
    X_missing: np.ndarray,
    missing_mask: np.ndarray,
    feature_means: np.ndarray,
) -> np.ndarray:
    """
    使用训练集特征均值插补缺失位置。

    插补发生在 raw physical feature space 中：
      X_raw → 制造 missing → training-set mean imputation
      → input_scaler.transform() → MLP

    不修改输入数组。

    Args:
        X_missing: 含 NaN 的输入数组，shape (n_samples, n_features)。
        missing_mask: bool 数组，True 表示缺失位置，
            shape 必须与 X_missing 一致。
        feature_means: 每个特征的均值，shape (n_features,)。
            必须由 compute_feature_means(X_train) 计算。

    Returns:
        插补后的数组，shape (n_samples, n_features)。
        所有人为缺失的 NaN 已被均值替换。

    Raises:
        ValueError: shape 不一致或 feature_means 维度不对。
    """
    if X_missing.shape != missing_mask.shape:
        raise ValueError(
            f"X_missing shape {X_missing.shape} 与 "
            f"missing_mask shape {missing_mask.shape} 不一致。"
        )

    if X_missing.ndim != 2:
        raise ValueError(
            f"X_missing 必须为二维数组，当前维度为 {X_missing.ndim}。"
        )

    if feature_means.ndim != 1:
        raise ValueError(
            f"feature_means 必须为一维数组，当前维度为 {feature_means.ndim}。"
        )

    n_features = X_missing.shape[1]
    if len(feature_means) != n_features:
        raise ValueError(
            f"feature_means 长度 ({len(feature_means)}) 与 "
            f"X_missing 特征数 ({n_features}) 不匹配。"
        )

    X_imputed = X_missing.copy()

    # 对每个缺失列使用对应的特征均值进行插补
    for j in range(n_features):
        col_mask = missing_mask[:, j]
        if col_mask.any():
            X_imputed[col_mask, j] = feature_means[j]

    return X_imputed


# ================================================================
# Missing Mask 保存与加载
# ================================================================

def save_missing_mask(
    filepath: "str | Path",
    missing_mask: np.ndarray,
    sample_indices: Optional[np.ndarray] = None,
) -> None:
    """
    保存 missing mask 到 npz 文件，以便后续实验复用。

    这样以后 Robust MLP 或其它模型可以面对完全相同的
    "缺失考试题"，保证跨模型比较的公平性。

    Args:
        filepath: 输出文件路径（.npz）。
        missing_mask: bool 数组，shape (n_samples, n_features)。
        sample_indices: 可选，原始 DataFrame 行索引，
            用于核对样本对应关系。
    """
    from pathlib import Path
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {"missing_mask": missing_mask}
    if sample_indices is not None:
        save_dict["sample_indices"] = sample_indices

    np.savez(filepath, **save_dict)


def load_missing_mask(
    filepath: "str | Path",
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    加载已保存的 missing mask。

    Args:
        filepath: npz 文件路径。

    Returns:
        (missing_mask, sample_indices) 元组。
        如果文件中没有 sample_indices，则 sample_indices 为 None。

    Raises:
        FileNotFoundError: 文件不存在。
        KeyError: 缺少必需的 "missing_mask" 键。
    """
    from pathlib import Path
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Missing mask 文件不存在: {filepath}")

    data = np.load(filepath, allow_pickle=True)

    if "missing_mask" not in data:
        raise KeyError(
            f"文件中缺少 'missing_mask' 键。"
            f"当前键: {list(data.keys())}"
        )

    missing_mask = data["missing_mask"]
    sample_indices = data.get("sample_indices", None)

    return missing_mask, sample_indices
