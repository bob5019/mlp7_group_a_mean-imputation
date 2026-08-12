#!/usr/bin/env python3
"""
evaluate_missingness.py — 输入缺失鲁棒性测试脚本
=================================================

加载已经训练好的 Original MLP-7 模型，在固定验证集（或测试集）上
测试不同程度和模式的输入传感器缺失对模型性能的影响。

设计原则：
  - 不重新训练模型；
  - 不重新划分数据；
  - 不修改网络结构；
  - 插补统计量仅从训练集计算；
  - 所有随机缺失由 seed 控制，确保可复现。

实验：
  A. Complete Baseline — 完整输入下的模型性能
  B. Single Sensor Ablation — 逐个传感器缺失
  C. Random-1 — 每条样本恰好缺失 1 个传感器
  D. Random-k — 每条样本恰好缺失 k 个传感器

用法:
    # 运行所有实验（默认验证集）
    python evaluate_missingness.py \
        --data data/group_a_data.xlsx \
        --model-dir models \
        --seed 42

    # 仅运行 Single Sensor Ablation
    python evaluate_missingness.py \
        --data data/group_a_data.xlsx \
        --model-dir models \
        --experiment single_sensor

    # 运行 Random-1
    python evaluate_missingness.py \
        --data data/group_a_data.xlsx \
        --model-dir models \
        --experiment random_one --seed 42

    # 运行 Random-k, k=2
    python evaluate_missingness.py \
        --data data/group_a_data.xlsx \
        --model-dir models \
        --experiment random_k --k 2 --seed 42
"""
from __future__ import annotations

import argparse
import sys
import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from config import (
    ROOT_DIR, MODELS_DIR, RESULTS_DIR,
    DROP_MISSING, DROP_DUPLICATES, DROP_OUT_OF_RANGE,
    INPUT_FEATURES, TARGET_FEATURES, INPUT_RANGES,
)

from src.data_loader import load_data, check_data_quality
from src.preprocessing import (
    load_scalers,
    load_feature_names,
    load_split_indices,
    validate_split_indices,
)
from src.model import MLP7
from src.metrics import compute_metrics_dataframe
from src.utils import select_device, get_device_name
from src.missingness import (
    remove_feature,
    random_missing_one,
    random_missing_k,
    compute_feature_means,
    mean_impute,
    save_missing_mask,
    load_missing_mask,
)


# ================================================================
# 结果目录
# ================================================================
MISSINGNESS_DIR = RESULTS_DIR / "missingness"
MASKS_DIR = MISSINGNESS_DIR / "masks"


# ================================================================
# 模型加载
# ================================================================

def load_trained_model(
    model_dir: Path,
    device: torch.device,
) -> tuple[MLP7, dict]:
    """
    加载训练好的 MLP-7 模型和配置。

    复用 predict.py 中的加载逻辑。

    Args:
        model_dir: 模型目录。
        device: 计算设备。

    Returns:
        (model, model_config) 元组。
    """
    config_path = model_dir / "model_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"模型配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    model_path = model_dir / "final_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"模型权重文件不存在: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = MLP7(
        input_dim=model_config.get("input_dim", 7),
        hidden_layers=model_config.get("hidden_layers", [30, 30]),
        output_dim=model_config.get("output_dim", 2),
        activation=model_config.get("activation", "tanh"),
        weight_init=model_config.get("weight_init", "xavier_uniform"),
        bias_init=model_config.get("bias_init", 0.0),
        dtype=model_config.get("dtype", "float64"),
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, model_config


# ================================================================
# 预测辅助函数
# ================================================================

def predict_raw(
    model: MLP7,
    X_raw: np.ndarray,
    x_scaler,
    y_scaler,
    device: torch.device,
) -> np.ndarray:
    """
    对 raw physical space 输入进行预测，返回 raw physical space 输出。

    流程：
      X_raw → input_scaler.transform() → MLP → inverse_transform()

    Args:
        model: 训练好的 MLP-7 模型（已 eval）。
        X_raw: raw 物理空间输入，shape (n_samples, n_features)。
        x_scaler: 训练好的输入 MinMaxScaler。
        y_scaler: 训练好的输出 MinMaxScaler。
        device: 计算设备。

    Returns:
        反归一化后的预测值，shape (n_samples, n_outputs)。
    """
    dtype = model._torch_dtype

    X_scaled = x_scaler.transform(X_raw)
    X_t = torch.tensor(X_scaled, dtype=dtype, device=device)

    with torch.no_grad():
        y_scaled = model(X_t).cpu().numpy()

    y_pred = y_scaler.inverse_transform(y_scaled)
    return y_pred


# ================================================================
# 实验 A: Complete Baseline
# ================================================================

def run_complete_baseline(
    model: MLP7,
    X_eval_raw: np.ndarray,
    y_eval_raw: np.ndarray,
    x_scaler,
    y_scaler,
    device: torch.device,
    split_name: str,
) -> pd.DataFrame:
    """
    实验 A：完整输入下的模型性能（Baseline）。

    Args:
        model: 训练好的模型。
        X_eval_raw: 评价集 raw 输入。
        y_eval_raw: 评价集 raw 目标。
        x_scaler: 输入 scaler。
        y_scaler: 输出 scaler。
        device: 计算设备。
        split_name: 数据集名称（"validation" 或 "test"）。

    Returns:
        包含指标和预测结果的 DataFrame。
    """
    print(f"\n{'='*60}")
    print(f"实验 A：Complete Baseline（{split_name}）")
    print(f"{'='*60}")

    y_pred = predict_raw(model, X_eval_raw, x_scaler, y_scaler, device)
    metrics_df = compute_metrics_dataframe(
        y_eval_raw, y_pred, TARGET_FEATURES, dataset_name=split_name
    )

    print(f"  完整输入 Baseline:")
    for _, row in metrics_df.iterrows():
        print(f"    {row['target']}: RMSE = {row['RMSE']:.6f}, R² = {row['R2']:.6f}")

    return metrics_df


# ================================================================
# 实验 B: Single Sensor Ablation
# ================================================================

def run_single_sensor_ablation(
    model: MLP7,
    X_eval_raw: np.ndarray,
    y_eval_raw: np.ndarray,
    x_scaler,
    y_scaler,
    device: torch.device,
    feature_means: np.ndarray,
    feature_names: list[str],
    split_name: str,
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    实验 B：逐个传感器缺失测试。

    对每个输入传感器，将全部评价样本中该传感器设为缺失，
    使用训练集均值插补，然后评估模型性能退化。

    Args:
        model: 训练好的模型。
        X_eval_raw: 评价集 raw 输入。
        y_eval_raw: 评价集 raw 目标。
        x_scaler: 输入 scaler。
        y_scaler: 输出 scaler。
        device: 计算设备。
        feature_means: 训练集特征均值。
        feature_names: 输入特征名称列表。
        split_name: 数据集名称。
        baseline_metrics: complete baseline 的指标 DataFrame。

    Returns:
        传感器消融结果 DataFrame。
    """
    print(f"\n{'='*60}")
    print(f"实验 B：Single Sensor Ablation（{split_name}）")
    print(f"{'='*60}")

    n_features = X_eval_raw.shape[1]
    records = []

    for idx in range(n_features):
        fname = feature_names[idx]

        # 制造缺失
        X_missing, missing_mask = remove_feature(X_eval_raw, feature_idx=idx)

        # 均值插补
        X_imputed = mean_impute(X_missing, missing_mask, feature_means)

        # 预测
        y_pred = predict_raw(model, X_imputed, x_scaler, y_scaler, device)

        # 计算指标
        for i, tname in enumerate(TARGET_FEATURES):
            from src.metrics import compute_metrics as _cm
            m = _cm(y_eval_raw[:, i], y_pred[:, i])

            # 获取 baseline 值
            bl_row = baseline_metrics[baseline_metrics["target"] == tname]
            bl_rmse = float(bl_row["RMSE"].values[0]) if not bl_row.empty else float("nan")
            bl_r2 = float(bl_row["R2"].values[0]) if not bl_row.empty else float("nan")

            delta_rmse = m["RMSE"] - bl_rmse
            rel_degrad = (delta_rmse / bl_rmse * 100.0) if bl_rmse > 1e-12 else 0.0

            records.append({
                "condition": "single_sensor",
                "missing_feature": fname,
                "target": tname,
                "RMSE": m["RMSE"],
                "R2": m["R2"],
                "MAE": m["MAE"],
                "baseline_RMSE": bl_rmse,
                "baseline_R2": bl_r2,
                "delta_RMSE": delta_rmse,
                "relative_RMSE_degradation_percent": rel_degrad,
            })

        print(f"  [{fname} missing] "
              f"Tpo RMSE={records[-2]['RMSE']:.6f} "
              f"(+{records[-2]['relative_RMSE_degradation_percent']:.1f}%), "
              f"omega_po RMSE={records[-1]['RMSE']:.6f} "
              f"(+{records[-1]['relative_RMSE_degradation_percent']:.1f}%)")

    return pd.DataFrame(records)


# ================================================================
# 实验 C: Random-1
# ================================================================

def run_random_one(
    model: MLP7,
    X_eval_raw: np.ndarray,
    y_eval_raw: np.ndarray,
    x_scaler,
    y_scaler,
    device: torch.device,
    feature_means: np.ndarray,
    feature_names: list[str],
    split_name: str,
    seed: int,
    baseline_metrics: pd.DataFrame,
    sample_indices: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    实验 C：每条样本恰好缺失 1 个输入（Random-1）。

    Args:
        model: 训练好的模型。
        X_eval_raw: 评价集 raw 输入。
        y_eval_raw: 评价集 raw 目标。
        x_scaler: 输入 scaler。
        y_scaler: 输出 scaler。
        device: 计算设备。
        feature_means: 训练集特征均值。
        feature_names: 输入特征名称列表。
        split_name: 数据集名称。
        seed: 随机种子。
        baseline_metrics: complete baseline 指标。
        sample_indices: 可选，样本在原始 DataFrame 中的索引。

    Returns:
        (summary_df, detail_df, missing_mask) 元组：
          - summary_df: 聚合指标。
          - detail_df: 每条样本的详细缺失和预测信息。
          - missing_mask: 生成的缺失 mask（供后续复用）。
    """
    print(f"\n{'='*60}")
    print(f"实验 C：Random-1（{split_name}, seed={seed}）")
    print(f"{'='*60}")

    # 检查是否已有保存的 mask
    mask_path = MASKS_DIR / f"random_one_{split_name}_seed_{seed}.npz"
    if mask_path.exists():
        print(f"  加载已有 missing mask: {mask_path}")
        missing_mask, _ = load_missing_mask(mask_path)
        X_missing = X_eval_raw.copy().astype(np.float64)
        X_missing[missing_mask] = np.nan
    else:
        X_missing, missing_mask = random_missing_one(X_eval_raw, seed=seed)
        save_missing_mask(mask_path, missing_mask, sample_indices)
        print(f"  已保存 missing mask: {mask_path}")

    # 验证每条样本缺失数
    missing_per_sample = missing_mask.sum(axis=1)
    assert np.all(missing_per_sample == 1), \
        f"Random-1: 期望每条样本恰好缺失 1 个特征，" \
        f"实际: min={missing_per_sample.min()}, max={missing_per_sample.max()}"

    # 均值插补
    X_imputed = mean_impute(X_missing, missing_mask, feature_means)

    # 预测
    y_pred = predict_raw(model, X_imputed, x_scaler, y_scaler, device)

    # 汇总指标
    metrics_df = compute_metrics_dataframe(
        y_eval_raw, y_pred, TARGET_FEATURES, dataset_name=f"{split_name}_random1"
    )

    summary_records = []
    for _, row in metrics_df.iterrows():
        tname = row["target"]
        bl_row = baseline_metrics[baseline_metrics["target"] == tname]
        bl_rmse = float(bl_row["RMSE"].values[0]) if not bl_row.empty else float("nan")
        bl_r2 = float(bl_row["R2"].values[0]) if not bl_row.empty else float("nan")

        delta_rmse = row["RMSE"] - bl_rmse
        rel_degrad = (delta_rmse / bl_rmse * 100.0) if bl_rmse > 1e-12 else 0.0

        summary_records.append({
            "condition": "random_one",
            "seed": seed,
            "target": tname,
            "RMSE": row["RMSE"],
            "R2": row["R2"],
            "MAE": row["MAE"],
            "baseline_RMSE": bl_rmse,
            "baseline_R2": bl_r2,
            "delta_RMSE": delta_rmse,
            "relative_RMSE_degradation_percent": rel_degrad,
        })

    summary_df = pd.DataFrame(summary_records)

    # 详细记录（每条样本的缺失特征和预测）
    missing_feature_names = []
    for i in range(len(X_eval_raw)):
        missing_col = int(np.argmax(missing_mask[i]))
        missing_feature_names.append(feature_names[missing_col])

    detail_records = []
    idx_array = sample_indices if sample_indices is not None else np.arange(len(X_eval_raw))
    for i in range(len(X_eval_raw)):
        rec = {
            "sample_index": idx_array[i],
            "missing_feature": missing_feature_names[i],
        }
        for j, tname in enumerate(TARGET_FEATURES):
            rec[f"{tname}_actual"] = y_eval_raw[i, j]
            rec[f"{tname}_pred"] = y_pred[i, j]
        detail_records.append(rec)

    detail_df = pd.DataFrame(detail_records)

    print(f"  Random-1 结果:")
    for _, row in summary_df.iterrows():
        print(f"    {row['target']}: RMSE = {row['RMSE']:.6f} "
              f"(+{row['relative_RMSE_degradation_percent']:.1f}%)")

    return summary_df, detail_df, missing_mask


# ================================================================
# 实验 D: Random-k
# ================================================================

def run_random_k(
    model: MLP7,
    X_eval_raw: np.ndarray,
    y_eval_raw: np.ndarray,
    x_scaler,
    y_scaler,
    device: torch.device,
    feature_means: np.ndarray,
    split_name: str,
    seed: int,
    k: int,
    baseline_metrics: pd.DataFrame,
    sample_indices: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    实验 D：每条样本恰好缺失 k 个输入。

    Args:
        model: 训练好的模型。
        X_eval_raw: 评价集 raw 输入。
        y_eval_raw: 评价集 raw 目标。
        x_scaler: 输入 scaler。
        y_scaler: 输出 scaler。
        device: 计算设备。
        feature_means: 训练集特征均值。
        split_name: 数据集名称。
        seed: 随机种子。
        k: 每条样本缺失的特征数量。
        baseline_metrics: complete baseline 指标。
        sample_indices: 可选，样本索引。

    Returns:
        (summary_df, missing_mask) 元组。
    """
    print(f"\n{'='*60}")
    print(f"实验 D：Random-k（{split_name}, k={k}, seed={seed}）")
    print(f"{'='*60}")

    # 检查是否已有保存的 mask
    mask_path = MASKS_DIR / f"random_k{k}_{split_name}_seed_{seed}.npz"
    if mask_path.exists():
        print(f"  加载已有 missing mask: {mask_path}")
        missing_mask, _ = load_missing_mask(mask_path)
        X_missing = X_eval_raw.copy().astype(np.float64)
        X_missing[missing_mask] = np.nan
    else:
        X_missing, missing_mask = random_missing_k(X_eval_raw, k=k, seed=seed)
        save_missing_mask(mask_path, missing_mask, sample_indices)
        print(f"  已保存 missing mask: {mask_path}")

    # 验证每条样本缺失数
    missing_per_sample = missing_mask.sum(axis=1)
    assert np.all(missing_per_sample == k), \
        f"Random-k: 期望每条样本恰好缺失 {k} 个特征，" \
        f"实际: min={missing_per_sample.min()}, max={missing_per_sample.max()}"

    # 均值插补
    X_imputed = mean_impute(X_missing, missing_mask, feature_means)

    # 预测
    y_pred = predict_raw(model, X_imputed, x_scaler, y_scaler, device)

    # 汇总指标
    metrics_df = compute_metrics_dataframe(
        y_eval_raw, y_pred, TARGET_FEATURES, dataset_name=f"{split_name}_random_k{k}"
    )

    summary_records = []
    for _, row in metrics_df.iterrows():
        tname = row["target"]
        bl_row = baseline_metrics[baseline_metrics["target"] == tname]
        bl_rmse = float(bl_row["RMSE"].values[0]) if not bl_row.empty else float("nan")
        bl_r2 = float(bl_row["R2"].values[0]) if not bl_row.empty else float("nan")

        delta_rmse = row["RMSE"] - bl_rmse
        rel_degrad = (delta_rmse / bl_rmse * 100.0) if bl_rmse > 1e-12 else 0.0

        summary_records.append({
            "k": k,
            "seed": seed,
            "target": tname,
            "RMSE": row["RMSE"],
            "R2": row["R2"],
            "MAE": row["MAE"],
            "baseline_RMSE": bl_rmse,
            "baseline_R2": bl_r2,
            "delta_RMSE": delta_rmse,
            "relative_RMSE_degradation_percent": rel_degrad,
        })

    summary_df = pd.DataFrame(summary_records)

    print(f"  Random-k (k={k}) 结果:")
    for _, row in summary_df.iterrows():
        print(f"    {row['target']}: RMSE = {row['RMSE']:.6f} "
              f"(+{row['relative_RMSE_degradation_percent']:.1f}%)")

    return summary_df, missing_mask


# ================================================================
# 命令行参数
# ================================================================

def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="MLP-7 输入缺失鲁棒性测试（Missingness Benchmark）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 运行所有实验
    python evaluate_missingness.py --data data/group_a_data.xlsx --model-dir models

    # 仅运行 Single Sensor Ablation
    python evaluate_missingness.py --data data/group_a_data.xlsx --model-dir models --experiment single_sensor

    # 仅运行 Random-1
    python evaluate_missingness.py --data data/group_a_data.xlsx --model-dir models --experiment random_one --seed 42

    # 运行 Random-k (k=2)
    python evaluate_missingness.py --data data/group_a_data.xlsx --model-dir models --experiment random_k --k 2 --seed 42

    # 在测试集上运行
    python evaluate_missingness.py --data data/group_a_data.xlsx --model-dir models --split test
        """,
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="原始数据文件路径（CSV 或 XLSX）。",
    )
    parser.add_argument(
        "--model-dir", type=str, default="models",
        help="训练好的模型目录（默认: models）。",
    )
    parser.add_argument(
        "--split", type=str, default="validation",
        choices=["validation", "test"],
        help="评价数据集（默认: validation）。开发阶段请使用 validation。",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="人工缺失随机种子（默认: 42）。",
    )
    parser.add_argument(
        "--experiment", type=str, default="all",
        choices=["complete", "single_sensor", "random_one", "random_k", "all"],
        help="要运行的实验类型（默认: all）。",
    )
    parser.add_argument(
        "--k", type=int, default=None,
        help="random_k 实验的 k 值。如果 experiment=random_k 或 all，"
             "默认测试 k=1,2,3。如果指定了 --k，则只测试该 k 值。",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="计算设备（默认: auto）。",
    )
    return parser.parse_args()


# ================================================================
# 主流程
# ================================================================

def main() -> None:
    """主 Missingness Benchmark 流程。"""
    args = parse_args()

    model_dir = Path(args.model_dir)
    data_path = Path(args.data)
    split_name = args.split
    seed = args.seed
    experiment = args.experiment

    # 确保输出目录存在
    MISSINGNESS_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("MLP-7 输入缺失鲁棒性测试 (Missingness Benchmark)")
    print("=" * 60)
    print(f"  数据文件: {data_path}")
    print(f"  模型目录: {model_dir}")
    print(f"  评价数据集: {split_name}")
    print(f"  随机种子: {seed}")
    print(f"  实验类型: {experiment}")
    if args.k is not None:
        print(f"  k 值: {args.k}")
    print()

    # ================================================================
    # 1. 加载数据
    # ================================================================
    print("=" * 60)
    print("步骤 1：加载数据")
    print("=" * 60)

    if not data_path.exists():
        print(f"\n错误: 数据文件不存在: {data_path}")
        sys.exit(1)

    df = load_data(data_path)
    df, quality_report = check_data_quality(
        df,
        drop_missing=DROP_MISSING,
        drop_duplicates=DROP_DUPLICATES,
        drop_out_of_range=DROP_OUT_OF_RANGE,
    )
    print(f"  数据行数: {len(df)}")
    print(f"  数据列: {list(df.columns)}")

    # ================================================================
    # 2. 加载固定数据划分
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 2：加载固定数据划分")
    print("=" * 60)

    split_path = RESULTS_DIR / "split_indices.npz"
    split_indices = load_split_indices(split_path)
    validate_split_indices(df, split_indices)

    idx_train = split_indices["idx_train"]
    idx_val = split_indices["idx_val"]
    idx_test = split_indices["idx_test"]

    # 使用 .loc[] 按标签恢复数据集
    train_df = df.loc[idx_train].copy()
    val_df = df.loc[idx_val].copy()
    test_df = df.loc[idx_test].copy()

    print(f"  训练集样本数: {len(train_df)}")
    print(f"  验证集样本数: {len(val_df)}")
    print(f"  测试集样本数: {len(test_df)}")

    # ================================================================
    # 3. 提取 raw 数据并计算训练集均值
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 3：提取 raw 数据并计算训练集均值")
    print("=" * 60)

    X_train_raw = train_df[cfg.INPUT_FEATURES].values.astype(np.float64)
    y_train_raw = train_df[cfg.TARGET_FEATURES].values.astype(np.float64)

    # 选择评价集
    if split_name == "validation":
        eval_df = val_df
    else:
        eval_df = test_df

    X_eval_raw = eval_df[cfg.INPUT_FEATURES].values.astype(np.float64)
    y_eval_raw = eval_df[cfg.TARGET_FEATURES].values.astype(np.float64)
    # 保留样本在原始 DataFrame 中的索引
    eval_indices = eval_df.index.values

    print(f"  X_train_raw shape: {X_train_raw.shape}")
    print(f"  X_eval_raw ({split_name}) shape: {X_eval_raw.shape}")

    # 关键：仅从训练集计算特征均值
    feature_means = compute_feature_means(X_train_raw)
    print(f"  训练集特征均值: {dict(zip(cfg.INPUT_FEATURES, feature_means))}")

    # ================================================================
    # 4. 加载模型和 scaler
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 4：加载模型和 scaler")
    print("=" * 60)

    device = select_device(args.device)
    print(f"  设备: {get_device_name(device)}")

    model, model_config = load_trained_model(model_dir, device)
    x_scaler, y_scaler = load_scalers(model_dir)
    input_features, target_features = load_feature_names(model_dir)

    print(f"  模型结构: MLP-7 (输入={model_config.get('input_dim')}, "
          f"隐藏层={model_config.get('hidden_layers')}, "
          f"输出={model_config.get('output_dim')})")
    print(f"  训练阶段: {model_config.get('final_stage', 'unknown')}")
    print(f"  输入特征: {input_features}")
    print(f"  目标变量: {target_features}")

    # ================================================================
    # 5. 运行实验
    # ================================================================

    # --- 始终先运行 Complete Baseline（其他实验依赖 baseline_RMSE） ---
    complete_metrics = run_complete_baseline(
        model, X_eval_raw, y_eval_raw, x_scaler, y_scaler, device,
        split_name=split_name,
    )
    complete_metrics["condition"] = "complete"
    complete_metrics["seed"] = seed
    complete_path = MISSINGNESS_DIR / f"complete_{split_name}.csv"
    complete_metrics.to_csv(complete_path, index=False)
    print(f"\n  已保存 Complete Baseline 结果: {complete_path}")

    # --- 实验 B: Single Sensor Ablation ---
    if experiment in ("single_sensor", "all"):
        ablation_df = run_single_sensor_ablation(
            model, X_eval_raw, y_eval_raw,
            x_scaler, y_scaler, device,
            feature_means, input_features, split_name,
            baseline_metrics=complete_metrics,
        )
        ablation_path = MISSINGNESS_DIR / f"sensor_ablation_{split_name}.csv"
        ablation_df.to_csv(ablation_path, index=False)
        print(f"\n  已保存 Sensor Ablation 结果: {ablation_path}")

    # --- 实验 C: Random-1 ---
    if experiment in ("random_one", "all"):
        r1_summary, r1_detail, r1_mask = run_random_one(
            model, X_eval_raw, y_eval_raw,
            x_scaler, y_scaler, device,
            feature_means, input_features, split_name,
            seed=seed,
            baseline_metrics=complete_metrics,
            sample_indices=eval_indices,
        )
        r1_summary_path = MISSINGNESS_DIR / f"random_one_{split_name}_seed_{seed}.csv"
        r1_summary.to_csv(r1_summary_path, index=False)
        r1_detail_path = MISSINGNESS_DIR / f"random_one_{split_name}_seed_{seed}_detail.csv"
        r1_detail.to_csv(r1_detail_path, index=False)
        print(f"\n  已保存 Random-1 汇总结果: {r1_summary_path}")
        print(f"  已保存 Random-1 详细结果: {r1_detail_path}")

    # --- 实验 D: Random-k ---
    if experiment in ("random_k", "all"):
        if args.k is not None:
            k_values = [args.k]
        else:
            k_values = [1, 2, 3]

        all_rk_records = []

        for k in k_values:
            rk_summary, rk_mask = run_random_k(
                model, X_eval_raw, y_eval_raw,
                x_scaler, y_scaler, device,
                feature_means, split_name,
                seed=seed, k=k,
                baseline_metrics=complete_metrics,
                sample_indices=eval_indices,
            )
            all_rk_records.append(rk_summary)

        if all_rk_records:
            rk_all = pd.concat(all_rk_records, ignore_index=True)
            rk_path = MISSINGNESS_DIR / f"random_k_{split_name}_seed_{seed}.csv"
            rk_all.to_csv(rk_path, index=False)
            print(f"\n  已保存 Random-k 汇总结果: {rk_path}")

    # ================================================================
    # 6. 完成
    # ================================================================
    print("\n" + "=" * 60)
    print("Missingness Benchmark 完成！")
    print(f"  所有结果已保存至: {MISSINGNESS_DIR}")
    print(f"  Missing masks 保存至: {MASKS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
