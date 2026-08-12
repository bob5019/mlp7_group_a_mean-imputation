"""
visualization.py — 可视化模块
=============================

生成所有图表，每个输出变量和每种图分别生成独立图片。

图表：
  1. 实际值与预测值散点图（含 y=x 参考线）
  2. 相对误差直方图
  3. 绝对残差直方图
  4. 残差与预测值关系图
  5. 训练/验证损失曲线
  6. Adam vs LBFGS 损失对比图
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional


# 全局样式设置
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _get_unit(var_name: str) -> str:
    """获取变量的物理单位。"""
    if var_name in ("Tpo", "Tpi", "Tri"):
        return "°C"
    elif var_name in ("omega_po", "omega_pi", "omega_ri"):
        return "g/kg"
    elif var_name in ("NDW",):
        return "rph"
    elif var_name in ("vpi", "vri"):
        return "m/s"
    return ""


def plot_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    var_name: str,
    dataset_name: str,
    rmse: float,
    r2: float,
    save_path: Path,
) -> None:
    """
    实际值 vs 预测值散点图（含 y=x 参考线）。

    Args:
        y_true: 真实值（一维数组）。
        y_pred: 预测值（一维数组）。
        var_name: 输出变量名称。
        dataset_name: 数据集名称。
        rmse: RMSE 值。
        r2: R² 值。
        save_path: 保存路径。
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(y_true, y_pred, alpha=0.4, s=8, edgecolors="none", color="steelblue")

    # y=x 参考线
    vals = np.concatenate([y_true, y_pred])
    min_val, max_val = vals.min(), vals.max()
    margin = (max_val - min_val) * 0.05
    ax.plot([min_val - margin, max_val + margin],
            [min_val - margin, max_val + margin],
            "r--", linewidth=1.5, alpha=0.7, label="y = x")

    unit = _get_unit(var_name)
    ax.set_xlabel(f"实际值 ({unit})")
    ax.set_ylabel(f"预测值 ({unit})")
    ax.set_title(f"{var_name} — {dataset_name} (n={len(y_true)})")
    ax.legend(loc="upper left")

    # 文本框显示指标
    textstr = f"RMSE = {rmse:.4f} {unit}\n$R^2$ = {r2:.6f}"
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def plot_relative_error_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    var_name: str,
    dataset_name: str,
    save_path: Path,
) -> None:
    """
    相对误差直方图。

    Args:
        y_true: 真实值（一维数组）。
        y_pred: 预测值（一维数组）。
        var_name: 输出变量名称。
        dataset_name: 数据集名称。
        save_path: 保存路径。
    """
    denom = np.maximum(np.abs(y_true), 1e-12)
    re_percent = ((y_true - y_pred) / denom) * 100.0

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(re_percent, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xlabel("相对误差 (%)")
    ax.set_ylabel("频数")
    ax.set_title(f"{var_name} 相对误差分布 — {dataset_name} (n={len(y_true)})")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def plot_absolute_residual_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    var_name: str,
    dataset_name: str,
    save_path: Path,
) -> None:
    """
    绝对残差直方图。

    Args:
        y_true: 真实值（一维数组）。
        y_pred: 预测值（一维数组）。
        var_name: 输出变量名称。
        dataset_name: 数据集名称。
        save_path: 保存路径。
    """
    residuals = np.abs(y_true - y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=60, color="darkorange", edgecolor="white", alpha=0.85)
    ax.set_xlabel(f"绝对残差 ({_get_unit(var_name)})")
    ax.set_ylabel("频数")
    ax.set_title(f"{var_name} 绝对残差分布 — {dataset_name} (n={len(y_true)})")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def plot_residuals_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    var_name: str,
    dataset_name: str,
    save_path: Path,
) -> None:
    """
    残差与预测值关系图。

    Args:
        y_true: 真实值（一维数组）。
        y_pred: 预测值（一维数组）。
        var_name: 输出变量名称。
        dataset_name: 数据集名称。
        save_path: 保存路径。
    """
    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.4, s=8, edgecolors="none", color="teal")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xlabel(f"预测值 ({_get_unit(var_name)})")
    ax.set_ylabel(f"残差 ({_get_unit(var_name)})")
    ax.set_title(f"{var_name} 残差 vs 预测值 — {dataset_name} (n={len(y_true)})")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def plot_loss_curves(
    history_df: pd.DataFrame,
    stage: str,
    save_path: Path,
) -> None:
    """
    训练/验证损失曲线。

    Args:
        history_df: 训练历史 DataFrame。
        stage: 训练阶段名称 ("adam" 或 "lbfgs")。
        save_path: 保存路径。
    """
    stage_df = history_df[history_df["stage"] == stage].copy()

    if stage_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    if stage == "adam":
        x = stage_df["epoch"].values
        xlabel = "Epoch"
    else:
        x = stage_df["lbfgs_iter"].values
        xlabel = "LBFGS 迭代"

    ax.plot(x, stage_df["train_loss"].values, "b-", linewidth=1, alpha=0.8, label="训练损失")
    ax.plot(x, stage_df["val_loss"].values, "r-", linewidth=1, alpha=0.8, label="验证损失")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MSE（对数尺度）")
    ax.set_title(f"{stage.upper()} 阶段 — 训练与验证损失曲线")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def plot_combined_loss(
    history_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """
    Adam 与 LBFGS 阶段损失对比图。

    Args:
        history_df: 训练历史 DataFrame。
        save_path: 保存路径。
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Adam 阶段验证损失
    adam_df = history_df[history_df["stage"] == "adam"]
    if not adam_df.empty:
        ax.plot(adam_df["epoch"].values, adam_df["val_loss"].values,
                "b-", linewidth=1.5, alpha=0.8, label="Adam 验证损失")

    # LBFGS 阶段验证损失
    lbfgs_df = history_df[history_df["stage"] == "lbfgs"]
    if not lbfgs_df.empty:
        # LBFGS 的 x 轴接续 Adam
        offset = adam_df["epoch"].max() if not adam_df.empty else 0
        ax.plot(offset + lbfgs_df["lbfgs_iter"].values,
                lbfgs_df["val_loss"].values,
                "r-", linewidth=1.5, alpha=0.8, label="LBFGS 验证损失")

    ax.set_yscale("log")
    ax.set_xlabel("Adam Epoch / (Adam Epoch + LBFGS Iter)")
    ax.set_ylabel("MSE（对数尺度）")
    ax.set_title("Adam 预训练 + LBFGS 微调 — 验证损失对比")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, format="png")
    plt.close(fig)


def generate_all_figures(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    target_names: list[str],
    metrics_train: pd.DataFrame,
    metrics_val: pd.DataFrame,
    metrics_test: pd.DataFrame,
    history_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """
    生成所有可视化图表。

    Args:
        y_train, y_train_pred: 训练集真实值和预测值（反归一化后）。
        y_val, y_val_pred: 验证集真实值和预测值（反归一化后）。
        y_test, y_test_pred: 测试集真实值和预测值（反归一化后）。
        target_names: 目标变量名称列表。
        metrics_train/val/test: 各数据集的指标 DataFrame。
        history_df: 训练历史。
        figures_dir: 图表保存目录。
    """
    datasets = [
        ("train", y_train, y_train_pred, metrics_train),
        ("validation", y_val, y_val_pred, metrics_val),
        ("test", y_test, y_test_pred, metrics_test),
    ]

    for ds_name, y_true, y_pred, metrics_df in datasets:
        for i, var_name in enumerate(target_names):
            # 提取该变量的指标
            row = metrics_df[(metrics_df["dataset"] == ds_name) & (metrics_df["target"] == var_name)]
            if row.empty:
                continue
            rmse = row["RMSE"].values[0]
            r2 = row["R2"].values[0]

            base = f"{ds_name}_{var_name}"

            # 1. 散点图
            plot_scatter(
                y_true[:, i], y_pred[:, i], var_name, ds_name, rmse, r2,
                figures_dir / f"scatter_{base}.png"
            )

            # 2. 相对误差直方图
            plot_relative_error_histogram(
                y_true[:, i], y_pred[:, i], var_name, ds_name,
                figures_dir / f"re_hist_{base}.png"
            )

            # 3. 绝对残差直方图
            plot_absolute_residual_histogram(
                y_true[:, i], y_pred[:, i], var_name, ds_name,
                figures_dir / f"residual_hist_{base}.png"
            )

            # 4. 残差 vs 预测值
            plot_residuals_vs_predicted(
                y_true[:, i], y_pred[:, i], var_name, ds_name,
                figures_dir / f"residual_vs_pred_{base}.png"
            )

    # 5. 损失曲线
    plot_loss_curves(history_df, "adam", figures_dir / "loss_curve_adam.png")
    plot_loss_curves(history_df, "lbfgs", figures_dir / "loss_curve_lbfgs.png")

    # 6. 联合损失曲线
    plot_combined_loss(history_df, figures_dir / "loss_curve_combined.png")
