#!/usr/bin/env python3
"""
predict.py — Group A MLP-7 预测脚本
====================================

加载训练好的模型，对新数据进行预测。

用法:
    python predict.py \
        --model-dir models \
        --input data/new_samples.csv \
        --output results/new_predictions.csv

输入文件必须包含以下列:
    Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri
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
import joblib

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.model import MLP7
from src.data_loader import REQUIRED_INPUT_COLS, INPUT_RANGES
from src.preprocessing import load_scalers, load_feature_names
from src.utils import select_device, get_device_name


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="MLP-7 Group A 模型预测脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-dir", type=str, required=True,
        help="模型目录（包含 final_model.pt, input_scaler.joblib 等）。",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="输入数据文件路径（CSV 或 XLSX）。",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="预测结果输出路径（CSV）。",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="计算设备（默认: auto）。",
    )
    return parser.parse_args()


def check_input_columns(df: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    """
    检查输入列并按照训练时的特征顺序排列。

    Args:
        df: 输入数据帧。
        model_dir: 模型目录。

    Returns:
        按特征顺序排列后的数据帧。

    Raises:
        ValueError: 缺少必需列。
    """
    input_features, _ = load_feature_names(model_dir)

    missing = [c for c in input_features if c not in df.columns]
    if missing:
        raise ValueError(
            f"输入文件缺少必需的列: {missing}。\n"
            f"必需的输入列: {input_features}"
        )

    return df[input_features].copy()


def check_input_ranges(df: pd.DataFrame) -> None:
    """
    检查输入变量是否在论文规定的范围内，超出范围时发出警告。

    Args:
        df: 输入数据帧。
    """
    for col in REQUIRED_INPUT_COLS:
        if col not in df.columns:
            continue
        low, high = INPUT_RANGES[col]
        below = (df[col] < low).sum()
        above = (df[col] > high).sum()
        if below > 0:
            print(f"  警告: 列 '{col}' 有 {below} 行低于论文范围最小值 {low}。")
        if above > 0:
            print(f"  警告: 列 '{col}' 有 {above} 行高于论文范围最大值 {high}。")


def load_model(
    model_dir: Path,
    device: torch.device,
) -> tuple[MLP7, dict]:
    """
    加载训练好的 MLP-7 模型和配置。

    Args:
        model_dir: 模型目录。
        device: 计算设备。

    Returns:
        (模型, 模型配置字典)。
    """
    # 加载模型配置
    config_path = model_dir / "model_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"模型配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    # 加载模型权重
    model_path = model_dir / "final_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"模型权重文件不存在: {model_path}")

    # weights_only=False 需要 PyTorch >= 2.0；低版本省略此参数
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # 创建模型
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


def predict(
    model: MLP7,
    df_input: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    """
    执行预测。

    Args:
        model: 训练好的 MLP-7 模型。
        df_input: 输入数据帧（已按特征顺序排列）。
        model_dir: 模型目录。
        device: 计算设备。

    Returns:
        包含原始输入列和预测结果的 DataFrame。
    """
    # 加载 scalers
    x_scaler, y_scaler = load_scalers(model_dir)

    # 加载目标名称
    _, target_features = load_feature_names(model_dir)

    # 获取数据类型
    dtype = model._torch_dtype

    # 归一化输入
    X = df_input.values.astype(np.float64)
    X_scaled = x_scaler.transform(X)

    # 转换为张量并预测
    X_t = torch.tensor(X_scaled, dtype=dtype, device=device)
    with torch.no_grad():
        y_scaled = model(X_t).cpu().numpy()

    # 反归一化
    y_pred = y_scaler.inverse_transform(y_scaled)

    # 构建输出 DataFrame
    result = df_input.copy()
    for i, name in enumerate(target_features):
        result[f"{name}_pred"] = y_pred[:, i]

    return result


def main() -> None:
    """主预测流程。"""
    args = parse_args()

    model_dir = Path(args.model_dir)
    input_path = Path(args.input)
    output_path = Path(args.output)

    print("=" * 60)
    print("MLP-7 Group A 预测")
    print("=" * 60)
    print(f"  模型目录: {model_dir}")
    print(f"  输入文件: {input_path}")
    print(f"  输出文件: {output_path}")

    # 检查文件
    if not model_dir.exists():
        print(f"\n错误: 模型目录不存在: {model_dir}")
        sys.exit(1)

    if not input_path.exists():
        print(f"\n错误: 输入文件不存在: {input_path}")
        sys.exit(1)

    # 选择设备
    device = select_device(args.device)
    print(f"  使用设备: {get_device_name(device)}")

    # 读取输入数据
    print("\n" + "-" * 40)
    print("读取输入数据...")
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(input_path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(input_path)
    else:
        print(f"错误: 不支持的文件格式: '{suffix}'。支持: .csv, .xlsx, .xls。")
        sys.exit(1)

    print(f"  行数: {len(df)}, 列数: {len(df.columns)}")
    print(f"  列名: {list(df.columns)}")

    # 检查输入列
    df_input = check_input_columns(df, model_dir)

    # 检查数值
    for col in df_input.columns:
        try:
            df_input[col] = pd.to_numeric(df_input[col])
        except (ValueError, TypeError):
            print(f"错误: 列 '{col}' 包含无法转换为数值的数据。")
            sys.exit(1)

    if df_input.isna().any().any():
        print("错误: 输入数据包含 NaN 值，请先清洗数据。")
        nan_cols = df_input.isna().sum()
        for col, cnt in nan_cols.items():
            if cnt > 0:
                print(f"  {col}: {cnt} 个 NaN")
        sys.exit(1)

    # 检查变量范围
    check_input_ranges(df_input)

    # 加载模型
    print("\n" + "-" * 40)
    print("加载模型...")
    model, model_config = load_model(model_dir, device)
    print(f"  模型结构: MLP-7 (输入={model_config.get('input_dim')}, "
          f"隐藏层={model_config.get('hidden_layers')}, "
          f"输出={model_config.get('output_dim')})")
    print(f"  训练阶段: {model_config.get('final_stage', 'unknown')}")

    # 执行预测
    print("\n" + "-" * 40)
    print("执行预测...")
    result = predict(model, df_input, model_dir, device)

    # 保存结果
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, float_format="%.6f")

    _, target_features = load_feature_names(model_dir)
    print(f"  预测完成。结果已保存至: {output_path}")
    print(f"  输出列: {list(result.columns)}")
    print(f"  预测目标: {[f'{t}_pred' for t in target_features]}")

    # 打印简要统计
    print("\n预测结果统计:")
    for t in target_features:
        col = f"{t}_pred"
        if col in result.columns:
            print(f"  {col}: min={result[col].min():.4f}, "
                  f"max={result[col].max():.4f}, "
                  f"mean={result[col].mean():.4f}")

    print("\n" + "=" * 60)
    print("预测完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
