#!/usr/bin/env python3
"""
train.py — Group A MLP-7 复现训练脚本
======================================

使用 Adam 预训练 + PyTorch LBFGS 微调来复现论文中的 MLP-7 模型。

重要说明：
  - 论文原模型使用 MATLAB trainlm，本项目使用 Adam + PyTorch LBFGS
  - PyTorch LBFGS ≠ MATLAB trainlm
  - 本项目属于网络结构与工程训练流程复现，非 trainlm 严格算法复现

用法:
    python train.py --data data/group_a_data.csv --config config.py --device auto
"""
from __future__ import annotations


import argparse
import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import torch

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from config import (
    ROOT_DIR, DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR,
    RANDOM_SEED, DTYPE, DEVICE,
    TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO,
    DROP_MISSING, DROP_DUPLICATES, DROP_OUT_OF_RANGE,
    FEATURE_RANGE, INPUT_FEATURES, TARGET_FEATURES, INPUT_RANGES,
    INPUT_DIM, HIDDEN_LAYERS, OUTPUT_DIM, HIDDEN_ACTIVATION,
    WEIGHT_INIT, BIAS_INIT,
    FIGURE_DPI, PAPER_METRICS,
)
from src.reproducibility import set_seed
from src.utils import select_device, get_device_name, get_env_info, save_environment_file, save_json
from src.data_loader import load_data, check_data_quality, save_data_quality_report
from src.preprocessing import (
    split_data, fit_scalers, transform_data,
    save_scalers, save_feature_names, save_split_indices,
)
from src.model import MLP7
from src.trainer import train_full_pipeline
from src.metrics import (
    compute_metrics_dataframe,
    compute_relative_error_ranges,
    compute_test_predictions_df,
)
from src.visualization import generate_all_figures


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="复现论文 Group A MLP-7 模型训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="输入数据文件路径（CSV 或 XLSX）。",
    )
    parser.add_argument(
        "--config", type=str, default="config.py",
        help="配置文件路径（默认为 config.py）。",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="计算设备（默认: auto）。",
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED,
        help=f"随机种子（默认: {RANDOM_SEED}）。",
    )
    return parser.parse_args()


def main() -> None:
    """主训练流程。"""
    args = parse_args()

    # ================================================================
    # 0. 初始化
    # ================================================================
    t_total_start = time.time()

    # 确保输出目录存在
    for d in [MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Group A MLP-7 模型复现训练")
    print("=" * 60)
    print(f"  数据文件: {args.data}")
    print(f"  随机种子: {args.seed}")
    print(f"  设备: {args.device}")
    print(f"  数据类型: {DTYPE}")
    print()

    # 设置随机种子
    set_seed(args.seed)

    # 选择设备
    device = select_device(args.device)
    print(f"  使用设备: {get_device_name(device)}")
    print()

    # ================================================================
    # 1. 数据读取与检查
    # ================================================================
    print("=" * 60)
    print("步骤 1：数据读取与检查")
    print("=" * 60)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"\n错误: 数据文件不存在: {data_path}")
        print("请提供包含以下列的 CSV 或 XLSX 文件:")
        print(f"  输入: {INPUT_FEATURES}")
        print(f"  输出: {TARGET_FEATURES}")
        print(f"\n模板文件: data/group_a_template.csv")
        sys.exit(1)

    df = load_data(data_path)
    df, quality_report = check_data_quality(
        df,
        drop_missing=DROP_MISSING,
        drop_duplicates=DROP_DUPLICATES,
        drop_out_of_range=DROP_OUT_OF_RANGE,
    )

    quality_report["data_file"] = str(data_path)
    quality_report["drop_missing"] = DROP_MISSING
    quality_report["drop_duplicates"] = DROP_DUPLICATES
    quality_report["drop_out_of_range"] = DROP_OUT_OF_RANGE

    save_data_quality_report(quality_report, RESULTS_DIR / "data_quality_report.json")

    print(f"  原始行数: {quality_report['original_rows']}")
    print(f"  清洗后行数: {quality_report['final_rows']}")
    if quality_report["issues"]:
        print("  数据问题:")
        for issue in quality_report["issues"]:
            print(f"    - {issue}")
    else:
        print("  数据质量: 未发现问题。")

    # 如果清洗后没有数据，退出
    if quality_report["final_rows"] == 0:
        print("\n错误: 数据清洗后没有剩余数据，无法训练。")
        sys.exit(1)

    # ================================================================
    # 2. 数据划分
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 2：数据划分")
    print("=" * 60)
    print(f"  训练集: {TRAIN_RATIO*100:.0f}%")
    print(f"  验证集: {VALIDATION_RATIO*100:.0f}%")
    print(f"  测试集: {TEST_RATIO*100:.0f}%")
    print("  注意: 该划分比例属于复现假设，论文未公开具体划分方式。")

    split_result = split_data(
        df, INPUT_FEATURES, TARGET_FEATURES,
        train_ratio=TRAIN_RATIO,
        validation_ratio=VALIDATION_RATIO,
        test_ratio=TEST_RATIO,
        random_seed=args.seed,
    )

    X_train_raw = split_result["X_train"]
    y_train_raw = split_result["y_train"]
    X_val_raw = split_result["X_val"]
    y_val_raw = split_result["y_val"]
    X_test_raw = split_result["X_test"]
    y_test_raw = split_result["y_test"]

    print(f"  训练集样本数: {len(X_train_raw)}")
    print(f"  验证集样本数: {len(X_val_raw)}")
    print(f"  测试集样本数: {len(X_test_raw)}")

    # 保存原始索引
    save_split_indices(
        split_result["idx_train"],
        split_result["idx_val"],
        split_result["idx_test"],
        RESULTS_DIR / "split_indices.npz",
    )

    # ================================================================
    # 3. 归一化
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 3：归一化")
    print("=" * 60)
    print("  方法: MinMaxScaler 缩放到 [-1, 1]")
    print("  注意: 该归一化方法属于复现假设，论文未公开归一化方式。")

    x_scaler, y_scaler = fit_scalers(X_train_raw, y_train_raw, feature_range=FEATURE_RANGE)

    X_train, _ = transform_data(X_train_raw, None, x_scaler, y_scaler)
    X_val, _ = transform_data(X_val_raw, None, x_scaler, y_scaler)
    X_test, _ = transform_data(X_test_raw, None, x_scaler, y_scaler)
    _, y_train = transform_data(None, y_train_raw, x_scaler, y_scaler)
    _, y_val = transform_data(None, y_val_raw, x_scaler, y_scaler)
    _, y_test = transform_data(None, y_test_raw, x_scaler, y_scaler)

    # 保存 scalers 和特征名称
    save_scalers(x_scaler, y_scaler, MODELS_DIR)
    save_feature_names(INPUT_FEATURES, TARGET_FEATURES, MODELS_DIR)

    print(f"  输入缩放范围: {FEATURE_RANGE}")
    print(f"  训练集 X 形状: {X_train.shape}")
    print(f"  训练集 y 形状: {y_train.shape}")

    # ================================================================
    # 4. 构建网络
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 4：构建 MLP-7 网络")
    print("=" * 60)
    print(f"  结构: Linear({INPUT_DIM},{HIDDEN_LAYERS[0]}) → "
          f"{HIDDEN_ACTIVATION} → Linear({HIDDEN_LAYERS[0]},{HIDDEN_LAYERS[1]})"
          f" → {HIDDEN_ACTIVATION} → Linear({HIDDEN_LAYERS[1]},{OUTPUT_DIM})")
    print(f"  权重初始化: {WEIGHT_INIT}（复现假设）")
    print(f"  偏置初始化: {BIAS_INIT}")
    print(f"  数据类型: {DTYPE}")

    model = MLP7(
        input_dim=INPUT_DIM,
        hidden_layers=HIDDEN_LAYERS,
        output_dim=OUTPUT_DIM,
        activation=HIDDEN_ACTIVATION,
        weight_init=WEIGHT_INIT,
        bias_init=BIAS_INIT,
        dtype=DTYPE,
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    # ================================================================
    # 5. 训练
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 5：训练（Adam 预训练 + LBFGS 微调）")
    print("=" * 60)

    train_result = train_full_pipeline(
        model, X_train, y_train, X_val, y_val, device, cfg,
    )

    final_model = train_result["final_model"]
    final_stage = train_result["final_stage"]
    history = train_result["history"]
    adam_val_loss = train_result["adam_val_loss"]
    lbfgs_val_loss = train_result["lbfgs_val_loss"]

    print(f"\n  最终采用模型: {final_stage}")

    # ================================================================
    # 6. 保存模型
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 6：保存模型和训练历史")
    print("=" * 60)

    # 保存 Adam 最佳模型
    torch.save({"model_state_dict": train_result["adam_best_state"]},
               MODELS_DIR / "adam_best_model.pt")
    print(f"  已保存 Adam 最佳模型: {MODELS_DIR / 'adam_best_model.pt'}")

    # 保存 LBFGS 最佳模型（如适用）
    torch.save({"model_state_dict": final_model.state_dict()},
               MODELS_DIR / "lbfgs_best_model.pt")
    print(f"  已保存 LBFGS 最佳模型: {MODELS_DIR / 'lbfgs_best_model.pt'}")

    # 保存最终模型
    torch.save({"model_state_dict": final_model.state_dict()},
               MODELS_DIR / "final_model.pt")
    print(f"  已保存最终模型: {MODELS_DIR / 'final_model.pt'}")

    # 保存模型配置
    model_config = {
        "model_type": "MLP-7",
        "group": "A",
        "input_dim": INPUT_DIM,
        "hidden_layers": HIDDEN_LAYERS,
        "output_dim": OUTPUT_DIM,
        "activation": HIDDEN_ACTIVATION,
        "weight_init": WEIGHT_INIT,
        "bias_init": BIAS_INIT,
        "dtype": DTYPE,
        "final_stage": final_stage,
        "adam_val_loss": adam_val_loss,
        "lbfgs_val_loss": lbfgs_val_loss,
        "random_seed": args.seed,
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "total_params": total_params,
    }
    save_json(model_config, MODELS_DIR / "model_config.json")

    # 保存训练历史
    history.save(RESULTS_DIR / "training_history.csv")

    # ================================================================
    # 7. 模型评估
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 7：模型评估（反归一化后）")
    print("=" * 60)
    print("  注意: 测试集仅在此最终评估阶段使用一次。")

    final_model.eval()
    dtype_torch = final_model._torch_dtype

    with torch.no_grad():
        # 训练集预测
        X_train_t = torch.tensor(X_train, dtype=dtype_torch, device=device)
        y_train_pred_scaled = final_model(X_train_t).cpu().numpy()

        # 验证集预测
        X_val_t = torch.tensor(X_val, dtype=dtype_torch, device=device)
        y_val_pred_scaled = final_model(X_val_t).cpu().numpy()

        # 测试集预测
        X_test_t = torch.tensor(X_test, dtype=dtype_torch, device=device)
        y_test_pred_scaled = final_model(X_test_t).cpu().numpy()

    # 反归一化
    y_train_pred = y_scaler.inverse_transform(y_train_pred_scaled)
    y_val_pred = y_scaler.inverse_transform(y_val_pred_scaled)
    y_test_pred = y_scaler.inverse_transform(y_test_pred_scaled)

    # 计算指标
    metrics_train = compute_metrics_dataframe(y_train_raw, y_train_pred,
                                              TARGET_FEATURES, "train")
    metrics_val = compute_metrics_dataframe(y_val_raw, y_val_pred,
                                            TARGET_FEATURES, "validation")
    metrics_test = compute_metrics_dataframe(y_test_raw, y_test_pred,
                                             TARGET_FEATURES, "test")

    # 保存指标
    metrics_train.to_csv(RESULTS_DIR / "metrics_train.csv", index=False)
    metrics_val.to_csv(RESULTS_DIR / "metrics_validation.csv", index=False)
    metrics_test.to_csv(RESULTS_DIR / "metrics_test.csv", index=False)

    # 打印测试集结果
    print("\n测试集结果（复现）:")
    for _, row in metrics_test.iterrows():
        print(f"  {row['target']}: RMSE = {row['RMSE']:.4f}, R² = {row['R2']:.6f}")

    # 相对误差区间统计
    re_ranges_train = compute_relative_error_ranges(y_train_raw, y_train_pred,
                                                     TARGET_FEATURES, "train")
    re_ranges_val = compute_relative_error_ranges(y_val_raw, y_val_pred,
                                                   TARGET_FEATURES, "validation")
    re_ranges_test = compute_relative_error_ranges(y_test_raw, y_test_pred,
                                                    TARGET_FEATURES, "test")
    re_ranges_all = pd.concat([re_ranges_train, re_ranges_val, re_ranges_test],
                              ignore_index=True)
    re_ranges_all.to_csv(RESULTS_DIR / "relative_error_ranges.csv", index=False)

    # 测试集详细预测结果
    test_pred_df = compute_test_predictions_df(
        y_test_raw, y_test_pred, TARGET_FEATURES,
        split_result["idx_test"],
    )
    test_pred_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    # ================================================================
    # 8. 论文结果对照
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 8：论文结果对照")
    print("=" * 60)
    print("  注意: 论文未公开其指标对应的数据划分方式，")
    print("        因此本对照不能视为完全相同条件下的严格比较。")

    comparison_records = []
    for target in ["Tpo", "omega_po"]:
        paper_rmse = PAPER_METRICS["Group_A"][target]["rmse"]
        paper_r2 = PAPER_METRICS["Group_A"][target]["r2"]

        row_test = metrics_test[metrics_test["target"] == target]
        if not row_test.empty:
            repro_rmse = float(row_test["RMSE"].values[0])
            repro_r2 = float(row_test["R2"].values[0])
        else:
            repro_rmse = float("nan")
            repro_r2 = float("nan")

        rmse_diff = abs(repro_rmse - paper_rmse)
        rmse_rel_diff = (rmse_diff / paper_rmse) * 100.0 if paper_rmse > 0 else 0.0
        r2_diff = abs(repro_r2 - paper_r2)

        comparison_records.append({
            "model_group": "Group_A",
            "model_name": "MLP-7",
            "target": target,
            "evaluation_dataset": "test",
            "paper_rmse": paper_rmse,
            "reproduced_rmse": repro_rmse,
            "rmse_absolute_difference": rmse_diff,
            "rmse_relative_difference_percent": rmse_rel_diff,
            "paper_r2": paper_r2,
            "reproduced_r2": repro_r2,
            "r2_absolute_difference": r2_diff,
            "final_training_stage": final_stage,
            "random_seed": args.seed,
        })

    comparison_df = pd.DataFrame(comparison_records)
    comparison_df.to_csv(RESULTS_DIR / "paper_comparison.csv", index=False)

    print("\n论文与复现结果对照表:")
    for rec in comparison_records:
        print(f"  {rec['target']}: "
              f"论文 RMSE={rec['paper_rmse']:.4f}, "
              f"复现 RMSE={rec['reproduced_rmse']:.4f}, "
              f"差异={rec['rmse_absolute_difference']:.4f} "
              f"({rec['rmse_relative_difference_percent']:.1f}%)")

    # ================================================================
    # 9. 生成图表
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 9：生成图表")
    print("=" * 60)

    generate_all_figures(
        y_train_raw, y_train_pred,
        y_val_raw, y_val_pred,
        y_test_raw, y_test_pred,
        TARGET_FEATURES,
        metrics_train, metrics_val, metrics_test,
        history.to_dataframe(),
        FIGURES_DIR,
    )
    print(f"  图表已保存至: {FIGURES_DIR}")

    # ================================================================
    # 10. 运行信息汇总
    # ================================================================
    t_total_end = time.time()
    total_elapsed = t_total_end - t_total_start

    env_info = get_env_info()
    save_environment_file(
        RESULTS_DIR / "environment.txt",
        env_info, args.seed, total_elapsed, device,
    )

    # 运行摘要
    run_summary = {
        "model": "Group A MLP-7",
        "training_stage": final_stage,
        "random_seed": args.seed,
        "data_file": str(data_path),
        "final_rows": quality_report["final_rows"],
        "train_samples": len(X_train_raw),
        "val_samples": len(X_val_raw),
        "test_samples": len(X_test_raw),
        "total_trainable_params": trainable_params,
        "adam_val_loss": adam_val_loss,
        "lbfgs_val_loss": lbfgs_val_loss,
        "test_metrics": metrics_test.to_dict(orient="records"),
        "total_time_seconds": total_elapsed,
        "device_used": get_device_name(device),
        "assumptions": [
            "数据划分比例 70/15/15 属于复现假设（论文未公开）",
            "MinMaxScaler 归一化到 [-1,1] 属于复现假设（论文未公开）",
            "Xavier Uniform 权重初始化属于复现假设（论文未公开）",
            "Adam + PyTorch LBFGS 训练方式属于复现假设（论文使用 MATLAB trainlm）",
            "PyTorch LBFGS ≠ MATLAB trainlm",
        ],
    }
    save_json(run_summary, RESULTS_DIR / "run_summary.json")

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"  总耗时: {total_elapsed:.1f} 秒 ({total_elapsed/60:.1f} 分钟)")
    print(f"  最终模型: {final_stage}")
    print(f"  模型保存在: {MODELS_DIR}")
    print(f"  结果保存在: {RESULTS_DIR}")
    print(f"  图表保存在: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    import pandas as pd  # noqa: E402 (在 main 中使用的 pandas)
    main()
