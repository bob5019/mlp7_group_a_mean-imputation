"""
trainer.py — 训练器模块
=======================

实现两阶段训练：
  1. Adam 预训练（小批量 + 早停 + ReduceLROnPlateau）
  2. PyTorch LBFGS 微调（全批量优化）

重要说明：
  PyTorch LBFGS 不是 MATLAB trainlm 的等价实现。
  trainlm 使用 Levenberg–Marquardt 算法，而 PyTorch LBFGS
  使用 Limited-memory BFGS。这是本项目的一个复现假设。
"""
from __future__ import annotations


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from pathlib import Path
import copy
import time
from typing import Optional


def _to_tensor(
    data: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """将 NumPy 数组转换为 PyTorch 张量。"""
    return torch.tensor(data, dtype=dtype, device=device)


class TrainingHistory:
    """记录训练过程中的损失和学习率。"""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        lr: float,
        stage: str = "adam",
        lbfgs_iter: int = -1,
    ) -> None:
        self.records.append({
            "stage": stage,
            "epoch": epoch,
            "lbfgs_iter": lbfgs_iter,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": lr,
        })

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, filepath: Path) -> None:
        self.to_dataframe().to_csv(filepath, index=False)


def train_adam(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    config,
) -> tuple[nn.Module, TrainingHistory, float]:
    """
    Adam 预训练阶段。

    使用小批量训练，根据验证集 MSE 进行早停并保存最佳权重。

    Args:
        model: 待训练的模型。
        X_train: 训练集输入（已归一化）。
        y_train: 训练集目标（已归一化）。
        X_val: 验证集输入（已归一化）。
        y_val: 验证集目标（已归一化）。
        device: 计算设备。
        config: 配置模块。

    Returns:
        (最佳 Adam 模型, 训练历史, 训练耗时)。
    """
    dtype = model._torch_dtype

    # 转换为张量
    X_train_t = _to_tensor(X_train, device, dtype)
    y_train_t = _to_tensor(y_train, device, dtype)
    X_val_t = _to_tensor(X_val, device, dtype)
    y_val_t = _to_tensor(y_val, device, dtype)

    # 创建 DataLoader
    dataset = TensorDataset(X_train_t, y_train_t)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )

    # 损失函数
    criterion = nn.MSELoss()

    # 优化器
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.ADAM_LEARNING_RATE,
        weight_decay=config.ADAM_WEIGHT_DECAY,
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
        min_lr=config.LR_SCHEDULER_MIN_LR,
    )

    # 早停
    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    history = TrainingHistory()
    t_start = time.time()

    for epoch in range(1, config.ADAM_EPOCHS + 1):
        # ---- 训练阶段 ----
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        avg_train_loss = train_loss_sum / train_batches

        # ---- 验证阶段 ----
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        current_lr = optimizer.param_groups[0]["lr"]

        history.add(epoch, avg_train_loss, val_loss, current_lr, stage="adam")

        # 学习率调度
        scheduler.step(val_loss)

        # 早停检查
        if val_loss < best_val_loss - config.MIN_DELTA:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"    Adam 早停触发于 epoch {epoch}，最佳验证损失: {best_val_loss:.8f}")
            break

    # 恢复最佳 Adam 模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    elapsed = time.time() - t_start
    print(f"    Adam 阶段完成，耗时: {elapsed:.1f}s，最佳验证损失: {best_val_loss:.8f}")

    return model, history, elapsed


def train_lbfgs(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    config,
) -> tuple[nn.Module, TrainingHistory, float]:
    """
    PyTorch LBFGS 微调阶段。

    使用完整训练集进行全批量优化。

    重要说明：PyTorch LBFGS 不是 MATLAB trainlm 的等价实现。
    trainlm 基于 Levenberg–Marquardt 算法，而 LBFGS 是拟牛顿法。

    Args:
        model: 从 Adam 阶段最佳权重初始化的模型。
        X_train: 训练集输入（已归一化）。
        y_train: 训练集目标（已归一化）。
        X_val: 验证集输入（已归一化）。
        y_val: 验证集目标（已归一化）。
        device: 计算设备。
        config: 配置模块。

    Returns:
        (LBFGS 微调后的最佳模型, 训练历史, 训练耗时)。
    """
    dtype = model._torch_dtype

    # 转换为张量
    X_train_t = _to_tensor(X_train, device, dtype)
    y_train_t = _to_tensor(y_train, device, dtype)
    X_val_t = _to_tensor(X_val, device, dtype)
    y_val_t = _to_tensor(y_val, device, dtype)

    criterion = nn.MSELoss()

    # LBFGS 优化器
    optimizer = optim.LBFGS(
        model.parameters(),
        lr=config.LBFGS_LEARNING_RATE,
        max_iter=config.LBFGS_MAX_ITER,
        history_size=config.LBFGS_HISTORY_SIZE,
        tolerance_grad=config.LBFGS_TOLERANCE_GRAD,
        tolerance_change=config.LBFGS_TOLERANCE_CHANGE,
        line_search_fn=config.LBFGS_LINE_SEARCH_FN,
    )

    history = TrainingHistory()
    best_val_loss = float("inf")
    best_model_state = None
    iter_count = [0]  # 使用列表以便在 closure 中修改

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()

        iter_count[0] += 1

        # 记录验证损失
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        model.train()

        current_lr = optimizer.param_groups[0]["lr"]
        history.add(0, loss.item(), val_loss, current_lr,
                    stage="lbfgs", lbfgs_iter=iter_count[0])

        # 跟踪最佳验证集模型
        nonlocal best_val_loss, best_model_state
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

        return loss

    t_start = time.time()

    # 先计算一次初始验证损失
    model.eval()
    with torch.no_grad():
        init_val_pred = model(X_val_t)
        init_val_loss = criterion(init_val_pred, y_val_t).item()
    best_val_loss = init_val_loss
    best_model_state = copy.deepcopy(model.state_dict())
    model.train()

    print(f"    LBFGS 初始验证损失: {init_val_loss:.8f}")

    # 运行 LBFGS
    optimizer.step(closure)

    # 恢复 LBFGS 阶段最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    elapsed = time.time() - t_start
    print(f"    LBFGS 阶段完成，迭代 {iter_count[0]} 步，耗时: {elapsed:.1f}s，"
          f"最佳验证损失: {best_val_loss:.8f}")

    return model, history, elapsed


def train_full_pipeline(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    config,
) -> dict:
    """
    完整训练流程：Adam 预训练 + LBFGS 微调。

    最终模型选择规则：
      如果 LBFGS 模型的验证集 MSE 低于 Adam 最佳模型，
      则使用 LBFGS 模型；否则保留 Adam 最佳模型。

    Args:
        model: 待训练的模型。
        X_train, y_train: 训练集数据（已归一化）。
        X_val, y_val: 验证集数据（已归一化）。
        device: 计算设备。
        config: 配置模块。

    Returns:
        包含训练结果信息的字典。
    """
    print("\n" + "=" * 60)
    print("阶段 1：Adam 预训练")
    print("=" * 60)

    model, adam_history, adam_time = train_adam(
        model, X_train, y_train, X_val, y_val, device, config
    )

    # 保存 Adam 最佳模型
    adam_best_state = copy.deepcopy(model.state_dict())
    adam_val_loss = adam_history.records[-1]["val_loss"] if adam_history.records else float("inf")
    # 找到 Adam 历史中的最佳验证损失
    for r in adam_history.records:
        if r["val_loss"] < adam_val_loss:
            adam_val_loss = r["val_loss"]

    print("\n" + "=" * 60)
    print("阶段 2：PyTorch LBFGS 微调")
    print("  重要说明：PyTorch LBFGS ≠ MATLAB trainlm")
    print("=" * 60)

    lbfgs_model, lbfgs_history, lbfgs_time = train_lbfgs(
        model, X_train, y_train, X_val, y_val, device, config
    )

    # 找到 LBFGS 阶段最佳验证损失
    lbfgs_val_loss = float("inf")
    for r in lbfgs_history.records:
        if r["val_loss"] < lbfgs_val_loss:
            lbfgs_val_loss = r["val_loss"]

    # 决定最终模型
    if lbfgs_val_loss < adam_val_loss:
        final_model = lbfgs_model
        final_stage = "adam+lbfgs"
        print(f"\n    采用 Adam+LBFGS 模型（LBFGS 验证损失 {lbfgs_val_loss:.8f} "
              f"< Adam 验证损失 {adam_val_loss:.8f}）")
    else:
        # 恢复 Adam 最佳权重到 model 对象并作为最终模型
        model.load_state_dict(adam_best_state)
        final_model = model
        final_stage = "adam"
        print(f"\n    保留 Adam 最佳模型（Adam 验证损失 {adam_val_loss:.8f} "
              f"≤ LBFGS 验证损失 {lbfgs_val_loss:.8f}）")

    # 合并历史记录
    combined_history = adam_history
    for r in lbfgs_history.records:
        combined_history.records.append(r)

    total_time = adam_time + lbfgs_time

    return {
        "final_model": final_model,
        "adam_best_state": adam_best_state,
        "adam_val_loss": adam_val_loss,
        "lbfgs_val_loss": lbfgs_val_loss,
        "final_stage": final_stage,
        "history": combined_history,
        "adam_time": adam_time,
        "lbfgs_time": lbfgs_time,
        "total_time": total_time,
    }
