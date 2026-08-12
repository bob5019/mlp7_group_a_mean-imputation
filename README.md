# Group A MLP-7 模型复现

复现论文 *"Predicting process and regeneration air conditions in LT3 molecular sieve desiccant wheels using machine learning and regression methods"* (International Communications in Heat and Mass Transfer, 2025) 中的 **Group A MLP-7** 模型。

## 重要说明

### 复现假设
论文未公开以下内容，本项目使用以下假设进行复现：

| 项目 | 复现假设 | 说明 |
|------|---------|------|
| 训练算法 | Adam + PyTorch LBFGS | 论文使用 MATLAB trainlm（Levenberg-Marquardt） |
| 数据划分 | 70% / 15% / 15% | 论文未公开划分比例 |
| 归一化方法 | MinMaxScaler 到 [-1, 1] | 论文未公开归一化方式 |
| 权重初始化 | Xavier Uniform | 论文未公开初始化方式 |
| 随机种子 | 42 | 论文未公开随机种子 |

### PyTorch LBFGS ≠ MATLAB trainlm

**PyTorch LBFGS 不是 MATLAB trainlm 的等价实现。**
- MATLAB trainlm 使用 Levenberg-Marquardt 算法（高斯-牛顿法的变体）
- PyTorch LBFGS 使用 Limited-memory BFGS（拟牛顿法）
- 本项目属于**网络结构与工程训练流程复现**，不属于 trainlm 算法的严格复现

## 模型结构

```
Linear(7, 30) → Tanh → Linear(30, 30) → Tanh → Linear(30, 2)
```

| 参数 | 值 |
|------|-----|
| 输入维度 | 7 |
| 隐藏层 | [30, 30] |
| 隐藏层激活 | Tanh（对应 MATLAB tansig） |
| 输出维度 | 2 |
| 输出层激活 | 无（线性） |

## 输入/输出

### 输入特征（严格按此顺序）

| 列名 | 描述 | 单位 | 范围 |
|------|------|------|------|
| Tpi | 处理空气进口温度 | °C | 24–40 |
| omega_pi | 处理空气进口湿度 | g/kg | 6–18 |
| Tri | 再生空气进口温度 | °C | 66–90 |
| omega_ri | 再生空气进口湿度 | g/kg | 6–18 |
| NDW | 转轮转速 | rph | 6–42 |
| vpi | 处理空气迎面风速 | m/s | 1.57–3.88 |
| vri | 再生空气迎面风速 | m/s | 0.39–5.88 |

### 输出目标

| 列名 | 描述 | 单位 |
|------|------|------|
| Tpo | 处理空气出口温度 | °C |
| omega_po | 处理空气出口湿度 | g/kg |

## 论文参考指标（Group A MLP-7）

| 目标 | RMSE | R² |
|------|------|-----|
| Tpo | 0.2017 °C | 0.9994 |
| omega_po | 0.0663 g/kg | 0.9997 |

## 安装

```bash
cd mlp7_group_a
pip install -r requirements.txt
```

## 训练

```bash
python train.py --data data/group_a_data.csv --device auto
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 训练数据文件路径（CSV 或 XLSX） | 必需 |
| `--config` | 配置文件路径 | config.py |
| `--device` | 计算设备 (auto/cpu/cuda) | auto |
| `--seed` | 随机种子 | 42 |

### 训练流程

1. **数据读取与质量检查** — 检查列名、缺失值、重复行、变量范围
2. **数据划分** — 70% 训练 / 15% 验证 / 15% 测试
3. **归一化** — MinMaxScaler 缩放到 [-1, 1]
4. **构建网络** — MLP-7 结构
5. **Adam 预训练** — 小批量训练 + 早停 + ReduceLROnPlateau
6. **LBFGS 微调** — 全批量优化
7. **模型选择** — 根据验证集 MSE 选择最佳模型
8. **评估** — 测试集最终评估（仅评估一次）
9. **结果保存** — 模型、指标、图表

## 预测

```bash
python predict.py \
    --model-dir models \
    --input data/new_samples.csv \
    --output results/new_predictions.csv
```

输入文件必须包含列: `Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri`

## 项目结构

```
mlp7_group_a/
├── README.md                 # 本文件
├── requirements.txt          # Python 依赖
├── config.py                 # 配置文件
├── train.py                  # 训练脚本
├── predict.py                # 预测脚本
├── src/
│   ├── __init__.py
│   ├── model.py              # MLP-7 网络结构
│   ├── data_loader.py        # 数据读取与质量检查
│   ├── preprocessing.py      # 数据划分与归一化
│   ├── trainer.py            # Adam + LBFGS 训练器
│   ├── metrics.py            # 评价指标计算
│   ├── visualization.py      # 图表生成
│   ├── reproducibility.py    # 随机种子设置
│   └── utils.py              # 通用工具函数
├── data/
│   ├── group_a_template.csv     # 训练数据模板
│   └── new_samples_template.csv # 预测输入模板
├── models/                   # 训练后保存的模型文件
├── results/                  # 训练后保存的结果文件
├── figures/                  # 训练后保存的图表
└── logs/                     # 日志目录
```

## 输出文件

### models/

| 文件 | 说明 |
|------|------|
| `adam_best_model.pt` | Adam 阶段最佳模型权重 |
| `lbfgs_best_model.pt` | LBFGS 阶段最佳模型权重 |
| `final_model.pt` | 最终选定模型权重 |
| `input_scaler.joblib` | 输入归一化器 |
| `output_scaler.joblib` | 输出归一化器 |
| `model_config.json` | 模型配置 |
| `feature_names.json` | 输入特征名称与顺序 |
| `target_names.json` | 输出目标名称与顺序 |

### results/

| 文件 | 说明 |
|------|------|
| `data_quality_report.json` | 数据质量报告 |
| `split_indices.npz` | 数据划分索引 |
| `training_history.csv` | 训练损失历史 |
| `metrics_train.csv` | 训练集指标 |
| `metrics_validation.csv` | 验证集指标 |
| `metrics_test.csv` | 测试集指标 |
| `test_predictions.csv` | 测试集详细预测 |
| `relative_error_ranges.csv` | 相对误差区间统计 |
| `paper_comparison.csv` | 论文结果对照 |
| `run_summary.json` | 运行摘要 |
| `environment.txt` | 运行环境信息 |

## 原始数据限制

本项目不包含论文的原始 32,975 组 NovelAire 数据。如果没有原始数据：

1. **不会**随机生成虚假训练数据
2. **不会**伪造 RMSE 或 R² 结果
3. **不会**声称达到论文指标
4. 运行 `train.py` 时如果找不到数据文件，将给出清晰提示并退出

数据模板文件（仅含列名表头）位于 `data/` 目录。
