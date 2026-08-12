"""
model.py — MLP-7 网络结构
==========================

复现论文 Group A MLP-7 的网络架构：

    Linear(7, 30) → Tanh → Linear(30, 30) → Tanh → Linear(30, 2)

复现假设：
  - 权重初始化：Xavier Uniform（论文未公开）
  - 偏置初始化：0（论文未公开）
  - 隐藏层激活函数：Tanh（等价于 MATLAB tansig）
"""
from __future__ import annotations


import torch
import torch.nn as nn
from typing import Optional


class MLP7(nn.Module):
    """
    Group A MLP-7 网络结构复现。

    Args:
        input_dim: 输入维度，默认 7。
        hidden_layers: 隐藏层神经元数量列表，默认 [30, 30]。
        output_dim: 输出维度，默认 2。
        activation: 隐藏层激活函数名称，默认 "tanh"。
        weight_init: 权重初始化方式，默认 "xavier_uniform"（复现假设）。
        bias_init: 偏置初始化值，默认 0.0。
        dtype: 数据类型，可选 "float32" 或 "float64"。
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_layers: Optional[list[int]] = None,
        output_dim: int = 2,
        activation: str = "tanh",
        weight_init: str = "xavier_uniform",
        bias_init: float = 0.0,
        dtype: str = "float64",
    ) -> None:
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [30, 30]

        # 设置数据类型
        if dtype == "float64":
            self._torch_dtype = torch.float64
        elif dtype == "float32":
            self._torch_dtype = torch.float32
        else:
            raise ValueError(f"无效的 dtype: '{dtype}'。可选: 'float32', 'float64'。")

        # 选择激活函数
        if activation == "tanh":
            act_fn = nn.Tanh
        elif activation == "relu":
            act_fn = nn.ReLU
        elif activation == "sigmoid":
            act_fn = nn.Sigmoid
        else:
            raise ValueError(f"不支持的激活函数: '{activation}'。可选: 'tanh', 'relu', 'sigmoid'。")

        # 构建网络层
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(act_fn())
            prev_dim = h_dim

        # 输出层（不使用激活函数）
        layers.append(nn.Linear(prev_dim, output_dim))

        self.net = nn.Sequential(*layers)

        # 初始化权重
        self._init_weights(weight_init, bias_init)

        # 转换为指定数据类型
        self.to(self._torch_dtype)

    def _init_weights(self, weight_init: str, bias_init: float) -> None:
        """
        初始化网络权重和偏置。

        Args:
            weight_init: 初始化方式名称。
            bias_init: 偏置初始化值。
        """
        for module in self.net:
            if isinstance(module, nn.Linear):
                if weight_init == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif weight_init == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                elif weight_init == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight)
                elif weight_init == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight)
                else:
                    raise ValueError(f"不支持的权重初始化方式: '{weight_init}'。")

                if module.bias is not None:
                    nn.init.constant_(module.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。"""
        return self.net(x)

    @property
    def dtype_str(self) -> str:
        """返回当前数据类型的字符串表示。"""
        return "float64" if self._torch_dtype == torch.float64 else "float32"
