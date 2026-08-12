"""
config.py - Project Configuration File
=======================================

Reproduces the Group A MLP-7 model from the paper.
All adjustable parameters are centralized here.

Key reproduction assumptions (paper did NOT disclose these):
  - Weight initialization: Xavier Uniform
  - Normalization: MinMaxScaler scaled to [-1, 1]
  - Data split ratio: 70% / 15% / 15%
  - Random seed: 42
  - Adam hyperparameters
  - LBFGS hyperparameters
  - Training mode: Adam pretraining + PyTorch LBFGS fine-tuning (NOT MATLAB trainlm)
"""
from __future__ import annotations


from pathlib import Path

# ============================================================
# Path configuration
# ============================================================
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
LOGS_DIR = ROOT_DIR / "logs"

# ============================================================
# Random seed (reproduction assumption)
# ============================================================
RANDOM_SEED: int = 42

# ============================================================
# Data type
# ============================================================
# Default float64 for better numerical stability during LBFGS fine-tuning
DTYPE: str = "float64"  # Options: "float32", "float64"

# ============================================================
# Device configuration
# ============================================================
DEVICE: str = "auto"  # Options: "auto", "cpu", "cuda"

# ============================================================
# Data split ratios (reproduction assumption: paper did not disclose)
# ============================================================
TRAIN_RATIO: float = 0.70
VALIDATION_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ============================================================
# Data cleaning switches
# ============================================================
DROP_MISSING: bool = False
DROP_DUPLICATES: bool = False
DROP_OUT_OF_RANGE: bool = False

# ============================================================
# Normalization (reproduction assumption: paper did not disclose)
# ============================================================
# MinMaxScaler scaled to [-1, 1]
FEATURE_RANGE: tuple = (-1.0, 1.0)

# ============================================================
# Input features and target variables (strict order)
# ============================================================
INPUT_FEATURES: list[str] = [
    "Tpi",        # Process air inlet temperature (C)        range: 24-40
    "omega_pi",   # Process air inlet humidity (g/kg)        range: 6-18
    "Tri",        # Regeneration air inlet temperature (C)   range: 66-90
    "omega_ri",   # Regeneration air inlet humidity (g/kg)   range: 6-18
    "NDW",        # Wheel rotation speed (rph)               range: 6-42
    "vpi",        # Process air frontal velocity (m/s)       range: 1.57-3.88
    "vri",        # Regeneration air frontal velocity (m/s)  range: 0.39-5.88
]

TARGET_FEATURES: list[str] = [
    "Tpo",        # Process air outlet temperature (C)
    "omega_po",   # Process air outlet humidity (g/kg)
]

# Variable ranges (paper Table 1)
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Tpi": (24.0, 40.0),
    "omega_pi": (6.0, 18.0),
    "Tri": (66.0, 90.0),
    "omega_ri": (6.0, 18.0),
    "NDW": (6.0, 42.0),
    "vpi": (1.57, 3.88),
    "vri": (0.39, 5.88),
}

# ============================================================
# Network architecture (paper Group A MLP-7)
# ============================================================
INPUT_DIM: int = 7
HIDDEN_LAYERS: list[int] = [30, 30]      # Two hidden layers, 30 neurons each
OUTPUT_DIM: int = 2
HIDDEN_ACTIVATION: str = "tanh"           # Equivalent to MATLAB tansig
# Weight initialization (reproduction assumption)
WEIGHT_INIT: str = "xavier_uniform"       # Xavier Uniform initialization
BIAS_INIT: float = 0.0                    # Bias initialized to 0

# ============================================================
# Adam pretraining parameters
# ============================================================
ADAM_LEARNING_RATE: float = 1e-3
ADAM_EPOCHS: int = 2000
BATCH_SIZE: int = 256
ADAM_WEIGHT_DECAY: float = 0.0
EARLY_STOPPING_PATIENCE: int = 150
MIN_DELTA: float = 1e-8

# ReduceLROnPlateau parameters
LR_SCHEDULER_FACTOR: float = 0.5
LR_SCHEDULER_PATIENCE: int = 50
LR_SCHEDULER_MIN_LR: float = 1e-7

# ============================================================
# LBFGS fine-tuning parameters
# ============================================================
LBFGS_LEARNING_RATE: float = 0.5
LBFGS_MAX_ITER: int = 500
LBFGS_HISTORY_SIZE: int = 100
LBFGS_TOLERANCE_GRAD: float = 1e-9
LBFGS_TOLERANCE_CHANGE: float = 1e-12
LBFGS_LINE_SEARCH_FN: str = "strong_wolfe"

# ============================================================
# Figure configuration
# ============================================================
FIGURE_DPI: int = 300
FIGURE_FORMAT: str = "png"

# ============================================================
# Paper reference metrics (Group A MLP-7)
# ============================================================
PAPER_METRICS: dict = {
    "Group_A": {
        "model_name": "MLP-7",
        "Tpo": {"rmse": 0.2017, "r2": 0.9994},
        "omega_po": {"rmse": 0.0663, "r2": 0.9997},
    }
}
