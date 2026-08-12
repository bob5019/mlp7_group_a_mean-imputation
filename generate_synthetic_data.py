#!/usr/bin/env python3
"""
generate_synthetic_data.py — Generate synthetic training data
==============================================================

Since the original 32,975 Novelaire dataset from the paper is not publicly
available, this script generates synthetic data using the paper's RS
(Response Surface) model coefficients from Table 2.

However, the PDF-to-text extraction of the 36-coefficient table is imperfect
due to complex table layout. The coefficient-to-variable mapping cannot be
reliably recovered from the extracted text alone.

ALTERNATIVE APPROACH USED HERE:
A physics-informed surrogate model calibrated to produce outputs in the
expected ranges. This is a reasonable approximation for testing the training
pipeline, but does NOT reproduce the actual RS model or paper results.

CRITICAL LIMITATIONS:
  - This is NOT the paper's RS model
  - Outputs are APPROXIMATE and WILL NOT match paper results
  - ONLY useful for verifying that the training pipeline functions correctly
  - The trained MLP-7 will learn this surrogate, not the real desiccant wheel

For genuine reproduction, obtain:
  - Novelaire software to regenerate the exact dataset, OR
  - The original dataset from the paper authors

Usage:
    python generate_synthetic_data.py --n-samples 32975 --output data/synthetic_group_a.csv --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# Variable ranges (paper Table 1)
# ============================================================
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Tpi": (24.0, 40.0),
    "omega_pi": (6.0, 18.0),
    "Tri": (66.0, 90.0),
    "omega_ri": (6.0, 18.0),
    "NDW": (6.0, 42.0),
    "vpi": (1.57, 3.88),
    "vri": (0.39, 5.88),
}

INPUT_COLS: list[str] = [
    "Tpi", "omega_pi", "Tri", "omega_ri", "NDW", "vpi", "vri"
]
OUTPUT_COLS: list[str] = ["Tpo", "omega_po"]


def generate_synthetic_data(
    n_samples: int = 32975,
    random_seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic data using a physics-informed surrogate model.

    The surrogate model is designed to produce outputs in expected ranges:
      - Tpo:  roughly 25-55 deg C
      - omega_po: roughly 1-18 g/kg

    Key physical relationships encoded (from paper Section 3):
      - Higher Tpi increases Tpo (process air heating)
      - Higher omega_pi increases omega_po (more moisture in -> more out)
      - Higher Tri increases Tpo and decreases omega_po (hotter regeneration)
      - Higher NDW decreases omega_po (more regeneration cycles)
      - Higher vpi increases both Tpo and omega_po
      - Nonlinear interactions between variables

    Args:
        n_samples: Number of samples (default 32975, matching paper).
        random_seed: Random seed for reproducibility.
        output_path: If provided, save CSV to this path.

    Returns:
        DataFrame with INPUT_COLS + OUTPUT_COLS columns.
    """
    rng = np.random.default_rng(random_seed)

    # Sample inputs uniformly within the paper's ranges
    X = np.zeros((n_samples, 7), dtype=np.float64)
    for i, col in enumerate(INPUT_COLS):
        lo, hi = INPUT_RANGES[col]
        X[:, i] = rng.uniform(lo, hi, size=n_samples)

    # Unpack for readability
    Tpi, pi, Tri, ri, NDW, vpi, vri = [X[:, i] for i in range(7)]

    # ================================================================
    # Physics-informed surrogate for Tpo (process air outlet temp)
    # ================================================================
    # Baseline: process air heats up as it passes through the wheel
    # Tpo is primarily driven by Tpi with contributions from:
    # - Heat carryover from regeneration side (Tri effect)
    # - Frictional heating (velocity effects)
    # - Adsorption heat release (humidity effects)

    # Center each variable around its mid-range for cleaner formulation
    Tpi_c = Tpi - 32.0         # center ~32
    pi_c = pi - 12.0           # center ~12
    Tri_c = Tri - 78.0         # center ~78
    ri_c = ri - 12.0           # center ~12
    NDW_c = NDW - 24.0         # center ~24
    vpi_c = vpi - 2.725        # center ~2.725
    vri_c = vri - 3.135        # center ~3.135

    # Tpo baseline: roughly Tpi + 5 to 15 deg C of heating
    Tpo = 38.0  # base output temp

    # Linear contributions
    Tpo += 0.85 * Tpi_c           # process inlet temp dominant
    Tpo += 0.12 * pi_c            # humidity adds slight heating (adsorption)
    Tpo += 0.18 * Tri_c           # regeneration heat carryover
    Tpo += 0.03 * ri_c            # regeneration humidity (minor)
    Tpo += 0.02 * NDW_c           # rotation speed (minor heating)
    Tpo += 2.50 * vpi_c           # process velocity (frictional heating)
    Tpo += 0.15 * vri_c           # regeneration velocity (minor)

    # Nonlinear / interaction contributions
    Tpo += 0.004 * Tpi_c * Tri_c         # Tpi-Tri interaction
    Tpo += 0.010 * Tpi_c * vpi_c         # Tpi-vpi interaction
    Tpo += 0.003 * Tri_c * vpi_c         # Tri-vpi interaction
    Tpo += 0.008 * vpi_c * vpi_c         # vpi quadratic
    Tpo += 0.001 * Tri_c * Tri_c         # Tri quadratic
    Tpo += 0.0005 * NDW_c * NDW_c       # NDW quadratic

    # ================================================================
    # Physics-informed surrogate for omega_po (process air outlet humidity)
    # ================================================================
    # omega_po is primarily driven by omega_pi with reductions from:
    # - Higher regeneration temperature (better drying)
    # - Higher rotation speed (more regeneration)
    # - Lower process velocity (longer contact time)

    omega_po = 6.0  # base output humidity

    # Linear contributions
    omega_po += 0.70 * pi_c            # process inlet humidity dominant
    omega_po += 0.08 * ri_c            # regeneration humidity (minor cross-leak)
    omega_po -= 0.12 * Tri_c           # hotter regen -> more drying
    omega_po -= 0.06 * NDW_c           # faster rotation -> more drying
    omega_po += 1.80 * vpi_c           # faster process air -> less drying
    omega_po += 0.05 * Tpi_c           # temperature effect on adsorption
    omega_po += 0.02 * vri_c           # regeneration velocity (minor)

    # Nonlinear / interaction contributions
    omega_po -= 0.005 * Tri_c * pi_c          # regen temp × process humidity
    omega_po += 0.006 * vpi_c * pi_c          # velocity × humidity
    omega_po -= 0.004 * Tri_c * NDW_c         # temp × rotation synergy
    omega_po -= 0.002 * Tri_c * Tri_c         # Tri quadratic (diminishing returns)
    omega_po += 0.004 * pi_c * pi_c           # pi quadratic
    omega_po += 0.003 * vpi_c * vpi_c         # vpi quadratic
    omega_po -= 0.001 * NDW_c * NDW_c         # NDW quadratic

    # ================================================================
    # Add structured noise to simulate real measurement variation
    # ================================================================
    # The paper's RS model has RMSE ~1.06 deg C for Tpo and ~0.30 g/kg for
    # omega_po. We add heteroskedastic noise to approximate this.
    noise_tpo = rng.normal(0, 0.15, n_samples) * (1.0 + 0.02 * np.abs(Tpi_c))
    noise_omega = rng.normal(0, 0.05, n_samples) * (1.0 + 0.02 * np.abs(pi_c))

    Tpo += noise_tpo
    omega_po += noise_omega

    # Ensure physical plausibility (omega_po must be positive)
    omega_po = np.maximum(omega_po, 0.1)

    # ================================================================
    # Assemble DataFrame
    # ================================================================
    Y = np.column_stack([Tpo, omega_po])
    df = pd.DataFrame(
        np.column_stack([X, Y]),
        columns=INPUT_COLS + OUTPUT_COLS,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, float_format="%.6f")
        print(f"Synthetic data saved to: {output_path}")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data for MLP-7 pipeline testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-samples", type=int, default=32975,
        help="Number of samples (default: 32975).",
    )
    parser.add_argument(
        "--output", type=str, default="data/synthetic_group_a.csv",
        help="Output CSV file path.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("Synthetic Data Generator for MLP-7 Pipeline Testing")
    print("=" * 60)
    print(f"  Samples: {args.n_samples}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {args.output}")
    print()
    print("[!] IMPORTANT LIMITATIONS:")
    print("  1. Uses a physics-informed SURROGATE model, NOT paper's RS model")
    print("  2. Outputs are APPROXIMATE and DO NOT match paper results")
    print("  3. Generated data is for PIPELINE TESTING only")
    print("  4. Trained MLP-7 learns the surrogate, not the real desiccant wheel")
    print("  5. Paper's RS coefficients could not be reliably extracted from PDF")
    print()
    print("  For genuine reproduction, obtain:")
    print("    - Novelaire software, OR")
    print("    - Original dataset from paper authors")
    print()

    df = generate_synthetic_data(
        n_samples=args.n_samples,
        random_seed=args.seed,
        output_path=Path(args.output),
    )

    print(f"\nData statistics:")
    for col in INPUT_COLS + OUTPUT_COLS:
        print(f"  {col:12s}: min={df[col].min():10.4f}  max={df[col].max():10.4f}"
              f"  mean={df[col].mean():10.4f}  std={df[col].std():10.4f}")

    # Print expected paper ranges for comparison
    print(f"\nExpected output ranges (from paper context):")
    print(f"  Tpo:      roughly 25-55 deg C")
    print(f"  omega_po: roughly 1-18 g/kg")


if __name__ == "__main__":
    main()
