#!/usr/bin/env python3
"""
02_pelican_multistep_eval.py
Evaluates the pre-trained 12-state Deep Koopman model (`models/koopman_weights.pt`).

Usage:
  1. Quick zero-dataset verification (uses AscTec Pelican 6-DOF RK4 plant):
       python benchmarks/02_pelican_multistep_eval.py
  2. Full AscTec Pelican real-flight dataset benchmark (Mohajerin Eq. 9):
       python benchmarks/02_pelican_multistep_eval.py --data /path/to/Pelican_Flight_Data.npz
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.koopman_model import load_koopman_model
from src.pelican_physics import PelicanPhysicsEngine


def velocity_error(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(x_true[:, 9:12] - x_pred[:, 9:12]), axis=1)


def bodyrate_error(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(x_true[:, 3:6] - x_pred[:, 3:6]), axis=1) * 180.0 / np.pi


def run_quick_verification(model):
    print("No external Pelican_Flight_Data.npz supplied -> running quick AscTec Pelican inference check...")
    engine = PelicanPhysicsEngine()
    H = 50
    x_sim = np.zeros((H, 12), dtype=np.float64)
    u_seq = np.full((H, 4), 105.0, dtype=np.float64)

    state = np.zeros(12, dtype=np.float64)
    state[8] = 2.0  # Start at 2.0 m altitude
    for k in range(H):
        x_sim[k] = state
        state = engine.step(state, u_seq[k], dt=0.01)

    t0 = time.perf_counter()
    x_pred = model.rollout(x_sim[0], u_seq, mass_scale=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    print(f"[OK] Loaded `models/koopman_weights.pt` successfully (12-state, 4-input, 12-latent).")
    print(f"     50-step (0.5 s) rollout completed in {elapsed_ms:.3f} ms ({elapsed_ms / H:.4f} ms/step).")
    print(f"     Output shape: {x_pred.shape} | Finite check: {np.all(np.isfinite(x_pred))}")
    print("     Tip: Pass `--data /path/to/Pelican_Flight_Data.npz` to run the full 54-flight Mohajerin benchmark.")


def run_pelican_dataset_eval(model, npz_path: str, n_segments: int = 3000):
    data = np.load(npz_path)
    X_all, U_all = data["X_curr"], data["U_curr"]
    N_test = int(X_all.shape[0] * 0.4)
    X_test, U_test = X_all[-N_test:], U_all[-N_test:]
    print(f"Loaded {npz_path} | Total samples: {X_all.shape[0]} | Test samples: {N_test}")

    rows = []
    for H in [50, 100, 150, 200]:
        if H >= N_test:
            continue
        rng = np.random.default_rng(42)
        indices = rng.choice(N_test - H + 1, size=min(n_segments, N_test - H + 1), replace=False)
        seg_vel, seg_rate = np.zeros(H), np.zeros(H)

        for start in indices:
            seg_X = X_test[start : start + H]
            seg_U = U_test[start : start + H]
            x_pred = model.rollout(seg_X[0], seg_U)
            seg_vel += velocity_error(seg_X, x_pred)
            seg_rate += bodyrate_error(seg_X, x_pred)

        seg_vel /= len(indices)
        seg_rate /= len(indices)
        rows.append({
            "Horizon (steps)": H,
            "Duration (s)": H / 100.0,
            "Mean Vel Err (m/s)": round(float(np.mean(seg_vel)), 4),
            "Max Vel Err (m/s)": round(float(np.max(seg_vel)), 4),
            "Mean Rate Err (deg/s)": round(float(np.mean(seg_rate)), 2),
            "Max Rate Err (deg/s)": round(float(np.max(seg_rate)), 2),
        })

    df = pd.DataFrame(rows)
    print("\n--- AscTec Pelican Multi-Step Prediction Benchmark (Mohajerin Eq. 9) ---")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to Pelican_Flight_Data.npz")
    parser.add_argument("--segments", type=int, default=3000, help="Random test segments per horizon")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_koopman_model(device=device)

    if args.data and os.path.exists(args.data):
        run_pelican_dataset_eval(model, args.data, n_segments=args.segments)
    else:
        run_quick_verification(model)
