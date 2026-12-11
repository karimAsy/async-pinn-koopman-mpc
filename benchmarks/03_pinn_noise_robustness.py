#!/usr/bin/env python3
"""
03_pinn_noise_robustness.py
Evaluates the single-parameter Physics-Informed Mass Estimator across
0.0x to 2.5x MPU6050-scale IMU vibration noise (base std = 0.4 m/s^2).
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pelican_physics import PelicanPhysicsEngine
from src.pinn_estimator import PhysicsInformedMassEstimator

torch.set_default_dtype(torch.float64)


def generate_noisy_flight_data(true_delta_m, m_base, g, max_thrust, noise_multiplier, samples=500):
    torch.manual_seed(42)
    u_cmds = torch.rand(samples, dtype=torch.float64) * 0.4 + 0.4
    true_a_z = ((u_cmds * max_thrust) / (m_base + true_delta_m)) - g
    injected_noise_std = 0.4 * noise_multiplier
    noisy_a_z = true_a_z + torch.randn(samples, dtype=torch.float64) * injected_noise_std
    return u_cmds, noisy_a_z, injected_noise_std


def main():
    engine = PelicanPhysicsEngine()
    g = float(engine.params.get("g", 9.81))
    max_thrust = float(engine.params.get("max_thrust", 32.0))
    m_nominal = 1.60
    true_payload = 0.50
    multipliers = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    print(f"PINN IMU Noise Robustness Benchmark (AscTec Pelican | m0={m_nominal} kg | payload=+{true_payload} kg)")
    estimates = []
    for nm in multipliers:
        u_cmds, noisy_a_z, std = generate_noisy_flight_data(true_payload, m_nominal, g, max_thrust, nm)
        pinn = PhysicsInformedMassEstimator(m_nominal, g, max_thrust)
        est, _, time_ms, _ = pinn.identify_mass(u_cmds, noisy_a_z, steps=400)
        err_pct = abs(true_payload - est) / true_payload * 100.0
        estimates.append(est)
        print(f"  Noise {nm:3.1f}x (std={std:.2f} m/s^2) | Est: {est:.4f} kg | Err: {err_pct:.2f}% | Time: {time_ms:.1f} ms")

    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=200)
    ax.axhline(true_payload, color="black", ls="-.", lw=1.2, label=f"True Payload ({true_payload:.2f} kg)")
    ax.axhspan(true_payload - 0.02, true_payload + 0.02, color="#1b7837", alpha=0.15, label="+-20 g Band")
    ax.plot(multipliers, estimates, marker="o", color="#1f4e79", lw=1.8, label="PINN Estimate")
    ax.set_xlabel("IMU Noise Multiplier (1.0x = 0.4 m/s^2 std)")
    ax.set_ylabel("Identified Payload Mass (kg)")
    ax.set_title("PINN Robustness to Escalating IMU Accelerometer Noise")
    ax.set_ylim(true_payload - 0.06, true_payload + 0.06)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="lower left")

    out_png = os.path.join(REPO_ROOT, "assets", "pinn_noise_robustness.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved noise robustness plot -> {out_png}")


if __name__ == "__main__":
    main()
