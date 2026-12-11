#!/usr/bin/env python3
"""
04_closed_loop_payload_drop.py
Live-coupled 3D closed-loop benchmark comparing Blind Nominal Koopman OSQP-MPC
vs. Live Asynchronous PINN-Adaptive Koopman OSQP-MPC across Hover, Linear,
and Lemniscate trajectories under an abrupt -0.90 kg payload drop at t = 7.5 s,
with 0.05 s motor lag, aerodynamic drag, and IMU measurement noise.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pinn_estimator import OnlinePhysicsPINN
from src.koopman_osqp_mpc import AdaptiveKoopmanOSQPMPC

G = 9.81
M_EMPTY = 1.60
M_PAYLOAD = 0.90
M_INIT = M_EMPTY + M_PAYLOAD  # 2.50 kg
DT = 0.02                     # 50 Hz MPC loop
T_TOTAL = 15.0
DROP_TIME = 7.5
MOTOR_TAU = 0.05              # 50 ms first-order actuator lag
HORIZON = 15


def build_3d_osqp_controller(m_init: float, dt: float, horizon: int = HORIZON) -> AdaptiveKoopmanOSQPMPC:
    # 6D translational state [x, y, z, vx, vy, vz], 3D thrust force delta [fx, fy, dfz]
    A = np.eye(6, dtype=np.float64)
    A[0, 3] = A[1, 4] = A[2, 5] = dt
    B_nom = np.zeros((6, 3), dtype=np.float64)
    B_nom[0, 0] = B_nom[1, 1] = B_nom[2, 2] = 0.5 * dt**2 / m_init
    B_nom[3, 0] = B_nom[4, 1] = B_nom[5, 2] = dt / m_init

    Q = np.diag([40.0, 40.0, 45.0, 8.0, 8.0, 8.0])
    R = np.diag([0.02, 0.02, 0.02])
    u_min = np.array([-20.0, -20.0, -m_init * G])
    u_max = np.array([20.0, 20.0, 40.0 - m_init * G])
    return AdaptiveKoopmanOSQPMPC(A, B_nom, Q, R, u_min, u_max, horizon=horizon)


def simulate_scenario(ref_xyz: np.ndarray, adaptive: bool = True):
    steps = ref_xyz.shape[0]
    ref_vel = np.gradient(ref_xyz, DT, axis=0)
    ref_full = np.hstack([ref_xyz, ref_vel])

    mpc = build_3d_osqp_controller(M_INIT, DT, horizon=HORIZON)
    pinn = OnlinePhysicsPINN(base_mass=M_INIT, initial_delta_m=0.0, lr=0.25)

    pos = ref_xyz[0].copy()
    vel = ref_vel[0].copy()
    actual_force = np.array([0.0, 0.0, M_INIT * G], dtype=np.float64)

    pos_log = np.zeros((steps, 3))
    err_log = np.zeros(steps)
    mass_log = np.zeros(steps)
    solve_ms_log = np.zeros(steps)

    rng = np.random.default_rng(42)

    for k in range(steps):
        t = k * DT
        m_true = M_EMPTY if t >= DROP_TIME else M_INIT

        state = np.concatenate([pos, vel])
        idx = np.clip(np.arange(k, k + HORIZON + 1), 0, steps - 1)
        u_opt, solve_ms = mpc.solve(state, ref_full[idx])

        m_ctrl = pinn.estimated_mass if adaptive else M_INIT
        cmd_force = np.array([
            np.clip(u_opt[0], -20.0, 20.0),
            np.clip(u_opt[1], -20.0, 20.0),
            np.clip(m_ctrl * G + u_opt[2], 0.0, 40.0),
        ])

        # First-order motor lag + quadratic aerodynamic drag
        actual_force += (DT / MOTOR_TAU) * (cmd_force - actual_force)
        drag = -0.05 * vel * np.abs(vel)
        accel = (actual_force + drag) / m_true - np.array([0.0, 0.0, G])

        vel += accel * DT
        pos += vel * DT

        # Live asynchronous PyTorch PINN update from noisy IMU vertical acceleration
        if adaptive:
            az_meas = accel[2] + rng.normal(0.0, 0.08)
            pinn.update_online(a_z=az_meas, thrust=actual_force[2], grad_steps=8)
            mpc.update_b_matrix(pinn.mass_scaling_factor)

        pos_log[k] = pos
        err_log[k] = np.linalg.norm(pos - ref_xyz[k])
        mass_log[k] = pinn.estimated_mass if adaptive else M_INIT
        solve_ms_log[k] = solve_ms

    return {
        "pos": pos_log,
        "err": err_log,
        "mass": mass_log,
        "rmse": float(np.sqrt(np.mean(err_log**2))),
        "mean_solve_ms": float(np.mean(solve_ms_log)),
    }


def main():
    time_steps = np.arange(0.0, T_TOTAL, DT)
    n = len(time_steps)
    omega = 2.0 * np.pi / T_TOTAL

    scenarios = {
        "Hover": np.column_stack([np.zeros(n), np.zeros(n), np.full(n, 3.0)]),
        "Linear": np.column_stack([1.0 * time_steps, np.zeros(n), np.full(n, 3.0)]),
        "Lemniscate": np.column_stack([
            3.0 * np.sin(omega * time_steps),
            1.5 * np.sin(2.0 * omega * time_steps),
            np.full(n, 3.0),
        ]),
    }

    print("Running Live-Coupled PINN + OSQP-MPC 3D Payload Drop Benchmark (-0.90 kg at t=7.5 s):")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)

    for ax, (name, ref_xyz) in zip(axes, scenarios.items()):
        blind = simulate_scenario(ref_xyz, adaptive=False)
        adapt = simulate_scenario(ref_xyz, adaptive=True)
        red = 100.0 * (1.0 - adapt["rmse"] / blind["rmse"])
        print(
            f"  {name:10s} | Blind RMSE: {blind['rmse']:.4f} m | "
            f"PINN-Adaptive RMSE: {adapt['rmse']:.4f} m ({red:5.1f}% reduction) | "
            f"OSQP Solve: {adapt['mean_solve_ms']:.3f} ms"
        )

        ax.axvline(DROP_TIME, color="#8B4513", ls=":", lw=1.4, label="Payload Drop (-0.90 kg)")
        ax.plot(time_steps, blind["err"], color="#b2182b", lw=1.8, label=f"Blind OSQP ({blind['rmse']:.3f} m)")
        ax.plot(time_steps, adapt["err"], color="#1b7837", lw=2.0, label=f"Live PINN-OSQP ({adapt['rmse']:.3f} m)")
        ax.set_title(f"{name} Trajectory")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("3D Tracking Error (m)")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8)

    out_png = os.path.join(REPO_ROOT, "assets", "closed_loop_payload_drop.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 3-scenario live benchmark plot -> {out_png}")


if __name__ == "__main__":
    main()
