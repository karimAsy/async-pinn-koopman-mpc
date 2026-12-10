"""
Self-Contained Quadrotor Payload-Drop Benchmark Demo
Compares Blind Nominal Koopman-OSQP vs. PINN-Adaptive Koopman-OSQP
under an abrupt -0.90 kg payload drop at t = 7.5 s.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.pinn_mass_estimator import AsynchronousPINNMassEstimator
from src.koopman_osqp_mpc import AdaptiveKoopmanOSQPMPC


def run_simulation(adaptive: bool = True):
    dt = 0.02          # 50 Hz control loop
    T_sim = 15.0
    steps = int(T_sim / dt)
    drop_time = 7.5
    g = 9.81

    m_empty = 1.60
    m_payload = 0.90
    m_init = m_empty + m_payload  # 2.50 kg initially carrying payload

    # Linearized vertical lifted state: [z, vz]
    # Control input u = delta_thrust around nominal hover thrust (m_init * g)
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B_nom = np.array([[0.5 * dt**2 / m_init], [dt / m_init]])

    Q = np.diag([25.0, 4.0])
    R = np.diag([0.05])
    u_min = np.array([-m_init * g])
    u_max = np.array([40.0 - m_init * g])

    mpc = AdaptiveKoopmanOSQPMPC(A, B_nom, Q, R, u_min, u_max, horizon=10)
    pinn = AsynchronousPINNMassEstimator(m_nominal=m_init, initial_delta_m=0.0, lr=0.12)

    z, vz = 3.0, 0.0
    z_ref = np.array([3.0, 0.0])
    tau_motor = 0.05  # First-order motor lag (Section 4.7)
    actual_thrust = m_init * g

    t_log = np.zeros(steps)
    z_log = np.zeros(steps)
    m_est_log = np.zeros(steps)
    m_true_log = np.zeros(steps)
    solve_ms_log = np.zeros(steps)

    rng = np.random.default_rng(42)

    for k in range(steps):
        t = k * dt
        m_true = m_empty if t >= drop_time else m_init

        u_cmd, solve_ms = mpc.solve(np.array([z, vz]), z_ref)

        m_ctrl = pinn.estimated_mass if adaptive else m_init
        cmd_thrust = float(np.clip(m_ctrl * g + u_cmd[0], 0.0, 40.0))

        actual_thrust += (dt / tau_motor) * (cmd_thrust - actual_thrust)
        drag = -0.05 * vz * abs(vz)
        a_z = (actual_thrust + drag) / m_true - g

        vz += a_z * dt
        z += vz * dt

        if adaptive:
            a_z_meas = a_z + rng.normal(0.0, 0.08)
            pinn.update_online(a_z=a_z_meas, thrust=actual_thrust, grad_steps=6)
            mpc.update_b_matrix(pinn.mass_scaling_factor)

        t_log[k] = t
        z_log[k] = z
        m_est_log[k] = pinn.estimated_mass if adaptive else m_init
        m_true_log[k] = m_true
        solve_ms_log[k] = solve_ms

    rmse = float(np.sqrt(np.mean((z_log - 3.0) ** 2)))
    return {
        "t": t_log,
        "z": z_log,
        "m_est": m_est_log,
        "m_true": m_true_log,
        "solve_ms": solve_ms_log,
        "rmse": rmse,
    }


def main():
    print("Running Quadrotor Payload-Drop Benchmark (-0.90 kg at t = 7.5 s)...")
    blind = run_simulation(adaptive=False)
    adapt = run_simulation(adaptive=True)

    reduction = 100.0 * (1.0 - adapt["rmse"] / blind["rmse"])
    print(f"  Blind Koopman-OSQP RMSE     : {blind['rmse']:.4f} m | Mean Solve: {np.mean(blind['solve_ms']):.3f} ms")
    print(f"  PINN-Adaptive OSQP RMSE     : {adapt['rmse']:.4f} m | Mean Solve: {np.mean(adapt['solve_ms']):.3f} ms")
    print(f"  Tracking Error Reduction    : {reduction:.2f}%")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True, dpi=200)

    ax1.axhline(3.0, color="#1f4e79", ls="-.", lw=1.6, label="Target Altitude (3.0 m)")
    ax1.axvline(7.5, color="#8B4513", ls=":", lw=1.5, label="Payload Drop (-0.90 kg)")
    ax1.plot(blind["t"], blind["z"], color="#b2182b", lw=2.2, label=f"Blind DK-MPC (RMSE: {blind['rmse']:.3f} m)")
    ax1.plot(adapt["t"], adapt["z"], color="#1b7837", lw=2.4, label=f"PINN-Adaptive MPC (RMSE: {adapt['rmse']:.3f} m)")
    ax1.set_ylabel("Altitude Z (m)")
    ax1.set_title("Asynchronous PINN-Adaptive Koopman OSQP-MPC: Payload Drop Demo")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(adapt["t"], adapt["m_true"], color="#1f2328", ls="--", lw=1.8, label="Ground-Truth Mass")
    ax2.plot(adapt["t"], adapt["m_est"], color="#1b7837", lw=2.2, label="Asynchronous PINN Estimate")
    ax2.axvline(7.5, color="#8B4513", ls=":", lw=1.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Mass (kg)")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)

    out_path = os.path.join(ROOT_DIR, "assets", "payload_drop_demo.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved benchmark plot -> {out_path}")


if __name__ == "__main__":
    main()
