#!/usr/bin/env python3
"""
05_inertia_tensor_derivation.py
Symbolic (SymPy) and numerical derivation for extending the framework to
Center-of-Mass (CoM) migration and parallel-axis rotational inertia tensor shifts
during aerial manipulation (Section 4.12, Eq. 10).
"""

import os
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def derive_inertia_equations():
    m_base, I_base, L_grip, m_pay = sp.symbols("m_base I_base L_grip m_pay")
    z_com = (m_pay * (-L_grip)) / (m_base + m_pay)
    I_total = sp.simplify(
        I_base + m_base * (0 - z_com) ** 2 + m_pay * (-L_grip - z_com) ** 2
    )
    print("Derived Z-Axis CoM Shift (z_com):")
    sp.pprint(z_com)
    print("\nDerived Parallel-Axis Rotational Inertia (I_xx_total):")
    sp.pprint(I_total)
    return z_com, I_total


def plot_continuous_shift():
    m_base, I_base, L_grip = 1.60, 0.002, 0.50
    payloads = np.linspace(0.0, 1.5, 100)
    z_com = (payloads * -L_grip) / (m_base + payloads)
    I_xx = I_base + m_base * (0 - z_com) ** 2 + payloads * (-L_grip - z_com) ** 2

    fig, ax1 = plt.subplots(figsize=(6.5, 3.8), dpi=200)
    ax2 = ax1.twinx()
    l1 = ax1.plot(payloads, z_com, color="#b2182b", lw=2.0, label="Z-Axis CoM Offset (m)")
    l2 = ax2.plot(payloads, I_xx, color="#1f4e79", lw=2.0, ls="--", label="Rotational Inertia I_xx (kg*m^2)")
    ax1.axvline(1.0, color="gray", ls=":", lw=1.2)
    ax1.set_xlabel("Suspended Payload Mass (kg)")
    ax1.set_ylabel("CoM Offset (m)", color="#b2182b")
    ax2.set_ylabel("Rotational Inertia I_xx (kg*m^2)", color="#1f4e79")
    ax1.set_title("AscTec Pelican CoM & Inertia Tensor Shift (L_grip = 0.50 m)")
    ax1.grid(True, ls="--", alpha=0.4)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left")

    out_png = os.path.join(REPO_ROOT, "assets", "theoretical_inertia_shift.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved inertia shift plot -> {out_png}")


if __name__ == "__main__":
    derive_inertia_equations()
    plot_continuous_shift()
