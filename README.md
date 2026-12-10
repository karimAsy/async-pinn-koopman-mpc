# Asynchronous Physics-Aware Adaptation for Ultra-Fast Koopman MPC on Agile Quadrotors

[![Journal](https://img.shields.io/badge/ISA%20Transactions-Elsevier%20(Q1)-0B5394.svg)](https://www.sciencedirect.com/science/article/pii/S001905782600594X)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.isatra.2026.11.023-blue.svg)](https://doi.org/10.1016/j.isatra.2026.11.023)
[![YouTube 4K Demo](https://img.shields.io/badge/YouTube-4K%20Benchmark%20Video-FF0000.svg?logo=youtube&logoColor=white)](https://youtu.be/Pqpmd5YXKkU)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reference repository accompanying our peer-reviewed paper in **ISA Transactions (Elsevier, Nov. 2026)**:

> **Asynchronous physics-aware adaptation for ultra-fast Koopman MPC on agile quadrotors**  
> **K. M. Asy**<sup>a,*</sup>, **Haitham El-Hussieny**<sup>b</sup>  
> <sup>a</sup> *Faculty of Engineering, Menoufia University, Egypt*  
> <sup>b</sup> *Department of Mechatronics and Robotics Engineering, E-JUST, Egypt*  
> 📄 [ScienceDirect Paper](https://www.sciencedirect.com/science/article/pii/S001905782600594X) · 🎥 [4K UHD Benchmark Video](https://youtu.be/Pqpmd5YXKkU)

---

## 🎥 4K UHD Visual Benchmark

Watch the full 4K comparison of **PINN-Adaptive Koopman MPC (green)** vs. **Blind Deep Koopman MPC (red)** across **Hover**, **Linear**, and **Lemniscate** trajectories under an abrupt mid-flight **0.90 kg payload drop** ($t = 7.5\,\text{s}$):

[![Watch the 4K Benchmark on YouTube](https://img.youtube.com/vi/Pqpmd5YXKkU/maxresdefault.jpg)](https://youtu.be/Pqpmd5YXKkU)

---

## ⚡ Key Highlights

- **Decoupled Asynchronous Architecture:** A lightweight, single-parameter Physics-Informed Neural Network (PINN) runs asynchronously at **200 Hz** to estimate mid-flight mass shifts ($\Delta m$) and dynamically scale the Koopman input matrix:
  $$B_{\text{adapt}} = B \cdot \frac{m_0}{m_0 + \Delta m}$$
  without pausing or re-factorizing the convex MPC loop.
- **Sub-Millisecond CPU Solve Time:** Sparse **OSQP-MPC** solves predictive horizons in **0.17–0.44 ms** on CPU only (**12.9× faster** than Deep Koopman MPC at $N=5$), requiring **zero onboard GPUs**.
- **Microcontroller-Ready Footprint:** Only **336 parameters** ($A \in \mathbb{R}^{12\times 12}$, $B \in \mathbb{R}^{12\times 4}$, $C \in \mathbb{R}^{12\times 12}$), occupying **2.62 KB of SRAM** (**1.03%** of an STM32F4).
- **Rapid Adaptation & Reality-Gap Resilience:** Converges in **80 ms** (**98.76%** accuracy vs. **>3,000 ms** for classical EKF), achieving **>85% RMSE reduction** under simultaneous 0.05 s motor lag, sensor drift, and 3–10 m/s wind turbulence.
- **Hardware-Safe Actuation:** Over **10× lower thrust variance** than Sliding Mode Control (**18.64 vs. 202.34 N²**), eliminating destructive actuator chattering.

---

## 📊 Summary of Benchmark Results

| Metric | Baseline / SOTA | Proposed PINN-Adaptive Koopman MPC | Improvement |
| :--- | :--- | :--- | :--- |
| **OSQP Solve Time ($N=5$, CPU)** | 2.19 ms (DK-MPC) / 16.72 ms (NMPC) | **0.17 ms** | **12.9× faster** than DK-MPC |
| **Online Mass Convergence** | >3,000 ms (EKF, 95.91% acc.) | **80.0 ms (98.76% acc.)** | **>37× faster** convergence |
| **Unified Reality-Gap RMSE (10 m/s wind)** | 0.5706 m (Blind DK-MPC) | **0.0837 m** | **85.32% error reduction** |
| **Hover Payload Drop RMSE (-0.90 kg)** | 0.3984 m (Blind DK-MPC) | **0.0529 m** | **86.72% error reduction** |
| **Thrust Variance (Actuator Safety)** | 202.34 N² (SMC chattering) | **18.64 N²** (smooth) | **>10× lower** thrust variance |
| **Embedded Memory Footprint** | GPU / Jetson required | **2.62 KB SRAM** (336 params) | **1.03%** of STM32F4 SRAM |

---

## 📁 Repository Structure

```text
async-pinn-koopman-mpc/
├── README.md
├── CITATION.cff                   # GitHub "Cite this repository" metadata
├── LICENSE                        # MIT License
├── requirements.txt               # Python dependencies
├── assets/                        # Place architecture diagram (Fig. 1) & plots here
├── src/
│   ├── __init__.py
│   ├── pinn_mass_estimator.py     # Asynchronous single-parameter PINN (Eq. 1 & 6)
│   └── koopman_osqp_mpc.py        # Sparse OSQP-MPC with online B-matrix scaling (Eq. 7)
└── scripts/
    └── run_payload_drop_demo.py   # Runnable 0.90 kg payload-drop comparison demo
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/karimAsy/async-pinn-koopman-mpc.git
cd async-pinn-koopman-mpc
pip install -r requirements.txt
python scripts/run_payload_drop_demo.py
```

This runs a self-contained closed-loop quadrotor payload-drop benchmark (`2.50 kg -> 1.60 kg` at `t = 7.5 s`), prints per-step OSQP solve latencies and RMSE metrics, and exports a comparison figure to `assets/payload_drop_demo.png`.

---

## 🤝 Hardware & Research Collaboration

We are actively looking to collaborate with aerial robotics laboratories and UAV R&D teams (PX4, Crazyflie, STM32, Vicon/OptiTrack flight arenas) on:
1. **Hardware-in-the-Loop (HIL) & Physical Flight Deployment** of the 2.62 KB OSQP-MPC + asynchronous PINN pipeline.
2. **Full 3D Inertia-Tensor Adaptation** (Section 4.12, Eq. 10) for aerial manipulation with eccentric payloads.

Feel free to open an issue or reach out directly at **Karim.asy@sh-eng.menofia.edu.eg**.

---

## 📚 Citation

If you find this work useful in your research, please cite:

```bibtex
@article{asy2026asynchronous,
  title     = {Asynchronous physics-aware adaptation for ultra-fast Koopman MPC on agile quadrotors},
  author    = {Asy, K. M. and El-Hussieny, Haitham},
  journal   = {ISA Transactions},
  year      = {2026},
  month     = {nov},
  publisher = {Elsevier},
  doi       = {10.1016/j.isatra.2026.11.023},
  url       = {https://www.sciencedirect.com/science/article/pii/S001905782600594X}
}
```
