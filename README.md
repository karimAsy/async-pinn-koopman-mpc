# Asynchronous Physics-Aware Adaptation for Ultra-Fast Koopman MPC on Agile Quadrotors

[![Journal](https://img.shields.io/badge/ISA%20Transactions-Elsevier%20(Q1)-0B5394.svg)](https://www.sciencedirect.com/science/article/pii/S001905782600594X)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.isatra.2026.11.023-blue.svg)](https://doi.org/10.1016/j.isatra.2026.11.023)
[![YouTube 4K Demo](https://img.shields.io/badge/YouTube-4K%20Benchmark%20Video-FF0000.svg?logo=youtube&logoColor=white)](https://youtu.be/Pqpmd5YXKkU)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official pre-trained model weights (`models/koopman_weights.pt`), **2.62 KB** Koopman matrices (`models/deep_koopman_model.npz`), and verification benchmarks accompanying our peer-reviewed paper in **ISA Transactions (Elsevier, Nov. 2026)**:

> **Asynchronous physics-aware adaptation for ultra-fast Koopman MPC on agile quadrotors**  
> **K. M. Asy**<sup>a,*</sup>, **Haitham El-Hussieny**<sup>b</sup>  
> <sup>a</sup> *Faculty of Engineering, Menoufia University, Egypt*  
> <sup>b</sup> *Department of Mechatronics and Robotics Engineering, E-JUST, Egypt*  
> 📄 [ScienceDirect Paper](https://www.sciencedirect.com/science/article/pii/S001905782600594X) · 🎥 [4K UHD Benchmark Video](https://youtu.be/Pqpmd5YXKkU)

---

## 🎥 4K UHD Visual Benchmark

[![Watch the 4K Benchmark on YouTube](https://img.youtube.com/vi/Pqpmd5YXKkU/maxresdefault.jpg)](https://youtu.be/Pqpmd5YXKkU)

---

## 🚁 Validated Drone Platform & Testbed Specifications

To ensure complete experimental transparency, all pre-trained models and benchmarks in this repository correspond to the exact platform and validation pipeline below:

| Component | Specification |
| :--- | :--- |
| **Checked Quadrotor Airframe** | **AscTec Pelican** quadrotor (12-state `[phi, theta, psi, p, q, r, x, y, z, vx, vy, vz]`, 4 motor inputs `u_1..u_4`, arm length `l = 0.225 m`, `max_thrust = 32.0 N`) |
| **Real-Flight Identification Dataset** | **54 real flights** sampled at **100 Hz** (`dt = 0.01 s`) from the public WAVELab AscTec Pelican dataset ([wavelab/pelican_dataset](https://github.com/wavelab/pelican_dataset)) |
| **Nominal & Calibrated Mass** | Factory empty mass `m_0 = 1.60 kg`; calibrated flight mass `m_cal = 1.7538 kg`; payload-drop tests from `2.50 kg -> 1.60 kg` (`-0.90 kg` at `t = 7.5 s`) |
| **Closed-Loop & Reality-Gap Testbed** | Custom 6-DOF RK4 dynamics simulator (`src/pelican_physics.py`) + live PyTorch PINN & OSQP-MPC suite with `0.05 s` first-order motor lag, aerodynamic drag, MPU6050-scale IMU noise (`0.0x–2.5x`, base `0.4 m/s^2`), and wind turbulence (`3–10 m/s`) |
| **Embedded Compute Target Profiled** | **CPU-only** OSQP execution (zero GPU required); **336 float64 parameters** (`A: 12x12`, `B: 12x4`, `C: 12x12`) = **2.62 KB SRAM** (**1.03%** of an **STM32F4** 256 KB SRAM) |
| **Hardware Flight Status** | Validated on real AscTec Pelican flight logs and high-fidelity closed-loop reality-gap simulation; physical flight-arena deployment (PX4 / Crazyflie / STM32) is our active collaboration target |

---

## 🧩 System Architecture

![Asynchronous PINN-Adaptive Koopman MPC Architecture](assets/architecture.png)

A single-parameter Physics-Informed Neural Network (PINN) runs asynchronously to minimize the Newton-Euler vertical force residual and estimate online mass shifts ($\Delta m$). It updates the Koopman control matrix online without pausing or re-factorizing the convex OSQP-MPC loop:
$$B_{\text{adapt}} = B \cdot \frac{m_0}{m_0 + \Delta m}$$

---

## 📊 Summary of Paper Benchmarks

| Metric | Baseline / SOTA | Proposed PINN-Adaptive Koopman MPC | Improvement |
| :--- | :--- | :--- | :--- |
| **OSQP Solve Time ($N=5$, CPU)** | 2.19 ms (DK-MPC) / 16.72 ms (NMPC) | **0.17 ms** | **12.9× faster** than DK-MPC |
| **Online Mass Convergence** | >3,000 ms (EKF, 95.91% acc.) | **80.0 ms (98.76% acc.)** | **>37× faster** convergence |
| **Unified Reality-Gap RMSE (10 m/s wind)** | 0.5706 m (Blind DK-MPC) | **0.0837 m** | **85.32% error reduction** |
| **Hover Payload Drop RMSE (-0.90 kg)** | 0.3984 m (Blind DK-MPC) | **0.0529 m** | **86.72% error reduction** |
| **Thrust Variance (Actuator Safety)** | 202.34 N² (SMC chattering) | **18.64 N²** (smooth) | **>10× lower** thrust variance |
| **Embedded Memory Footprint** | GPU / Jetson required | **2.62 KB SRAM** (336 params) | **1.03%** of STM32F4 SRAM |

---

## 🚀 Quick Start — Try the Pre-Trained Model & Benchmarks

```bash
git clone https://github.com/karimAsy/async-pinn-koopman-mpc.git
cd async-pinn-koopman-mpc
pip install -r requirements.txt

# 1. Verify the real 2.62 KB Koopman matrices & PyTorch checkpoint sync
python benchmarks/01_memory_and_hardware_profile.py

# 2. Test the pre-trained 12-state Deep Koopman neural network (`models/koopman_weights.pt`)
python benchmarks/02_pelican_multistep_eval.py

# 3. Run IMU noise robustness benchmark (0.0x to 2.5x noise)
python benchmarks/03_pinn_noise_robustness.py

# 4. Run live-coupled 3D Hover / Linear / Lemniscate payload-drop benchmark
python benchmarks/04_closed_loop_payload_drop.py

# 5. Run symbolic & numerical CoM / inertia-tensor derivation (Section 4.12)
python benchmarks/05_inertia_tensor_derivation.py
```

To run the full 54-flight real-data multi-step rollout table (Mohajerin Eq. 9), download the public AscTec Pelican dataset from [wavelab/pelican_dataset](https://github.com/wavelab/pelican_dataset) and pass `--data /path/to/Pelican_Flight_Data.npz` to `benchmarks/02_pelican_multistep_eval.py`.

### Load the Pre-Trained Model in Your Own Python Script

```python
from src.koopman_model import load_koopman_model, load_koopman_matrices

model = load_koopman_model()          # Loads models/koopman_weights.pt (12-state, 4-input)
A, B, C = load_koopman_matrices()     # Loads models/deep_koopman_model.npz (336 float64 params)
```

---

## 🤝 Code Availability & Hardware Collaboration

- **Included publicly here:** Pre-trained Deep Koopman inference weights (`models/koopman_weights.pt`), exact 2.62 KB float64 `(A, B, C)` matrices (`models/deep_koopman_model.npz`), calibrated AscTec Pelican config, inference loader, live asynchronous PINN estimator, sparse OSQP-MPC, and verification benchmarks.
- **Available for joint collaboration:** The custom-airframe training & thrust-calibration pipeline, residual sequence-correction extensions, and ongoing embedded C++/STM32/PX4 flight-arena deployment for 3D inertia-tensor adaptation.

If you lead an aerial robotics lab or UAV testbed (PX4, Crazyflie, STM32, Vicon/OptiTrack) and would like to collaborate on physical flight validation, open an issue or reach out at **Karim.asy@sh-eng.menofia.edu.eg**.

---

## 📚 Citation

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
