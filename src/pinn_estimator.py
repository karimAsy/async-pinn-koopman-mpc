"""
Asynchronous Single-Parameter Physics-Informed Neural Network (PINN)
for Real-Time Online Quadrotor Mass Estimation (Section 3.4, Eq. 1 & Eq. 6).
"""

import time
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)


class OnlinePhysicsPINN(nn.Module):
    """
    Single-parameter online PINN minimizing the vertical Newton-Euler force residual:
        L_PINN = mean( ((m_0 + delta_m) * (a_z + g) - T * cos(phi) * cos(theta))^2 )
    """

    def __init__(
        self,
        base_mass: float = 1.60,
        initial_delta_m: float = 0.0,
        lr: float = 0.25,
        g: float = 9.81,
        min_mass: float = 0.5,
        max_mass: float = 6.0,
    ):
        super().__init__()
        self.m_nominal = float(base_mass)
        self.register_buffer("m_0", torch.tensor(float(base_mass), dtype=torch.float64))
        self.register_buffer("g", torch.tensor(float(g), dtype=torch.float64))
        self.min_mass = float(min_mass)
        self.max_mass = float(max_mass)

        self.delta_m = nn.Parameter(torch.tensor(float(initial_delta_m), dtype=torch.float64))
        self.optimizer = torch.optim.Adam([self.delta_m], lr=lr)

    @property
    def estimated_mass(self) -> float:
        return float(np.clip((self.m_0 + self.delta_m).detach().item(), self.min_mass, self.max_mass))

    @property
    def mass_scaling_factor(self) -> float:
        """Returns m_0 / (m_0 + delta_m) for online Koopman B-matrix scaling (Eq. 7)."""
        return self.m_nominal / self.estimated_mass

    def forward(self, z_accel: torch.Tensor, thrust_proj: torch.Tensor) -> torch.Tensor:
        m_total = self.m_0 + self.delta_m
        residual = m_total * (z_accel + self.g) - thrust_proj
        return torch.mean(residual ** 2)

    def update_online(
        self,
        a_z: float,
        thrust: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        grad_steps: int = 8,
    ) -> tuple[float, float]:
        t_z = torch.tensor([float(a_z)], dtype=torch.float64)
        t_th = torch.tensor([float(thrust * np.cos(roll) * np.cos(pitch))], dtype=torch.float64)

        loss_val = 0.0
        for _ in range(grad_steps):
            self.optimizer.zero_grad()
            loss = self.forward(t_z, t_th)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                self.delta_m.clamp_(self.min_mass - self.m_nominal, self.max_mass - self.m_nominal)
            loss_val = float(loss.detach().item())

        return self.estimated_mass, loss_val


class PhysicsInformedMassEstimator:
    """Batch PINN estimator for IMU sensor noise robustness validation."""

    def __init__(self, nominal_mass: float, gravity: float = 9.81, max_thrust: float = 32.0, lr: float = 0.01):
        self.g = float(gravity)
        self.max_thrust = float(max_thrust)
        self.m_base = float(nominal_mass)
        self.delta_m = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
        self.optimizer = torch.optim.Adam([self.delta_m], lr=lr)

    def identify_mass(self, u_cmds: torch.Tensor, a_z_measured: torch.Tensor, steps: int = 400):
        t0 = time.perf_counter()
        loss_val = 0.0
        for _ in range(steps):
            self.optimizer.zero_grad()
            thrust_n = u_cmds * self.max_thrust
            a_z_pred = (thrust_n / (self.m_base + self.delta_m)) - self.g
            loss = torch.mean((a_z_pred - a_z_measured) ** 2)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                self.delta_m.clamp_(min=0.0, max=2.0)
            loss_val = float(loss.item())
        return float(self.delta_m.item()), loss_val, (time.perf_counter() - t0) * 1000.0, steps
