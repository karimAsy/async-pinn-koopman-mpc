"""
Asynchronous Single-Parameter Physics-Informed Neural Network (PINN)
for Online Quadrotor Mass Estimation (Section 3.4, Eq. 1 & Eq. 6).

Physics residual:
    L_PINN = mean( ((m_0 + delta_m) * (a_z + g) - T * cos(phi) * cos(theta))^2 )
"""

import numpy as np
import torch
import torch.nn as nn


class AsynchronousPINNMassEstimator(nn.Module):
    def __init__(
        self,
        m_nominal: float = 1.60,
        initial_delta_m: float = 0.0,
        lr: float = 0.08,
        g: float = 9.81,
        min_mass: float = 0.5,
        max_mass: float = 6.0,
    ):
        super().__init__()
        self.m_nominal = float(m_nominal)
        self.g = float(g)
        self.min_mass = float(min_mass)
        self.max_mass = float(max_mass)

        # Single learnable physical parameter: scalar mass offset (delta_m)
        self.delta_m = nn.Parameter(
            torch.tensor([float(initial_delta_m)], dtype=torch.float32)
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    @property
    def estimated_mass(self) -> float:
        return float(
            np.clip(
                self.m_nominal + self.delta_m.detach().item(),
                self.min_mass,
                self.max_mass,
            )
        )

    @property
    def mass_scaling_factor(self) -> float:
        """Returns m_0 / (m_0 + delta_m) used to scale Koopman B-matrix (Eq. 7)."""
        return self.m_nominal / self.estimated_mass

    def update_online(
        self,
        a_z: float,
        thrust: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        grad_steps: int = 8,
    ) -> tuple[float, float]:
        """
        Performs asynchronous online gradient updates on the Newton-Euler
        vertical force residual (Eq. 6).

        Returns:
            (estimated_mass_kg, final_physics_loss)
        """
        a_z_t = torch.tensor(float(a_z), dtype=torch.float32)
        t_proj = torch.tensor(
            float(thrust * np.cos(roll) * np.cos(pitch)), dtype=torch.float32
        )

        loss_val = 0.0
        for _ in range(grad_steps):
            self.optimizer.zero_grad()
            m_est = self.m_nominal + self.delta_m
            residual = m_est * (a_z_t + self.g) - t_proj
            loss = residual.pow(2).mean()
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                self.delta_m.clamp_(
                    self.min_mass - self.m_nominal,
                    self.max_mass - self.m_nominal,
                )
            loss_val = float(loss.detach().item())

        return self.estimated_mass, loss_val
