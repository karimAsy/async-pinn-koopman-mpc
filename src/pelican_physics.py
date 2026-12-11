"""
6-DOF AscTec Pelican Physics Engine (RK4) and Differentiable PyTorch
Newton-Euler Vertical Force Residual Module (Eq. 1 & Eq. 6).
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_CSV = os.path.join(REPO_ROOT, "models", "pelican_physics_config.csv")


class PelicanPhysicsEngine:
    """6-DOF RK4 Physics Engine synchronized with `models/pelican_physics_config.csv`."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_CSV):
        self.config_path = config_path
        self.params = {
            "g": 9.81,
            "m_nominal": 1.60,
            "max_thrust": 32.0,
            "max_motor_cmd": 218.0,
            "Ixx": 4.856e-3,
            "Iyy": 4.856e-3,
            "Izz": 8.801e-3,
            "Ir": 3.357e-5,
            "l": 0.225,
            "k": 2.98e-6,
            "b": 0.114e-6,
            "k_tau": 0.01,
            "k_t": 0.05,
            "Ax": 0.3,
            "Ay": 0.3,
            "Az": 0.25,
            "Ar": 0.2,
        }

        if os.path.exists(self.config_path):
            df_config = pd.read_csv(self.config_path)
            csv_dict = dict(zip(df_config["Parameter"], df_config["Value"]))
            self.params.update(csv_dict)

        for key, value in self.params.items():
            setattr(self, key, float(value))

        if not hasattr(self, "m"):
            self.m = self.m_nominal
        self.dt = 0.01

    def motor_commands_to_forces_torques(self, u_input):
        u_array = np.array(u_input, dtype=np.float64).flatten()
        sum_u = np.sum(u_array)

        if hasattr(self, "thrust_a") and hasattr(self, "thrust_b"):
            t_total = max(0.0, self.thrust_a * sum_u + self.thrust_b)
        else:
            motor_cmds = u_array * self.max_motor_cmd if np.max(u_array) <= 1.0 else u_array
            thrust_ratio = (motor_cmds / self.max_motor_cmd) ** 2
            max_per_motor = self.max_thrust / 4.0
            t_total = float(np.sum(np.clip(thrust_ratio * max_per_motor, 0.0, max_per_motor)))

        return t_total, np.array([0.0, 0.0, 0.0]), np.zeros(4)

    def derivatives(self, state, motor_cmds):
        # state = [phi, theta, psi, p, q, r, x, y, z, vx, vy, vz]
        phi, theta, psi, p, q, r, x, y, z, vx, vy, vz = state
        T, tau, _ = self.motor_commands_to_forces_torques(motor_cmds)

        k_tau = getattr(self, "k_tau", 0.01)
        k_t = getattr(self, "k_t", 0.05)

        W = np.array([
            [1.0, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
            [0.0, np.cos(phi), -np.sin(phi)],
            [0.0, np.sin(phi) / np.cos(theta), np.cos(phi) / np.cos(theta)],
        ])
        euler_dot = W @ np.array([p, q, r])

        Ixx, Iyy, Izz = self.Ixx, self.Iyy, self.Izz
        p_dot = ((Iyy - Izz) / Ixx) * q * r - (k_tau / Ixx) * p + (1.0 / Ixx) * tau[0]
        q_dot = ((Izz - Ixx) / Iyy) * p * r - (k_tau / Iyy) * q + (1.0 / Iyy) * tau[1]
        r_dot = ((Ixx - Iyy) / Izz) * p * q - (k_tau / Izz) * r + (1.0 / Izz) * tau[2]

        sin1, cos1 = np.sin(phi), np.cos(phi)
        sin2, cos2 = np.sin(theta), np.cos(theta)
        sin3, cos3 = np.sin(psi), np.cos(psi)

        vx_dot = (-k_t * vx / self.m) + (1.0 / self.m) * (cos1 * sin2 * cos3 + sin1 * sin3) * T
        vy_dot = (-k_t * vy / self.m) + (1.0 / self.m) * (cos1 * sin2 * sin3 - sin1 * cos3) * T
        vz_dot = (-k_t * vz / self.m) + (1.0 / self.m) * (cos1 * cos2) * T - self.g

        return np.array([
            euler_dot[0], euler_dot[1], euler_dot[2],
            p_dot, q_dot, r_dot,
            vx, vy, vz,
            vx_dot, vy_dot, vz_dot,
        ])

    def step(self, state, action, dt=None):
        dt = self.dt if dt is None else dt
        k1 = self.derivatives(state, action)
        k2 = self.derivatives(state + 0.5 * dt * k1, action)
        k3 = self.derivatives(state + 0.5 * dt * k2, action)
        k4 = self.derivatives(state + dt * k3, action)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class FlyingScalePhysics(nn.Module):
    """Differentiable Newton-Euler vertical force residual for PINN mass estimation."""

    def __init__(self, physics_engine=None):
        super().__init__()
        self.engine = PelicanPhysicsEngine() if physics_engine is None else physics_engine
        self.register_buffer("m_0", torch.tensor(self.engine.m_nominal, dtype=torch.float64))
        self.register_buffer("g", torch.tensor(self.engine.g, dtype=torch.float64))
        self.register_buffer("max_thrust", torch.tensor(self.engine.max_thrust, dtype=torch.float64))
        self.register_buffer("max_motor_cmd", torch.tensor(self.engine.max_motor_cmd, dtype=torch.float64))
        self.delta_m = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def map_thrust(self, motor_cmds: torch.Tensor) -> torch.Tensor:
        sum_u = torch.sum(motor_cmds, dim=1)
        if hasattr(self.engine, "thrust_a") and hasattr(self.engine, "thrust_b"):
            thrust = self.engine.thrust_a * sum_u + self.engine.thrust_b
            return torch.clamp(thrust, min=0.0)
        return (sum_u / (4.0 * self.max_motor_cmd)) * self.max_thrust

    def forward(self, z_accel, roll, pitch, motor_cmds):
        m_total = self.m_0 + self.delta_m
        t_total = self.map_thrust(motor_cmds)
        force_z = torch.cos(roll) * torch.cos(pitch) * t_total
        residual = m_total * (z_accel + self.g) - force_z
        return torch.mean(residual ** 2)
