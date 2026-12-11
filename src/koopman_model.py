"""
Inference-only Deep Koopman Autoencoder & Safe Portable Weight Loader.
Matches the trained AscTec Pelican 12-state, 4-input, 12-latent architecture
reported in ISA Transactions (2026).
"""

import os
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS_PATH = os.path.join(REPO_ROOT, "models", "koopman_weights.pt")
DEFAULT_MATRICES_PATH = os.path.join(REPO_ROOT, "models", "deep_koopman_model.npz")


class FrozenKoopman(nn.Module):
    def __init__(self, state_dim=12, control_dim=4, latent_dim=12, hidden_width=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, state_dim),
        )
        self.A_matrix = nn.Linear(latent_dim, latent_dim, bias=False)
        self.B_matrix = nn.Linear(control_dim, latent_dim, bias=False)

        # Registered normalization buffers (populated on load)
        self.register_buffer("mean_x", torch.zeros(1, state_dim))
        self.register_buffer("std_x", torch.ones(1, state_dim))
        self.register_buffer("u_mean", torch.zeros(1, control_dim))
        self.register_buffer("u_std", torch.ones(1, control_dim))

    def normalize_state(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean_x) / self.std_x

    def denormalize_state(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.std_x + self.mean_x

    def normalize_control(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.u_mean) / self.u_std

    def forward(self, x: torch.Tensor, u: torch.Tensor):
        z_curr = self.encoder(x)
        x_recon = self.decoder(z_curr)
        z_next_pred = self.A_matrix(z_curr) + self.B_matrix(u)
        x_next_pred = self.decoder(z_next_pred)
        return z_curr, z_next_pred, x_next_pred, x_recon

    @torch.no_grad()
    def rollout(self, x0_raw: np.ndarray, u_seq_raw: np.ndarray, mass_scale: float = 1.0) -> np.ndarray:
        """
        Multi-step open-loop rollout in physical units with optional B-matrix mass scaling.
        Args:
            x0_raw: Initial state shape (12,) or (1, 12)
            u_seq_raw: Control sequence shape (H, 4)
            mass_scale: m_0 / (m_0 + delta_m) applied to B-matrix (Eq. 7)
        Returns:
            Predicted state trajectory shape (H, 12) in original physical units.
        """
        device = next(self.parameters()).device
        x0 = torch.as_tensor(x0_raw, dtype=torch.float64, device=device).reshape(1, -1)
        u_seq = torch.as_tensor(u_seq_raw, dtype=torch.float64, device=device)

        z = self.encoder(self.normalize_state(x0))
        u_norm = self.normalize_control(u_seq)

        preds = []
        for k in range(u_norm.shape[0]):
            z = self.A_matrix(z) + mass_scale * self.B_matrix(u_norm[k : k + 1])
            x_pred = self.denormalize_state(self.decoder(z))
            preds.append(x_pred.cpu().numpy().squeeze(0))
        return np.asarray(preds, dtype=np.float64)


def load_koopman_model(weights_path: str = DEFAULT_WEIGHTS_PATH, device: str = "cpu") -> FrozenKoopman:
    """Safely loads the portable state_dict checkpoint (`weights_only=True`)."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pre-trained Koopman weights not found at: {weights_path}")

    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {"state_dim": 12, "control_dim": 4, "latent_dim": 12, "hidden_width": 64})
    model = FrozenKoopman(**cfg).double().to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.mean_x.copy_(ckpt["mean_x"].double().to(device))
    model.std_x.copy_(ckpt["std_x"].double().to(device))
    model.u_mean.copy_(ckpt["u_mean"].double().to(device))
    model.u_std.copy_(ckpt["u_std"].double().to(device))
    model.eval()
    return model


def load_koopman_matrices(npz_path: str = DEFAULT_MATRICES_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads the 336-parameter float64 (A, B, C) matrices (2.62 KB SRAM footprint)."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Koopman matrices not found at: {npz_path}")
    data = np.load(npz_path)
    return data["A_matrix"], data["B_matrix"], data["C_matrix"]
