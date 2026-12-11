"""
Structured Sparse OSQP-MPC with Asynchronous B-Matrix Scaling (Section 3.5, Eq. 7).
Uses persistent OSQP warm-starting (`solver.update`) without re-factorizing from scratch.
"""

import time
import numpy as np
import scipy.sparse as sp
import osqp


class AdaptiveKoopmanOSQPMPC:
    def __init__(
        self,
        A: np.ndarray,
        B_nominal: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        u_min: np.ndarray,
        u_max: np.ndarray,
        horizon: int = 10,
    ):
        self.A = np.asarray(A, dtype=np.float64)
        self.B_nominal = np.asarray(B_nominal, dtype=np.float64)
        self.B_current = self.B_nominal.copy()
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.u_min = np.asarray(u_min, dtype=np.float64)
        self.u_max = np.asarray(u_max, dtype=np.float64)
        self.N = int(horizon)

        self.nx = self.A.shape[0]
        self.nu = self.B_nominal.shape[1]
        self._build_qp()

    def _assemble_constraint_matrix(self, B_mat: np.ndarray) -> sp.csc_matrix:
        nx, nu, N = self.nx, self.nu, self.N
        Ax = sp.kron(sp.eye(N + 1, format="csc"), -sp.eye(nx, format="csc")) + sp.kron(
            sp.eye(N + 1, k=-1, format="csc"), sp.csc_matrix(self.A)
        )
        Bu = sp.kron(
            sp.vstack([sp.csc_matrix((1, N)), sp.eye(N, format="csc")]),
            sp.csc_matrix(B_mat),
        )
        A_eq = sp.hstack([Ax, Bu], format="csc")
        A_ineq = sp.hstack(
            [sp.csc_matrix((N * nu, (N + 1) * nx)), sp.eye(N * nu, format="csc")],
            format="csc",
        )
        return sp.vstack([A_eq, A_ineq], format="csc")

    def _build_qp(self):
        nx, nu, N = self.nx, self.nu, self.N
        P_z = sp.block_diag([sp.csc_matrix(self.Q)] * (N + 1), format="csc")
        P_u = sp.block_diag([sp.csc_matrix(self.R)] * N, format="csc")
        self.P = sp.block_diag([P_z, P_u], format="csc")
        self.q = np.zeros((N + 1) * nx + N * nu)

        self.A_qp = self._assemble_constraint_matrix(self.B_current)
        self.l = np.hstack([np.zeros((N + 1) * nx), np.tile(self.u_min, N)])
        self.u = np.hstack([np.zeros((N + 1) * nx), np.tile(self.u_max, N)])

        self.solver = osqp.OSQP()
        self.solver.setup(
            P=self.P,
            q=self.q,
            A=self.A_qp,
            l=self.l,
            u=self.u,
            warm_start=True,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            polish=False,
        )

    def update_b_matrix(self, scale_factor: float):
        """Asynchronously updates B_adapt = B_nominal * scale_factor (Eq. 7)."""
        self.B_current = self.B_nominal * float(scale_factor)
        A_new = self._assemble_constraint_matrix(self.B_current)
        self.solver.update(Ax=A_new.data)

    def solve(self, z_current: np.ndarray, z_ref: np.ndarray) -> tuple[np.ndarray, float]:
        nx, nu, N = self.nx, self.nu, self.N
        self.l[:nx] = -z_current
        self.u[:nx] = -z_current
        if z_ref.ndim == 2:
            self.q[: (N + 1) * nx] = -(z_ref @ self.Q).ravel()
        else:
            self.q[: (N + 1) * nx] = np.tile(-self.Q @ z_ref, N + 1)

        self.solver.update(q=self.q, l=self.l, u=self.u)
        t0 = time.perf_counter()
        res = self.solver.solve()
        solve_ms = (time.perf_counter() - t0) * 1e3

        if res.x is None or res.x[0] is None:
            return np.zeros(nu), solve_ms
        return res.x[(N + 1) * nx : (N + 1) * nx + nu], solve_ms
