"""
Sparse OSQP Koopman-MPC with Asynchronous B-Matrix Scaling (Section 3.5, Eq. 7).

Solves:
    min  sum_{k=0}^{N-1} [ (z_k - z_ref)^T Q (z_k - z_ref) + u_k^T R u_k ]
    s.t. z_{k+1} = A z_k + B_adapt u_k
         u_min <= u_k <= u_max
where B_adapt = B_nominal * (m_0 / (m_0 + delta_m)).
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

    def _build_qp(self):
        nx, nu, N = self.nx, self.nu, self.N

        # Decision vector: [z_0, ..., z_N, u_0, ..., u_{N-1}]
        P_z = sp.block_diag([sp.csc_matrix(self.Q)] * (N + 1), format="csc")
        P_u = sp.block_diag([sp.csc_matrix(self.R)] * N, format="csc")
        self.P = sp.block_diag([P_z, P_u], format="csc")

        self.q = np.zeros((N + 1) * nx + N * nu)

        # Dynamics equality constraints: -z_{k+1} + A z_k + B u_k = 0
        Ax_mat = sp.kron(sp.eye(N + 1, format="csc"), -sp.eye(nx, format="csc")) + sp.kron(
            sp.eye(N + 1, k=-1, format="csc"), sp.csc_matrix(self.A)
        )
        Bu_mat = sp.kron(
            sp.vstack([sp.csc_matrix((1, N)), sp.eye(N, format="csc")]),
            sp.csc_matrix(self.B_current),
        )
        A_eq = sp.hstack([Ax_mat, Bu_mat], format="csc")

        # Input box constraints: u_min <= u_k <= u_max
        A_ineq = sp.hstack(
            [sp.csc_matrix((N * nu, (N + 1) * nx)), sp.eye(N * nu, format="csc")],
            format="csc",
        )

        self.A_qp = sp.vstack([A_eq, A_ineq], format="csc")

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
        nx, nu, N = self.nx, self.nu, self.N
        Ax_mat = sp.kron(sp.eye(N + 1, format="csc"), -sp.eye(nx, format="csc")) + sp.kron(
            sp.eye(N + 1, k=-1, format="csc"), sp.csc_matrix(self.A)
        )
        Bu_mat = sp.kron(
            sp.vstack([sp.csc_matrix((1, N)), sp.eye(N, format="csc")]),
            sp.csc_matrix(self.B_current),
        )
        A_eq = sp.hstack([Ax_mat, Bu_mat], format="csc")
        A_ineq = sp.hstack(
            [sp.csc_matrix((N * nu, (N + 1) * nx)), sp.eye(N * nu, format="csc")],
            format="csc",
        )
        A_new = sp.vstack([A_eq, A_ineq], format="csc")
        self.solver.update(Ax=A_new.data)

    def solve(self, z_current: np.ndarray, z_ref: np.ndarray) -> tuple[np.ndarray, float]:
        """Solves the convex QP and returns (optimal_u0, solve_time_ms)."""
        nx, nu, N = self.nx, self.nu, self.N

        self.l[:nx] = -z_current
        self.u[:nx] = -z_current

        q_z = np.tile(-self.Q @ z_ref, N + 1)
        self.q[: (N + 1) * nx] = q_z

        self.solver.update(q=self.q, l=self.l, u=self.u)

        t0 = time.perf_counter()
        res = self.solver.solve()
        solve_ms = (time.perf_counter() - t0) * 1e3

        if res.x is None or res.x[0] is None:
            return np.zeros(nu), solve_ms

        u_opt = res.x[(N + 1) * nx : (N + 1) * nx + nu]
        return u_opt, solve_ms
