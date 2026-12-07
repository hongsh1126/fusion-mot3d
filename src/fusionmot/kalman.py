"""Constant-velocity Kalman filter over 3D boxes.

State (10): [x, y, z, yaw, l, w, h, vx, vy, vz]
Measurement (7): [x, y, z, yaw, l, w, h]
"""

from __future__ import annotations

import numpy as np

from .geometry import wrap_angle

DIM_X, DIM_Z = 10, 7


class BoxKalmanFilter:
    def __init__(self, z: np.ndarray, R: np.ndarray, q_pos: float = 0.5, q_vel: float = 1.0,
                 init_vel_var: float = 25.0):
        self.x = np.zeros(DIM_X)
        self.x[:7] = z[:7]
        self.P = np.zeros((DIM_X, DIM_X))
        self.P[:7, :7] = R
        self.P[7:, 7:] = np.eye(3) * init_vel_var
        self.H = np.zeros((DIM_Z, DIM_X))
        self.H[:, :7] = np.eye(7)
        self.q_pos, self.q_vel = q_pos, q_vel

    def predict(self, dt: float) -> None:
        F = np.eye(DIM_X)
        F[0, 7] = F[1, 8] = F[2, 9] = dt
        # Piecewise white-acceleration noise on position/velocity, small drift on the rest.
        Q = np.zeros((DIM_X, DIM_X))
        for p, v in ((0, 7), (1, 8), (2, 9)):
            Q[p, p] = 0.25 * dt ** 4 * self.q_vel
            Q[p, v] = Q[v, p] = 0.5 * dt ** 3 * self.q_vel
            Q[v, v] = dt ** 2 * self.q_vel
        Q[3, 3] = 0.05 * dt
        Q[4:7, 4:7] = np.eye(3) * 1e-3 * dt
        Q[:3, :3] += np.eye(3) * self.q_pos * 1e-2 * dt
        self.x = F @ self.x
        self.x[3] = wrap_angle(self.x[3])
        self.P = F @ self.P @ F.T + Q

    def _innovation(self, z: np.ndarray) -> np.ndarray:
        y = z[:7] - self.H @ self.x
        # A detector often confuses front and back: flip the measured heading if that is closer.
        dyaw = wrap_angle(y[3])
        if abs(dyaw) > np.pi / 2:
            dyaw = wrap_angle(dyaw + np.pi)
        y[3] = dyaw
        return y

    def innovation_cov(self, R: np.ndarray) -> np.ndarray:
        return self.H @ self.P @ self.H.T + R

    def mahalanobis_xy(self, z: np.ndarray, R: np.ndarray) -> float:
        """Squared Mahalanobis distance on the bird's-eye-view position only (2 dof)."""
        y = self._innovation(z)[:2]
        S = self.innovation_cov(R)[:2, :2]
        return float(y @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray, R: np.ndarray) -> None:
        y = self._innovation(z)
        S = self.innovation_cov(R)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[3] = wrap_angle(self.x[3])
        I_KH = np.eye(DIM_X) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form, keeps P symmetric PSD

    @property
    def box(self) -> np.ndarray:
        return self.x[:7].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[7:10].copy()
