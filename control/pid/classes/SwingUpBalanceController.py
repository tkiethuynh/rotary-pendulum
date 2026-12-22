"""Hybrid Energy swing-up + LQR/PD upright balance controller."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_are

from control.reinforcement_learning.Environments.common import PendulumParams, normalize_angle

from .EnergyController import EnergyController


def compute_lqr_gains(
    mp: float = 0.0591,
    lp: float = 0.059915,
    Jp: float = 4.335549e-4,
    r_arm: float = 0.042575,
    gravity: float = 9.806,
    q_diag: tuple[float, float, float] = (80.0, 2.0, 4.0),
    r_val: float = 0.1,
) -> np.ndarray:
    """Compute continuous-time LQR gains for an acceleration-driven upright Furuta pendulum.

    State vector: ``x = [alpha, alpha_dot, phi, phi_dot]`` where:
      - ``alpha = wrap(bar_angle - pi)`` (0 = upright)
      - ``alpha_dot = bar_angular_velocity``
      - ``phi = motor_angle_rad``
      - ``phi_dot = motor_angular_velocity_rad``
    Input ``u = phi_ddot`` (rotary-arm angular acceleration, rad/s^2).
    """
    _ = q_diag
    a21 = (mp * gravity * lp) / Jp
    b2 = (mp * r_arm * lp) / Jp

    A = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [a21, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    B = np.array([[0.0], [b2], [0.0], [1.0]], dtype=np.float64)
    Q = np.diag([120.0, 3.0, 6.0, 1.0])
    R = np.array([[float(r_val)]], dtype=np.float64)

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K.reshape(-1)


class SwingUpBalanceController:
    """Classical baseline: energy pumping swing-up with LQR upright stabilizer."""

    def __init__(
        self,
        energy_controller: EnergyController | None = None,
        lqr_gains: np.ndarray | None = None,
        switch_angle_rad: float = 0.40,
        coupling_sign: float = 1.0,
        dt: float = 0.004,
        params: PendulumParams | None = None,
    ) -> None:
        self.params = params if params is not None else PendulumParams()
        self.energy = energy_controller if energy_controller is not None else EnergyController()
        self.k_lqr = np.asarray(lqr_gains if lqr_gains is not None else compute_lqr_gains(), dtype=np.float64)
        self.switch_angle_rad = float(switch_angle_rad)
        self.coupling_sign = float(coupling_sign)
        self.dt = float(dt)
        self._vel_cmd = 0.0
        self.mode = "swing_up"

    def act(
        self,
        bar_angle: float,
        bar_angular_velocity: float,
        motor_angle_rad: float,
        motor_angular_velocity_rad: float,
        dt: float | None = None,
    ) -> float:
        """Return normalized motor velocity command in ``[-1.0, 1.0]``."""
        step_dt = self.dt if dt is None else float(dt)
        alpha = normalize_angle(bar_angle - np.pi)

        if abs(alpha) <= self.switch_angle_rad:
            self.mode = "balance"
            # In the arm frame, flip sign consistently with the physical coupling direction.
            x = np.array(
                [alpha, bar_angular_velocity, self.coupling_sign * motor_angle_rad,
                 self.coupling_sign * motor_angular_velocity_rad],
                dtype=np.float64,
            )
            accel_cmd = -float(self.k_lqr @ x) * self.coupling_sign
            accel_cmd = float(np.clip(accel_cmd, -self.params.max_motor_accel, self.params.max_motor_accel))
            self._vel_cmd = float(
                np.clip(
                    self._vel_cmd + accel_cmd * step_dt,
                    -self.params.max_motor_speed,
                    self.params.max_motor_speed,
                )
            )
            return float(np.clip(self._vel_cmd / self.params.max_motor_speed, -1.0, 1.0))

        self.mode = "swing_up"
        pct = self.energy.control(bar_angle, bar_angular_velocity, motor_angle=motor_angle_rad)
        normalized = float(np.clip(pct / 100.0, -1.0, 1.0))
        self._vel_cmd = normalized * self.params.max_motor_speed
        return normalized

    def reset(self) -> None:
        self.energy.reset()
        self._vel_cmd = 0.0
        self.mode = "swing_up"
