"""Shared physical constants, observation construction, and reward shaping.

Both ``MuJoCoPendulumEnv`` and ``RealPendulumEnv`` use these helpers so the
observation vector, angle convention, limits, and reward function stay
identical between simulation and physical hardware.

Angle convention:
    - ``bar_angle = 0.0`` rad: pendulum hanging straight down (``cos = +1``)
    - ``bar_angle = +-pi`` rad: pendulum balanced upright (``cos = -1``)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PendulumParams:
    """Physical and actuator parameters shared across sim and real hardware."""

    steps_per_rev: int = 3200
    max_speed_steps_per_sec: float = 4000.0
    max_accel_steps_per_sec2: float = 40000.0
    motor_angle_limit_deg: float = 150.0
    omega_max: float = 10.0

    @property
    def radians_per_step(self) -> float:
        return (2.0 * np.pi) / float(self.steps_per_rev)

    @property
    def max_motor_speed(self) -> float:
        """Maximum rotary-arm angular speed in rad/s (~7.854 rad/s)."""
        return float(self.max_speed_steps_per_sec) * self.radians_per_step

    @property
    def max_motor_accel(self) -> float:
        """Maximum rotary-arm angular acceleration in rad/s^2 (~78.54 rad/s^2)."""
        return float(self.max_accel_steps_per_sec2) * self.radians_per_step

    @property
    def motor_angle_limit_rad(self) -> float:
        return float(np.deg2rad(self.motor_angle_limit_deg))


def normalize_angle(angle: float) -> float:
    """Wrap an angle in radians to ``(-pi, pi]``."""
    wrapped = (float(angle) + np.pi) % (2.0 * np.pi) - np.pi
    if wrapped <= -np.pi:
        wrapped += 2.0 * np.pi
    return float(wrapped)


def wrap_angle_diff(diff: float) -> float:
    """Wrap an angular difference in radians to ``(-pi, pi]``."""
    return normalize_angle(diff)


def build_observation(
    bar_angle: float,
    bar_angular_velocity: float,
    motor_angle_rad: float,
    motor_angular_velocity_rad: float,
    params: PendulumParams,
) -> np.ndarray:
    """Build the normalized 5-D float32 observation vector in ``[-1, 1]``."""
    return np.array(
        [
            np.sin(bar_angle),
            np.cos(bar_angle),
            np.clip(bar_angular_velocity / params.omega_max, -1.0, 1.0),
            np.clip(motor_angle_rad / params.motor_angle_limit_rad, -1.0, 1.0),
            np.clip(motor_angular_velocity_rad / params.max_motor_speed, -1.0, 1.0),
        ],
        dtype=np.float32,
    )


def compute_reward(
    state: np.ndarray,
    action_normalized: float = 0.0,
    out_of_range: bool = False,
) -> float:
    """Compute swing-up + upright balance reward.

    ``state`` is ``[sin(theta), cos(theta), theta_dot_norm, motor_angle_norm, motor_vel_norm]``.
    """
    _sin_theta, cos_theta, theta_dot, motor_angle, motor_velocity = state

    # theta=0 is hanging down (cos=+1), theta=+-pi is upright (cos=-1).
    upright_reward = 0.5 * (1.0 - float(cos_theta))
    velocity_penalty = 0.01 * float(theta_dot) ** 2
    motor_angle_penalty = 0.02 * float(motor_angle) ** 2
    motor_velocity_penalty = 0.002 * float(motor_velocity) ** 2
    action_penalty = 0.001 * float(action_normalized) ** 2

    reward = upright_reward - velocity_penalty - motor_angle_penalty - motor_velocity_penalty - action_penalty

    if upright_reward > 0.97 and abs(float(theta_dot)) < 0.2:
        reward += 0.25

    if out_of_range:
        reward -= 2.0

    return float(reward)
