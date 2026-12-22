"""Discrete-time PID controller with timestep scaling and optional clamping."""

from __future__ import annotations

import numpy as np


class PIDController:
    """PID controller supporting explicit ``dt``, anti-windup, and output limits."""

    def __init__(
        self,
        Kp: float,
        Ki: float,
        Kd: float,
        dt: float = 1.0,
        output_limits: tuple[float, float] | None = None,
        integral_limits: tuple[float, float] | None = None,
    ) -> None:
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.dt = float(dt)
        self.output_limits = output_limits
        self.integral_limits = integral_limits
        self.prev_error = 0.0
        self.integral = 0.0

    def compute(self, error: float, dt: float | None = None) -> float:
        """Compute PID control signal for ``error`` over timestep ``dt``."""
        step_dt = self.dt if dt is None else float(dt)
        error = float(error)

        self.integral += error * step_dt
        if self.integral_limits is not None:
            low, high = self.integral_limits
            self.integral = float(np.clip(self.integral, low, high))

        derivative = (error - self.prev_error) / step_dt if step_dt > 0.0 else 0.0
        control_input = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        self.prev_error = error

        if self.output_limits is not None:
            low, high = self.output_limits
            control_input = float(np.clip(control_input, low, high))

        return float(control_input)

    def reset(self) -> None:
        self.prev_error = 0.0
        self.integral = 0.0
