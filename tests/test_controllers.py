"""Tests for EnergyController, PIDController, and SwingUpBalanceController."""

from __future__ import annotations

import numpy as np
import pytest

from control.pid.classes.EnergyController import EnergyController
from control.pid.classes.PIDController import PIDController
from control.pid.classes.SwingUpBalanceController import SwingUpBalanceController, compute_lqr_gains
from control.reinforcement_learning.Environments.common import normalize_angle
from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import MuJoCoPendulumEnv


def test_energy_controller_physics_and_bounds() -> None:
    ec = EnergyController()
    # Mass of 6 mm diameter (3 mm radius), 0.2 m steel rod
    expected_mass = 7850.0 * np.pi * (0.003**2) * 0.2
    assert ec.calculate_bar_mass(0.003, 0.2) == pytest.approx(expected_mass, rel=1e-6)
    # Pivot inertia of thin rod: (1/3) * m * L^2
    assert ec.calculate_polar_inertia(0.06, 0.2) == pytest.approx((1.0 / 3.0) * 0.06 * 0.04, rel=1e-6)

    # Energy convention: 0 at bottom (theta=0), 2*m*g*l_com at top (theta=pi)
    assert ec.total_energy(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert ec.total_energy(np.pi, 0.0) == pytest.approx(2.0 * ec.bar_mass * ec.gravity * ec.com_length, rel=1e-6)

    # Kick at rest at bottom
    assert ec.control(0.0, 0.0) != 0.0
    # Bounded output
    assert -100.0 <= ec.control(0.5, 4.0) <= 100.0
    ec.reset()
    assert ec.control_input == 0.0


def test_pid_controller_dt_and_limits() -> None:
    pid = PIDController(Kp=2.0, Ki=1.0, Kd=0.5, dt=0.1, output_limits=(-5.0, 5.0), integral_limits=(-2.0, 2.0))
    out1 = pid.compute(1.0)
    # P=2.0, I=0.1, D=5.0 -> 7.1 clamped to 5.0
    assert out1 == pytest.approx(5.0)
    pid.reset()
    assert pid.integral == 0.0
    assert pid.prev_error == 0.0

    # Explicit dt override
    assert pid.compute(1.0, dt=0.5) == pytest.approx(2.0 + 0.5 + 1.0)


def test_lqr_stabilizes_upright_in_mujoco() -> None:
    gains = compute_lqr_gains()
    assert gains.shape == (4,)

    env = MuJoCoPendulumEnv(render_mode=None, frame_skip=2, latency_steps=0, episode_seconds=3.0)
    ctrl = SwingUpBalanceController(lqr_gains=gains, dt=env.control_dt)
    try:
        env.reset(seed=0, options={"mode": "upright", "bar_angle": np.pi - 0.12, "bar_vel": 0.0})
        ctrl.reset()
        max_err = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = ctrl.act(
                bar_angle=env.barAngle,
                bar_angular_velocity=env.barAngularVelocity,
                motor_angle_rad=float(np.deg2rad(env.motorAngle)),
                motor_angular_velocity_rad=float(env.motorAngularVelocity),
                dt=env.control_dt,
            )
            _, _, terminated, truncated, _ = env.step(np.array([action], dtype=np.float32))
            max_err = max(max_err, abs(normalize_angle(env.barAngle - np.pi)))
            steps += 1
        assert not terminated
        assert truncated
        assert steps >= 700
        assert max_err < 0.35
    finally:
        env.close()
