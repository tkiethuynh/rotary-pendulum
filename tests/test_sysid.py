"""Tests for TelemetryRecorder and MuJoCo SysID parameter fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import DEFAULT_MJCF_PATH
from control.sysid.fit_mujoco import fit_pendulum_parameters, save_params_json, simulate_open_loop
from control.sysid.record_excitation import excitation_action
from control.sysid.telemetry import TelemetryRecorder


def test_telemetry_recorder_roundtrip(tmp_path: Path) -> None:
    rec = TelemetryRecorder()
    for i in range(10):
        rec.record(i * 0.004, 0.1 * i, -0.5, 0.02 * i, 0.1, 0.25, flags=0)

    npz_path = rec.save_npz(tmp_path / "run.npz")
    csv_path = rec.save_csv(tmp_path / "run.csv")
    assert csv_path.exists()
    loaded = TelemetryRecorder.load_npz(npz_path)
    assert len(loaded["t"]) == 10
    np.testing.assert_allclose(loaded["bar_angle"][-1], 0.9)


def test_sysid_recovers_damping_and_reduces_error(tmp_path: Path) -> None:
    dt = 0.01
    duration = 1.6
    n = int(duration / dt)
    t = np.arange(n) * dt
    actions = np.array([excitation_action("chirp", ti, duration, 0.4, 0.8, 2.5) for ti in t])

    true_damping = 0.003
    true_friction = 0.001
    true_inertia_scale = 1.15

    sim_ang, sim_vel = simulate_open_loop(
        DEFAULT_MJCF_PATH,
        actions[:-1],
        dt,
        init_bar_angle=0.2,
        init_bar_vel=0.0,
        damping=true_damping,
        frictionloss=true_friction,
        inertia_scale=true_inertia_scale,
        latency_steps=0,
    )

    data = {
        "t": t,
        "bar_angle": np.concatenate([[0.2], sim_ang]),
        "bar_vel": np.concatenate([[0.0], sim_vel]),
        "motor_angle_rad": np.zeros(n),
        "motor_vel_rad": np.zeros(n),
        "action": actions,
    }

    # Baseline error with nominal parameters
    base_ang, _ = simulate_open_loop(DEFAULT_MJCF_PATH, actions[:-1], dt, 0.2, 0.0)
    base_rmse = float(np.sqrt(np.mean((base_ang - data["bar_angle"][1:]) ** 2)))

    result = fit_pendulum_parameters(data, latency_candidates=(0,), max_nfev=60)
    assert result.rmse_angle_rad < base_rmse * 0.2
    assert abs(result.damping - true_damping) < 0.001
    assert abs(result.inertia_scale - true_inertia_scale) < 0.15

    json_path = save_params_json(result, tmp_path / "fitted.json")
    assert json_path.exists()
