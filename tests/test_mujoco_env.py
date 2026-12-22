"""Tests for MuJoCo MJCF model physics and MuJoCoPendulumEnv Gymnasium API."""

from __future__ import annotations

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import (
    DEFAULT_BAR_COMPENSATION_ANGLE,
    DEFAULT_MJCF_PATH,
    DomainRandomizationConfig,
    MuJoCoPendulumEnv,
)


def test_mjcf_equilibrium_and_natural_period() -> None:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    data = mujoco.MjData(model)

    pend_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")])
    pend_dof = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")])

    # At bar_angle = 0 (hanging straight down), gravitational torque must be ~0.
    data.qpos[pend_qpos] = -DEFAULT_BAR_COMPENSATION_ANGLE
    mujoco.mj_forward(model, data)
    assert abs(float(data.qacc[pend_dof])) < 0.05

    # Small free-swing oscillation with near-zero damping should match analytical ~0.70 s period.
    model.dof_damping[pend_dof] = 0.0
    model.dof_frictionloss[pend_dof] = 0.0
    mujoco.mj_resetData(model, data)
    data.qpos[pend_qpos] = -DEFAULT_BAR_COMPENSATION_ANGLE + 0.15
    mujoco.mj_forward(model, data)

    crossings: list[float] = []
    prev = float(data.qpos[pend_qpos]) + DEFAULT_BAR_COMPENSATION_ANGLE
    for _ in range(int(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        cur = float(data.qpos[pend_qpos]) + DEFAULT_BAR_COMPENSATION_ANGLE
        if prev < 0.0 <= cur:
            crossings.append(float(data.time))
        prev = cur

    assert len(crossings) >= 3
    period = float(np.mean(np.diff(crossings)))
    assert 0.65 <= period <= 0.76


def test_mujoco_env_passes_gym_checker() -> None:
    env = MuJoCoPendulumEnv(render_mode=None, episode_seconds=1.0)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_mujoco_env_accel_ramp_latency_and_termination() -> None:
    env = MuJoCoPendulumEnv(render_mode=None, latency_steps=2, episode_seconds=5.0)
    try:
        env.reset(seed=0, options={"mode": "home"})
        # First 2 steps are delayed by latency buffer (zeros)
        env.step(np.array([1.0], dtype=np.float32))
        assert abs(env.motorAngularVelocity) < 0.05
        env.step(np.array([1.0], dtype=np.float32))
        assert abs(env.motorAngularVelocity) < 0.05

        # Drive continuously until hitting +-150 deg motor limit
        terminated = False
        for _ in range(500):
            _, _, terminated, _, _ = env.step(np.array([1.0], dtype=np.float32))
            if terminated:
                break
        assert terminated
        assert abs(env.motorAngle) > 150.0
    finally:
        env.close()


def test_mujoco_env_domain_randomization() -> None:
    env = MuJoCoPendulumEnv(
        render_mode=None,
        domain_randomization=True,
        dr_config=DomainRandomizationConfig(pendulum_damping=(1e-4, 2e-3)),
    )
    try:
        env.reset(seed=1)
        d1 = float(env.model.dof_damping[env.pendulum_dof_adr])
        env.reset(seed=2)
        d2 = float(env.model.dof_damping[env.pendulum_dof_adr])
        assert d1 != d2
        assert 1e-4 <= d1 <= 2e-3
        assert 1e-4 <= d2 <= 2e-3
    finally:
        env.close()
