"""Fit MuJoCo pendulum damping, Coulomb friction, inertia scale, and latency from telemetry."""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from control.reinforcement_learning.Environments.common import PendulumParams, normalize_angle
from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import (
    DEFAULT_BAR_COMPENSATION_ANGLE,
    DEFAULT_MJCF_PATH,
    DEFAULT_MOTOR_COMPENSATION_ANGLE,
    _ramp_velocity,
)

from .telemetry import TelemetryRecorder


@dataclass(frozen=True)
class SysIDResult:
    """Fitted MuJoCo physical parameters and residual summary."""

    damping: float
    frictionloss: float
    inertia_scale: float
    latency_steps: int
    rmse_angle_rad: float
    rmse_vel_rad_s: float
    control_dt: float


def simulate_open_loop(
    mjcf_path: str | Path,
    actions: np.ndarray,
    control_dt: float,
    init_bar_angle: float,
    init_bar_vel: float,
    init_motor_angle_rad: float = 0.0,
    init_motor_vel_rad: float = 0.0,
    *,
    damping: float = 0.0005,
    frictionloss: float = 0.0002,
    inertia_scale: float = 1.0,
    latency_steps: int = 0,
    bar_compensation_angle: float = DEFAULT_BAR_COMPENSATION_ANGLE,
    motor_compensation_angle: float = DEFAULT_MOTOR_COMPENSATION_ANGLE,
    params: PendulumParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out an open-loop action sequence in MuJoCo and return ``(bar_angles, bar_vels)``."""
    cfg = params if params is not None else PendulumParams()
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    motor_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "motor_joint")
    pend_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")
    holder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Holder_Bar_Cylinder_v31")
    bar_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Steel_Bar_6mm_v31")
    act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_vel")

    motor_qpos = int(model.jnt_qposadr[motor_joint_id])
    motor_dof = int(model.jnt_dofadr[motor_joint_id])
    pend_qpos = int(model.jnt_qposadr[pend_joint_id])
    pend_dof = int(model.jnt_dofadr[pend_joint_id])

    model.dof_damping[pend_dof] = max(0.0, float(damping))
    model.dof_frictionloss[pend_dof] = max(0.0, float(frictionloss))
    model.body_inertia[holder_id] = model.body_inertia[holder_id] * float(inertia_scale)
    model.body_inertia[bar_id] = model.body_inertia[bar_id] * float(inertia_scale)
    mujoco.mj_setConst(model, data)

    data.qpos[pend_qpos] = float(init_bar_angle) - bar_compensation_angle
    data.qvel[pend_dof] = float(init_bar_vel)
    data.qpos[motor_qpos] = float(init_motor_angle_rad) - motor_compensation_angle
    data.qvel[motor_dof] = float(init_motor_vel_rad)
    mujoco.mj_forward(model, data)

    substeps = max(1, int(round(control_dt / float(model.opt.timestep))))
    sub_dt = float(model.opt.timestep)
    queue: deque[float] = deque([0.0] * (max(0, int(latency_steps)) + 1))
    motor_cmd_vel = float(init_motor_vel_rad)

    n = len(actions)
    sim_angles = np.empty(n, dtype=np.float64)
    sim_vels = np.empty(n, dtype=np.float64)

    for i in range(n):
        queue.append(float(np.clip(actions[i], -1.0, 1.0)))
        delayed = queue.popleft()
        target_vel = delayed * cfg.max_motor_speed
        for _ in range(substeps):
            motor_cmd_vel = _ramp_velocity(motor_cmd_vel, target_vel, cfg.max_motor_accel, sub_dt)
            data.ctrl[act_id] = motor_cmd_vel
            mujoco.mj_step(model, data)
        sim_angles[i] = normalize_angle(float(data.qpos[pend_qpos]) + bar_compensation_angle)
        sim_vels[i] = float(data.qvel[pend_dof])

    return sim_angles, sim_vels


def fit_pendulum_parameters(
    telemetry: str | Path | dict[str, np.ndarray],
    mjcf_path: str | Path | None = None,
    *,
    latency_candidates: tuple[int, ...] = (0, 1, 2, 3),
    vel_weight: float = 0.05,
    max_nfev: int = 80,
) -> SysIDResult:
    """Fit ``(damping, frictionloss, inertia_scale, latency_steps)`` via least squares."""
    data = TelemetryRecorder.load_npz(telemetry) if not isinstance(telemetry, dict) else telemetry
    xml_path = Path(mjcf_path) if mjcf_path is not None else DEFAULT_MJCF_PATH

    t = np.asarray(data["t"], dtype=np.float64)
    bar_angle = np.asarray(data["bar_angle"], dtype=np.float64)
    bar_vel = np.asarray(data["bar_vel"], dtype=np.float64)
    motor_angle = np.asarray(data["motor_angle_rad"], dtype=np.float64)
    motor_vel = np.asarray(data["motor_vel_rad"], dtype=np.float64)
    actions = np.asarray(data["action"], dtype=np.float64)

    if len(t) < 5:
        raise ValueError("Need at least 5 telemetry samples for SysID.")

    control_dt = float(np.median(np.diff(t)))
    target_angles = bar_angle[1:]
    target_vels = bar_vel[1:]
    rollout_actions = actions[:-1]

    best_result: SysIDResult | None = None
    best_cost = float("inf")

    for lat in latency_candidates:

        def residuals(theta: np.ndarray, _lat: int = lat) -> np.ndarray:
            damping, frictionloss, inertia_scale = theta
            sim_ang, sim_vel = simulate_open_loop(
                xml_path,
                rollout_actions,
                control_dt,
                bar_angle[0],
                bar_vel[0],
                motor_angle[0],
                motor_vel[0],
                damping=damping,
                frictionloss=frictionloss,
                inertia_scale=inertia_scale,
                latency_steps=_lat,
            )
            ang_err = np.arctan2(np.sin(sim_ang - target_angles), np.cos(sim_ang - target_angles))
            vel_err = vel_weight * (sim_vel - target_vels)
            return np.concatenate([ang_err, vel_err])

        opt = least_squares(
            residuals,
            x0=np.array([5e-4, 2e-4, 1.0]),
            bounds=([0.0, 0.0, 0.5], [0.05, 0.05, 2.0]),
            max_nfev=max_nfev,
        )

        if opt.cost < best_cost:
            best_cost = float(opt.cost)
            damping_f, friction_f, inertia_f = (float(v) for v in opt.x)
            sim_ang, sim_vel = simulate_open_loop(
                xml_path,
                rollout_actions,
                control_dt,
                bar_angle[0],
                bar_vel[0],
                motor_angle[0],
                motor_vel[0],
                damping=damping_f,
                frictionloss=friction_f,
                inertia_scale=inertia_f,
                latency_steps=lat,
            )
            ang_err = np.arctan2(np.sin(sim_ang - target_angles), np.cos(sim_ang - target_angles))
            vel_err = sim_vel - target_vels
            best_result = SysIDResult(
                damping=damping_f,
                frictionloss=friction_f,
                inertia_scale=inertia_f,
                latency_steps=int(lat),
                rmse_angle_rad=float(np.sqrt(np.mean(ang_err**2))),
                rmse_vel_rad_s=float(np.sqrt(np.mean(vel_err**2))),
                control_dt=control_dt,
            )

    assert best_result is not None
    return best_result


def save_params_json(result: SysIDResult, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit MuJoCo pendulum parameters from recorded telemetry.")
    parser.add_argument("--data", type=str, required=True, help="Input NPZ telemetry path.")
    parser.add_argument("--mjcf", type=str, default=str(DEFAULT_MJCF_PATH))
    parser.add_argument("--output", type=str, default="runs/sysid/fitted_params.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = fit_pendulum_parameters(args.data, mjcf_path=args.mjcf)
    out_path = save_params_json(result, args.output)
    print(f"Fitted SysID parameters saved to {out_path}:")
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
