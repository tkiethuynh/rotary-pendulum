"""Run inference with a trained SB3 SAC rotary pendulum model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from control.sysid.telemetry import TelemetryRecorder

from .main_sb3 import _normalize_render_mode, make_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained SB3 SAC rotary pendulum model.")
    parser.add_argument(
        "--model", type=str, default="runs/sac/best_model/best_model.zip", help="Path to SAC model zip."
    )
    parser.add_argument("--vecnormalize", type=str, default=None, help="Path to VecNormalize stats.")
    parser.add_argument("--sim", choices=["mujoco", "pybullet"], default="mujoco", help="Simulation backend.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run.")
    parser.add_argument(
        "--render-mode",
        type=str,
        default="human",
        choices=["human", "direct", "rgb_array"],
        help="Simulator render mode.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cpu, cuda, cuda:0.")
    parser.add_argument("--frame-skip", type=int, default=2, help="Physics steps per policy action.")
    parser.add_argument("--episode-seconds", type=float, default=5.0, help="Maximum episode duration in seconds.")
    parser.add_argument("--sysid-params", type=str, default=None, help="Optional SysID JSON params path (MuJoCo).")
    parser.add_argument(
        "--record-telemetry",
        type=str,
        default=None,
        help="Optional NPZ path to save rollout telemetry.",
    )
    parser.add_argument(
        "--real-time-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Throttle PyBullet GUI to real time.",
    )
    parser.add_argument("--real", action="store_true", help="Use real pendulum over serial.")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0", help="Serial port for real robot.")
    parser.add_argument("--baudrate", type=int, default=921600, help="Serial baudrate for real robot.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy actions instead of deterministic inference.",
    )
    return parser.parse_args()


def _resolve_vecnormalize_path(model_path: Path, explicit: str | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    sibling = model_path.parent / "vecnormalize.pkl"
    if sibling.exists():
        return sibling
    return model_path.parent.parent / "vecnormalize.pkl"


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    vecnormalize_path = _resolve_vecnormalize_path(model_path, args.vecnormalize)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not vecnormalize_path.exists():
        raise FileNotFoundError(f"VecNormalize stats not found: {vecnormalize_path}")

    render_mode = _normalize_render_mode(args.sim, args.render_mode)
    base_env = make_env(
        args.real,
        args.port,
        args.baudrate,
        render_mode,
        args.frame_skip,
        args.real_time_render,
        args.episode_seconds,
        sim=args.sim,
        domain_randomization=False,
        sysid_params_path=args.sysid_params,
    )
    env = DummyVecEnv([lambda: Monitor(base_env)])
    env = VecNormalize.load(str(vecnormalize_path), env)
    env.training = False
    env.norm_reward = False

    model = SAC.load(str(model_path), env=env, device=args.device)
    recorder = TelemetryRecorder() if args.record_telemetry else None
    dt = float(getattr(base_env, "control_dt", 0.004))

    deterministic = not args.stochastic
    try:
        for episode_idx in range(args.episodes):
            obs = env.reset()
            done = False
            episode_reward = 0.0
            episode_steps = 0

            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, rewards, dones, infos = env.step(action)
                episode_reward += float(rewards[0])
                episode_steps += 1
                done = bool(dones[0])
                if recorder is not None:
                    recorder.record(
                        t=episode_steps * dt,
                        bar_angle=float(base_env.barAngle),
                        bar_vel=float(base_env.barAngularVelocity),
                        motor_angle_rad=float(np.deg2rad(base_env.motorAngle)),
                        motor_vel_rad=float(base_env.motorAngularVelocity),
                        action=float(np.asarray(action).reshape(-1)[0]),
                        flags=int(infos[0].get("flags", 0)),
                    )

            print(f"Episode {episode_idx + 1}: reward={episode_reward:.3f}, steps={episode_steps}, info={infos[0]}")
    finally:
        if recorder is not None and args.record_telemetry:
            out = recorder.save_npz(args.record_telemetry)
            print(f"Saved {len(recorder)} telemetry samples to {out}")
        env.close()


if __name__ == "__main__":
    main()
