"""Run the classical swing-up + LQR balance baseline in MuJoCo or on hardware."""

from __future__ import annotations

import argparse

import numpy as np

from control.pid.classes.SwingUpBalanceController import SwingUpBalanceController
from control.reinforcement_learning.Environments.common import normalize_angle


def build_env(args: argparse.Namespace):
    if args.env == "real":
        from control.reinforcement_learning.Environments.RealPendulumEnv import RealPendulumEnv

        return RealPendulumEnv(args.port, args.baudrate, episode_seconds=args.episode_seconds)
    if args.env == "pybullet":
        from control.reinforcement_learning.Environments.PyBulletPendulumEnv import PyBulletPendulumEnv

        return PyBulletPendulumEnv(render_mode=args.render_mode, episode_seconds=args.episode_seconds)

    from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import MuJoCoPendulumEnv

    return MuJoCoPendulumEnv(
        render_mode=args.render_mode,
        episode_seconds=args.episode_seconds,
        sysid_params_path=args.sysid_params,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run classical swing-up + LQR balance controller.")
    parser.add_argument("--env", choices=["mujoco", "real", "pybullet"], default="mujoco")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--render-mode", type=str, default=None, choices=[None, "human", "rgb_array"])
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--mode", choices=["home", "upright", "random"], default="home")
    parser.add_argument("--sysid-params", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = build_env(args)
    dt = getattr(env, "control_dt", 0.004)
    controller = SwingUpBalanceController(dt=dt)

    try:
        for ep in range(args.episodes):
            if args.env == "mujoco":
                env.reset(options={"mode": args.mode})
            else:
                env.reset()
            controller.reset()
            terminated = False
            truncated = False
            total_reward = 0.0
            upright_steps = 0
            steps = 0

            while not (terminated or truncated):
                action = controller.act(
                    bar_angle=env.barAngle,
                    bar_angular_velocity=env.barAngularVelocity,
                    motor_angle_rad=float(np.deg2rad(env.motorAngle)),
                    motor_angular_velocity_rad=float(env.motorAngularVelocity),
                    dt=dt,
                )
                _, reward, terminated, truncated, _ = env.step(np.array([action], dtype=np.float32))
                total_reward += reward
                steps += 1
                if abs(normalize_angle(env.barAngle - np.pi)) < 0.25:
                    upright_steps += 1

            print(
                f"Episode {ep + 1}: steps={steps}, reward={total_reward:.2f}, "
                f"upright={100.0 * upright_steps / max(steps, 1):.1f}%, terminated={terminated}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
