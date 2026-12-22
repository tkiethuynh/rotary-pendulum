"""Run the energy-based swing-up controller in MuJoCo, PyBullet, or on hardware."""

from __future__ import annotations

import argparse

import numpy as np

from control.pid.classes.EnergyController import EnergyController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run energy-based swing-up controller.")
    parser.add_argument("--env", choices=["mujoco", "real", "pybullet"], default="mujoco")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--render-mode", type=str, default=None, choices=[None, "human", "rgb_array"])
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--episodes", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.env == "real":
        from control.reinforcement_learning.Environments.RealPendulumEnv import RealPendulumEnv

        env = RealPendulumEnv(args.port, args.baudrate, episode_seconds=args.episode_seconds)
    elif args.env == "pybullet":
        from control.reinforcement_learning.Environments.PyBulletPendulumEnv import PyBulletPendulumEnv

        env = PyBulletPendulumEnv(render_mode=args.render_mode, episode_seconds=args.episode_seconds)
    else:
        from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import MuJoCoPendulumEnv

        env = MuJoCoPendulumEnv(render_mode=args.render_mode, episode_seconds=args.episode_seconds)

    energy_controller = EnergyController()
    try:
        for ep in range(args.episodes):
            if args.env == "mujoco":
                env.reset(options={"mode": "home"})
            else:
                env.reset()
            energy_controller.reset()
            terminated = False
            truncated = False
            steps = 0
            max_height = 0.0

            while not (terminated or truncated):
                control_signal = energy_controller.control(
                    env.barAngle,
                    env.barAngularVelocity,
                    motor_angle=float(np.deg2rad(env.motorAngle)),
                )
                action = float(np.clip(control_signal / 100.0, -1.0, 1.0))
                _, _, terminated, truncated, _ = env.step(np.array([action], dtype=np.float32))
                max_height = max(max_height, 0.5 * (1.0 - float(np.cos(env.barAngle))))
                steps += 1

            print(f"Episode {ep + 1}: steps={steps}, max_height={max_height:.3f}, terminated={terminated}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
