"""Record free-swing decay or swept-sine stepper chirp trajectories for SysID."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .telemetry import TelemetryRecorder


def excitation_action(mode: str, t: float, duration: float, amplitude: float, f0: float, f1: float) -> float:
    """Compute safe excitation command in ``[-1, 1]``."""
    if mode == "free_swing":
        return 0.0
    # Swept sine chirp (linear frequency sweep from f0 to f1 Hz)
    rate = (f1 - f0) / max(duration, 1e-6)
    phase = 2.0 * np.pi * (f0 * t + 0.5 * rate * t**2)
    return float(np.clip(amplitude * np.sin(phase), -1.0, 1.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record SysID excitation telemetry.")
    parser.add_argument("--env", choices=["mujoco", "real"], default="mujoco")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--mode", choices=["free_swing", "chirp"], default="chirp")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration [s].")
    parser.add_argument("--amplitude", type=float, default=0.35, help="Chirp amplitude [0..1].")
    parser.add_argument("--f0", type=float, default=0.5, help="Start frequency [Hz].")
    parser.add_argument("--f1", type=float, default=2.5, help="End frequency [Hz].")
    parser.add_argument("--output", type=str, default="runs/sysid/excitation.npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recorder = TelemetryRecorder()

    if args.env == "real":
        from control.reinforcement_learning.Environments.RealPendulumEnv import RealPendulumEnv

        env = RealPendulumEnv(args.port, args.baudrate, episode_seconds=args.duration)
        dt = 0.004
    else:
        from control.reinforcement_learning.Environments.MuJoCoPendulumEnv import MuJoCoPendulumEnv

        env = MuJoCoPendulumEnv(render_mode=None, episode_seconds=args.duration)
        dt = env.control_dt

    try:
        if args.env == "mujoco":
            init_opts = {"mode": "home", "bar_angle": 1.2 if args.mode == "free_swing" else 0.0}
            env.reset(options=init_opts)
        else:
            env.reset()

        t_start = time.monotonic()
        t = 0.0
        while t < args.duration:
            action = excitation_action(args.mode, t, args.duration, args.amplitude, args.f0, args.f1)
            _, _, terminated, truncated, info = env.step(np.array([action], dtype=np.float32))
            recorder.record(
                t=t,
                bar_angle=env.barAngle,
                bar_vel=env.barAngularVelocity,
                motor_angle_rad=float(np.deg2rad(env.motorAngle)),
                motor_vel_rad=float(env.motorAngularVelocity),
                action=action,
                flags=int(info.get("flags", 0)),
            )
            if terminated or truncated:
                break
            if args.env == "real":
                time.sleep(dt)
                t = time.monotonic() - t_start
            else:
                t += dt

        out_path = recorder.save_npz(Path(args.output))
        print(f"Saved {len(recorder)} samples to {out_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
