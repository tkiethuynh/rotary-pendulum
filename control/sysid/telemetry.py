"""Telemetry recording and serialization helpers for SysID and diagnostics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class TelemetryRecorder:
    """In-memory buffer for time-stamped pendulum rollouts (NPZ / CSV)."""

    def __init__(self) -> None:
        self._t: list[float] = []
        self._bar_angle: list[float] = []
        self._bar_vel: list[float] = []
        self._motor_angle_rad: list[float] = []
        self._motor_vel_rad: list[float] = []
        self._action: list[float] = []
        self._flags: list[int] = []

    def __len__(self) -> int:
        return len(self._t)

    def record(
        self,
        t: float,
        bar_angle: float,
        bar_vel: float,
        motor_angle_rad: float,
        motor_vel_rad: float,
        action: float,
        flags: int = 0,
    ) -> None:
        self._t.append(float(t))
        self._bar_angle.append(float(bar_angle))
        self._bar_vel.append(float(bar_vel))
        self._motor_angle_rad.append(float(motor_angle_rad))
        self._motor_vel_rad.append(float(motor_vel_rad))
        self._action.append(float(action))
        self._flags.append(int(flags))

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "t": np.asarray(self._t, dtype=np.float64),
            "bar_angle": np.asarray(self._bar_angle, dtype=np.float64),
            "bar_vel": np.asarray(self._bar_vel, dtype=np.float64),
            "motor_angle_rad": np.asarray(self._motor_angle_rad, dtype=np.float64),
            "motor_vel_rad": np.asarray(self._motor_vel_rad, dtype=np.float64),
            "action": np.asarray(self._action, dtype=np.float64),
            "flags": np.asarray(self._flags, dtype=np.int32),
        }

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **self.to_dict())
        return out

    def save_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["t", "bar_angle", "bar_vel", "motor_angle_rad", "motor_vel_rad", "action", "flags"]
            )
            for i in range(len(self._t)):
                writer.writerow(
                    [
                        data["t"][i],
                        data["bar_angle"][i],
                        data["bar_vel"][i],
                        data["motor_angle_rad"][i],
                        data["motor_vel_rad"][i],
                        data["action"][i],
                        data["flags"][i],
                    ]
                )
        return out

    @staticmethod
    def load_npz(path: str | Path) -> dict[str, np.ndarray]:
        with np.load(Path(path)) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}
