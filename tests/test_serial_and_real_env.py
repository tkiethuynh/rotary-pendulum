"""Unit and integration tests for SerialReader and RealPendulumEnv."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
import pytest

from control.reinforcement_learning.Environments.common import (
    PendulumParams,
    build_observation,
    compute_reward,
)
from control.reinforcement_learning.Environments.protocol import (
    TLM_FLAG_EPISODE_DONE,
    TLM_FLAG_HOMING,
    TelemetryFrame,
    decode_command,
    encode_telemetry,
)
from control.reinforcement_learning.Environments.RealPendulumEnv import RealPendulumEnv
from control.reinforcement_learning.Environments.SerialReader import SerialReader


class FakeSerial:
    """Thread-safe in-memory stand-in for ``serial.Serial``."""

    def __init__(self, *args, **kwargs) -> None:
        self.is_open = True
        self.timeout = kwargs.get("timeout", 0.05)
        self._rx = deque[bytes]()
        self._tx: list[bytes] = []
        self._lock = threading.Lock()

    @property
    def in_waiting(self) -> int:
        with self._lock:
            return sum(len(chunk) for chunk in self._rx)

    def push_rx(self, data: bytes) -> None:
        with self._lock:
            self._rx.append(data)

    def read(self, size: int = 1) -> bytes:
        deadline = time.monotonic() + float(self.timeout)
        while time.monotonic() < deadline:
            with self._lock:
                if self._rx:
                    out = bytearray()
                    while self._rx and len(out) < size:
                        chunk = self._rx.popleft()
                        take = size - len(out)
                        out.extend(chunk[:take])
                        if len(chunk) > take:
                            self._rx.appendleft(chunk[take:])
                    return bytes(out)
            time.sleep(0.002)
        return b""

    def write(self, data: bytes) -> int:
        with self._lock:
            self._tx.append(bytes(data))
        return len(data)

    def pop_tx(self) -> list[bytes]:
        with self._lock:
            items = list(self._tx)
            self._tx.clear()
            return items

    def close(self) -> None:
        self.is_open = False


def test_serial_reader_binary_and_garbage_resilience() -> None:
    ser = FakeSerial(timeout=0.05)
    reader = SerialReader(ser)
    reader.start()
    try:
        # Push malformed bytes followed by valid frame
        ser.push_rx(b"\xff\xfe\xaa\x55bad-frame-bytes")
        valid = TelemetryFrame(theta=1.57, theta_dot=-2.5, motor_angle_deg=30.0, flags=0, seq=9)
        ser.push_rx(encode_telemetry(valid))

        deadline = time.monotonic() + 1.0
        while reader.frames_decoded < 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        tlm = reader.get_telemetry()
        assert reader.is_alive()
        assert tlm.theta == pytest.approx(1.57, abs=1e-5)
        assert tlm.theta_dot == pytest.approx(-2.5, abs=1e-5)
        assert tlm.motor_angle_deg == pytest.approx(30.0, abs=1e-2)
    finally:
        reader.stop()
        ser.close()
        reader.join(timeout=1.0)
    assert not reader.is_alive()


def test_real_env_no_double_scaling_and_parity(monkeypatch) -> None:
    fake_ser = FakeSerial(timeout=0.02)
    monkeypatch.setattr(
        "control.reinforcement_learning.Environments.RealPendulumEnv.serial.Serial",
        lambda *a, **kw: fake_ser,
    )

    env = RealPendulumEnv("FAKE", reset_timeout=0.5)
    try:
        frame = TelemetryFrame(theta=np.pi / 2.0, theta_dot=-2.5, motor_angle_deg=30.0, flags=0, seq=1)
        fake_ser.push_rx(encode_telemetry(frame))
        deadline = time.monotonic() + 1.0
        while env.reader.frames_decoded < 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        assert env.barAngle == pytest.approx(np.pi / 2.0, abs=1e-5)
        assert env.barAngularVelocity == pytest.approx(-2.5, abs=1e-5)

        # Must match common.build_observation exactly (no *pi or *omega_max double scaling).
        expected = build_observation(
            np.pi / 2.0, -2.5, np.deg2rad(30.0), env.motorAngularVelocity, PendulumParams()
        )
        np.testing.assert_allclose(obs, expected, atol=1e-4)

        obs2, reward, terminated, truncated, step_info = env.step(np.array([0.5], dtype=np.float32))
        assert env.observation_space.contains(obs2)
        assert reward == pytest.approx(compute_reward(obs2, 0.5, out_of_range=terminated), abs=1e-6)
        assert not terminated
        assert not truncated
        assert "elapsed_time" in step_info

        # Verify PC->ESP32 binary command was emitted properly
        tx = fake_ser.pop_tx()
        cmds = [decode_command(pkt) for pkt in tx]
        assert any(c is not None and c.home_request for c in cmds)
        assert any(c is not None and pytest.approx(0.5, abs=1e-3) == c.speed_normalized for c in cmds)
    finally:
        env.close()

    assert not env.reader.is_alive()
    assert not fake_ser.is_open


def test_real_env_reset_timeout(monkeypatch) -> None:
    fake_ser = FakeSerial(timeout=0.02)
    monkeypatch.setattr(
        "control.reinforcement_learning.Environments.RealPendulumEnv.serial.Serial",
        lambda *a, **kw: fake_ser,
    )

    env = RealPendulumEnv("FAKE", reset_timeout=0.1)
    try:
        stuck = TelemetryFrame(
            theta=0.0,
            theta_dot=0.0,
            motor_angle_deg=90.0,
            flags=TLM_FLAG_EPISODE_DONE | TLM_FLAG_HOMING,
        )
        fake_ser.push_rx(encode_telemetry(stuck))
        deadline = time.monotonic() + 1.0
        while env.reader.frames_decoded < 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        with pytest.raises(TimeoutError):
            env.reset()
    finally:
        env.close()
