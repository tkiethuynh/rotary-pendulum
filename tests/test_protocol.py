"""Protocol tests including bit-for-bit C++ <-> Python parity via g++."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from control.reinforcement_learning.Environments.protocol import (
    COMMAND_FRAME_SIZE,
    TELEMETRY_FRAME_SIZE,
    TLM_FLAG_EPISODE_DONE,
    TLM_FLAG_HALL_ACTIVE,
    CommandFrame,
    TelemetryFrame,
    TelemetryStreamParser,
    crc8,
    decode_command,
    decode_telemetry,
    encode_command,
    encode_telemetry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_crc8_known_vector() -> None:
    assert crc8(b"123456789") == 0xF4


def test_command_roundtrip_and_corruption() -> None:
    cmd = CommandFrame(speed_normalized=-0.425, enable_motor=True, home_request=False, zero_encoder=True, seq=200)
    raw = encode_command(cmd)
    assert len(raw) == COMMAND_FRAME_SIZE
    decoded = decode_command(raw)
    assert decoded is not None
    assert decoded.speed_normalized == pytest.approx(-0.425, abs=1e-4)
    assert decoded.enable_motor is True
    assert decoded.home_request is False
    assert decoded.zero_encoder is True
    assert decoded.seq == 200

    # Flip one bit -> CRC must reject
    corrupted = bytearray(raw)
    corrupted[4] ^= 0x01
    assert decode_command(corrupted) is None


def test_telemetry_roundtrip_and_stream_parser() -> None:
    f1 = TelemetryFrame(theta=1.25, theta_dot=-3.5, motor_angle_deg=-45.25, flags=TLM_FLAG_EPISODE_DONE, seq=1)
    f2 = TelemetryFrame(theta=-2.75, theta_dot=8.0, motor_angle_deg=120.5, flags=0, seq=2)
    raw1 = encode_telemetry(f1)
    raw2 = encode_telemetry(f2)
    assert len(raw1) == TELEMETRY_FRAME_SIZE

    bad = bytearray(raw1)
    bad[6] ^= 0xFF
    assert decode_telemetry(bad) is None

    # Inject noise, false sync bytes, corrupted frame, then valid frames split across chunks.
    stream = b"\x00\xaa\xaa\x55\x99" + bytes(bad) + b"\x11\x22" + raw1 + raw2
    parser = TelemetryStreamParser()
    out: list[TelemetryFrame] = []
    for i in range(0, len(stream), 3):
        out.extend(parser.feed(stream[i : i + 3]))

    assert len(out) == 2
    assert parser.crc_errors >= 1
    assert out[0].theta == pytest.approx(1.25, abs=1e-6)
    assert out[0].motor_angle_deg == pytest.approx(-45.25, abs=1e-2)
    assert out[0].episode_done is True
    assert out[1].theta == pytest.approx(-2.75, abs=1e-6)
    assert out[1].seq == 2


def test_cpp_python_protocol_parity(tmp_path: Path) -> None:
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    fw_src = REPO_ROOT / "firmware" / "platformio" / "rotary_pendulum_serial" / "src"
    test_cpp = REPO_ROOT / "tests" / "cpp" / "test_protocol_native.cpp"
    exe = tmp_path / "test_protocol_native"

    build = subprocess.run(
        [
            "g++",
            "-std=c++11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{fw_src}",
            str(fw_src / "protocol.cpp"),
            str(test_cpp),
            "-lm",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert build.returncode == 0

    run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "NATIVE_OK" in run.stdout

    tlm_lines = [line for line in run.stdout.splitlines() if line.startswith("TLM:")]
    assert len(tlm_lines) == 1
    cpp_bytes = bytes.fromhex(tlm_lines[0][4:])

    py_bytes = encode_telemetry(
        TelemetryFrame(
            theta=1.25,
            theta_dot=-3.5,
            motor_angle_deg=-45.25,
            flags=TLM_FLAG_EPISODE_DONE | TLM_FLAG_HALL_ACTIVE,
            seq=42,
        )
    )
    assert cpp_bytes == py_bytes
