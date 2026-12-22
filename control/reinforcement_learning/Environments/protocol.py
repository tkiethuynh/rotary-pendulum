"""Binary framed serial protocol matching ESP32 firmware ``src/protocol.{h,cpp}``.

Wire format (little-endian, 921600 baud):
  Telemetry frame (ESP32 -> PC, 16 bytes, ``<2sBBffhBB``):
    [0..1]   Sync bytes: 0xAA, 0x55
    [2]      MsgType:    0x01
    [3]      Flags:      bit0=episode_done, bit1=homing, bit2=watchdog, bit3=hall_active
    [4..7]   theta:      float32 (rad in (-pi, pi], 0=hanging down)
    [8..11]  theta_dot:  float32 (rad/s)
    [12..13] motor_cdeg: int16 (motor angle in centi-degrees = deg * 100)
    [14]     seq:        uint8
    [15]     crc8:       CRC-8/SMBUS (poly 0x07, init 0x00) over bytes [2..14]

  Command frame (PC -> ESP32, 8 bytes, ``<2sBBhBB``):
    [0..1]   Sync bytes: 0xAA, 0x55
    [2]      MsgType:    0x02
    [3]      Flags:      bit0=home_request, bit1=enable_motor, bit2=zero_encoder
    [4..5]   speed_cmd:  int16 in [-10000, 10000] -> [-1.0, 1.0] * maxSpeed
    [6]      seq:        uint8
    [7]      crc8:       CRC-8/SMBUS (poly 0x07, init 0x00) over bytes [2..6]
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

SYNC_BYTES = b"\xaa\x55"
SYNC_BYTE_0 = 0xAA
SYNC_BYTE_1 = 0x55

MSG_TELEMETRY = 0x01
MSG_COMMAND = 0x02

TELEMETRY_STRUCT = struct.Struct("<2sBBffhBB")
COMMAND_STRUCT = struct.Struct("<2sBBhBB")

TELEMETRY_FRAME_SIZE = TELEMETRY_STRUCT.size  # 16
COMMAND_FRAME_SIZE = COMMAND_STRUCT.size  # 8

# Telemetry flags
TLM_FLAG_EPISODE_DONE = 1 << 0
TLM_FLAG_HOMING = 1 << 1
TLM_FLAG_WATCHDOG = 1 << 2
TLM_FLAG_HALL_ACTIVE = 1 << 3

# Command flags
CMD_FLAG_HOME = 1 << 0
CMD_FLAG_ENABLE = 1 << 1
CMD_FLAG_ZERO_ENCODER = 1 << 2

SPEED_CMD_SCALE = 10000


def crc8(data: bytes | bytearray) -> int:
    """Compute CRC-8/SMBUS (polynomial 0x07, init 0x00)."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


@dataclass(frozen=True)
class TelemetryFrame:
    """Decoded telemetry packet from the ESP32."""

    theta: float = 0.0  # rad in (-pi, pi], 0 = hanging down
    theta_dot: float = 0.0  # rad/s
    motor_angle_deg: float = 0.0  # degrees
    flags: int = 0
    seq: int = 0

    @property
    def episode_done(self) -> bool:
        return bool(self.flags & TLM_FLAG_EPISODE_DONE)

    @property
    def homing(self) -> bool:
        return bool(self.flags & TLM_FLAG_HOMING)

    @property
    def watchdog_triggered(self) -> bool:
        return bool(self.flags & TLM_FLAG_WATCHDOG)

    @property
    def hall_active(self) -> bool:
        return bool(self.flags & TLM_FLAG_HALL_ACTIVE)


@dataclass(frozen=True)
class CommandFrame:
    """Command packet sent to the ESP32."""

    speed_normalized: float = 0.0
    enable_motor: bool = True
    home_request: bool = False
    zero_encoder: bool = False
    seq: int = 0


def encode_command(cmd: CommandFrame) -> bytes:
    """Pack a ``CommandFrame`` into an 8-byte binary frame with CRC-8."""
    flags = 0
    if cmd.home_request:
        flags |= CMD_FLAG_HOME
    if cmd.enable_motor:
        flags |= CMD_FLAG_ENABLE
    if cmd.zero_encoder:
        flags |= CMD_FLAG_ZERO_ENCODER

    speed_clamped = max(-1.0, min(1.0, float(cmd.speed_normalized)))
    speed_i16 = int(round(speed_clamped * SPEED_CMD_SCALE))
    seq_u8 = cmd.seq & 0xFF

    header_and_body = struct.pack("<2sBBhB", SYNC_BYTES, MSG_COMMAND, flags, speed_i16, seq_u8)
    checksum = crc8(header_and_body[2:])
    return header_and_body + bytes([checksum])


def decode_command(raw: bytes | bytearray) -> CommandFrame | None:
    """Validate and decode an 8-byte command frame (useful for tests/loopback)."""
    if len(raw) != COMMAND_FRAME_SIZE:
        return None
    sync, msg_type, flags, speed_i16, seq_u8, checksum = COMMAND_STRUCT.unpack(raw)
    if sync != SYNC_BYTES or msg_type != MSG_COMMAND:
        return None
    if crc8(raw[2:-1]) != checksum:
        return None
    return CommandFrame(
        speed_normalized=speed_i16 / float(SPEED_CMD_SCALE),
        enable_motor=bool(flags & CMD_FLAG_ENABLE),
        home_request=bool(flags & CMD_FLAG_HOME),
        zero_encoder=bool(flags & CMD_FLAG_ZERO_ENCODER),
        seq=seq_u8,
    )


def encode_telemetry(frame: TelemetryFrame) -> bytes:
    """Pack a ``TelemetryFrame`` into a 16-byte binary frame (for tests/loopback)."""
    motor_cdeg = int(round(max(-32767.0, min(32767.0, frame.motor_angle_deg * 100.0))))
    header_and_body = struct.pack(
        "<2sBBffhB",
        SYNC_BYTES,
        MSG_TELEMETRY,
        frame.flags & 0xFF,
        float(frame.theta),
        float(frame.theta_dot),
        motor_cdeg,
        frame.seq & 0xFF,
    )
    checksum = crc8(header_and_body[2:])
    return header_and_body + bytes([checksum])


def decode_telemetry(raw: bytes | bytearray) -> TelemetryFrame | None:
    """Validate and decode a 16-byte telemetry frame."""
    if len(raw) != TELEMETRY_FRAME_SIZE:
        return None
    sync, msg_type, flags, theta, theta_dot, motor_cdeg, seq_u8, checksum = TELEMETRY_STRUCT.unpack(raw)
    if sync != SYNC_BYTES or msg_type != MSG_TELEMETRY:
        return None
    if crc8(raw[2:-1]) != checksum:
        return None
    return TelemetryFrame(
        theta=float(theta),
        theta_dot=float(theta_dot),
        motor_angle_deg=motor_cdeg / 100.0,
        flags=flags,
        seq=seq_u8,
    )


class TelemetryStreamParser:
    """Incremental non-blocking byte-stream parser for ESP32 telemetry frames."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.frames_decoded = 0
        self.crc_errors = 0

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes | bytearray) -> list[TelemetryFrame]:
        """Feed raw serial bytes and return all valid frames decoded so far."""
        self._buf.extend(data)
        frames: list[TelemetryFrame] = []

        while len(self._buf) >= TELEMETRY_FRAME_SIZE:
            sync_idx = self._buf.find(SYNC_BYTES)
            if sync_idx == -1:
                # Keep the last byte in case it is SYNC_BYTE_0 split across reads.
                if self._buf and self._buf[-1] == SYNC_BYTE_0:
                    del self._buf[:-1]
                else:
                    self._buf.clear()
                break

            if sync_idx > 0:
                del self._buf[:sync_idx]

            if len(self._buf) < TELEMETRY_FRAME_SIZE:
                break

            candidate = bytes(self._buf[:TELEMETRY_FRAME_SIZE])
            frame = decode_telemetry(candidate)
            if frame is not None:
                frames.append(frame)
                self.frames_decoded += 1
                del self._buf[:TELEMETRY_FRAME_SIZE]
            else:
                self.crc_errors += 1
                # Advance by 1 byte to resync on the next valid header.
                del self._buf[0]

        return frames
