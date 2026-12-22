"""Gymnasium environment for the physical ESP32-based rotary pendulum."""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import serial
from gymnasium import spaces

from .common import PendulumParams, build_observation, compute_reward, normalize_angle
from .protocol import CommandFrame, encode_command
from .SerialReader import SerialReader


class RealPendulumEnv(gym.Env):
    """Real rotary pendulum over 921600-baud framed binary USB serial."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        render_mode: str | None = None,
        episode_seconds: float = 5.0,
        reset_timeout: float = 10.0,
        serial_timeout: float = 0.05,
        params: PendulumParams | None = None,
    ) -> None:
        super().__init__()

        self.params = params if params is not None else PendulumParams()
        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
            timeout=serial_timeout,
        )
        self.reader = SerialReader(self.ser)
        self.reader.start()

        self.render_mode = render_mode
        self.name = "RealPendulum"
        self.nbJoint = 1
        self.num_state = 5
        self.action = 0.0
        self.cmd_seq = 0

        self.barAngle = 0.0
        self.barAngularVelocity = 0.0
        self.motorAngle = 0.0
        self.motorAngularVelocity = 0.0
        self.last_flags = 0
        self._previous_motor_angle_deg: float | None = None
        self._previous_motor_time: float | None = None

        self.episode_seconds = float(episode_seconds)
        self.reset_timeout = float(reset_timeout)
        self.episode_start_time: float | None = None
        self.terminated = False
        self.truncated = False
        self.episode_reward = 0.0
        self.iterCount = 0
        self.episode_angles: list[float] = []
        self.info: dict = {}

        # Backward-compatible attribute aliases
        self.omega_max = self.params.omega_max
        self.motor_angle_limit = self.params.motor_angle_limit_deg
        self.max_motor_speed = self.params.max_motor_speed
        self.range_actions = np.array([-1.0, 1.0], dtype=np.float32)

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_state,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.state = np.zeros(self.num_state, dtype=np.float32)

    def send_command(
        self,
        speed_normalized: float = 0.0,
        *,
        enable_motor: bool = True,
        home_request: bool = False,
        zero_encoder: bool = False,
    ) -> None:
        """Send a CRC-protected binary command frame to the ESP32."""
        frame = CommandFrame(
            speed_normalized=speed_normalized,
            enable_motor=enable_motor,
            home_request=home_request,
            zero_encoder=zero_encoder,
            seq=self.cmd_seq,
        )
        self.cmd_seq = (self.cmd_seq + 1) & 0xFF
        self.ser.write(encode_command(frame))

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)

        self.episode_angles = []
        self.episode_reward = 0.0
        self.terminated = False
        self.truncated = False
        self._previous_motor_angle_deg = None
        self._previous_motor_time = None
        self.iterCount = 0

        # Request homing to hall-sensor center.
        self.send_command(0.0, enable_motor=True, home_request=True)

        wait_start = time.monotonic()
        while True:
            self.state, self.motorAngle, self.terminated = self.get_state()
            frame = self.reader.get_telemetry()
            if not frame.episode_done and not frame.homing:
                break
            if time.monotonic() - wait_start > self.reset_timeout:
                raise TimeoutError(
                    f"Timed out after {self.reset_timeout:.1f}s waiting for pendulum to finish homing."
                )
            time.sleep(0.005)

        self.episode_start_time = time.monotonic()
        self.info = {"episode": {"r": 0.0, "l": self.iterCount}, "elapsed_time": 0.0}
        return self.state.astype(np.float32), self.info

    def step(self, action):
        action_normalized = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        self.action = action_normalized
        self.send_command(action_normalized, enable_motor=True, home_request=False)

        self.state, self.motorAngle, self.terminated = self.get_state()
        self.episode_angles.append(float(self.state[1]))

        reward = self.calculate_reward(self.state, action_normalized)
        self.episode_reward += reward
        self.iterCount += 1

        elapsed_time = 0.0
        if self.episode_start_time is not None:
            elapsed_time = time.monotonic() - self.episode_start_time
            if elapsed_time >= self.episode_seconds:
                self.truncated = True

        self.info = {
            "episode": {"r": self.episode_reward, "l": self.iterCount},
            "elapsed_time": elapsed_time,
            "flags": self.last_flags,
        }
        return self.state.astype(np.float32), reward, self.terminated, self.truncated, self.info

    def get_state(self) -> tuple[np.ndarray, float, bool]:
        """Convert latest firmware telemetry (already in rad and rad/s) to observation."""
        frame = self.reader.get_telemetry()
        # Firmware emits theta in (-pi, pi] rad and theta_dot in rad/s — do NOT re-scale.
        bar_angle = normalize_angle(frame.theta)
        bar_angular_velocity = float(frame.theta_dot)
        motor_angle_deg = float(frame.motor_angle_deg)
        motor_velocity_deg_s = self.estimate_motor_velocity(motor_angle_deg)

        self.barAngle = bar_angle
        self.barAngularVelocity = bar_angular_velocity
        self.motorAngle = motor_angle_deg
        self.motorAngularVelocity = float(np.deg2rad(motor_velocity_deg_s))
        self.last_flags = frame.flags

        obs = build_observation(
            bar_angle=bar_angle,
            bar_angular_velocity=bar_angular_velocity,
            motor_angle_rad=float(np.deg2rad(motor_angle_deg)),
            motor_angular_velocity_rad=self.motorAngularVelocity,
            params=self.params,
        )
        out_of_range = bool(frame.episode_done or abs(motor_angle_deg) > self.params.motor_angle_limit_deg)
        return obs, motor_angle_deg, out_of_range

    def estimate_motor_velocity(self, motor_angle_deg: float) -> float:
        current_time = time.monotonic()
        if self._previous_motor_angle_deg is None or self._previous_motor_time is None:
            self._previous_motor_angle_deg = motor_angle_deg
            self._previous_motor_time = current_time
            return 0.0

        dt = max(current_time - self._previous_motor_time, 1e-6)
        motor_velocity_deg_s = (motor_angle_deg - self._previous_motor_angle_deg) / dt
        self._previous_motor_angle_deg = motor_angle_deg
        self._previous_motor_time = current_time
        return motor_velocity_deg_s

    def calculate_reward(self, state: np.ndarray, action_normalized: float = 0.0) -> float:
        return compute_reward(state, action_normalized=action_normalized, out_of_range=self.terminated)

    def render(self, camera: bool = False) -> None:
        if camera:
            print("Connect a camera stream to visualize the real pendulum.")

    def close(self) -> None:
        """Stop motor safely, stop reader thread, and close the serial port."""
        try:
            if getattr(self.ser, "is_open", False):
                self.send_command(0.0, enable_motor=False, home_request=False)
        except (serial.SerialException, OSError):
            pass

        self.reader.stop()
        try:
            if getattr(self.ser, "is_open", False):
                self.ser.close()
        except (serial.SerialException, OSError):
            pass
        self.reader.join(timeout=1.0)
