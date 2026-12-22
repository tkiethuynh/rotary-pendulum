"""Background serial reader thread for ESP32 binary telemetry frames."""

from __future__ import annotations

import threading
import time

import numpy as np
import serial

from .protocol import TelemetryFrame, TelemetryStreamParser


class SerialReader(threading.Thread):
    """Non-busy-spinning daemon thread decoding framed ESP32 telemetry."""

    def __init__(self, ser) -> None:
        super().__init__(daemon=True)
        self.ser = ser
        self._parser = TelemetryStreamParser()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frame = TelemetryFrame()
        self._last_rx_time: float | None = None
        self.read_errors = 0

    @property
    def crc_errors(self) -> int:
        return self._parser.crc_errors

    @property
    def frames_decoded(self) -> int:
        return self._parser.frames_decoded

    def stop(self) -> None:
        """Signal the reader loop to exit cleanly."""
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.read_serial()

    def read_serial(self) -> None:
        """Read available bytes (blocking up to ``ser.timeout``) and parse frames."""
        try:
            waiting = getattr(self.ser, "in_waiting", 0)
            chunk = self.ser.read(waiting if waiting and waiting > 0 else 1)
        except (serial.SerialException, OSError, ValueError):
            self.read_errors += 1
            if not self._stop_event.is_set():
                time.sleep(0.005)
            return

        if not chunk:
            return

        frames = self._parser.feed(chunk)
        if frames:
            latest = frames[-1]
            now = time.monotonic()
            with self._lock:
                self._frame = latest
                self._last_rx_time = now

    def get_telemetry(self) -> TelemetryFrame:
        """Return the most recently decoded ``TelemetryFrame``."""
        with self._lock:
            return self._frame

    def get_last_rx_time(self) -> float | None:
        with self._lock:
            return self._last_rx_time

    def get_state(self) -> tuple[np.ndarray, float, bool]:
        """Return ``(np.array([theta, theta_dot]), motor_angle_deg, episode_done)``."""
        frame = self.get_telemetry()
        return (
            np.array([frame.theta, frame.theta_dot], dtype=np.float64),
            frame.motor_angle_deg,
            frame.episode_done,
        )
