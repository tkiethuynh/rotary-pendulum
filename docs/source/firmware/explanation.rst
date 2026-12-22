Firmware Explanation
--------------------

The ESP32 firmware lives in ``firmware/platformio/rotary_pendulum_serial/`` and is
split into:

* ``src/main.cpp`` — hardware setup, ISR-safe stepper timer, watchdog,
  acceleration ramp, and 250 Hz control/telemetry loop.
* ``src/protocol.h`` / ``src/protocol.cpp`` — pure C++11 CRC-8 binary protocol,
  non-blocking command parser, modulo ``getTheta()``, angle wrapping, and
  trapezoidal speed ramp (shared with native ``g++`` unit tests).
* ``src/utils.h`` / ``src/utils.cpp`` — compatibility re-exports for
  ``getTheta``, ``wrapAngleDiff``, and ``clip``.

Angle Convention
^^^^^^^^^^^^^^^^

* ``theta = 0`` rad: pendulum hanging straight down (``cos(theta) = +1``).
* ``theta = ±π`` rad: pendulum balanced upright (``cos(theta) = -1``).
* ``getTheta(encoderPosition, encoderSteps)`` uses modulo arithmetic over
  ``2 * encoderSteps`` counts so there are no discontinuities across
  half-revolutions.

Binary Serial Protocol (921600 baud)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All multi-byte fields are little-endian and protected by CRC-8/SMBUS
(polynomial ``0x07``, init ``0x00``) over the payload starting at byte ``2``.

Telemetry frame (ESP32 → PC, 16 bytes, ``<2sBBffhBB``):

* Bytes ``[0..1]``: sync header ``0xAA, 0x55``
* Byte ``[2]``: message type ``0x01``
* Byte ``[3]``: flags (``bit0=episode_done``, ``bit1=homing``,
  ``bit2=watchdog``, ``bit3=hall_active``)
* Bytes ``[4..7]``: ``theta`` (``float32``, radians)
* Bytes ``[8..11]``: ``theta_dot`` (``float32``, rad/s)
* Bytes ``[12..13]``: ``motor_angle_cdeg`` (``int16``, ``deg * 100``)
* Byte ``[14]``: sequence counter (``uint8``)
* Byte ``[15]``: CRC-8

Command frame (PC → ESP32, 8 bytes, ``<2sBBhBB``):

* Bytes ``[0..1]``: sync header ``0xAA, 0x55``
* Byte ``[2]``: message type ``0x02``
* Byte ``[3]``: flags (``bit0=home_request``, ``bit1=enable_motor``,
  ``bit2=zero_encoder``)
* Bytes ``[4..5]``: ``speed_cmd`` (``int16`` in ``[-10000, 10000]``)
* Byte ``[6]``: sequence counter (``uint8``)
* Byte ``[7]``: CRC-8

Safety & Stepper Timing
^^^^^^^^^^^^^^^^^^^^^^^

* **ISR-safe critical sections**: ``onTimer()`` calls lock-free
  ``*Unsafe`` helpers while holding ``timerMux`` (never nested spinlocks).
* **Exact step rate**: ``STEP_PIN`` toggles once per interrupt, so the 1 MHz
  hardware timer uses ``halfPeriodUs = 500000 / steps_per_sec``.
* **Hall zeroing**: only executes during homing completion after debouncing.
* **Acceleration ramp**: ramps stepper velocity at
  ``40000 steps/s²`` (~78.5 rad/s²) to prevent missed steps on fast reversals.
* **Host-disconnect watchdog**: stops the motor if no valid command frame
  arrives within ``150 ms``.
