# Rotary-Pendulum-RL

[![GitHub contributors](https://img.shields.io/github/contributors/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/graphs/contributors)
[![GitHub forks](https://img.shields.io/github/forks/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/network/members)
[![GitHub stars](https://img.shields.io/github/stars/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/issues)
[![GitHub license](https://img.shields.io/github/license/PeriniM/Rotary-Pendulum-RL)](LICENSE)

Open-source Furuta **rotary pendulum** project spanning CAD hardware, ESP32
embedded firmware, **MuJoCo** simulation, system identification (**SysID**),
classical swing-up + LQR control, and **Stable-Baselines3 SAC** reinforcement
learning for sim-to-real transfer.

## Documentation

Full documentation: [rotary-pendulum-rl.readthedocs.io](https://rotary-pendulum-rl.readthedocs.io/)

## Quick Start

Dependencies are managed cross-platform with [`uv`](https://docs.astral.sh/uv/)
and Python `>=3.10` (tested on Linux, macOS, and Windows).

```bash
# Base simulation, classical control, and SysID stack (MuJoCo + SciPy + Gymnasium)
uv sync

# Add Stable-Baselines3 + PyTorch for RL training
uv sync --extra rl

# Add pytest + ruff for development
uv sync --extra dev

# Optional extras
uv sync --extra docs      # Sphinx documentation build
uv sync --extra pybullet  # Legacy PyBullet simulator
```

> **CUDA PyTorch:** On NVIDIA GPUs, install a CUDA build of PyTorch matching
> your driver (for example, `uv pip install torch --index-url https://download.pytorch.org/whl/cu124`).

## Usage

### 1. Classical Swing-Up + LQR Balance Baseline

```bash
# MuJoCo (default)
uv run python -m control.pid.src.main --env mujoco --mode home --episode-seconds 10

# Physical ESP32 pendulum
uv run python -m control.pid.src.main --env real --port /dev/ttyUSB0 --baudrate 921600
```

### 2. System Identification (SysID)

Record free-swing decay or swept-sine stepper chirp trajectories, then fit
MuJoCo pendulum damping, Coulomb friction, inertia scale, and serial latency:

```bash
# Record excitation rollout (use --env real on hardware)
uv run python -m control.sysid.record_excitation --env mujoco --mode chirp --duration 5 --output runs/sysid/chirp.npz

# Fit MuJoCo parameters to recorded telemetry
uv run python -m control.sysid.fit_mujoco --data runs/sysid/chirp.npz --output runs/sysid/fitted_params.json
```

### 3. Train & Evaluate SB3 SAC

```bash
# Headless MuJoCo training with domain randomization
uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 \
  --sim mujoco --domain-randomization --timesteps 500000 --episode-seconds 5

# Optional: ground training on SysID-fitted parameters
uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 \
  --sim mujoco --domain-randomization --sysid-params runs/sysid/fitted_params.json

# Evaluate best saved model (loads matching best_model/vecnormalize.pkl automatically)
uv run --extra rl python -m control.reinforcement_learning.src.play_sb3 \
  --model runs/sac/best_model/best_model.zip --episodes 5 --render-mode human
```

Both `MuJoCoPendulumEnv` and `RealPendulumEnv` share the exact same
observation vector (`[sin(theta), cos(theta), theta_dot, motor_angle, motor_vel]`
in `[-1, 1]`, with `theta = 0` hanging down and `±π` upright), action space
(`[-1, 1]` motor speed command), and reward shaping via
`control/reinforcement_learning/Environments/common.py`.

### 4. ESP32 Firmware (PlatformIO)

The single source of truth for firmware is
`firmware/platformio/rotary_pendulum_serial/`:

- **921600-baud framed binary serial protocol** with CRC-8/SMBUS
- **250 Hz fixed control/telemetry loop** with non-blocking stream parser
- **ISR-safe stepper pulse generator** (`500000 / speed` half-period toggle)
- **Trapezoidal acceleration ramp** and **150 ms host-disconnect watchdog**
- **Modulo-wrapped `getTheta()`** and Hall-sensor zeroing gated strictly to homing

```bash
pio run -d firmware/platformio/rotary_pendulum_serial
pio run -d firmware/platformio/rotary_pendulum_serial -t upload
```

### 5. Tests & Linting

```bash
uv run ruff check control simulation tests
uv run pytest -v
```

## Folder Structure

```text
├── hardware/
│   ├── 3d_models/
│   ├── BOM/
│   └── schematics/
├── firmware/
│   └── platformio/rotary_pendulum_serial/
├── simulation/
│   ├── mujoco/       # Primary MJCF model (rotary_pendulum.xml)
│   ├── urdf/         # Source Fusion360 URDF + STL meshes
│   └── pybullet/     # Legacy optional simulator
├── control/
│   ├── pid/          # Energy swing-up, PID, and LQR balance controllers
│   ├── sysid/        # Telemetry recorder + MuJoCo parameter fitter
│   └── reinforcement_learning/
│       ├── Environments/  # common, protocol, SerialReader, MuJoCo, Real, PyBullet
│       └── src/           # main_sb3.py, play_sb3.py
├── tests/
└── docs/
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Distributed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
