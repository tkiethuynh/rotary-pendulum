# Rotary-Pendulum-RL

[![GitHub contributors](https://img.shields.io/github/contributors/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/graphs/contributors)
[![GitHub forks](https://img.shields.io/github/forks/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/network/members)
[![GitHub stars](https://img.shields.io/github/stars/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/PeriniM/Rotary-Pendulum-RL)](https://github.com/PeriniM/Rotary-Pendulum-RL/issues)
[![GitHub license](https://img.shields.io/github/license/PeriniM/Rotary-Pendulum-RL)](LICENSE)

https://github.com/PeriniM/Rotary-Pendulum-RL/assets/19621159/0168d43d-66d2-4de8-862b-840ff1d75a66

<!-- ![Rotary Pendulum](docs/assets/rotary_pybullet.jpg) -->
This is an open source project aimed at introducing people to **robotics**, from the hardware and embedded systems implementation to the software and control algorithms. The goal is to control a real life **rotary pendulum** to make it perform a swing-up and balance task.

The project is divided into four parts: **hardware**, **firmware**, **simulation** and **control**. The hardware part is responsible for the mechanical design and the electronic components. The firmware part is responsible for the embedded systems implementation. The simulation part is responsible for the simulation of the rotary pendulum in a virtual environment. The control part is responsible for the implementation of the control algorithms.


## [Documentation](https://rotary-pendulum-rl.readthedocs.io/)

## Quick Start with uv

This project now uses `uv` and `pyproject.toml` for Python dependencies. On Windows, use Python 3.10 because `tensorflow==2.10.1` is pinned for compatibility.

```powershell
uv sync
```

Install the RL training stack (Stable-Baselines3 + CUDA PyTorch):

```powershell
uv sync --extra rl
```

Install the older TensorFlow/DQN stack only when needed:

```powershell
uv sync --extra tensorflow
```

Install the documentation build stack only when needed:

```powershell
uv sync --extra docs
```

Verify GPU-enabled PyTorch:

```powershell
uv run --extra rl python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

Train the simulated pendulum with Stable-Baselines3 SAC on GPU:

```powershell
uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode direct --device cuda --episode-seconds 5
```

The SAC environment observes `sin(theta)`, `cos(theta)`, pendulum velocity, motor angle, and motor velocity. Its reward is shaped for swing-up: maximize pendulum height, avoid motor travel limits, and only softly penalize velocity/action so the policy can build energy.

Use the PyBullet GUI during training:

```powershell
uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode human --device cuda --episode-seconds 5
```

Accelerate GUI training by removing the real-time render sleep and stepping more physics ticks per SAC action:

```powershell
uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode human --device cuda --episode-seconds 5 --no-real-time-render --frame-skip 4
```

`--episode-seconds 5` limits each episode to 5 seconds of simulated physics time. `direct` mode is much faster for training. `human` mode is useful for visual inspection, but the training loop will run slower because PyBullet rendering and SAC updates share the same process. CUDA accelerates the neural network updates, while PyBullet physics/rendering still runs mostly on the CPU.

Run inference with the best saved SAC model:

```powershell
uv run --extra rl python -m control.reinforcement_learning.src.play_sb3 --model runs\sac\best_model\best_model.zip --vecnormalize runs\sac\vecnormalize.pkl --episodes 5 --render-mode human --device cuda --episode-seconds 5
```

The inference script must use the same observation/reward environment version and the same `vecnormalize.pkl` produced during training.

## Folder Structure

```bash
├─── hardware
│   ├─── 3d_models
│   ├─── BOM
│   ├─── schematics
│   └─── instructions
│
├─── firmware
│   ├─── arduino
│   └─── platformio
│
├─── simulation
│   ├─── urdf
│   ├─── pybullet
│   └─── gazebo
│
├─── control
│   ├─── pid
│   ├─── optimal_control
│   └─── reinforcement_learning
│
└─── docs
    └─── assets
```
### 📂[hardware](hardware)

This folder contains the mechanical design and the electronic schematics as well as the instructions on how to build the rotary pendulum.
It will guide you through the process of 3D printing the parts, choosing the right mechanical and electronic components and assembling the rotary pendulum.

### 📂[firmware](firmware)

This folder contains the microcontroller code that will run on the embedded systems of the rotary pendulum.
It will guide you through the process of setting up the development environment, compiling and uploading the code to the microcontroller.

### 📂[simulation](simulation)

This folder contains the simulation code that will run on the computer. It will simulate the rotary pendulum in a virtual environment, such as the [PyBullet](https://pybullet.org/wordpress/) or [Gazebo](http://gazebosim.org/) simulators.

### 📂[control](control)

This folder contains the control code that will run on the computer. It will implement the control algorithms that will be used to control the rotary pendulum, from model-free to model-based control algorithms.

## Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

If you want to contribute to this project, please read the [CONTRIBUTING.md](CONTRIBUTING.md) file.

## License

Distributed under the **Apache License 2.0**. See [LICENSE](LICENSE) for more information.
