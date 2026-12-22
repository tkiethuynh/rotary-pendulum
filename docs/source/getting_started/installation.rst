Installation
------------

Prerequisites
^^^^^^^^^^^^^

- `Python 3.10+ <https://www.python.org/downloads/>`_
- `uv <https://docs.astral.sh/uv/>`_
- `Git <https://git-scm.com/downloads>`_
- `PlatformIO <https://platformio.org/install/ide?install=vscode>`_ (for flashing the ESP32)

Clone the repository
^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/PeriniM/Rotary-Pendulum-RL.git
   cd Rotary-Pendulum-RL

Install dependencies
^^^^^^^^^^^^^^^^^^^^

Dependencies are managed cross-platform with **uv** and ``pyproject.toml``:

.. code-block:: bash

   # Base simulation (MuJoCo), classical control, and SysID
   uv sync

   # Reinforcement learning (Stable-Baselines3 + PyTorch)
   uv sync --extra rl

   # Development tools (pytest + ruff)
   uv sync --extra dev

   # Documentation build
   uv sync --extra docs

   # Optional legacy PyBullet simulator
   uv sync --extra pybullet

Verify installation
^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   uv run pytest -v
   uv run python -m control.pid.src.main --env mujoco --episode-seconds 5
   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --help
