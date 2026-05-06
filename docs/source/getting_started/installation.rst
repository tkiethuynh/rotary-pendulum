Installation
------------

In the following sections I will guide you through the installation process of the required components
for this project. From the python dependencies (for running the simulation and controlling the robot)
to the set-up of the microcontroller firmware development.

If you would like to jump straight to the building and assembling of the robot and then come back later,
you can do so by skipping to the :ref:`bill of materials <bom>` section.

Prerequisites
^^^^^^^^^^^^^

- `Python 3.10 <https://www.python.org/downloads/>`_
- `uv <https://docs.astral.sh/uv/>`_
- `Git <https://git-scm.com/downloads>`_
- `Arduino IDE <https://www.arduino.cc/en/software>`_ or `PlatformIO <https://platformio.org/install/ide?install=vscode>`_
- `Visual Studio Code <https://code.visualstudio.com/download>`_ or IDE of your choice

External dependencies
^^^^^^^^^^^^^^^^^^^^^

Windows
+++++++

If you plan to simulate the rotary pendulum on your PC, for example using PyBullet, you will need to install `Build Tools for Visual Studio 2022 <https://aka.ms/vs/17/release/vs_BuildTools.exe>`_. Make sure to select the **C++ build tools** option.

You can as well install them in one go using `winget <https://docs.microsoft.com/en-us/windows/package-manager/winget/>`_ in the command line:

.. code-block:: bash

   # Windows 10 SDK
   winget install Microsoft.VisualStudio.2022.BuildTools --force --override "--wait --passive --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows10SDK"

   # Windows 11 SDK
   winget install Microsoft.VisualStudio.2022.BuildTools --force --override "--wait --passive --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.22000"

Linux
++++++

You don't need to install any external dependencies.

Clone the repository
^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/PeriniM/Rotary-Pendulum-RL.git
   cd Rotary-Pendulum-RL

Install the dependencies
^^^^^^^^^^^^^^^^^^^^^^^^

Python dependencies are managed with **uv** and **pyproject.toml**. From the repository root, run:

.. code-block:: powershell

   uv sync

This installs the base simulation/control dependencies. Stable-Baselines3, PyTorch, TensorFlow, and Sphinx are optional extras:

.. code-block:: powershell

   # RL training stack: Stable-Baselines3 + CUDA PyTorch
   uv sync --extra rl

   # Older DQN/TensorFlow stack
   uv sync --extra tensorflow

   # Documentation build stack
   uv sync --extra docs

The project currently targets Python 3.10 because TensorFlow 2.10.1 is used for the older DQN code and is not available for newer Windows Python versions.

GPU acceleration
^^^^^^^^^^^^^^^^

Stable-Baselines3 uses PyTorch. On a CUDA-capable NVIDIA GPU, verify that the driver and CUDA toolkit are visible:

.. code-block:: powershell

   nvidia-smi
   nvcc --version

The ``rl`` extra is configured for the CUDA 11.8 PyTorch wheels:

.. code-block:: powershell

   uv sync --extra rl

Verify that PyTorch sees the GPU:

.. code-block:: powershell

   uv run --extra rl python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"

Test the installation
^^^^^^^^^^^^^^^^^^^^^

- Let's test if the pybullet installation was successful. Run the following command:

    .. code-block:: bash

       uv run python ./simulation/pybullet/main.py

- Let's test if the modules works. Run the following command:

    .. code-block:: bash

       uv run python -m control.reinforcement_learning.src.main
       # or
       uv run python -m control.pid.src.main

- Verify the SAC training entrypoint:

    .. code-block:: powershell

       uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --help