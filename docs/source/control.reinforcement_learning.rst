control.reinforcement\_learning package
=======================================

Stable-Baselines3 SAC training
------------------------------

The rotary pendulum simulation can be trained with `Soft Actor-Critic (SAC) <https://stable-baselines3.readthedocs.io/en/master/modules/sac.html>`_ from Stable-Baselines3.

The PyBullet environment exposes:

- a continuous one-dimensional action space in ``[-1, 1]`` that is scaled to motor speed percentage;
- a five-dimensional observation: ``sin(theta)``, ``cos(theta)``, normalized pendulum angular velocity, normalized motor angle, and normalized motor angular velocity;
- a Gymnasium-compatible API for SB3.

The swing-up reward is shaped for a Furuta/rotary pendulum:

- reward increases with pendulum height, from hanging down to upright;
- excessive pendulum speed is penalized lightly so the agent can still build swing-up energy;
- motor angle, motor speed, and action magnitude are softly penalized;
- hitting the motor travel limit receives an additional penalty and ends the episode;
- staying near upright with low velocity receives a small balance bonus.

The SAC entrypoint is:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode direct --device cuda --episode-seconds 5

Use ``--render-mode direct`` for fast training. Use ``--render-mode human`` to visualize PyBullet while training:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode human --device cuda --episode-seconds 5

By default, GUI rendering is throttled near real time. To accelerate visible simulation, disable real-time render sleeping and optionally step several PyBullet physics ticks for each SAC action:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --timesteps 1000000 --render-mode human --device cuda --episode-seconds 5 --no-real-time-render --frame-skip 4

``--episode-seconds`` limits each PyBullet episode by simulated physics time. For example, with a 240 Hz physics timestep and ``--frame-skip 4``, a 5 second episode lasts 300 SAC environment steps. CUDA accelerates PyTorch/SAC neural network updates. PyBullet physics and GUI rendering still run mostly on the CPU, so ``--render-mode direct`` remains the fastest training mode.

The trainer supports these important options:

- ``--device auto|cpu|cuda|cuda:0`` selects the PyTorch device.
- ``--render-mode direct|human`` selects headless or GUI PyBullet simulation.
- ``--frame-skip`` controls how many PyBullet physics steps are advanced per RL action.
- ``--episode-seconds`` controls the maximum episode duration.
- ``--real-time-render`` and ``--no-real-time-render`` enable or disable GUI sleep throttling.
- ``--real`` switches from the PyBullet environment to the serial real-robot environment.
- ``--port`` and ``--baudrate`` configure the real-robot serial connection.
- ``--progress-bar`` enables the SB3 progress bar.
- ``--log-dir`` controls where checkpoints, TensorBoard logs, replay buffer, and normalization statistics are saved.

Training outputs are written to ``runs/sac`` by default:

- ``checkpoints/`` contains periodic model checkpoints, replay buffers, and VecNormalize statistics.
- ``best_model/`` contains the best evaluated model.
- ``tensorboard/`` contains TensorBoard logs.
- ``sac_rotary_pendulum_final.zip`` is the final model.
- ``vecnormalize.pkl`` stores observation/reward normalization state and must be reused for evaluation.

Inference
---------

Run the best saved model in the PyBullet GUI:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.play_sb3 --model runs\sac\best_model\best_model.zip --vecnormalize runs\sac\vecnormalize.pkl --episodes 5 --render-mode human --device cuda --episode-seconds 5

Run a specific checkpoint:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.play_sb3 --model runs\sac\checkpoints\sac_rotary_pendulum_125000_steps.zip --vecnormalize runs\sac\vecnormalize.pkl --episodes 5 --render-mode human --device cuda --episode-seconds 5

The inference script loads ``vecnormalize.pkl`` in evaluation mode. Models trained before an observation-space or reward change are not compatible with newer environments and should be retrained.

For real hardware:

.. code-block:: powershell

   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 --real --port COM3 --baudrate 115200 --timesteps 300000 --device cuda --episode-seconds 5

Subpackages
-----------

.. toctree::
   :maxdepth: 4

   control.reinforcement_learning.DQN
   control.reinforcement_learning.Environments

Module contents
---------------

.. automodule:: control.reinforcement_learning
   :members:
   :undoc-members:
   :show-inheritance:
