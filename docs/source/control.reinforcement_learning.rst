control.reinforcement\_learning package
=======================================

Stable-Baselines3 SAC training
------------------------------

The rotary pendulum can be trained with `Soft Actor-Critic (SAC) <https://stable-baselines3.readthedocs.io/en/master/modules/sac.html>`_
using **MuJoCo** (default) with optional domain randomization and SysID-fitted
parameters, then deployed directly to ``RealPendulumEnv``.

.. code-block:: bash

   uv run --extra rl python -m control.reinforcement_learning.src.main_sb3 \
     --sim mujoco --domain-randomization --timesteps 500000 --episode-seconds 5

   uv run --extra rl python -m control.reinforcement_learning.src.play_sb3 \
     --model runs/sac/best_model/best_model.zip --episodes 5 --render-mode human

``best_model/vecnormalize.pkl`` is automatically saved whenever a new best
evaluation model is found so inference always matches the training
normalization statistics.

Subpackages
-----------

.. toctree::
   :maxdepth: 4

   control.reinforcement_learning.Environments

Module contents
---------------

.. automodule:: control.reinforcement_learning
   :members:
   :undoc-members:
   :show-inheritance:
