# MuJoCo Simulation

`rotary_pendulum.xml` is the primary simulation model, converted from
`simulation/urdf/Rotary_Pendulum_URDF.urdf` using the existing STL meshes in
`simulation/urdf/meshes/`.

Key properties (derived from the CAD inertias in SI units):

- Pendulum mass (`Holder_Bar_Cylinder_v31` + `Steel_Bar_6mm_v31`): `0.0591 kg`
- Effective CoM length from pivot: `0.0599 m`
- Moment of inertia about `pendulum_joint`: `4.336e-4 kg*m^2`
- Downward equilibrium offset: `bar_compensation_angle = -0.262161 rad`
  (`bar_angle = normalize_angle(qpos[pendulum_joint] + bar_compensation_angle) = 0` hangs straight down)
- Natural small-oscillation period: `~0.70 s`

Use `control.reinforcement_learning.Environments.MuJoCoPendulumEnv` for RL
training, classical control evaluation, and SysID parameter fitting.
