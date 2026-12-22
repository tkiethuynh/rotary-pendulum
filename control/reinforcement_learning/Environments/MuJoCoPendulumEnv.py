"""Gymnasium environment for the rotary pendulum simulated in MuJoCo."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .common import PendulumParams, build_observation, compute_reward, normalize_angle

DEFAULT_MJCF_PATH = (
    Path(__file__).resolve().parents[3] / "simulation" / "mujoco" / "rotary_pendulum.xml"
)

# Exact static-equilibrium offsets derived from the URDF CAD inertias / geometry.
# At qpos[pendulum_joint] = -BAR_COMPENSATION_ANGLE, bar_angle = 0 (hanging straight down).
DEFAULT_BAR_COMPENSATION_ANGLE = -0.262161
DEFAULT_MOTOR_COMPENSATION_ANGLE = 0.0


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Ranges for per-episode sim-to-real domain randomization."""

    mass_scale: tuple[float, float] = (0.90, 1.10)
    inertia_scale: tuple[float, float] = (0.85, 1.15)
    pendulum_damping: tuple[float, float] = (1e-4, 2e-3)
    pendulum_frictionloss: tuple[float, float] = (0.0, 1e-3)
    motor_accel_rad_s2: tuple[float, float] = (50.0, 110.0)
    latency_steps: tuple[int, int] = (0, 2)
    bar_angle_noise_std: float = 0.005  # rad
    bar_vel_noise_std: float = 0.05  # rad/s


def _ramp_velocity(current: float, target: float, max_accel: float, dt: float) -> float:
    max_delta = max_accel * dt
    delta = target - current
    if delta > max_delta:
        return current + max_delta
    if delta < -max_delta:
        return current - max_delta
    return target


class MuJoCoPendulumEnv(gym.Env):
    """MuJoCo Furuta rotary pendulum with stepper accel ramp, latency, and DR."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        mjcf_path: str | Path | None = None,
        render_mode: str | None = None,
        frame_skip: int = 2,
        episode_seconds: float = 5.0,
        latency_steps: int = 1,
        domain_randomization: bool = False,
        dr_config: DomainRandomizationConfig | None = None,
        sysid_params_path: str | Path | None = None,
        params: PendulumParams | None = None,
        bar_compensation_angle: float = DEFAULT_BAR_COMPENSATION_ANGLE,
        motor_compensation_angle: float = DEFAULT_MOTOR_COMPENSATION_ANGLE,
    ) -> None:
        super().__init__()

        self.mjcf_path = Path(mjcf_path) if mjcf_path is not None else DEFAULT_MJCF_PATH
        if not self.mjcf_path.exists():
            raise FileNotFoundError(f"MJCF model not found: {self.mjcf_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)

        self.motor_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "motor_joint")
        self.pendulum_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")
        self.holder_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Holder_Bar_Cylinder_v31")
        self.bar_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Steel_Bar_6mm_v31")
        self.actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_vel")

        self.motor_qpos_adr = int(self.model.jnt_qposadr[self.motor_joint_id])
        self.motor_dof_adr = int(self.model.jnt_dofadr[self.motor_joint_id])
        self.pendulum_qpos_adr = int(self.model.jnt_qposadr[self.pendulum_joint_id])
        self.pendulum_dof_adr = int(self.model.jnt_dofadr[self.pendulum_joint_id])

        # Snapshot nominal values for clean DR / SysID resets.
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_dof_damping = self.model.dof_damping.copy()
        self._nominal_dof_frictionloss = self.model.dof_frictionloss.copy()

        self.params = params if params is not None else PendulumParams()
        self.bar_compensation_angle = float(bar_compensation_angle)
        self.motor_compensation_angle = float(motor_compensation_angle)

        self.physics_timestep = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(frame_skip))
        self.control_dt = self.physics_timestep * self.frame_skip
        self.episode_seconds = max(self.control_dt, float(episode_seconds))
        self.maxIter = int(np.ceil(self.episode_seconds / self.control_dt))

        self.domain_randomization = bool(domain_randomization)
        self.dr_config = dr_config if dr_config is not None else DomainRandomizationConfig()

        self.nominal_latency_steps = max(0, int(latency_steps))
        self.active_latency_steps = self.nominal_latency_steps
        self.active_motor_accel = self.params.max_motor_accel
        self._action_queue: deque[float] = deque([0.0] * (self.active_latency_steps + 1))
        self._motor_cmd_vel = 0.0

        self.render_mode = render_mode
        self._renderer: mujoco.Renderer | None = None
        self._viewer = None

        self.name = "MuJoCoPendulum"
        self.nbJoint = 1
        self.num_state = 5
        self.action = 0.0
        self.omega_max = self.params.omega_max
        self.motor_angle_limit_rad = self.params.motor_angle_limit_rad
        self.max_motor_speed = self.params.max_motor_speed

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_state,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.state = np.zeros(self.num_state, dtype=np.float32)
        self.barAngle = 0.0
        self.barAngularVelocity = 0.0
        self.motorAngle = 0.0
        self.motorAngularVelocity = 0.0
        self.out_of_range = False
        self.terminated = False
        self.truncated = False
        self.iterCount = 0
        self.episode_reward = 0.0
        self.episode_angles: list[float] = []
        self.info: dict = {}

        if sysid_params_path is not None:
            self.load_sysid_params(sysid_params_path)

    def apply_physics_params(
        self,
        *,
        damping: float | None = None,
        frictionloss: float | None = None,
        inertia_scale: float = 1.0,
        mass_scale: float = 1.0,
        motor_accel_rad_s2: float | None = None,
        latency_steps: int | None = None,
    ) -> None:
        """Apply physical parameters (e.g., from SysID) to the pendulum joint/bodies."""
        for body_id in (self.holder_body_id, self.bar_body_id):
            self.model.body_mass[body_id] = self._nominal_body_mass[body_id] * float(mass_scale)
            self.model.body_inertia[body_id] = self._nominal_body_inertia[body_id] * float(inertia_scale)
        if damping is not None:
            self.model.dof_damping[self.pendulum_dof_adr] = max(0.0, float(damping))
        if frictionloss is not None:
            self.model.dof_frictionloss[self.pendulum_dof_adr] = max(0.0, float(frictionloss))
        if motor_accel_rad_s2 is not None:
            self.active_motor_accel = max(1.0, float(motor_accel_rad_s2))
        if latency_steps is not None:
            self.nominal_latency_steps = max(0, int(latency_steps))
            self.active_latency_steps = self.nominal_latency_steps
        mujoco.mj_setConst(self.model, self.data)

    def load_sysid_params(self, path: str | Path) -> dict:
        """Load SysID-fitted JSON parameters produced by ``control.sysid.fit_mujoco``."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.apply_physics_params(
            damping=data.get("damping"),
            frictionloss=data.get("frictionloss"),
            inertia_scale=data.get("inertia_scale", 1.0),
            mass_scale=data.get("mass_scale", 1.0),
            motor_accel_rad_s2=data.get("motor_accel_rad_s2"),
            latency_steps=data.get("latency_steps"),
        )
        return data

    def _randomize_domain(self) -> None:
        cfg = self.dr_config
        mass_scale = float(self.np_random.uniform(*cfg.mass_scale))
        inertia_scale = float(self.np_random.uniform(*cfg.inertia_scale))
        damping = float(self.np_random.uniform(*cfg.pendulum_damping))
        frictionloss = float(self.np_random.uniform(*cfg.pendulum_frictionloss))
        motor_accel = float(self.np_random.uniform(*cfg.motor_accel_rad_s2))
        lat_low, lat_high = cfg.latency_steps
        latency = int(self.np_random.integers(lat_low, lat_high + 1))

        for body_id in (self.holder_body_id, self.bar_body_id):
            self.model.body_mass[body_id] = self._nominal_body_mass[body_id] * mass_scale
            self.model.body_inertia[body_id] = self._nominal_body_inertia[body_id] * inertia_scale
        self.model.dof_damping[self.pendulum_dof_adr] = damping
        self.model.dof_frictionloss[self.pendulum_dof_adr] = frictionloss
        self.active_motor_accel = motor_accel
        self.active_latency_steps = latency
        mujoco.mj_setConst(self.model, self.data)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)

        mode = "random"
        if options is not None:
            mode = str(options.get("mode", "random"))

        if self.domain_randomization:
            self._randomize_domain()
        else:
            self.active_latency_steps = self.nominal_latency_steps
            self.active_motor_accel = self.params.max_motor_accel

        mujoco.mj_resetData(self.model, self.data)

        if mode == "random":
            bar_angle = float(self.np_random.uniform(-np.pi, np.pi))
            bar_vel = float(self.np_random.uniform(-self.omega_max, self.omega_max))
            motor_angle_rad = 0.0
        elif mode == "home":
            bar_angle = float(options.get("bar_angle", 0.0)) if options else 0.0
            bar_vel = float(options.get("bar_vel", 0.0)) if options else 0.0
            motor_angle_rad = float(options.get("motor_angle_rad", 0.0)) if options else 0.0
        elif mode == "upright":
            bar_angle = float(options.get("bar_angle", np.pi)) if options else np.pi
            bar_vel = float(options.get("bar_vel", 0.0)) if options else 0.0
            motor_angle_rad = float(options.get("motor_angle_rad", 0.0)) if options else 0.0
        else:
            raise ValueError(f"Unsupported reset mode: {mode!r}")

        self.data.qpos[self.pendulum_qpos_adr] = bar_angle - self.bar_compensation_angle
        self.data.qvel[self.pendulum_dof_adr] = bar_vel
        self.data.qpos[self.motor_qpos_adr] = motor_angle_rad - self.motor_compensation_angle
        self.data.qvel[self.motor_dof_adr] = 0.0
        self.data.ctrl[self.actuator_id] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._motor_cmd_vel = 0.0
        self._action_queue = deque([0.0] * (self.active_latency_steps + 1))

        self.episode_angles = []
        self.episode_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.iterCount = 0

        self.state, self.motorAngle, self.terminated = self.get_state(add_noise=self.domain_randomization)
        self.info = {"episode": {"r": 0.0, "l": 0}, "sim_time": 0.0}
        return self.state.astype(np.float32), self.info

    def step(self, action):
        action_normalized = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        self.action = action_normalized

        # Apply action latency FIFO queue.
        self._action_queue.append(action_normalized)
        delayed_action = self._action_queue.popleft()
        target_motor_vel = delayed_action * self.params.max_motor_speed

        for _ in range(self.frame_skip):
            self._motor_cmd_vel = _ramp_velocity(
                self._motor_cmd_vel, target_motor_vel, self.active_motor_accel, self.physics_timestep
            )
            self.data.ctrl[self.actuator_id] = self._motor_cmd_vel
            mujoco.mj_step(self.model, self.data)

        self.state, self.motorAngle, self.terminated = self.get_state(add_noise=self.domain_randomization)
        self.episode_angles.append(float(self.state[1]))

        reward = self.calculate_reward(self.state, action_normalized)
        self.episode_reward += reward
        self.iterCount += 1

        if self.iterCount >= self.maxIter:
            self.truncated = True

        self.info = {
            "episode": {"r": self.episode_reward, "l": self.iterCount},
            "sim_time": self.iterCount * self.control_dt,
        }

        if self.render_mode == "human":
            self.render()

        return self.state.astype(np.float32), reward, self.terminated, self.truncated, self.info

    def get_state(self, add_noise: bool = False) -> tuple[np.ndarray, float, bool]:
        raw_bar_angle = float(self.data.qpos[self.pendulum_qpos_adr]) + self.bar_compensation_angle
        raw_bar_vel = float(self.data.qvel[self.pendulum_dof_adr])
        motor_angle_rad = float(self.data.qpos[self.motor_qpos_adr]) + self.motor_compensation_angle
        motor_vel_rad = float(self.data.qvel[self.motor_dof_adr])

        if add_noise:
            raw_bar_angle += float(self.np_random.normal(0.0, self.dr_config.bar_angle_noise_std))
            raw_bar_vel += float(self.np_random.normal(0.0, self.dr_config.bar_vel_noise_std))

        bar_angle = normalize_angle(raw_bar_angle)
        self.out_of_range = bool(abs(motor_angle_rad) > self.motor_angle_limit_rad)
        self.barAngle = bar_angle
        self.barAngularVelocity = raw_bar_vel
        self.motorAngle = float(np.rad2deg(motor_angle_rad))
        self.motorAngularVelocity = motor_vel_rad

        obs = build_observation(
            bar_angle=bar_angle,
            bar_angular_velocity=raw_bar_vel,
            motor_angle_rad=motor_angle_rad,
            motor_angular_velocity_rad=motor_vel_rad,
            params=self.params,
        )
        return obs, self.motorAngle, self.out_of_range

    def calculate_reward(self, state: np.ndarray, action_normalized: float = 0.0) -> float:
        return compute_reward(state, action_normalized=action_normalized, out_of_range=self.out_of_range)

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="front")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer

                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
