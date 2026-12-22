"""Train a Stable-Baselines3 SAC agent on MuJoCo, PyBullet, or the real rotary pendulum."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class SaveVecNormalizeCallback(BaseCallback):
    """Persist ``VecNormalize`` stats whenever ``EvalCallback`` saves a new best model."""

    def __init__(self, save_path: Path, mirror_path: Path | None = None, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.save_path = Path(save_path)
        self.mirror_path = Path(mirror_path) if mirror_path is not None else None

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            vec_env.save(str(self.save_path))
            if self.mirror_path is not None:
                self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
                vec_env.save(str(self.mirror_path))
        return True


def make_env(
    is_real: bool,
    port: str,
    baudrate: int,
    render_mode: str | None,
    frame_skip: int,
    real_time_render: bool,
    episode_seconds: float,
    sim: str = "mujoco",
    domain_randomization: bool = False,
    sysid_params_path: str | None = None,
):
    if is_real:
        from ..Environments.RealPendulumEnv import RealPendulumEnv

        return RealPendulumEnv(
            port,
            baudrate,
            render_mode=render_mode,
            episode_seconds=episode_seconds,
        )
    if sim == "pybullet":
        from ..Environments.PyBulletPendulumEnv import PyBulletPendulumEnv

        return PyBulletPendulumEnv(
            render_mode=render_mode or "direct",
            frame_skip=frame_skip,
            real_time_render=real_time_render,
            episode_seconds=episode_seconds,
        )
    from ..Environments.MuJoCoPendulumEnv import MuJoCoPendulumEnv

    return MuJoCoPendulumEnv(
        render_mode=render_mode,
        frame_skip=frame_skip,
        episode_seconds=episode_seconds,
        domain_randomization=domain_randomization,
        sysid_params_path=sysid_params_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train rotary pendulum with SB3 SAC.")
    parser.add_argument("--sim", choices=["mujoco", "pybullet"], default="mujoco", help="Simulation backend.")
    parser.add_argument("--real", action="store_true", help="Use real pendulum over serial.")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0", help="Serial port for real robot.")
    parser.add_argument("--baudrate", type=int, default=921600, help="Serial baudrate for real robot.")
    parser.add_argument("--timesteps", type=int, default=500_000, help="Total training timesteps.")
    parser.add_argument(
        "--render-mode",
        type=str,
        default="direct",
        choices=["human", "direct", "rgb_array"],
        help="Simulator render mode.",
    )
    parser.add_argument("--log-dir", type=str, default="runs/sac", help="Directory for models/logs.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cpu, cuda, cuda:0.")
    parser.add_argument("--frame-skip", type=int, default=2, help="Physics steps per RL action.")
    parser.add_argument("--episode-seconds", type=float, default=5.0, help="Maximum episode duration in seconds.")
    parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="Enable per-episode physics/latency/noise domain randomization (MuJoCo).",
    )
    parser.add_argument(
        "--sysid-params",
        type=str,
        default=None,
        help="Optional path to SysID-fitted JSON parameters (MuJoCo).",
    )
    parser.add_argument(
        "--real-time-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Throttle PyBullet GUI to real time.",
    )
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="Enable SB3 progress bar (requires rich and tqdm).",
    )
    return parser.parse_args()


def _normalize_render_mode(sim: str, mode: str) -> str | None:
    if sim == "mujoco" and mode == "direct":
        return None
    return mode


def train() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = log_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)

    train_render_mode = _normalize_render_mode(args.sim, args.render_mode)
    headless_mode = _normalize_render_mode(args.sim, "direct")

    # Validate a single headless environment instance first.
    check_env_instance = make_env(
        args.real,
        args.port,
        args.baudrate,
        train_render_mode if args.real else headless_mode,
        args.frame_skip,
        args.real_time_render,
        args.episode_seconds,
        sim=args.sim,
        domain_randomization=args.domain_randomization,
        sysid_params_path=args.sysid_params,
    )
    check_env(check_env_instance, warn=True)
    check_env_instance.close()

    train_env = DummyVecEnv(
        [
            lambda: Monitor(
                make_env(
                    args.real,
                    args.port,
                    args.baudrate,
                    train_render_mode,
                    args.frame_skip,
                    args.real_time_render,
                    args.episode_seconds,
                    sim=args.sim,
                    domain_randomization=args.domain_randomization,
                    sysid_params_path=args.sysid_params,
                )
            )
        ]
    )
    eval_env = DummyVecEnv(
        [
            lambda: Monitor(
                make_env(
                    args.real,
                    args.port,
                    args.baudrate,
                    train_render_mode if args.real else headless_mode,
                    args.frame_skip,
                    args.real_time_render,
                    args.episode_seconds,
                    sim=args.sim,
                    domain_randomization=False,
                    sysid_params_path=args.sysid_params,
                )
            )
        ]
    )

    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        ent_coef="auto",
        tensorboard_log=str(tb_dir),
        verbose=1,
        seed=args.seed,
        device=args.device,
    )

    best_model_dir = log_dir / "best_model"
    save_vec_cb = SaveVecNormalizeCallback(
        save_path=best_model_dir / "vecnormalize.pkl",
        mirror_path=log_dir / "vecnormalize.pkl",
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=25_000,
        save_path=str(log_dir / "checkpoints"),
        name_prefix="sac_rotary_pendulum",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=save_vec_cb,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_dir / "eval"),
        eval_freq=10_000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    model.learn(
        total_timesteps=args.timesteps,
        log_interval=10,
        progress_bar=args.progress_bar,
        callback=CallbackList([checkpoint_callback, eval_callback]),
        tb_log_name="SAC",
    )

    model.save(str(log_dir / "sac_rotary_pendulum_final"))
    model.save_replay_buffer(str(log_dir / "sac_rotary_pendulum_replay_buffer.pkl"))
    train_env.save(str(log_dir / "vecnormalize.pkl"))

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    train()
