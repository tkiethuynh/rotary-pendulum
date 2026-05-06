import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ..Environments import PyBulletPendulumEnv as pb
from ..Environments import RealPendulumEnv as real


def make_env(
    is_real: bool,
    port: str,
    baudrate: int,
    render_mode: str,
    frame_skip: int,
    real_time_render: bool,
    episode_seconds: float,
):
    if is_real:
        return real.RealPendulumEnv(
            port,
            baudrate,
            render_mode=render_mode,
            episode_seconds=episode_seconds,
        )
    return pb.PyBulletPendulumEnv(
        render_mode=render_mode,
        frame_skip=frame_skip,
        real_time_render=real_time_render,
        episode_seconds=episode_seconds,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train rotary pendulum with SB3 SAC.")
    parser.add_argument("--real", action="store_true", help="Use real pendulum over serial.")
    parser.add_argument("--port", type=str, default="COM3", help="Serial COM port for real robot.")
    parser.add_argument("--baudrate", type=int, default=115200, help="Serial baudrate for real robot.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total training timesteps.")
    parser.add_argument("--render-mode", type=str, default="human", choices=["human", "direct"], help="PyBullet render mode.")
    parser.add_argument("--log-dir", type=str, default="runs/sac", help="Directory for models/logs.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cpu, cuda, cuda:0.")
    parser.add_argument("--frame-skip", type=int, default=1, help="PyBullet physics steps per RL action.")
    parser.add_argument("--episode-seconds", type=float, default=5.0, help="Maximum episode duration in seconds.")
    parser.add_argument(
        "--real-time-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Throttle PyBullet GUI to real time. Use --no-real-time-render to run faster.",
    )
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="Enable SB3 progress bar (requires rich and tqdm).",
    )
    return parser.parse_args()


def train():
    args = parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = log_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Validate a single environment instance first.
    # For simulation, always validate using DIRECT to avoid opening extra GUI clients.
    check_render_mode = args.render_mode if args.real else "direct"
    check_env_instance = make_env(
        args.real,
        args.port,
        args.baudrate,
        check_render_mode,
        args.frame_skip,
        args.real_time_render,
        args.episode_seconds,
    )
    check_env(check_env_instance, warn=True)
    check_env_instance.close()

    # Train/eval environments must be separate instances.
    train_env = DummyVecEnv(
        [
            lambda: Monitor(
                make_env(
                    args.real,
                    args.port,
                    args.baudrate,
                    args.render_mode,
                    args.frame_skip,
                    args.real_time_render,
                    args.episode_seconds,
                )
            )
        ]
    )
    # Keep eval in DIRECT mode to avoid opening a second PyBullet GUI.
    eval_render_mode = args.render_mode if args.real else "direct"
    eval_env = DummyVecEnv(
        [
            lambda: Monitor(
                make_env(
                    args.real,
                    args.port,
                    args.baudrate,
                    eval_render_mode,
                    args.frame_skip,
                    args.real_time_render,
                    args.episode_seconds,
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

    checkpoint_callback = CheckpointCallback(
        save_freq=25_000,
        save_path=str(log_dir / "checkpoints"),
        name_prefix="sac_rotary_pendulum",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best_model"),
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