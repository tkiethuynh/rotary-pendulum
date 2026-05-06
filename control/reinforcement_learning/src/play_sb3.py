import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .main_sb3 import make_env


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with a trained SB3 SAC rotary pendulum model.")
    parser.add_argument("--model", type=str, default="runs/sac/best_model/best_model.zip", help="Path to SAC model zip.")
    parser.add_argument("--vecnormalize", type=str, default="runs/sac/vecnormalize.pkl", help="Path to VecNormalize stats.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run.")
    parser.add_argument("--render-mode", type=str, default="human", choices=["human", "direct"], help="PyBullet render mode.")
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cpu, cuda, cuda:0.")
    parser.add_argument("--frame-skip", type=int, default=1, help="PyBullet physics steps per policy action.")
    parser.add_argument("--episode-seconds", type=float, default=5.0, help="Maximum episode duration in seconds.")
    parser.add_argument(
        "--real-time-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Throttle PyBullet GUI to real time.",
    )
    parser.add_argument("--real", action="store_true", help="Use real pendulum over serial.")
    parser.add_argument("--port", type=str, default="COM3", help="Serial COM port for real robot.")
    parser.add_argument("--baudrate", type=int, default=115200, help="Serial baudrate for real robot.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy actions instead of deterministic inference.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    vecnormalize_path = Path(args.vecnormalize)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not vecnormalize_path.exists():
        raise FileNotFoundError(f"VecNormalize stats not found: {vecnormalize_path}")

    env = DummyVecEnv(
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
    env = VecNormalize.load(str(vecnormalize_path), env)
    env.training = False
    env.norm_reward = False

    model = SAC.load(str(model_path), env=env, device=args.device)

    deterministic = not args.stochastic
    for episode_idx in range(args.episodes):
        obs = env.reset()
        done = False
        episode_reward = 0.0
        episode_steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, rewards, dones, infos = env.step(action)
            episode_reward += float(rewards[0])
            episode_steps += 1
            done = bool(dones[0])

        print(f"Episode {episode_idx + 1}: reward={episode_reward:.3f}, steps={episode_steps}, info={infos[0]}")

    env.close()


if __name__ == "__main__":
    main()
