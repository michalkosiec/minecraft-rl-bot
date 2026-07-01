from __future__ import annotations

import argparse

from minecraft_rl_bot.config import EnvConfig, TrainConfig
from minecraft_rl_bot.training.ppo import train_ppo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on multiple Minecraft instances.")
    parser.add_argument("--instances", type=int, default=4, help="Number of Minecraft instances.")
    parser.add_argument("--start-window-id", type=int, default=1, help="Starting window id.")
    parser.add_argument("--steps", type=int, default=2048, help="Rollout steps per update.")
    parser.add_argument("--updates", type=int, default=50, help="Number of PPO updates.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    window_ids = [args.start_window_id + i for i in range(args.instances)]

    env_cfg = EnvConfig(window_id=window_ids[0])
    train_cfg = TrainConfig(
        num_instances=args.instances,
        rollout_steps=args.steps,
        updates=args.updates,
    )
    train_ppo(
        train_config=train_cfg,
        env_config=env_cfg,
        window_ids=window_ids,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
