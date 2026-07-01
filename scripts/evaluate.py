from __future__ import annotations

import argparse

import numpy as np
import torch

from minecraft_rl_bot.config import EnvConfig
from minecraft_rl_bot.envs.minecraft_env import MinecraftGymEnv
from minecraft_rl_bot.training.network import PolicyValueNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one policy evaluation episode.")
    parser.add_argument("--window-id", type=int, default=1)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = MinecraftGymEnv(EnvConfig(window_id=args.window_id, max_episode_steps=args.max_steps))
    obs, _ = env.reset()

    obs_shape = tuple(env.observation_space.shape)
    n_actions = int(env.action_space.n)
    model = PolicyValueNet(obs_shape=obs_shape, n_actions=n_actions)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    total_reward = 0.0
    for _ in range(args.max_steps):
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(np.expand_dims(obs, axis=0)))
            action = int(torch.argmax(logits, dim=-1).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    env.close()
    print(f"Episode reward: {total_reward:.3f}")


if __name__ == "__main__":
    main()
