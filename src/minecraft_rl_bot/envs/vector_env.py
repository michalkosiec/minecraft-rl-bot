from __future__ import annotations

import gymnasium as gym

from minecraft_rl_bot.config import EnvConfig
from minecraft_rl_bot.envs.minecraft_env import MinecraftGymEnv


def _build_single_env(config: EnvConfig) -> gym.Env:
    return MinecraftGymEnv(config=config)


def make_vector_env(window_ids: list[int], base_config: EnvConfig) -> gym.vector.VectorEnv:
    env_fns = []
    for window_id in window_ids:
        cfg = EnvConfig(
            window_id=window_id,
            max_episode_steps=base_config.max_episode_steps,
            frame_height=base_config.frame_height,
            frame_width=base_config.frame_width,
            action_repeat=base_config.action_repeat,
        )
        env_fns.append(lambda cfg=cfg: _build_single_env(cfg))
    return gym.vector.AsyncVectorEnv(env_fns)
