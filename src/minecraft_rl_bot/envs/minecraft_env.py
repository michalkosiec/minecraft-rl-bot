from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from minecraft_rl_bot.config import EnvConfig
from minecraft_rl_bot.instance_manager import MinecraftInstance


class MinecraftGymEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig) -> None:
        super().__init__()
        self.config = config
        self.instance = MinecraftInstance(
            window_id=config.window_id,
            frame_shape=(config.frame_height, config.frame_width, 3),
        )
        self.current_step = 0

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(config.frame_height, config.frame_width, 3),
            dtype=np.uint8,
        )
        self.action_space = gym.spaces.Discrete(8)

    def _reward(self, info: dict[str, Any]) -> float:
        return float(info.get("reward", 0.0))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        _ = options
        self.current_step = 0
        obs = self.instance.reset()
        return obs, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward_from_backend, done, info = self.instance.step(action)
        reward = reward_from_backend + self._reward(info)
        self.current_step += 1
        truncated = self.current_step >= self.config.max_episode_steps
        return obs, reward, done, truncated, info

    def close(self) -> None:
        self.instance.close()
