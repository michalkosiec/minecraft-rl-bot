from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class MinecraftInstance:
    """
    Adapter for one Minecraft process.

    Replace the internals with your real backend (e.g. rmc-env bindings).
    """

    window_id: int
    frame_shape: tuple[int, int, int]

    def reset(self) -> np.ndarray:
        return np.zeros(self.frame_shape, dtype=np.uint8)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        _ = action
        obs = np.zeros(self.frame_shape, dtype=np.uint8)
        reward = 0.0
        done = False
        info: dict[str, Any] = {}
        return obs, reward, done, info

    def close(self) -> None:
        return None


class MinecraftInstanceManager:
    def __init__(self, window_ids: list[int], frame_shape: tuple[int, int, int]) -> None:
        if not window_ids:
            raise ValueError("window_ids must not be empty")
        self.instances = [MinecraftInstance(window_id=w, frame_shape=frame_shape) for w in window_ids]

    def __len__(self) -> int:
        return len(self.instances)

    def close(self) -> None:
        for instance in self.instances:
            instance.close()
