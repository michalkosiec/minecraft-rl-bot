from __future__ import annotations

import numpy as np
import torch
from torch import nn


class PolicyValueNet(nn.Module):
    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int, hidden_dim: int = 256) -> None:
        super().__init__()
        c = obs_shape[2]
        h = obs_shape[0]
        w = obs_shape[1]
        flat_dim = c * h * w

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.dtype != torch.float32:
            obs = obs.float()
        if obs.max() > 1:
            obs = obs / 255.0
        features = self.encoder(obs)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tensor_obs = torch.from_numpy(obs).to(device=device)
        logits, value = self.forward(tensor_obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logprob = dist.log_prob(action)
        return (
            action.cpu().numpy(),
            logprob.cpu().numpy(),
            value.cpu().numpy(),
        )
