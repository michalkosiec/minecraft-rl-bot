from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minecraft_rl_bot.config import EnvConfig, TrainConfig
from minecraft_rl_bot.envs.vector_env import make_vector_env
from minecraft_rl_bot.training.network import PolicyValueNet


@dataclass(slots=True)
class RolloutBatch:
    obs: np.ndarray
    actions: np.ndarray
    old_logprobs: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray


def _compute_returns_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps, n_envs = rewards.shape
    advantages = np.zeros((steps, n_envs), dtype=np.float32)
    last_gae_lam = np.zeros(n_envs, dtype=np.float32)

    for t in reversed(range(steps)):
        non_terminal = 1.0 - dones[t].astype(np.float32)
        next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        last_gae_lam = delta + gamma * gae_lambda * non_terminal * last_gae_lam
        advantages[t] = last_gae_lam

    returns = advantages + values[:-1]
    return returns, advantages


def _save_checkpoint(model: nn.Module, update_idx: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"policy_update_{update_idx:05d}.pt"
    torch.save(model.state_dict(), checkpoint_path)


def _iterate_minibatches(batch_size: int, minibatch_size: int) -> np.ndarray:
    indices = np.random.permutation(batch_size)
    for start in range(0, batch_size, minibatch_size):
        yield indices[start : start + minibatch_size]


def train_ppo(
    train_config: TrainConfig,
    env_config: EnvConfig,
    window_ids: list[int],
    checkpoint_dir: str = "checkpoints",
) -> None:
    if len(window_ids) != train_config.num_instances:
        raise ValueError("window_ids length must match train_config.num_instances")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_vector_env(window_ids, env_config)
    try:
        obs, _ = env.reset()
        n_actions = int(env.single_action_space.n)
        obs_shape = tuple(env.single_observation_space.shape)
        model = PolicyValueNet(obs_shape=obs_shape, n_actions=n_actions, hidden_dim=train_config.hidden_dim)
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)

        n_steps = train_config.rollout_steps
        n_envs = train_config.num_instances

        for update in range(train_config.updates):
            obs_buf = np.zeros((n_steps, n_envs, *obs_shape), dtype=np.uint8)
            actions_buf = np.zeros((n_steps, n_envs), dtype=np.int64)
            logprobs_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
            rewards_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
            dones_buf = np.zeros((n_steps, n_envs), dtype=bool)
            values_buf = np.zeros((n_steps + 1, n_envs), dtype=np.float32)

            for step in range(n_steps):
                obs_buf[step] = obs
                actions, logprobs, values = model.act(obs, device=device)
                actions_buf[step] = actions
                logprobs_buf[step] = logprobs
                values_buf[step] = values

                next_obs, rewards, terminated, truncated, _ = env.step(actions)
                dones = np.logical_or(terminated, truncated)
                rewards_buf[step] = rewards
                dones_buf[step] = dones
                obs = next_obs

            _, _, last_values = model.act(obs, device=device)
            values_buf[-1] = last_values

            returns, advantages = _compute_returns_advantages(
                rewards=rewards_buf,
                values=values_buf,
                dones=dones_buf,
                gamma=train_config.gamma,
                gae_lambda=train_config.gae_lambda,
            )

            batch = RolloutBatch(
                obs=obs_buf.reshape((-1, *obs_shape)),
                actions=actions_buf.reshape(-1),
                old_logprobs=logprobs_buf.reshape(-1),
                returns=returns.reshape(-1),
                advantages=advantages.reshape(-1),
            )

            adv = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            obs_tensor = torch.from_numpy(batch.obs).to(device=device)
            actions_tensor = torch.from_numpy(batch.actions).to(device=device)
            old_logprobs_tensor = torch.from_numpy(batch.old_logprobs).to(device=device)
            returns_tensor = torch.from_numpy(batch.returns).to(device=device)
            advantages_tensor = torch.from_numpy(adv).to(device=device)

            batch_size = obs_tensor.shape[0]
            minibatch_size = min(train_config.minibatch_size, batch_size)

            for _epoch in range(train_config.ppo_epochs):
                for mb_idx in _iterate_minibatches(batch_size, minibatch_size):
                    mb_obs = obs_tensor[mb_idx]
                    mb_actions = actions_tensor[mb_idx]
                    mb_old_logprobs = old_logprobs_tensor[mb_idx]
                    mb_returns = returns_tensor[mb_idx]
                    mb_advantages = advantages_tensor[mb_idx]

                    logits, values = model(mb_obs)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logprobs = dist.log_prob(mb_actions)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - mb_old_logprobs)
                    clipped_ratio = torch.clamp(
                        ratio,
                        1.0 - train_config.clip_coef,
                        1.0 + train_config.clip_coef,
                    )
                    policy_loss = -torch.min(
                        ratio * mb_advantages,
                        clipped_ratio * mb_advantages,
                    ).mean()
                    value_loss = nn.functional.mse_loss(values, mb_returns)
                    loss = (
                        policy_loss
                        + train_config.value_coef * value_loss
                        - train_config.entropy_coef * entropy
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            if (update + 1) % train_config.save_every == 0:
                _save_checkpoint(model, update + 1, Path(checkpoint_dir))
    finally:
        env.close()
