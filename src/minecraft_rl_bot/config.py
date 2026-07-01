from dataclasses import dataclass


@dataclass(slots=True)
class EnvConfig:
    window_id: int
    max_episode_steps: int = 2_000
    frame_height: int = 128
    frame_width: int = 128
    action_repeat: int = 1


@dataclass(slots=True)
class TrainConfig:
    num_instances: int = 4
    rollout_steps: int = 2_048
    updates: int = 50
    ppo_epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    learning_rate: float = 3e-4
    hidden_dim: int = 256
    save_every: int = 10
