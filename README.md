# minecraft-rl-bot

Python scaffold for reinforcement learning in Minecraft with:

- multi-instance environment orchestration
- Gymnasium-compatible environment wrappers
- PyTorch policy/value network and PPO-style training loop

## Project layout

```text
minecraft-rl-bot/
├── pyproject.toml
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── src/minecraft_rl_bot/
│   ├── config.py
│   ├── instance_manager.py
│   ├── envs/
│   │   ├── minecraft_env.py
│   │   └── vector_env.py
│   └── training/
│       ├── network.py
│       └── ppo.py
└── tests/
    └── test_env_interface.py
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Train

```bash
python scripts/train.py --instances 4 --steps 2048 --updates 50
```

## Notes

This is a scaffold: the Minecraft backend adapter is intentionally abstracted behind
`MinecraftInstance` in `instance_manager.py`. Plug in your actual Minecraft control/capture backend
(for example, wrappers over your `rmc-env` bindings) to start collecting real rollouts.
