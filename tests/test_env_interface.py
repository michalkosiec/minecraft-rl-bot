from minecraft_rl_bot.config import EnvConfig
from minecraft_rl_bot.envs.minecraft_env import MinecraftGymEnv


def test_env_reset_and_step_shapes() -> None:
    env = MinecraftGymEnv(EnvConfig(window_id=1, frame_height=64, frame_width=64))
    try:
        obs, info = env.reset()
        assert obs.shape == (64, 64, 3)
        assert isinstance(info, dict)

        next_obs, reward, terminated, truncated, step_info = env.step(0)
        assert next_obs.shape == (64, 64, 3)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(step_info, dict)
    finally:
        env.close()
