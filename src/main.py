import gym
import minedojo
import os
from stable_baselines3 import PPO
from pyvirtualdisplay import Display
from google.colab import drive

drive.mount('/content/drive')
SAVE_DIR = "/content/drive/MyDrive/MinecraftBot/models/"
os.makedirs(SAVE_DIR, exist_ok=True)

display = Display(visible=0, size=(400, 300))
display.start()

def train():
    print("Start training")
    env = minedojo.make("harvest_wood")

    model = PPO("CnnPolicy", env, verbose=1, device="cuda", tensorboard_log=SAVE_DIR+"logs/")

    model.learn(total_timesteps=50000)

    model.save(SAVE_DIR + "ppo_minerl_treechop_v1")
    print(f"Training finished! Model was securely saved on the Drive: {SAVE_DIR}")

    env.close()

def evaluate():
    print("Start evaluation")
    env = minedojo.make("harvest_wood")

    model_path = SAVE_DIR + "ppo_minerl_treechop_v1"

    if not os.path.exists(model_path + ".zip"):
        print("Model file not found!")
        return

    model = PPO.load(model_path)

    obs = env.reset()
    done = False
    total_reward = 0

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        total_reward += reward

    print(f"Game is finished! Total reward is: {total_reward}")

    env.close()


train()
#evaluate()
