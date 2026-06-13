'''
Example  of using StableBaselline3 to train our custom environment.
'''

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import os
from Custom_Env.AMR.v1 import v1_am_robot_env  # registers the AutomatedMobileRobot Environment

# Callback Class
class RewardCallback(BaseCallback):

    def __init__(self):
        super().__init__()

        self.episode_rewards = []

    def _on_step(self) -> bool:
        # infos contains episode statistics
        for info in self.locals["infos"]:
            # episode finished
            if "episode" in info:

                # episode reward
                reward = info["episode"]["r"]

                self.episode_rewards.append(reward)

        return True


# Train using StableBaseline3. i.e. use of the PPO (Proximal Policy Optimization) algorithm.
def train_sb3():
    # Change working directory to the script's folder so models/logs are saved here
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Where to store trained model and logs
    model_dir = "models"
    log_dir = "logs"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    env = gym.make('am-robot-v1')

    env = Monitor(env)

    # Auto-detect device: use CUDA if available, otherwise fall back to CPU
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Use Proximal Policy Optimization (PPO) algorithm.
    # Use MlpPolicy for observation space 1D vector.
    model = PPO('MlpPolicy', env, verbose=1, device=device, tensorboard_log=log_dir)

    # Callback
    reward_Callback = RewardCallback()

    TOTAL_TIMESTEPS = 1000000
    SAVE_INTERVAL = 25000
    iters = 0
   


    while iters < TOTAL_TIMESTEPS:

        model.learn(total_timesteps=SAVE_INTERVAL, reset_num_timesteps=False, callback=reward_Callback) # train
        
        iters += SAVE_INTERVAL
        model.save(f"{model_dir}/ppo_{iters}") # Save a trained model every TIMESTEPS

        print(f"Saved at {iters}")

    reward_per_episode = np.array(reward_Callback.episode_rewards)

    plt.plot(reward_per_episode)
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.title("Reward Per Episode")
    plt.savefig("ppo.png")
    plt.show()



# Test using StableBaseline3. Lots of hardcoding for simplicity.
def test_sb3(model_name, render=True):

    env = gym.make('am-robot-v1', render_mode='human' if render else None)

    # Load model — absolute path so it works regardless of where Python is launched from
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'models', model_name)
    print(f'Loading model: {model_path}')
    model = PPO.load(model_path, env=env)

    # Run a test
    obs = env.reset()[0]
    terminated = False
    while True:
        action, _ = model.predict(observation=obs, deterministic=True) # Turn on deterministic, so predict always returns the same behavior
        obs, _, terminated, _, _ = env.step(action)

        if terminated:
            break


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--model", default="ppo_25000")

    args = parser.parse_args()

    print("Mode:", args.mode)

    if args.mode == "train":
        train_sb3()
    else:
        test_sb3(model_name=args.model)

if __name__ == "__main__":
    main()
# To launch TensorBoard:
# /home/phanindra/RL/.venv/bin/python -m tensorboard.main --logdir=/home/phanindra/RL/Custom_Env/AMR/v1/logsv 