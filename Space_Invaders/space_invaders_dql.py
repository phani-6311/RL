import gymnasium as gym
import ale_py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from collections import deque

from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

gym.register_envs(ale_py)

torch.backends.cudnn.benchmark = True


# Dueling DQN Network

class DuelingDQN(nn.Module):
    def __init__(self, actions, input_shape=(4, 84, 84)):
        super().__init__()

        self.feature = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            n_flatten = self.feature(dummy).shape[1]

        self.value_stream = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, actions)
        )

    def forward(self, x):
        x = self.feature(x)
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))



# Agent

class AtariDQL:

    alpha = 1e-4
    gamma = 0.99
    tau = 0.005

    replay_memory_size = 100000
    mini_batch_size = 128

    train_frequency = 4
    learning_starts = 50000

    epsilon_start = 1.0
    epsilon_min = 0.1
    epsilon_decay_steps = 400000

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)

    # TRAIN

    def train(self, max_steps=2000000):

        def make_env():
            def _init():
                env = gym.make("ALE/SpaceInvaders-v5")
                env = AtariWrapper(env)
                return env
            return _init

        n_envs = 4
        env = DummyVecEnv([make_env() for _ in range(n_envs)])
        env = VecFrameStack(env, n_stack=4)

        num_actions = env.action_space.n

        policy_net = DuelingDQN(num_actions).to(self.device)
        target_net = DuelingDQN(num_actions).to(self.device)
        target_net.load_state_dict(policy_net.state_dict())

        optimizer = optim.Adam(policy_net.parameters(), lr=self.alpha)
        memory = deque(maxlen=self.replay_memory_size)

        obs = env.reset()

        step_count = 0
        start_time = time.time()

        # tracking
        episode_rewards = np.zeros(n_envs)
        episode_lengths = np.zeros(n_envs)

        completed_rewards = []
        completed_lengths = []
        episode_count = 0

        while step_count < max_steps:

            epsilon = max(
                self.epsilon_min,
                self.epsilon_start - step_count / self.epsilon_decay_steps
            )


            # ACTION SELECTION

            if random.random() < epsilon:
                actions = np.array([env.action_space.sample() for _ in range(n_envs)])
            else:
                state_tensor = torch.from_numpy(obs).permute(0, 3, 1, 2).float().to(self.device)
                with torch.no_grad():
                    q_values = policy_net(state_tensor)
                    actions = q_values.argmax(dim=1).cpu().numpy()

            # STEP ENV

            next_obs, rewards, dones, infos = env.step(actions)
            rewards = np.sign(rewards)


            # STORE MEMORY
            for i in range(n_envs):
                memory.append((np.array(obs[i], copy=False), actions[i], rewards[i], np.array(next_obs[i], copy=False), dones[i]))

            obs = next_obs

            episode_rewards += rewards
            episode_lengths += 1


            # EPISODE DONE TRACKING
  
            for i in range(n_envs):
                if dones[i]:
                    completed_rewards.append(episode_rewards[i])
                    completed_lengths.append(episode_lengths[i])

                    episode_rewards[i] = 0
                    episode_lengths[i] = 0

                    episode_count += 1

            # TRAINING

            if len(memory) > self.learning_starts and step_count % self.train_frequency == 0:
                self.optimize(memory, policy_net, target_net, optimizer)


            # TARGET UPDATE

            for t, p in zip(target_net.parameters(), policy_net.parameters()):
                t.data.copy_(self.tau * p.data + (1 - self.tau) * t.data)

            step_count += n_envs


            # LOGGING

            if step_count % 10000 == 0:
                elapsed = time.time() - start_time
                steps_per_sec = step_count / elapsed
                remaining = max_steps - step_count
                eta = remaining / steps_per_sec / 3600

                print(f"Steps: {step_count} | Speed: {steps_per_sec:.2f} | ETA: {eta:.2f} hrs | Epsilon: {epsilon:.3f}")


            # EPISODE LOGGING

            if episode_count > 0 and episode_count % 500 == 0:
                if len(completed_rewards) >= 500:
                    avg_reward = np.mean(completed_rewards[-500:])
                    avg_result = avg_reward - np.std(completed_rewards[-500:])
                    avg_steps = np.mean(completed_lengths[-500:])

                    print(f"Episodes: {episode_count} | Avg Reward: {avg_reward:.2f} | Avg Steps: {avg_steps:.2f} | Avg Result: {avg_result:.2f}")

                    episode_count += 1  
                    
        env.close()
        torch.save(policy_net.state_dict(), "space_invaders_dql.pt")
        print("Training complete & model saved")


    # OPTIMIZATION

    def optimize(self, memory, policy_net, target_net, optimizer):

        batch = random.sample(memory, self.mini_batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.from_numpy(np.stack(states)).permute(0,3,1,2).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1).to(self.device)
        next_states = torch.from_numpy(np.stack(next_states)).permute(0,3,1,2).float().to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)

        q = policy_net(states).gather(1, actions)

        with torch.no_grad():
            next_actions = policy_net(next_states).argmax(1, keepdim=True)
            next_q = target_net(next_states).gather(1, next_actions)
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss()(q, target)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
        optimizer.step()


    # ---------- Evaluation ----------
    def evaluate(self, episodes=5):

        def make_env():
            def _init():
                env = gym.make("ALE/SpaceInvaders-v5")
                env = AtariWrapper(env)
                return env
            return _init

        env = DummyVecEnv([make_env()])
        env = VecFrameStack(env, n_stack=4)

        num_actions = env.action_space.n

        policy_net = DuelingDQN(num_actions).to(self.device)
        policy_net.load_state_dict(torch.load("space_invaders_dql.pt"))
        policy_net.eval()

        rewards = []

        for _ in range(episodes):
            obs = env.reset()
            done = [False]
            total_reward = 0

            while not done[0]:
                state_tensor = torch.from_numpy(obs).permute(0, 3, 1, 2).float().to(self.device)

                with torch.no_grad():
                    action = policy_net(state_tensor).argmax(dim=1).cpu().numpy()

                obs, reward, done, info = env.step(action)
                total_reward += reward[0]

            rewards.append(total_reward)

        env.close()
        return np.mean(rewards), np.std(rewards)



# Hugging Face Upload
from huggingface_hub import HfApi
from huggingface_hub.repocard import metadata_eval_result, metadata_save
import shutil
import json
from pathlib import Path

def push_to_hub(agent, repo_id="Phanindra2503/spaceinvaders-dqn"):

    api = HfApi()
    repo_url = api.create_repo(repo_id=repo_id, exist_ok=True)

    repo_path = Path("hf_repo")
    repo_path.mkdir(exist_ok=True)

    shutil.copy("space_invaders_dql.pt", repo_path / "space_invaders_dql.pt")

    mean, std = agent.evaluate()

    results = {
        "mean_reward": float(mean),
        "std_reward": float(std)
    }

    with open(repo_path / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    readme = f"""
# Dueling DQN - Space Invaders

Mean Reward: {mean:.2f}  
Std Reward: {std:.2f}
"""

    readme_path = repo_path / "README.md"
    with open(readme_path, "w") as f:
        f.write(readme)

    metadata = metadata_eval_result(
        model_pretty_name="DQN",
        task_pretty_name="reinforcement-learning",
        task_id="reinforcement-learning",
        metrics_pretty_name="mean_reward",
        metrics_id="mean_reward",
        metrics_value=f"{mean:.2f} +/- {std:.2f}",
        dataset_pretty_name="SpaceInvaders",
        dataset_id="ALE/SpaceInvaders-v5",
    )

    metadata_save(readme_path, metadata)

    api.upload_folder(
        repo_id=repo_id,
        folder_path=repo_path,
        path_in_repo="."
    )

    print(f" Uploaded to: {repo_url}")


def main():
    import argparse, os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description='Space Invaders Dueling DQL')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'push'], default='train')
    parser.add_argument('--steps', type=int, default=2000000)
    args = parser.parse_args()
    agent = AtariDQL()
    if args.mode == 'train':
        agent.train(max_steps=args.steps)
    elif args.mode == 'evaluate':
        mean, std = agent.evaluate(episodes=5)
        print(f"Mean: {mean:.2f} ± {std:.2f}")
    else:
        push_to_hub(agent)

if __name__ == "__main__":
    main()
