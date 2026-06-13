import gymnasium as gym
import ale_py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import random
from collections import deque
from pathlib import Path
import json
import datetime
import shutil
import imageio
import time

from huggingface_hub import HfApi
from huggingface_hub.repocard import metadata_eval_result, metadata_save

gym.register_envs(ale_py)



torch.backends.cudnn.benchmark = True

# Dueling DQN Network

class DuelingDQN(nn.Module):
    def __init__(self, actions, input_shape=(4,84,84)):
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
start_time = time.time()
class AtariDQL:

    alpha = 1e-4
    gamma = 0.99
    tau = 0.005

    replay_memory_size = 100000
    mini_batch_size = 64

    train_frequency = 4
    learning_starts = 50000

    epsilon_start = 1.0
    epsilon_min = 0.1
    epsilon_decay_steps = 4000000

    frame_skip = 4

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.frames = deque(maxlen=4)
        print(self.device)
    # ---------- Preprocessing ----------
    def preprocess(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84))
        return frame / 255.0

    def stack_frames(self, frame, reset=False):
        frame = self.preprocess(frame)

        if reset:
            self.frames = deque([frame]*4, maxlen=4)
        else:
            self.frames.append(frame)

        return np.stack(self.frames, axis=0)

    # ---------- Training ----------
    def train(self, episodes, max_steps):

        env = gym.make("ALE/SpaceInvaders-v5")  
        num_actions = env.action_space.n

        policy_net = DuelingDQN(num_actions).to(self.device)
        target_net = DuelingDQN(num_actions).to(self.device)
        target_net.load_state_dict(policy_net.state_dict())

        optimizer = optim.Adam(policy_net.parameters(), lr=self.alpha)
        memory = deque(maxlen=self.replay_memory_size)

        step_count = 0
        episode_rewards = []
        episode_lengths = []

        for episode in range(episodes):
            episode_step_count = 0
            if step_count >= max_steps:
                print(f"Reached max steps: {max_steps}")
                break
            obs, _ = env.reset()

            # random no-ops
            for _ in range(random.randint(1, 30)):
                obs, _, terminated, truncated, _ = env.step(0)
                if terminated or truncated:
                    obs, _ = env.reset()

            state = self.stack_frames(obs, reset=True)
            done = False
            total_reward = 0  
            while not done:
                if step_count >= max_steps:
                    break
                epsilon = max(self.epsilon_min,
                              self.epsilon_start - step_count / self.epsilon_decay_steps)

                if random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        action = policy_net(state_tensor).argmax().item()

                reward_sum = 0
                for _ in range(self.frame_skip):
                    obs, reward, terminated, truncated, _ = env.step(action)
                    reward_sum += reward
                    if terminated or truncated:
                        break

                done = terminated or truncated
                reward_sum = np.sign(reward_sum)

                next_state = self.stack_frames(obs)

                memory.append((state, action, reward_sum, next_state, done))
                state = next_state

                # training
                if len(memory) > self.learning_starts and step_count % self.train_frequency == 0:
                    self.optimize(memory, policy_net, target_net, optimizer)

                # soft update
                for t, p in zip(target_net.parameters(), policy_net.parameters()):
                    t.data.copy_(self.tau * p.data + (1 - self.tau) * t.data)

                total_reward += reward_sum
                step_count += 1
                episode_step_count +=1
            episode_lengths.append(episode_step_count)
            episode_rewards.append(total_reward)

            if step_count % 10000 == 0 and step_count > 0:
                elapsed = time.time() - start_time
                steps_per_sec = step_count / elapsed
                print(f"Steps: {step_count}, Speed: {steps_per_sec:.2f} steps/sec")

            if (episode + 1) % 500 == 0:
                avg_reward = np.mean(episode_rewards[-500:])
                avg_result = avg_reward - np.std(episode_rewards[-500:])
                avg_steps = np.mean(episode_lengths[-500:])

                print(f"Episode {episode+1} | Avg Reward : {avg_reward:.2f} | Avg Steps : {avg_steps:.2f} | Avg Result : {avg_result:.2f} | Epsilon: {epsilon:.3f}")

        env.close()
        torch.save(policy_net.state_dict(), "space_invaders_dql.pt")
        print("Training complete & model saved")

    # ---------- Optimization ----------
    def optimize(self, memory, policy_net, target_net, optimizer):

        batch = random.sample(memory, self.mini_batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.from_numpy(np.array(states)).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        next_states = torch.from_numpy(np.array(next_states)).float().to(self.device)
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

        env = gym.make("ALE/SpaceInvaders-v5")
        num_actions = env.action_space.n

        policy_net = DuelingDQN(num_actions).to(self.device)
        policy_net.load_state_dict(torch.load("space_invaders_dql.pt"))
        policy_net.eval()

        rewards = []

        for _ in range(episodes):
            obs, _ = env.reset()
            state = self.stack_frames(obs, reset=True)

            terminated, truncated = False, False
            total_reward = 0

            while not terminated and not truncated:
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    action = policy_net(state_tensor).argmax().item()

                obs, reward, terminated, truncated, _ = env.step(action)

                next_state = self.stack_frames(obs)
                state = next_state   

                total_reward += reward

            rewards.append(total_reward)

        env.close()
        return np.mean(rewards), np.std(rewards)



# Hugging Face Upload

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
    parser = argparse.ArgumentParser(description='Space Invaders Dueling DQL (custom)')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'push'], default='train')
    parser.add_argument('--episodes', type=int, default=100000)
    parser.add_argument('--steps', type=int, default=10000000)
    args = parser.parse_args()
    agent = AtariDQL()
    if args.mode == 'train':
        agent.train(episodes=args.episodes, max_steps=args.steps)
    elif args.mode == 'evaluate':
        mean, std = agent.evaluate(episodes=5)
        print(f"Mean: {mean:.2f} ± {std:.2f}")
    else:
        push_to_hub(agent)

if __name__ == "__main__":
    main()