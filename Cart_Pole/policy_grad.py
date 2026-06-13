import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# 2. Policy Network
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.fc(x)


# 3. Training Function
def train():
    env = gym.make("CartPole-v1")
    policy = Policy()
    optimizer = optim.Adam(policy.parameters(), lr=0.001)  # stable LR
    gamma = 0.99

    for ep in range(700):
        state, _ = env.reset()
        log_probs = []
        rewards = []

        done = False
        while not done:
            state_t = torch.tensor(state, dtype=torch.float32)
            probs = policy(state_t)

            dist = Categorical(probs)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))

            state, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)

            done = terminated or truncated

        # Compute returns
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns)

        # Normalize returns (important for stability)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Compute loss
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss += -log_prob * G

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print progress
        if ep % 100 == 0:
            print(f" Episode {ep}, Total Reward: {sum(rewards)}")

    env.close()
    return policy


# 4. Test Function (visualize policy)
def test(policy, num_episodes=5):
    policy.eval()

    env = gym.make("CartPole-v1", render_mode="human")

    for ep in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            state_t = torch.tensor(state, dtype=torch.float32)
            probs = policy(state_t)

            action = torch.argmax(probs).item()  # greedy action

            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            done = terminated or truncated

        print(f"Test Episode {ep+1}, Reward: {total_reward}")

    env.close()


def main():
    # 1. Show environment info
    env = gym.make("CartPole-v1")
    env.reset()
    print("------OBSERVATION SPACE----- \n")
    print("Observation Space Shape", env.observation_space.shape)
    print("Sample Observation", env.observation_space.sample())
    print("\n ----ACTION SPACE------ \n")
    print("Action Space Shape", env.action_space.n)
    print("Action Space Sample", env.action_space.sample(), "\n")
    env.close()

    policy = train()
    test(policy, num_episodes=5)

# 5. Run
if __name__ == "__main__":
    main()