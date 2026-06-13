import gymnasium as gym
import ale_py
import torch 
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
from torch import nn
import torch.nn.functional as F
import math
from collections import deque

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device:", device)

# RL environment
gym.register_envs(ale_py)
env = gym.make("ALE/SpaceInvaders-v5", render_mode=None)
num_states = env.observation_space.shape
num_actions = env.action_space.n
print(f"Shape of states {num_states}: No. of Actions {num_actions}") 

# Preprocessing
class Preprocess:
    def __init__(self):
        self.frames = deque(maxlen=4)

    def process(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84))
        return frame / 255.0

    def stack(self, frame, reset=False):
        frame = self.process(frame)

        if reset:
            self.frames = deque([frame]*4, maxlen=4)
        else:
            self.frames.append(frame)

        return np.stack(self.frames, axis=0)  # (4,84,84)
    
# Define Model
class DuelingDQN(nn.Module):
    def __init__(self, n_actions):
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

        self.value_stream = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = self.feature(x)

        value = self.value_stream(x)
        advantage = self.advantage_stream(x)

        return value + (advantage - advantage.mean(dim=1, keepdim=True))
    

# Define memory for Experience Replay
class ReplayMemory():
    def __init__(self, maxlen):
        self.memory = deque([], maxlen=maxlen)

    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    def __len__(self):
        return len(self.memory) 
    
class SpaceInvaderDQL():

    # Hyperparameters
    # Learning parameters
    alpha = 1e-4
    gamma = 0.99
    # Target update (soft update instead of hard copy)
    tau = 0.005
    # Replay buffer
    replay_memory_size = 1_000_000
    mini_batch_size = 32
    # Training control
    train_frequency = 4
    learning_starts = 50_000
    # Exploration
    epsilon_start = 1.0
    epsilon_min = 0.1
    epsilon_decay_steps = 1_000_000
    # Environment tricks
    frame_skip = 4
    reward_clip = True
    # Gradient stability
    grad_clip = 10.0
    