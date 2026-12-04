# Reinforcement Learning: Algorithms and Custom Robot Environments

Reinforcement learning experiments in Python, built while preparing for my M.Tech thesis on RL-based quadruped locomotion at IIT Jodhpur. The repository covers tabular methods, deep Q-learning, policy gradients, and custom Gymnasium environments for a mobile robot trained with Stable-Baselines3.

---

## Repository Structure

```text
├── Custom_Env/AMR/
│   ├── v0/              # Discrete grid-world mobile robot, trained with A2C (Stable-Baselines3)
│   └── v1/              # Continuous velocity-control mobile robot, trained with PPO (Stable-Baselines3)
├── Q_Learning/          # Tabular Q-learning: Taxi, Frozen Lake, Cart Pole, Mountain Car
├── Cliff_Walking/       # Tabular Q-learning vs SARSA comparison
├── Cart_Pole/           # REINFORCE (PyTorch); Q-learning and SARSA with a neural Q-function (Keras)
├── Frozen_Lake/         # Deep Q-learning: MLP-based and CNN-based DQN (PyTorch)
├── Space_Invaders/      # Atari Space Invaders Dueling DQN with a CNN on image frames (PyTorch)
├── Hugging_face/        # Notebook from the Hugging Face Deep RL Course
├── main.py
├── pyproject.toml
└── uv.lock
```

---

## Contents

### 1. Custom Mobile Robot Environments (`Custom_Env/AMR`)

Two Gymnasium environments for a simplified autonomous mobile robot (AMR) that must reach a goal position.

| Version | Observation | Action | Reward | Algorithm |
|---|---|---|---|---|
| **v0** | Robot and target cell on a 1-D grid (discrete) | Move left / right (discrete) | +1 on reaching the target | A2C |
| **v1** | Robot position in [-1, 1] (continuous) | Velocity in [-0.5, 0.5] (continuous) | −distance to goal each step, +10 on reaching it | PPO |

- v1 integrates position with a fixed time step (dt = 0.05), clamps velocity and position, and ends an episode at the goal (within 0.02) or after 100 steps.
- v1 uses a dense, distance-based shaped reward, unlike the sparse reward in v0.
- PPO was trained for 1M timesteps, with checkpoints saved during training and learning curves logged to TensorBoard.
- Rendering is done with Pygame.

### 2. Deep Q-Learning (PyTorch)

- **Space Invaders:** Dueling DQN with a convolutional network learning from preprocessed Atari frames, with 4-frame stacking, an experience replay buffer, epsilon-greedy exploration, and a soft-updated target network.
- **Frozen Lake:** an MLP-based DQN compared with a CNN-based DQN, both using experience replay and a periodically synced target network.

### 3. Tabular Methods

- **Q-learning** on `Taxi-v3`, `FrozenLake-v1`, `CartPole-v1` (discretised state space), and `MountainCar-v0`.
- **Q-learning vs SARSA** on `CliffWalking-v1`, comparing the paths learned by off-policy and on-policy methods.

### 4. Policy Gradient

- **REINFORCE** on `CartPole-v1`, implemented in PyTorch.

---

## Installation

This project uses the [`uv`](https://docs.astral.sh/uv/) package manager and runs on Ubuntu with Python 3.13.

```bash
uv sync
```

Stable-Baselines3 2.8.0 declares `gymnasium<1.3.0`, which conflicts with the `gymnasium>=1.3.0` used here, so install it separately:

```bash
uv pip install stable-baselines3==2.8.0 --no-deps
```

The Keras-based Cart Pole scripts also need TensorFlow, which is not in `pyproject.toml`.

---

## Running

Entry points are registered in `pyproject.toml`.

**Custom AMR**
```bash
uv run train-amr-v0                                         # v0, A2C
uv run train-amr-v1 --mode train                            # v1, train PPO
uv run train-amr-v1 --mode test --model ppo_1000000.zip     # v1, test a trained model
```

**Deep Q-learning**
```bash
uv run space-invaders-dql
uv run dql-frozen-lake
uv run dql-frozen-lake-cnn
```

**Tabular Q-learning**
```bash
uv run ql-taxi
uv run ql-frozen-lake
uv run ql-cartpole
uv run ql-mountain-car
```

**Policy gradient**
```bash
uv run cartpole-pg
```

**Cliff Walking** (run directly)
```bash
uv run python -m Cliff_Walking.q_learning
uv run python -m Cliff_Walking.sarsa
```

---

## Monitoring

```bash
uv run tensorboard --logdir=Custom_Env/AMR/v1/logs
```

Then open `http://localhost:6006`.
