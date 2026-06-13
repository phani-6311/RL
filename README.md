# RL-Sandbox: Reinforcement Learning Experiments & Custom Environments

A comprehensive repository for Reinforcement Learning (RL) experiments, featuring classical tabular methods, deep reinforcement learning architectures, custom Gymnasium environments for robotics, and integration with Stable-Baselines3 and Hugging Face.

---

## 🚀 Suggested Repository Names

If you are pushing this to GitHub, here are some recommended repository names based on the contents:

1. **`rl-sandbox`** or **`reinforcement-learning-sandbox`** (Professional, simple, and clean)
2. **`gymnasium-rl-zoo`** (Highlights the diversity of environments and algorithms)
3. **`amr-rl-experiments`** (Emphasizes the custom Autonomous Mobile Robot environments)
4. **`deep-rl-playground`** (Perfect for a collection of diverse deep RL tasks)

---

## 📂 Project Directory Structure

```text
├── Cart_Pole/               # Policy Gradient (REINFORCE) on CartPole-v1
├── Cliff_Walking/           # Tabular Q-Learning and SARSA comparison
├── Custom_Env/
│   └── AMR/                 # Custom Autonomous Mobile Robot (continuous action space)
│       ├── v0/              # Version 0 AMR setup
│       └── v1/              # Version 1 AMR setup with pygame rendering & SB3 PPO
├── DQN_Learning/            # Placeholder/Empty directory for DQN modules
├── Frozen_Lake/             # Deep Q-Learning (DQL) and CNN-based DQL on FrozenLake
├── Hugging_face/            # Jupyter notebooks for Hugging Face Deep RL Course
├── Literature_Survey/       # Academic literature on robotic locomotion & Sim-to-Real
├── Q_Learning/              # Tabular Q-learning (Taxi, Frozen Lake, Cart Pole, Mountain Car)
├── Space_Invaders/          # Atari Space Invaders DQN with CNN (PyTorch)
├── main.py                  # Project entrypoint
├── pyproject.toml           # Modern PEP 518/621 project configuration
└── uv.lock                  # UV package manager lockfile
```

---

## 🛠️ Implemented Algorithms & Environments

### 🤖 1. Custom Robotics Environments (`Custom_Env/AMR`)
- **Environment**: Autonomous Mobile Robot (AMR) designed with continuous action and observation spaces using Gymnasium.
- **Training**: Integrates **Stable-Baselines3** to train a Proximal Policy Optimization (PPO) agent.
- **Visualization**: Pygame-based continuous target-seeking simulation.

### 🎮 2. Deep Reinforcement Learning (DQL & CNNs)
- **Atari Space Invaders**: PyTorch-based Deep Q-Network (DQL) utilizing Convolutional Neural Networks (CNN) to learn directly from visual frame buffers.
- **Frozen Lake (DQL)**: Comparison between a Standard MLP-based DQN and a CNN-based DQN mapping the grid layout.

### 📊 3. Tabular RL & Classical Methods (`Q_Learning` & `Cliff_Walking`)
- **Q-Learning**: Implemented on Gymnasium classic tasks:
  - `Taxi-v3`
  - `FrozenLake-v1`
  - `CartPole-v1`
  - `MountainCar-v0`
- **SARSA vs. Q-Learning**: Evaluated on the `CliffWalking-v0` grid-world environment, comparison plots, and model evaluations.

### 📈 4. Policy Gradient Methods
- **REINFORCE**: A basic Policy Gradient method implemented on `CartPole-v1`.

---

## ⚙️ Installation & Environment Setup

This project uses the modern, lightning-fast Python package manager **`uv`**.

### 1. Prerequisites
Install `uv` if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install Dependencies
Run the following command in the project root to create a virtual environment (`.venv`) and sync all dependencies defined in `pyproject.toml`:
```bash
uv sync
```

### 3. Install Stable-Baselines3 (Handling Conflicts)
> [!NOTE]
> Stable-Baselines3 (v2.8.0) is not listed in `pyproject.toml` dependencies due to its strict PyPI metadata declaring `gymnasium<1.3.0`, which conflicts with the newer `gymnasium>=1.3.0` utilized in this workspace. 

Install Stable-Baselines3 manually into the active environment without triggering dependency conflicts:
```bash
uv pip install stable-baselines3==2.8.0 --no-deps
```

---

## 🏃 How to Run Scripts

Since entry points are registered in `pyproject.toml`, you can invoke execution wrappers directly using `uv run`:

### 🤖 Custom AMR (Autonomous Mobile Robot)
* **Train PPO Agent (AMR v1)**:
  ```bash
  uv run train-amr-v1 --mode train
  ```
* **Test Trained AMR Agent**:
  ```bash
  uv run train-amr-v1 --mode test --model ppo_1000000.zip
  ```

### 🎮 Atari Space Invaders (DQN/CNN)
* **Run Random Space Invaders Agent**:
  ```bash
  uv run space-invaders
  ```
* **Run DQN Space Invaders Training**:
  ```bash
  uv run space-invaders-dql
  ```

### 📊 Tabular Q-Learning
* **Taxi**: `uv run ql-taxi`
* **Frozen Lake**: `uv run ql-frozen-lake`
* **Cart Pole Q-Learning**: `uv run ql-cartpole`
* **Mountain Car Q-Learning**: `uv run ql-mountain-car`

### ❄️ Deep Q-Learning (Frozen Lake)
* **Standard DQL**: `uv run dql-frozen-lake`
* **CNN-based DQL**: `uv run dql-frozen-lake-cnn`

---

## 📊 Monitoring & Logging with TensorBoard

Training runs write logs for TensorBoard monitoring. To launch TensorBoard and visualize agent learning curves:

```bash
uv run tensorboard --logdir=Custom_Env/AMR/v1/logs
```
Then navigate to `http://localhost:6006` in your browser.

---
