import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

def run(episodes, is_training=True, render=False):

    env = gym.make('FrozenLake-v1', map_name="8x8", is_slippery=True, render_mode='human' if render else None)
    env.reset()

    # --- File path (same folder as script) ---
    file_path = os.path.join(os.path.dirname(__file__), "frozen_lake8x8.pkl")

    # --- Load or initialize Q-table ---
    if is_training:
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                q = pickle.load(f)
            print(" Continuing training from saved Q-table")
        else:
            q = np.zeros((env.observation_space.n, env.action_space.n))
            print(" Starting fresh training")
    else:
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                q = pickle.load(f)
            print(" Loaded Q-table for testing")
        else:
            print(" No saved model found. Train first!")
            return


    learning_rate_a = 0.9       # alpha or learning rate
    discount_factor_g= 0.9      # gamma or discount factor

    epsilon = 1                 # 1 = 100% random actions
    epsilon_decay_rate = 0.0001 # epsilon decay rate: 1/0.0001 = 10,000
    rng = np.random.default_rng() # random number generator

    rewards_per_episode = np.zeros(episodes)

    for i in range(episodes):
        state = env.reset()[0]  # states: 0 to 63, 0=top  left corner, 63 = bottom right corner
        terminated = False      # Trues when fall in hole or reached goal
        truncated = False       # True when actions > 200

        done = False

        while not done:
            if is_training and rng.random() < epsilon:
                action = env.action_space.sample() # actions: 0=left, 1=down, 2=right, 3=up
            else:
                action = np.argmax(q[state, :])

            new_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if is_training:
                q[state, action] = q[state, action] + learning_rate_a*(
                    reward + discount_factor_g*np.max(q[new_state, :]) - q[state, action]
                )

            state = new_state

        epsilon = max(epsilon - epsilon_decay_rate, 0)

        if (epsilon==0):
            learning_rate_a = 0.0001

        if reward == 1:
            rewards_per_episode[i] = 1

    env.close()

    sum_rewards = np.zeros(episodes)
    for k in range(episodes):
        sum_rewards[k] = np.sum(rewards_per_episode[max(0, k-100): (k+1)])
    plt.plot(sum_rewards)
    plt.xlabel("Episodes")
    plt.ylabel("Rewards/100 last Episodes")
    plt.savefig('frozen_lake8x8.png')
    plt.show()

    if is_training:
        with open(file_path, "wb") as f:
            pickle.dump(q, f)
        print(" Q-table saved successfully!")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='FrozenLake Q-Learning')
    parser.add_argument('--mode', choices=['train', 'test'], default='train')
    parser.add_argument('--episodes', type=int, default=15000)
    args = parser.parse_args()
    if args.mode == 'train':
        run(args.episodes, is_training=True, render=False)
    else:
        run(3, is_training=False, render=True)

if __name__ == '__main__':
    main()