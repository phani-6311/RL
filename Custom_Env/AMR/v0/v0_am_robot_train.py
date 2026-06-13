'''
Example  of using Q-Learning or StableBaselline3 to train our custom environment.
'''

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
import pickle
from stable_baselines3 import A2C
import os
from Custom_Env.AMR.v0 import v0_am_robot_env  # registers the AutomatedMobileRobot Environment

# Train or test usin Q-Learning
def run_q(episodes, is_training=True, render=False):

    env = gym.make('am-robot-v0', render_mode='human' if render else None)

    if(is_training):
        # If training, initialize the Q Table, a 3D vector: [robot_pos, target-pos, actions]
        q = np.zeros((env.unwrapped.grid_rows, env.unwrapped.grid_rows, env.action_space.n))
    else:
        # If testing, load Q table from file.
        f = open('v0_am_robot_solution.pkl', 'rb')
        q = pickle.load(f)
        f.close()

    # Hyperparameters
    learning_rate_a = 0.9   # alpha or learning rate
    discount_factor_g = 0.9 # gamma or discount rate
    epsilon = 1             # 1 = 100% random actions

    steps_per_episode = np.zeros(episodes)

    step_count  = 0
    for i in range(episodes):
        if(render):
            print(f'Episode {i}')

        # Reset environment at the beginning of the episode
        state = env.reset()[0]
        terminated = False

        # Robot keeps going until it finds the target
        while(not terminated):

            # Select action based on epsilon-greedy
            if is_training and random.random() < epsilon:
                # select random action
                action = env.action_space.sample()
            else:                
                # Convert state of [1,2,3,4] to (1,2,3,4), use this to index into the 4th dimension of the 5D array.
                q_state_idx = tuple(state) 

                # select best action
                action = np.argmax(q[q_state_idx])
            
            # Perform action
            new_state,reward,terminated,_,_ = env.step(action)

            # Convert state of [1,2,3,4] and action of [1] into (1,2,3,4,1), use this to index into the 5th dimension of the 5D array.
            q_state_action_idx = tuple(state) + (action,)

            # Convert new_state of [1,2,3,4] into (1,2,3,4), use this to index into the 4th dimension of the 5D array.
            q_new_state_idx = tuple(new_state)

            if is_training:
                # Update Q-Table
                q[q_state_action_idx] = q[q_state_action_idx] + learning_rate_a * (
                        reward + discount_factor_g * np.max(q[q_new_state_idx]) - q[q_state_action_idx]
                )

            # Update current state
            state = new_state

            # Record steps
            step_count+=1
            if terminated:
                steps_per_episode[i] = step_count
                step_count = 0

        # Decrease epsilon
        epsilon = max(epsilon - 1/episodes, 0)

    env.close()

    # Graph steps
    sum_steps = np.zeros(episodes)
    for t in range(episodes):
        sum_steps[t] = np.mean(steps_per_episode[max(0, t-100):(t+1)]) # Average steps per 100 episodes
    plt.plot(sum_steps)
    plt.xlabel('Episodes')
    plt.ylabel('Average Steps (Last 100 Episodes)')
    plt.savefig('v0_am_robot_solution.png')

    if is_training:
        # Save Q Table
        f = open("v0_am_robot_solution.pkl","wb")
        pickle.dump(q, f)
        f.close()

# Train using StableBaseline3. Lots of hardcoding for simplicity i.e. use of the A2C (Advantage Actor Critic) algorithm.
def train_sb3():
    # Where to store trained model and logs
    model_dir = "models"
    log_dir = "logs"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    env = gym.make('am-robot-v0')

    # Use Advantage Actor Critic (A2C) algorithm.
    # Use MlpPolicy for observation space 1D vector.
    model = A2C('MlpPolicy', env, verbose=1, device='cuda', tensorboard_log=log_dir)
   
    # This loop will keep training until you stop it with Ctr-C.
    # Start another cmd prompt and launch Tensorboard: tensorboard --logdir logs
    # Once Tensorboard is loaded, it will print a URL. Follow the URL to see the status of the training.
    # Stop the training when you're satisfied with the status.
    TIMESTEPS = 1000
    iters = 0
    while True:
        iters += 1

        model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False) # train
        model.save(f"{model_dir}/a2c_{TIMESTEPS*iters}") # Save a trained model every TIMESTEPS

# Test using StableBaseline3. Lots of hardcoding for simplicity.
def test_sb3(render=True):

    env = gym.make('am-robot-v0', render_mode='human' if render else None)

    # Load model
    model = A2C.load('models/a2c_2000', env=env)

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
    parser = argparse.ArgumentParser(description='AMR v0 training/testing')
    parser.add_argument('--mode', choices=['train-q', 'test-q', 'train-sb3', 'test-sb3'], default='test-sb3')
    parser.add_argument('--episodes', type=int, default=1000)
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.mode == 'train-q':
        run_q(args.episodes, is_training=True, render=False)
    elif args.mode == 'test-q':
        run_q(1, is_training=False, render=True)
    elif args.mode == 'train-sb3':
        train_sb3()
    else:
        test_sb3()

if __name__ == '__main__':
    main()

# C:/Users/phani/anaconda3/envs/drl_env/python.exe -m tensorboard.main --logdir=logs