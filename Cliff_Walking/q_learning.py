import gymnasium as gym
import numpy as np  
import pickle as pkl

cliffenv = gym.make("CliffWalking-v1", render_mode="ansi")

q_table = np.zeros(shape=(cliffenv.observation_space.n, cliffenv.action_space.n)) # Q table initialized to zero with shape = (48(states), 4(actions))

# Parameters
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
NUM_EPISODES = 500

def policy(state, explore=0.0):
    action = np.argmax(q_table[state]) # action with highest Q value for the given state
    if np.random.random() <= explore: # epsilon-greedy exploration
        action = np.random.randint(0, cliffenv.action_space.n) # random action
    return action

for episode in range(NUM_EPISODES):

    done = False
    total_reward = 0
    episode_length = 0  

    state, _ = cliffenv.reset()
    while not done:
        action = policy(state, EPSILON)
        next_state, reward, terminated, truncated, _ = cliffenv.step(action)    
        next_action = policy(next_state, EPSILON)   

        # Q-learning update
        q_table[state][action] += ALPHA * (reward + GAMMA * np.max(q_table[next_state][next_action]) - q_table[state][action])

        state = next_state

        total_reward += reward
        episode_length += 1

        done = terminated or truncated

    print(f"Episode: {episode+1}, Total Reward: {total_reward}, Episode Length: {episode_length}")

cliffenv.close()

pkl.dump(q_table, open("q_learning_q_table.pkl", "wb"))
print("Training completed and Q-table saved as 'q_learning_q_table.pkl'")