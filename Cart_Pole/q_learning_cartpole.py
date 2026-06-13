import gymnasium as gym
import tensorflow as tf
from keras import Model, Input
from keras.layers import Dense


env = gym.make("CartPole-v1", render_mode="rgb_array")  

# Q Network
net_input = Input(shape=(4,))
x = Dense(64, activation='relu')(net_input)
x = Dense(64, activation='relu')(x)
net_output = Dense(2, activation='linear')(x)
q_net = Model(inputs=net_input, outputs=net_output)

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# Parameters
ALPHA = 0.01
GAMMA = 0.99
EPSILON = 0.1
EPSILON_DECAY = 1.001
NUM_EPISODES = 500

import numpy as np

def policy(state, explore=0.0):
    if np.random.rand() <= explore:
        return np.random.randint(2)  # Python int

    q_values = q_net(state)
    return int(tf.argmax(q_values[0]).numpy())  # FORCE Python int

for episode in range(NUM_EPISODES):

    done = False
    total_reward = 0 
    episode_length = 0
    state, _ = env.reset()
    state = tf.convert_to_tensor([state], dtype=tf.float32)

    while not done:
        action = policy(state, explore=EPSILON)
        action = int(action)  # Ensure action is a Python int
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        next_state = tf.convert_to_tensor([next_state], dtype=tf.float32)
        next_action = policy(next_state)

        # SARSA Target
        if done:
            target = reward
        else:
            target = reward + GAMMA * q_net(next_state)[0][next_action]

        with tf.GradientTape() as tape:
            q_values = q_net(state)
            q_value = q_values[0][action]

            loss = tf.square(target - q_value)

        grads = tape.gradient(loss, q_net.trainable_variables)
        optimizer.apply_gradients(zip(grads, q_net.trainable_variables))

        state = next_state
        action = next_action
        
        total_reward += reward
        episode_length += 1
    print(f"Episode {episode + 1}: Total Reward = {total_reward}, Episode Length = {episode_length}, Epsilon = {EPSILON:.4f}")
    EPSILON /= EPSILON_DECAY
q_net.save("q_learning_q_net.keras")  # Save the model for evaluation
env.close()


