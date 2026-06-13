import gymnasium as gym
import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model

env = gym.make("CartPole-v1", render_mode="rgb_array")
q_net = load_model("q_learning_q_net.keras")  # Load the trained model for evaluation

def policy(state, explore=0.0):
    if np.random.rand() < explore:
        return np.random.randint(2)  # Python int

    q_values = q_net(state)
    return int(tf.argmax(q_values[0]).numpy())  # FORCE Python int


for episode in range(5):

    done = False
    state, _ = env.reset()
    state = tf.convert_to_tensor([state], dtype=tf.float32)
    while not done:
        frame = env.render()
        cv2.imshow("CartPole Evaluation", frame)
        cv2.waitKey(100)
        action = policy(state)
        action = int(action)  # Ensure action is a Python int
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = tf.convert_to_tensor([state], dtype=tf.float32)
        frame = env.render()
env.close()