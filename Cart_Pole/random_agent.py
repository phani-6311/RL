import gymnasium as gym
import tensorflow as tf
import cv2


env = gym.make("CartPole-v1", render_mode="rgb_array")

done = False
state, _ = env.reset()
while not done:
    frame = env.render()
    cv2.imshow("CartPole", frame)
    cv2.waitKey(500)

    action = tf.random.uniform(shape=(), minval=0, maxval=2, dtype=tf.int32).numpy()
    state, reward, terminated, truncated, _ = env.step(action)

    done = terminated or truncated

env.close()