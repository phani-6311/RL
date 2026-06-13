import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
from gymnasium.utils.env_checker import check_env

from Custom_Env.AMR.v1 import v1_am_robot as amr
import numpy as np


# Register environment
register(
    id='am-robot-v1',
    entry_point='Custom_Env.AMR.v1.v1_am_robot_env:AMRobotEnv',
)


class AMRobotEnv(gym.Env):

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(self, render_mode=None):

        self.render_mode = render_mode

        self.max_steps = 100
        self.current_step = 0

        # Initialize continuous robot
        self.am_robot = amr.AMRobot(fps = self.metadata['render_fps'])

        # Continuous Action Space
        # velocity ∈ [-0.5, 0.5]
        self.action_space = spaces.Box(
            low=np.array([-0.5], dtype=np.float32),
            high=np.array([0.5], dtype=np.float32),
            shape=(1,),
            dtype=np.float32
        )

        # Continuous Observation Space
        # position ∈ [-1, 1]
        self.observation_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32
        )

    # Reset environment
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        # Reset robot
        position = self.am_robot.reset(seed=seed)

        # Observation
        obs = np.array([position], dtype=np.float32)

        info = {}

        if self.render_mode == "human":
            self.render()

        return obs, info

    # Step function
    def step(self, action):

        self.current_step += 1

        # continuous velocity action
        velocity = float(action[0])

        # Apply action
        target_reached = self.am_robot.perform_action(velocity)

        # Observation
        obs = np.array(
            [self.am_robot.position],
            dtype=np.float32
        )

        # Distance to goal
        distance = abs(
            self.am_robot.position -
            self.am_robot.goal_pos
        )

        # Reward shaping
        reward = -distance

        # Bonus for reaching target
        if target_reached:
            reward += 10

        # Normal Termination
        terminated = target_reached

        # Time-Limit Truncation
        truncated = self.current_step >=  self.max_steps

        info = {}

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    # Render environment
    def render(self):

        self.am_robot.render()


# Testing
if __name__ == "__main__":

    env = gym.make(
        'am-robot-v1',
        render_mode='human'
    )

    # print("Check Environment Begin:")
    # check_env(env.unwrapped)
    # print("Check Environment End.")

    obs, info = env.reset()

    while(True):

        # Random continuous action
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        # print("Observation:", obs)
        # print("Reward:", reward)

        if terminated:
            print("Goal Reached!")
            break