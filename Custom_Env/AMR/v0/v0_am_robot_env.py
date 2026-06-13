import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
from gymnasium.utils.env_checker import check_env

from Custom_Env.AMR.v0 import v0_am_robot as amr
import numpy as np

# Register this module as a gym environment. Once registered, the id is usable in gym.make()
register(
    id = 'am-robot-v0',
    entry_point = 'Custom_Env.AMR.v0.v0_am_robot_env:AMRobotEnv',
)

class AMRobotEnv(gym.Env):
    # metadata is a required attribute
    # render_modes in our environment is either None or 'human'
    # render_fps is not used in our env, but we are require to declare a non-zero value
    metadata = {"render_modes":["human"], 'render_fps': 1}

    def __init__(self, grid_rows=7, render_mode=None):

        self.grid_rows = grid_rows
        self.render_mode = render_mode

        # Initialize the AutomatedMobileRobot problem
        self.am_robot = amr.AMRobot(grid_rows=grid_rows)

        # gym requires defining the action space. The action space is robot's set of possible actiopns.
        # Training code can call action_space.sample() to randomly select an action.
        self.action_space = spaces.Discrete(len(amr.RobotAction))

        # Gym requires defining the observation space. The observation space consits of the robot's and target's set of possible positions
        # The observation space is used to validate the observation returned by reset() and step().
        # Use a 1D vector: [robot_pos, target_pos]
        self.observation_space = spaces.Box(
            low = 0,
            high = np.array([self.grid_rows-1, self.grid_rows-1]),
            shape=(2,),
            dtype=np.int32
        )

    # Gym required function (and parameters) to reset the environment
    def reset(self, seed=None, options=None):
        super().reset(seed=seed) # gym requires this call to control randomness and reproduce scenarios.

        # Reset the AutomatedMobileRobor. Optionally, pass in seed control randomness and reproduce scenarios
        self.am_robot.reset(seed=seed)

        # Construct the observation state:
        # [robot_pos, target_pos]
        obs = np.array([
             int(self.am_robot.robot_pos), 
             int(self.am_robot.target_pos)
             ], dtype=np.int32)

        # Additional info to return. For debugging 
        info = {}

        # Render environment
        if(self.render_mode == 'human'):
            self.render()

        # Return observation and info
        return obs, info
    
    # Gym required function (and parameters) to perform an action
    def step(self, action):
        # Perform action
        target_reached = self.am_robot.perform_action(amr.RobotAction(action))

        # Determine reward and termination
        reward = 0
        terminated = False
        if target_reached:
            reward = 1
            terminated = True

        # Construct the observation state:
        # [robot_pos, target_pos]
        obs = np.array([
             self.am_robot.robot_pos, 
             self.am_robot.target_pos
             ], dtype=np.int32)

        # Additional info to return.
        info = {}

        # Render environment
        if(self.render_mode == 'human'):
            self.render()

        # Return observation, reward, terminated, truncated  and info
        return obs, reward, terminated, False, info
    
    # Gym required function to render environment
    def render(self):
        self.am_robot.render()


# For testing
if __name__ == "__main__":
    env = gym.make('am-robot-v0', render_mode = 'human')

    # Use following to check our custom environment
    print("Check Environment Begin:")
    check_env(env.unwrapped)
    print("Check Environment End.")

    # Reset environment
    obs = env.reset()[0]

    # Take some random action
    for i in range(31):
        rand_action = env.action_space.sample()
        obs, reward, terminated, _, _ = env.step(rand_action)
