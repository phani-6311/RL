import random
from enum import Enum

# Actions the robot is capable of performing i.e. go in a certain direction
class RobotAction(Enum):
    LEFT = 0
    RIGHT = 1

# The 1D Line is divided into grid. Use these 'tiles' to represent the objects on the grid.
class GridTile(Enum):
    _FLOOR = 0
    ROBOT = 1
    TARGET = 2

    # Return the first letter of title name, for printing it in the console
    def __str__(self):
        return self.name[:1]


class AMRobot:

    # Initialize the Grid size.
    def __init__(self, grid_rows=7):

        self.grid_rows = grid_rows

        # Dedicated RNG
        self.rng = random.Random()

        self.reset()

    def reset(self, seed=None):

        # Set seed only if provided
        if seed is not None:
            self.rng.seed(seed)

        # Initialize Robot's starting position
        self.robot_pos = 0

        # Random target position
        self.target_pos = self.rng.randint(1, self.grid_rows - 1)

    def perform_action(self, robot_action: RobotAction):
        # Move robot to the next cell
        if robot_action == RobotAction.LEFT:
            if self.robot_pos > 0:
                self.robot_pos -= 1

        elif robot_action == RobotAction.RIGHT:
            if self.robot_pos < self.grid_rows - 1:
                self.robot_pos += 1
        # return true if Robot reches the Target
        done = self.robot_pos == self.target_pos

        # print("Robot:", self.robot_pos)
        # print("Target:", self.target_pos)
        # print("Done:", done)

        return done

    def render(self):
        # Print current state on console
        for r in range(self.grid_rows):

            if r == self.robot_pos and r == self.target_pos:
                print("X", end=' ')

            elif r == self.robot_pos:
                print(GridTile.ROBOT, end=' ')

            elif r == self.target_pos:
                print(GridTile.TARGET, end=' ')

            else:
                print(GridTile._FLOOR, end=' ')

        print() # new line

# Testing
if __name__ == "__main__":
    amrobot = AMRobot()
    amrobot.render()

    for i in range(12):
        rand_action = amrobot.rng.choice(list(RobotAction))
        print(rand_action)
        amrobot.perform_action(rand_action)
        amrobot.render()