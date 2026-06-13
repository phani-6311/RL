import random
import pygame
import sys
import os

class AMRobot:

    def __init__(self, fps=20):

        # Continuous world limits
        self.min_position = -1.0
        self.max_position = 1.0

        # Velocity limits
        self.min_velocity = -0.5
        self.max_velocity = 0.5

        # frequency = 20 Hz
        self.dt = 0.05

        # Start and goal
        self.start_pos = 0.7
        self.goal_pos = -0.7

        # RNG
        self.rng = random.Random()

        self.fps = fps
        self.last_velocity = 0.0

        self.reset()
        self._init_pygame()


    # Pygame Init
 
    def _init_pygame(self):

        pygame.init()
        pygame.display.init()

        self.clock = pygame.time.Clock()

        # Window
        self.width = 800
        self.height = 200
        self.window = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("AMR")

        # Colors
        self.bg_color = (255, 255, 255)
        self.robot_color = (0, 0, 255)
        self.goal_color = (255, 0, 0)
        self.line_color = (0, 0, 0)


        # Load images
        base_path = os.path.dirname(__file__)

        car_path = os.path.join(base_path, "sprites/car.png")
        flag_path = os.path.join(base_path, "sprites/flag.png")

        car_img = pygame.image.load(car_path)
        flag_img = pygame.image.load(flag_path)

        # Resize images
        self.car_img = pygame.transform.scale(car_img, (40, 40))
        self.flag_img = pygame.transform.scale(flag_img, (40, 40))
        
        # Font
        self.font = pygame.font.SysFont("Calibri", 24)


    # Reset

    def reset(self, seed=None):

        if seed is not None:
            self.rng.seed(seed)

        self.position = self.start_pos
        return self.position


    # Step

    def perform_action(self, velocity):

        # Clamp velocity
        velocity = max(self.min_velocity, min(self.max_velocity, velocity))
        self.last_velocity = velocity

        # Dynamics
        self.position = self.position + velocity * self.dt

        # Clamp position
        self.position = max(self.min_position, min(self.max_position, self.position))

        # Goal condition
        done = abs(self.position - self.goal_pos) < 0.02

        return done


    # Render

    def render(self):

        self._process_events()

        self.window.fill(self.bg_color)

        # Draw center line
        y = self.height // 2
        pygame.draw.line(self.window, self.line_color, (50, y), (750, y), 2)

        # Convert position [-1,1] → pixel [50,750]
        def to_pixel(x):
            return int(50 + (x + 1) * (700 / 2))

        robot_x = to_pixel(self.position)
        goal_x = to_pixel(self.goal_pos)

        # Draw goal
        self.window.blit(
            self.flag_img,
            (goal_x, y - 40)   # center alignment
        )

        # Draw robot
        self.window.blit(
            self.car_img,
            (robot_x, y - 40)
        )

        # Info text
        text = self.font.render(
            f"Pos: {self.position:.2f}  Vel: {self.last_velocity:.2f}",
            True,
            (0, 0, 0),
        )
        self.window.blit(text, (50, 20))

        pygame.display.update()
        self.clock.tick(self.fps)


    # Events

    def _process_events(self):

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()


# Testing

if __name__ == "__main__":

    env = AMRobot()

    while True:

        # Random continuous velocity
        velocity = env.rng.uniform(-0.5, 0.5)

        done = env.perform_action(velocity)

        env.render()

        if done:
            print("Goal reached!")
            env.reset()