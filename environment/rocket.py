import gymnasium as gym
from gymnasium import spaces
import numpy as np


class RocketLandingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps=1000):
        super().__init__()

        self.max_steps = max_steps
        self.pad_center = 50.0
        self.pad_width = 10.0

        self.gravity = 0.05
        self.main_thrust = 0.12
        self.side_thrust = 0.05

        self.max_x = 100.0
        self.max_y = 100.0
        self.max_velocity = 10.0

        self.observation_space = spaces.Box(
            low=np.array([0, 0, -10, -10, -np.pi], dtype=np.float32),
            high=np.array([100, 100, 10, 10, np.pi], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(4)

    def _get_obs(self):
        return np.array(
            [self.x, self.y, self.vx, self.vy, self.angle],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.x = float(self.np_random.uniform(40, 60))
        self.y = float(self.np_random.uniform(30.0, 80.0))
        self.vx = float(self.np_random.uniform(-0.1, 0.1))
        self.vy = 0.0
        self.angle = 0.0
        self.steps = 0

        return self._get_obs(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.steps += 1
        terminated = False
        truncated = False
        previous_y = self.y

        if action == 1:
            self.vy += self.main_thrust
        elif action == 2:
            self.vx -= self.side_thrust
        elif action == 3:
            self.vx += self.side_thrust

        self.vy -= self.gravity

        self.vx = float(np.clip(self.vx, -self.max_velocity, self.max_velocity))
        self.vy = float(np.clip(self.vy, -self.max_velocity, self.max_velocity))

        self.x += self.vx
        self.y += self.vy

        x_error = abs(self.x - self.pad_center)
        target_vy = -0.15 if self.y > 5.0 else -0.08
        reward = (
            -0.02
            - 0.05 * x_error
            - 0.10 * abs(self.vx)
            - 0.03 * abs(self.vy - target_vy)
            + 2.0 * (previous_y - self.y)
            - 0.02 * (self.y / self.max_y)
        )
        if action != 0:
            reward -= 0.001

        info = {"safe_landing": False}

        if self.y <= 0.0:
            self.y = 0.0

            safe = (
                abs(self.x - self.pad_center) <= self.pad_width / 2
                and abs(self.vx) < 0.5
                and abs(self.vy) < 0.5
            )

            terminated = True
            info = {
                "safe_landing": safe,
                "x": self.x,
                "y": self.y,
                "vx": self.vx,
                "vy": self.vy,
            }

            if safe:
                reward += 1000.0
            else:
                reward -= 100.0

        elif self.y > self.max_y:
            self.y = self.max_y
            terminated = True
            reward -= 100.0
            info = {
                "safe_landing": False,
                "reason": "Altitude limit",
                "x": self.x,
                "y": self.y,
                "vx": self.vx,
                "vy": self.vy,
            }

        elif self.x < 0.0 or self.x > self.max_x:
            terminated = True
            reward -= 100.0
            info = {
                "safe_landing": False,
                "reason": "Out of bounds",
                "x": self.x,
                "y": self.y,
                "vx": self.vx,
                "vy": self.vy,
            }

        if self.steps >= self.max_steps and not terminated:
            truncated = True
            reward -= 20.0
            info["reason"] = "Timeout"

        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        print(
            f"X={self.x:.2f}, Y={self.y:.2f}, "
            f"VX={self.vx:.2f}, VY={self.vy:.2f}"
        )

    def close(self):
        pass
