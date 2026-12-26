
import unittest

from rocket import RocketLandingEnv


class RocketControllerTests(unittest.TestCase):
    def test_manual_controller_lands_safely(self):
        env = RocketLandingEnv()
        successes = 0

        try:
            for seed in range(100):
                obs, _ = env.reset(seed=seed)
                for _ in range(env.max_steps):
                    x, y, vx, vy, _ = map(float, obs)
                    x_error = env.pad_center - x
                    target_vx = max(-0.25, min(0.25, 0.15 * x_error))

                    if vx < target_vx - 0.04:
                        horizontal_action = 3
                    elif vx > target_vx + 0.04:
                        horizontal_action = 2
                    else:
                        horizontal_action = 0

                    if y > 25:
                        target_vy = -1.0
                    elif y > 10:
                        target_vy = -0.6
                    elif y > 4:
                        target_vy = -0.35
                    elif y > 1:
                        target_vy = -0.15
                    else:
                        target_vy = -0.05

                    if vy < target_vy - 0.05:
                        action = 1
                    elif abs(vx - target_vx) > 0.08 and abs(x_error) > 0.5:
                        action = horizontal_action
                    else:
                        action = 0

                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        if info.get("safe_landing", False):
                            successes += 1
                        break
        finally:
            env.close()

        self.assertGreaterEqual(successes, 90)


if __name__ == "__main__":
    unittest.main()