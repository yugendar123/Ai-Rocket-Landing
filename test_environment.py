
import unittest

from environment.rocket import RocketLandingEnv


class RocketLandingEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = RocketLandingEnv()

    def tearDown(self):
        self.env.close()

    def test_reset_returns_observation_and_valid_info(self):
        observation, info = self.env.reset(seed=42)
        self.assertEqual(observation.shape, (5,))
        self.assertEqual(info, {})

    def test_no_thrust_decreases_height_and_downward_velocity(self):
        observation, _ = self.env.reset(seed=42)
        next_observation, reward, terminated, truncated, _ = self.env.step(0)
        self.assertLess(next_observation[1], observation[1])
        self.assertLess(next_observation[3], observation[3])
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_invalid_action_is_rejected(self):
        self.env.reset(seed=42)
        with self.assertRaises(ValueError):
            self.env.step(99)


if __name__ == "__main__":
    unittest.main()