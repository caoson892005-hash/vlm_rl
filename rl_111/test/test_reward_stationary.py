"""Sustained idle penalties without a live ROS graph."""

import unittest

from rl_111.reward import RewardConfig, StationaryTracker, evaluate_step


class StationaryRewardTest(unittest.TestCase):
    def outcome(self, **overrides):
        inputs = dict(goal_distance=2.0, previous_goal_distance=2.0,
                      minimum_scan=2.0, nearest_person_distance=2.0,
                      stationary_duration=2.2)
        inputs.update(overrides)
        return evaluate_step(RewardConfig(), **inputs)

    def test_grace_period_and_prolonged_idle(self):
        self.assertEqual(self.outcome(stationary_duration=2.0).reward, 0.0)
        outcome = self.outcome()
        self.assertFalse(outcome.terminated)
        self.assertEqual(outcome.components['stationary'], -0.05)
        self.assertEqual(outcome.reward, -0.05)

    def test_measured_motion_resets_continuous_idle(self):
        config = RewardConfig()
        tracker = StationaryTracker()
        for _ in range(11):
            tracker.update(config, linear_speed=0.01, elapsed=0.2)
        self.assertGreater(tracker.duration, config.stationary_grace_period)
        for speed in (0.02, -0.1):
            self.assertEqual(tracker.update(
                config, linear_speed=speed, elapsed=0.2), 0.0)
        self.assertEqual(tracker.update(
            config, linear_speed=0.0, elapsed=0.2), 0.2)

    def test_moving_detour_is_not_idle(self):
        tracker = StationaryTracker(duration=3.0)
        duration = tracker.update(
            RewardConfig(), linear_speed=0.1, elapsed=0.2)
        outcome = self.outcome(previous_goal_distance=1.9,
                               stationary_duration=duration)
        self.assertNotIn('stationary', outcome.components)
        self.assertAlmostEqual(outcome.reward, -0.2)

    def test_idle_and_proximity_penalties_add(self):
        outcome = self.outcome(nearest_person_distance=0.5)
        self.assertAlmostEqual(outcome.reward, -0.278 - 0.05)

    def test_terminal_rewards_take_priority(self):
        for inputs, reason, reward in (
                ({'nearest_person_distance': 0.2}, 'hit_person', -20.0),
                ({'minimum_scan': 0.2}, 'hit_obstacle', -10.0),
                ({'goal_distance': 0.2}, 'goal', 10.0)):
            outcome = self.outcome(**inputs)
            self.assertTrue(outcome.terminated)
            self.assertEqual(outcome.reason, reason)
            self.assertEqual(outcome.reward, reward)

    def test_zero_penalty_disables_charge(self):
        outcome = evaluate_step(
            RewardConfig(stationary_penalty=0.0), goal_distance=2.0,
            previous_goal_distance=2.0, minimum_scan=2.0,
            nearest_person_distance=2.0, stationary_duration=10.0)
        self.assertEqual(outcome.reward, 0.0)


if __name__ == '__main__':
    unittest.main()
