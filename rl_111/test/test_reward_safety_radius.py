"""Person protected radius and reward boundaries without a ROS graph."""

from pathlib import Path
import unittest

import yaml

from rl_111.reward import RewardConfig, evaluate_step


class RewardSafetyRadiusTest(unittest.TestCase):
    def setUp(self):
        self.config = RewardConfig(safety_margin=0.0, proximity_zone=0.45)

    def outcome(self, distance, config=None, **overrides):
        inputs = dict(goal_distance=2.0, previous_goal_distance=2.0,
                      minimum_scan=2.0, nearest_person_distance=distance)
        inputs.update(overrides)
        return evaluate_step(config or self.config, **inputs)

    def test_terminal_boundary_excludes_robot_radius(self):
        self.assertAlmostEqual(self.config.person_safety_distance, 0.25)
        for distance in (0.20, 0.249999):
            outcome = self.outcome(distance)
            self.assertTrue(outcome.terminated)
            self.assertEqual(outcome.reason, 'hit_person')
            self.assertEqual(outcome.reward, -20.0)
        self.assertFalse(self.outcome(0.25).terminated)
        self.assertFalse(self.outcome(0.250001).terminated)
        self.assertFalse(self.outcome(0.30).terminated)
        self.assertFalse(self.outcome(0.419999).terminated)

    def test_soft_onset_and_slope_remain_at_previous_distances(self):
        for distance in (0.70, 0.80, float('inf')):
            outcome = self.outcome(distance)
            self.assertFalse(outcome.terminated)
            self.assertNotIn('proximity', outcome.components)
            self.assertEqual(outcome.reward, 0.0)
        for distance, penalty in ((0.60, -0.139), (0.50, -0.278),
                                  (0.25, -0.6255)):
            self.assertAlmostEqual(self.outcome(distance).reward, penalty)

    def test_margin_is_added_exactly_once(self):
        config = RewardConfig(safety_margin=0.10, proximity_zone=0.45)
        self.assertAlmostEqual(config.person_safety_distance, 0.35)
        self.assertTrue(self.outcome(0.349999, config).terminated)
        self.assertFalse(self.outcome(0.35, config).terminated)
        self.assertNotIn('proximity', self.outcome(0.80, config).components)

    def test_person_radius_can_be_changed_independently(self):
        config = RewardConfig(person_collision_distance=0.30,
                              safety_margin=0.05)
        self.assertAlmostEqual(config.person_safety_distance, 0.35)

    def test_safety_violation_takes_priority_over_goal_and_wall(self):
        for overrides in ({'goal_distance': 0.1}, {'minimum_scan': 0.1}):
            outcome = self.outcome(0.20, **overrides)
            self.assertEqual(outcome.reason, 'hit_person')
            self.assertEqual(outcome.components, {'collision_person': -20.0})
        self.assertEqual(self.outcome(0.80, minimum_scan=0.1).reason,
                         'hit_obstacle')
        self.assertEqual(self.outcome(0.80, goal_distance=0.1).reason, 'goal')

    def test_progress_and_idle_still_add_to_proximity(self):
        outcome = self.outcome(0.50, previous_goal_distance=2.10,
                               stationary_duration=2.2)
        self.assertAlmostEqual(outcome.reward, 0.20 - 0.278 - 0.05)

    def test_legacy_config_and_saved_config_round_trip(self):
        legacy = RewardConfig.from_dict({'person_collision_distance': 0.25})
        self.assertEqual(legacy.safety_margin, 0.0)
        self.assertTrue(self.outcome(0.24, legacy).terminated)
        self.assertFalse(self.outcome(0.30, legacy).terminated)
        self.assertEqual(RewardConfig.from_dict(self.config.to_dict()), self.config)

    def test_training_yaml_restores_original_boundary(self):
        config_path = Path(__file__).resolve().parents[1] / 'config' / 'rl_train.yaml'
        with config_path.open() as handle:
            config = RewardConfig.from_dict(yaml.safe_load(handle)['reward'])
        self.assertAlmostEqual(config.person_safety_distance, 0.25)
        self.assertAlmostEqual(config.person_safety_distance + config.proximity_zone,
                               0.70)
        self.assertFalse(self.outcome(0.40, config).terminated)
        self.assertEqual(self.outcome(0.24, config).reason, 'hit_person')
        self.assertNotIn('robot_radius', config.to_dict())

    def test_invalid_radii_and_margin_are_rejected(self):
        for name in ('person_collision_distance', 'safety_margin'):
            for value in (-0.1, float('inf'), float('nan')):
                with self.subTest(parameter=name, value=value):
                    with self.assertRaises(ValueError):
                        RewardConfig(**{name: value})


if __name__ == '__main__':
    unittest.main()
