"""Waiting/none paired resets and route geometry without a live ROS graph."""

import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from rl_111.ros_env import SocialAvoidEnv
from rl_111.ros_interface import EnvConfig


ROOT = Path(__file__).resolve().parents[2]


class WaitingRouteConfigTest(unittest.TestCase):
    def test_legacy_config_and_yaml_round_trip(self):
        self.assertEqual(EnvConfig.from_dict({}).waiting_routes, [])
        config = EnvConfig(waiting_routes=[[2, .8, 7, 1, -1]],
                           waiting_routes_for_none=True)
        saved = yaml.safe_load(yaml.safe_dump(config.to_dict()))
        self.assertEqual(EnvConfig.from_dict(saved), config)

    def test_invalid_routes_fail_before_robot_reset(self):
        for route in ([0, 0, 3, 0], [0, 0, 3, 0, 0],
                      [0, 0, float('nan'), 0, -1], [0, 0, 1, 0, -1]):
            with self.subTest(route=route), self.assertRaises(ValueError):
                EnvConfig(waiting_routes=[route])
        with self.assertRaises(ValueError):
            EnvConfig(waiting_routes=[[0, 0, 3, 0, -1]],
                      randomize_start=False)
        for noise in (-.1, math.pi + .1, float('nan')):
            with self.assertRaises(ValueError):
                EnvConfig(waiting_yaw_noise=noise)


class WaitingResetTest(unittest.TestCase):
    def make_env(self, config):
        env = object.__new__(SocialAvoidEnv)
        env.env_config = config
        env._world = Mock()
        env._world.map_to_world.side_effect = lambda x, y, yaw: (x - 3, y, yaw)
        env._publish = Mock()
        env._spin_for = Mock()
        env._wait_for_data = Mock()
        env._sample_goal = Mock(return_value=(6, .5))
        env._robot_position_in_map = lambda: (
            env._world.teleport_robot.call_args.args[:2])
        env._bridge = Mock()
        env._bridge.observe.return_value = ({}, {'goal_distance': 5.0})
        env._ground_truth = Mock()
        env._scenario_pub = Mock()
        env._logger = Mock()
        env._free_space = None
        return env

    def test_waiting_uses_paired_endpoints_and_publishes_after_teleport(self):
        route = [7, 1, 2, .8, -1]
        env = self.make_env(EnvConfig(waiting_routes=[route],
                                      waiting_yaw_noise=0))
        # A configured free-space sampler must not replace waiting endpoints.
        env._free_space = Mock()
        events = []
        env._world.teleport_robot.side_effect = lambda *args: events.append('move')
        env._scenario_pub.publish.side_effect = lambda msg: events.append('spawn')
        with patch('rl_111.ros_env.random.choice', side_effect=['waiting', route]):
            _, info = env.reset(seed=7)
        self.assertEqual(events, ['move', 'spawn'])
        sx, sy, yaw = env._world.teleport_robot.call_args.args
        self.assertEqual((sx, sy), (7, 1))
        self.assertAlmostEqual(yaw, math.atan2(-.2, -5))
        self.assertEqual(env._goal, (2, .8))
        self.assertEqual(env._route, (4, 1, -1, .8))
        self.assertEqual(info['scenario'], 'waiting')
        command = env._scenario_pub.publish.call_args.args[0].data
        self.assertEqual(command, 'waiting route 4.000 1.000 -1.000 0.800 face -1')
        env._sample_goal.assert_not_called()
        env._free_space.sample_pose.assert_not_called()

    def test_none_preserves_shared_start_goal_and_heading_sampling(self):
        route = [2, .8, 7, 1, -1]
        env = self.make_env(EnvConfig(waiting_routes=[route]))
        pose = env.env_config.start_poses[1]
        with patch('rl_111.ros_env.random.choice', side_effect=['none', pose]), \
                patch('rl_111.ros_env.random.uniform', return_value=.4):
            env.reset()
        env._world.teleport_robot.assert_called_once_with(pose[0], pose[1], .4)
        env._sample_goal.assert_called_once_with(pose[0], pose[1])
        self.assertEqual(env._goal, (6, .5))
        self.assertNotIn('face', env._scenario_pub.publish.call_args.args[0].data)

    def test_none_controls_match_every_configured_waiting_route(self):
        config = yaml.safe_load(
            (ROOT / 'rl_111/config/rl_train.yaml').read_text())
        self.assertTrue(config['env']['waiting_routes_for_none'])
        for route in config['env']['waiting_routes']:
            poses = []
            for scenario in ('none', 'waiting'):
                with self.subTest(route=route, scenario=scenario):
                    env = self.make_env(EnvConfig.from_dict(config['env']))
                    with patch('rl_111.ros_env.random.choice',
                               side_effect=[scenario, route]), patch(
                            'rl_111.ros_env.random.uniform', return_value=.2):
                        _, info = env.reset()
                    poses.append(env._world.teleport_robot.call_args.args)
                    self.assertEqual(poses[-1][:2], tuple(route[:2]))
                    self.assertEqual(env._goal, tuple(route[2:4]))
                    self.assertEqual(info['scenario'], scenario)
                    env._sample_goal.assert_not_called()
                    command = env._scenario_pub.publish.call_args.args[0].data
                    self.assertEqual('face' in command, scenario == 'waiting')
            self.assertEqual(poses[0], poses[1])

    def test_none_controls_without_routes_keep_legacy_sampling(self):
        env = self.make_env(EnvConfig(waiting_routes_for_none=True))
        pose = env.env_config.start_poses[0]
        with patch('rl_111.ros_env.random.choice', side_effect=['none', pose]):
            env.reset()
        env._sample_goal.assert_called_once_with(pose[0], pose[1])

    def test_empty_waiting_routes_preserve_legacy_goal_sampling(self):
        env = self.make_env(EnvConfig(waiting_routes=[]))
        pose = env.env_config.start_poses[0]
        with patch('rl_111.ros_env.random.choice', side_effect=['waiting', pose]):
            env.reset()
        env._sample_goal.assert_called_once_with(pose[0], pose[1])
        self.assertEqual(env._waiting_face, -1)

    def test_face_is_reset_between_episodes(self):
        route = [2, .8, 7, 1, 1]
        env = self.make_env(EnvConfig(waiting_routes=[route]))
        with patch('rl_111.ros_env.random.choice', side_effect=['waiting', route]):
            env.reset()
        self.assertTrue(env._with_route('waiting').endswith('face 1'))
        with patch('rl_111.ros_env.random.choice',
                   side_effect=['none', env.env_config.start_poses[0]]):
            env.reset()
        self.assertEqual(env._waiting_face, -1)


class WaitingRouteGeometryTest(unittest.TestCase):
    def test_curriculum_has_fourteen_routes_with_varied_approaches(self):
        config = yaml.safe_load(
            (ROOT / 'rl_111/config/rl_train.yaml').read_text())
        routes = config['env']['waiting_routes']
        unique = {tuple(route) for route in routes}
        self.assertEqual(len(routes), 14)
        self.assertEqual(len(unique), 14)
        lengths = []
        slopes = set()
        for sx, sy, gx, gy, face in routes:
            self.assertIn((gx, gy, sx, sy, face), unique)
            lengths.append(math.hypot(gx - sx, gy - sy))
            slopes.add(round((gy - sy) / (gx - sx), 3))
        self.assertAlmostEqual(min(lengths), 3.75)
        self.assertAlmostEqual(max(lengths), 6.0)
        self.assertTrue(any(slope < 0 for slope in slopes))
        self.assertTrue(any(slope > 0 for slope in slopes))
        # Preserve the user's world (-1, .5) <-> (4, .5) reference route.
        self.assertIn((2., .5, 7., .5, -1), unique)

    def test_routes_pass_spawn_region_and_endpoints_are_clear(self):
        config = yaml.safe_load((ROOT / 'rl_111/config/rl_train.yaml').read_text())
        world = ET.parse(ROOT / 'linorobot2_gazebo/worlds/bookstorew.world')
        pose = world.getroot().find(
            "./world/model[@name='BookshelfA_01_002']/pose")
        x, y, _, _, _, yaw = map(float, pose.text.split())
        normal = np.array([math.cos(yaw), math.sin(yaw)])
        along = np.array([-normal[1], normal[0]])
        reward = config['reward']
        onset = (reward['person_collision_distance'] + reward['safety_margin']
                 + reward['proximity_zone'])
        for route in config['env']['waiting_routes']:
            with self.subTest(route=route):
                start = np.array(route[:2]) + [-3, 0]
                goal = np.array(route[2:4]) + [-3, 0]
                side = 1 if normal[1] * route[4] >= 0 else -1
                centre = np.array([x, y]) + side * 1.51 * normal
                # The entire placement strip is a rectangle. Distance to a
                # segment is convex, so its maximum occurs at a corner; this
                # bounds every random layout without copying the spawn search.
                corners = np.array([centre + a * .35 * normal + b * .6 * along
                                    for a in (-1, 1) for b in (-1, 1)])
                delta = goal - start
                ratio = np.clip((corners - start) @ delta / (delta @ delta), 0, 1)
                gaps = np.linalg.norm(corners - start - ratio[:, None] * delta,
                                      axis=1)
                # Every lane can encounter a person. The lower y=0.50 lane
                # intentionally allows distant spawns outside proximity;
                # the two upper lanes must still encounter every spawn.
                self.assertLess(float(gaps.min()), onset)
                if min(route[1], route[3]) >= 1.0:
                    self.assertLess(float(gaps.max()), onset)
                for endpoint in (start, goal):
                    relative = endpoint - centre
                    dx = max(abs(relative @ normal) - .35, 0)
                    dy = max(abs(relative @ along) - .6, 0)
                    # Even the whole goal acceptance disk stays outside the
                    # proximity zone for every possible actor placement.
                    self.assertGreater(math.hypot(dx, dy),
                                       onset + reward['goal_distance'])


if __name__ == '__main__':
    unittest.main()
