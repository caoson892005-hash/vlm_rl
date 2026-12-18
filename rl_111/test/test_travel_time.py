"""Regression coverage for route durations and incomplete deployment attempts."""

import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rl_111.travel_time import TravelTimeRecorder


class TravelTimeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.recorder = TravelTimeRecorder(
            self.directory.name, '/models/policy.zip', 0.25)

    def rows(self):
        with self.recorder.path.open(newline='') as handle:
            return list(csv.DictReader(handle))

    def test_arrival_persists_simulation_and_wall_durations_once(self):
        with patch('rl_111.travel_time.time.monotonic',
                   side_effect=[100.0, 140.0]):
            self.recorder.start(10.0, 'odom', (3.0, 4.0))
            row = self.recorder.finish(30.0, 'reached')
        self.assertEqual(row['elapsed_ros_s'], 20.0)
        self.assertEqual(row['elapsed_wall_s'], 40.0)
        self.assertIsNone(self.recorder.finish(31.0, 'reached'))
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['status'], 'reached')
        self.assertEqual(rows[0]['goal_frame'], 'odom')
        self.assertEqual(rows[0]['goal_x_m'], '3.0')
        self.assertEqual(rows[0]['model_path'], '/models/policy.zip')
        self.assertEqual(rows[0]['arrival_radius_m'], '0.25')

    def test_replacement_and_shutdown_are_not_successful_routes(self):
        self.recorder.start(1.0, 'odom', (3.0, 4.0))
        self.recorder.start(8.0, 'odom', (6.0, 7.0))
        self.recorder.finish(10.0, 'shutdown')
        rows = self.rows()
        self.assertEqual([row['status'] for row in rows],
                         ['replaced', 'shutdown'])
        self.assertEqual([row['elapsed_ros_s'] for row in rows],
                         ['7.0', '2.0'])

    def test_backward_clock_is_not_a_valid_duration(self):
        self.recorder.start(50.0, 'odom', (3.0, 4.0))
        self.recorder.finish(2.0, 'reached')
        self.assertEqual(self.rows()[0]['status'], 'clock_reset')
        self.assertEqual(self.rows()[0]['elapsed_ros_s'], '')

    def test_paused_simulation_keeps_wall_time_separate(self):
        with patch('rl_111.travel_time.time.monotonic',
                   side_effect=[100.0, 110.0]):
            self.recorder.start(5.0, 'odom', (3.0, 4.0))
            row = self.recorder.finish(5.0, 'shutdown')
        self.assertEqual(row['elapsed_ros_s'], 0.0)
        self.assertEqual(row['elapsed_wall_s'], 10.0)

    def test_sessions_do_not_overwrite_existing_data(self):
        self.recorder.start(1.0, 'odom', (3.0, 4.0))
        self.recorder.finish(5.0, 'shutdown')
        other = TravelTimeRecorder(self.directory.name, '/other.zip', 0.2)
        other.start(10.0, 'odom', (6.0, 7.0))
        other.finish(20.0, 'reached')
        self.assertEqual(self.recorder.path, other.path)
        self.assertEqual(self.recorder.path.name, 'travel_times1.csv')
        self.assertEqual(len(list(Path(self.directory.name).glob('*.csv'))), 1)
        rows = self.rows()
        self.assertEqual([row['model_path'] for row in rows],
                         ['/models/policy.zip', '/other.zip'])
        self.assertEqual([row['status'] for row in rows],
                         ['shutdown', 'reached'])
        with other.path.open(newline='') as handle:
            self.assertEqual(list(csv.reader(handle)).count(
                list(TravelTimeRecorder.fields)), 1)


class TravelTimeWiringTest(unittest.TestCase):
    """Call the real agent callbacks with fake inputs, without moving a robot."""

    setUp = TravelTimeTest.setUp
    rows = TravelTimeTest.rows

    def make_agent(self):
        from rl_111.agent_node import SocialRlAgent

        node = SimpleNamespace(
            _env_config=SimpleNamespace(goal_frame='odom', scan_topic='/scan'),
            _goal=None, _goal_identity=None, _goal_reached=False,
            _goal_distance=0.25, _travel_time=self.recorder,
            _reset_policy_state=Mock(), stop=Mock(),
            get_clock=Mock(), get_logger=Mock(), _bridge=Mock(), _model=Mock())
        node.get_clock().now().nanoseconds = 10_000_000_000
        node._finish_travel_time = lambda status: (
            SocialRlAgent._finish_travel_time(node, status))
        return node

    def test_duplicate_goal_does_not_restart_timer_and_arrival_is_saved(self):
        from geometry_msgs.msg import PoseStamped
        from rl_111.agent_node import SocialRlAgent

        node = self.make_agent()
        goal = PoseStamped()
        goal.header.frame_id = 'odom'
        goal.pose.position.x = 3.0
        SocialRlAgent._on_goal(node, goal)
        node.get_clock().now().nanoseconds = 20_000_000_000
        SocialRlAgent._on_goal(node, goal)
        node._bridge.observe.return_value = (
            {}, {'people_transform_valid': True, 'goal_distance': 0.2})
        SocialRlAgent._control_step(node)
        SocialRlAgent._control_step(node)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]['elapsed_ros_s'], '10.0')
        self.assertEqual(self.rows()[0]['status'], 'reached')
        node._model.predict.assert_not_called()

    def test_sensor_wait_is_included_and_logging_error_does_not_block_stop(self):
        from geometry_msgs.msg import PoseStamped
        from rl_111.agent_node import SocialRlAgent

        node = self.make_agent()
        SocialRlAgent._on_goal(node, PoseStamped())
        node._bridge.has_scan.return_value = False
        SocialRlAgent._control_step(node)
        self.assertEqual(self.rows(), [])
        self.assertFalse(node._goal_reached)
        node._bridge.has_scan.return_value = True
        node._bridge.observe.return_value = (
            {}, {'people_transform_valid': True, 'goal_distance': 0.1})
        node.get_clock().now().nanoseconds = 30_000_000_000
        with patch.object(self.recorder, 'finish', side_effect=OSError('disk')):
            SocialRlAgent._control_step(node)
        self.assertTrue(node._goal_reached)
        node.stop.assert_called()
        node.get_logger().error.assert_called()


if __name__ == '__main__':
    unittest.main()
