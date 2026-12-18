"""Deterministic command ramps and stop resets without a live ROS graph."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rl_111.velocity_smoother import VelocitySmoother


class VelocitySmootherTest(unittest.TestCase):
    def test_startup_and_convergence_without_overshoot(self):
        smoother = VelocitySmoother(0.5, 1.0)
        for step in range(1, 8):
            linear, angular = smoother.apply(0.5, 0.85, 0.2)
            self.assertAlmostEqual(linear, min(step * 0.1, 0.5))
            self.assertAlmostEqual(angular, min(step * 0.2, 0.85))

    def test_steering_reversal_is_bounded(self):
        smoother = VelocitySmoother(0.5, 1.0)
        for _ in range(5):
            smoother.apply(0.5, 1.0, 0.2)
        angular = 1.0
        for _ in range(10):
            _, next_angular = smoother.apply(0.5, -1.0, 0.2)
            self.assertLessEqual(abs(next_angular - angular), 0.2 + 1e-12)
            angular = next_angular
        self.assertAlmostEqual(angular, -1.0)

    def test_normal_braking_is_limited(self):
        smoother = VelocitySmoother(0.5, 1.0)
        for _ in range(5):
            smoother.apply(0.5, 1.0, 0.2)
        linear, angular = smoother.apply(0.0, 0.0, 0.2)
        self.assertAlmostEqual(linear, 0.4)
        self.assertAlmostEqual(angular, 0.8)

    def test_stop_reset_discards_previous_episode_command(self):
        smoother = VelocitySmoother(0.5, 1.0)
        for _ in range(5):
            smoother.apply(0.5, 1.0, 0.2)
        smoother.reset()
        self.assertEqual((smoother.linear, smoother.angular), (0.0, 0.0))
        linear, angular = smoother.apply(0.5, -1.0, 0.2)
        self.assertAlmostEqual(linear, 0.1)
        self.assertAlmostEqual(angular, -0.2)

    def test_disabled_axes_preserve_legacy_actions(self):
        smoother = VelocitySmoother(0.0, 0.0)
        for command in ((0.5, 1.0), (-0.5, -1.0), (0.0, 0.0)):
            self.assertEqual(smoother.apply(*command, 0.2), command)
        smoother = VelocitySmoother(0.0, 1.0)
        linear, angular = smoother.apply(0.5, -1.0, 0.2)
        self.assertEqual(linear, 0.5)
        self.assertAlmostEqual(angular, -0.2)

    def test_limits_scale_with_control_period(self):
        smoother = VelocitySmoother(0.5, 1.0)
        self.assertEqual(smoother.apply(-0.5, 1.0, 0.1), (-0.05, 0.1))

    def test_invalid_limits_are_rejected(self):
        for invalid in (-1.0, float('inf'), float('nan')):
            for limits in ((invalid, 1.0), (0.5, invalid)):
                with self.assertRaises(ValueError):
                    VelocitySmoother(*limits)

    def test_invalid_commands_do_not_change_state(self):
        smoother = VelocitySmoother(0.5, 1.0)
        for command in ((float('nan'), 0.0, 0.2),
                        (0.0, float('inf'), 0.2),
                        (0.0, 0.0, float('nan')),
                        (0.0, 0.0, 0.0), (0.0, 0.0, -0.2)):
            with self.assertRaises(ValueError):
                smoother.apply(*command)
            self.assertEqual((smoother.linear, smoother.angular), (0.0, 0.0))


class VelocitySmootherWiringTest(unittest.TestCase):
    """Exercise actual train/runtime publishing methods with fake ROS inputs."""

    def test_train_and_runtime_publish_identical_smoothed_commands(self):
        from rl_111.agent_node import SocialRlAgent
        from rl_111.ros_env import SocialAvoidEnv
        from rl_111.ros_interface import EnvConfig

        config = EnvConfig(command_linear_acceleration=0.5,
                           command_angular_acceleration=1.0,
                           pause_between_steps=False)
        training = SimpleNamespace(
            env_config=config, _velocity_smoother=VelocitySmoother(0.5, 1.0),
            _cmd_pub=Mock(), _node=Mock(),
            _spin_for=Mock(side_effect=RuntimeError('end fake simulation tick')))
        training._publish = lambda v, w: SocialAvoidEnv._publish(training, v, w)
        runtime = SimpleNamespace(
            _env_config=config, _velocity_smoother=VelocitySmoother(0.5, 1.0),
            _goal=(2.0, 0.0), _goal_reached=False, _goal_distance=0.2,
            _bridge=Mock(), _model=Mock(), _cmd_pub=Mock(),
            _lstm_states=None, _episode_start=True, _deterministic=True)
        runtime._bridge.observe.return_value = (
            {}, {'people_transform_valid': True, 'goal_distance': 2.0})
        for action in ([1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]):
            runtime._model.predict.return_value = (action, None)
            with self.assertRaisesRegex(RuntimeError, 'fake simulation tick'):
                SocialAvoidEnv.step(training, action)
            SocialRlAgent._control_step(runtime)
            train_command = training._cmd_pub.publish.call_args.args[0]
            run_command = runtime._cmd_pub.publish.call_args.args[0]
            self.assertEqual(train_command, run_command)

    def test_explicit_stops_publish_zero_and_reset_both_paths(self):
        from rl_111.agent_node import SocialRlAgent
        from rl_111.ros_env import SocialAvoidEnv

        for runtime in (False, True):
            holder = SimpleNamespace(
                _velocity_smoother=VelocitySmoother(0.5, 1.0), _cmd_pub=Mock())
            holder._velocity_smoother.apply(0.5, 1.0, 1.0)
            if runtime:
                with patch('rl_111.agent_node.rclpy.ok', return_value=True):
                    SocialRlAgent.stop(holder)
            else:
                SocialAvoidEnv._publish(holder, 0.0, 0.0)
            command = holder._cmd_pub.publish.call_args.args[0]
            self.assertEqual((command.linear.x, command.angular.z), (0.0, 0.0))
            smoother = holder._velocity_smoother
            self.assertEqual((smoother.linear, smoother.angular), (0.0, 0.0))

    def test_saved_configuration_round_trip_and_legacy_defaults(self):
        from rl_111.ros_interface import EnvConfig

        legacy = EnvConfig.from_dict({'max_linear_speed': 0.5})
        self.assertEqual(legacy.command_linear_acceleration, 0.0)
        self.assertEqual(legacy.command_angular_acceleration, 0.0)
        config = EnvConfig(command_linear_acceleration=0.5,
                           command_angular_acceleration=1.0)
        self.assertEqual(EnvConfig.from_dict(config.to_dict()), config)


if __name__ == '__main__':
    unittest.main()
