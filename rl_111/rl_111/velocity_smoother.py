"""Limit changes in base-frame velocity commands, without ROS dependencies."""

import math


class VelocitySmoother:
    """Apply identical command acceleration limits in training and deployment."""

    def __init__(self, linear_acceleration, angular_acceleration):
        # Zero disables an axis, preserving checkpoints saved before smoothing.
        for value in (linear_acceleration, angular_acceleration):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError('command acceleration limits must be finite '
                                 'and non-negative')
        self.linear_acceleration = linear_acceleration
        self.angular_acceleration = angular_acceleration
        self.reset()

    def reset(self):
        """Forget the previous command after an immediate stop or episode reset."""
        self.linear = 0.0
        self.angular = 0.0

    @staticmethod
    def _limit(target, previous, acceleration, dt):
        if acceleration == 0.0:
            return target
        change = acceleration * dt
        return previous + max(-change, min(change, target - previous))

    def apply(self, linear, angular, dt):
        """Return m/s and rad/s, using one control period in seconds.

        Normal acceleration, braking and steering reversals are bounded. Safety
        stops must bypass this method and call reset(), so braking is not delayed
        when sensor data is lost or an episode ends.
        """
        if not all(math.isfinite(value) for value in (linear, angular, dt)):
            raise ValueError('velocity commands and control period must be finite')
        if dt <= 0.0:
            raise ValueError('control period must be positive')
        self.linear = self._limit(
            linear, self.linear, self.linear_acceleration, dt)
        self.angular = self._limit(
            angular, self.angular, self.angular_acceleration, dt)
        return self.linear, self.angular
