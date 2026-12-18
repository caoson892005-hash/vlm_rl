"""Record deployment goal durations without depending on a running ROS graph."""

import csv
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time


class TravelTimeRecorder:
    """Append all sessions to one CSV, keeping ROS and wall seconds separate."""

    fields = (
        'started_utc', 'model_path', 'status', 'goal_frame', 'goal_x_m',
        'goal_y_m', 'start_ros_s', 'end_ros_s', 'elapsed_ros_s',
        'elapsed_wall_s', 'arrival_radius_m',
    )

    def __init__(self, directory, model_path, arrival_radius,
                 filename='travel_times1.csv'):
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / filename
        # Append preserves previous runs; locking avoids duplicate headers or
        # interleaved rows if two recorder sessions open the shared file.
        with self.path.open('a', newline='') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0, 2)
            if handle.tell() == 0:
                csv.DictWriter(handle, fieldnames=self.fields).writeheader()
        self._model_path = model_path
        self._arrival_radius = arrival_radius
        self._active = None

    def start(self, ros_s, frame, goal):
        self.finish(ros_s, 'replaced')
        self._active = {
            'started_utc': datetime.now(timezone.utc).isoformat(),
            'model_path': self._model_path,
            'goal_frame': frame,
            'goal_x_m': goal[0],
            'goal_y_m': goal[1],
            'start_ros_s': ros_s,
            'arrival_radius_m': self._arrival_radius,
        }
        self._wall_start = time.monotonic()

    def finish(self, ros_s, status):
        if self._active is None:
            return None
        row = dict(self._active)
        elapsed = ros_s - row['start_ros_s']
        # A reset Gazebo clock cannot produce a valid route duration.
        row.update(
            status=status if elapsed >= 0 else 'clock_reset',
            end_ros_s=ros_s,
            elapsed_ros_s=elapsed if elapsed >= 0 else '',
            elapsed_wall_s=time.monotonic() - self._wall_start,
        )
        with self.path.open('a', newline='') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            csv.DictWriter(handle, fieldnames=self.fields).writerow(row)
        self._active = None
        return row
