"""Pure fixed-list route sampling shared by RL episode reset tests and ROS."""

import math
import random


def sample_list_route(start_poses, goals, minimum_goal_distance,
                      reverse_list_routes, rng=random, *,
                      minimum_route_distance=None):
    """Choose one valid list route and optionally reverse its two endpoints.

    Reversing an already selected pair preserves the authored route set. It is
    intentionally different from mixing both coordinate lists, which would
    introduce start-to-start and goal-to-goal episodes with unknown clearance.
    """
    pose = rng.choice(start_poses)
    start = (float(pose[0]), float(pose[1]))
    route_distance = max(
        minimum_goal_distance,
        minimum_route_distance if minimum_route_distance is not None
        else minimum_goal_distance)
    candidates = [tuple(goal) for goal in goals
                  if math.hypot(goal[0] - start[0], goal[1] - start[1])
                  >= route_distance]
    if not candidates:
        raise RuntimeError(
            f'every goal is closer than {route_distance} m to '
            f'the start pose ({start[0]:.2f}, {start[1]:.2f}). Add a '
            f'farther goal or lower minimum_goal_distance.')
    goal = rng.choice(candidates)
    if reverse_list_routes and rng.random() < 0.5:
        return goal, start
    return start, goal


def route_start_yaw(start, goal, yaw_noise=0.0, rng=random):
    """Aim a route-starting robot at its goal, with bounded yaw noise."""
    if not 0.0 <= yaw_noise <= math.pi / 2.0:
        raise ValueError('talking_start_yaw_noise must be in [0, pi/2] radians')
    heading = math.atan2(goal[1] - start[1], goal[0] - start[0])
    return heading + rng.uniform(-yaw_noise, yaw_noise)


def route_seed_frame(goal_frame, waiting_route, list_route):
    """Return the frame used to seed an explicitly authored route.

    A fixed route's start, goal and initial heading form one geometric
    contract.  Seed its localization in `goal_frame`, otherwise an EKF reset
    in `map` can report a different odom pose and make a valid route look as
    though it starts at its goal.  Freely sampled episodes retain the legacy
    map-frame seed because they sample their goal after reset.
    """
    if waiting_route is not None or list_route is not None:
        return goal_frame
    return 'map'


def sample_walking_encounter(start, goal, *, categories, meet_time,
                             robot_speed, max_lead, after_meet,
                             goal_clearance, path_is_clear, rng=random):
    """Lay out one `walking` encounter on the straight line start -> goal.

    A meeting point P is chosen on the route. The walker is spawned later, by
    ros_env, when the robot's progress along the route reaches `trigger`; it
    then needs the same time T to reach P that the robot needs at
    `robot_speed`, so both arrive there together whatever the robot did
    before (turning on the spot, detouring). The walker crosses at an angle
    phi to the route drawn from `categories` (each a dict with share, phi_min,
    phi_max in degrees and v_min, v_max in m/s) and keeps walking `after_meet`
    metres past P.

    Returns None when this draw does not fit (route too short, walker line
    blocked by the map, walker spawning on the robot or the goal); the caller
    draws again.
    """
    length = math.dist(start, goal)
    heading = math.atan2(goal[1] - start[1], goal[0] - start[0])
    pick = rng.random() * sum(c['share'] for c in categories)
    for category in categories:
        pick -= category['share']
        if pick <= 0.0:
            break
    phi = math.radians(rng.uniform(category['phi_min'], category['phi_max']))
    phi *= rng.choice((-1.0, 1.0))
    speed = rng.uniform(category['v_min'], category['v_max'])
    meet = min(rng.uniform(meet_time[0], meet_time[1]), max_lead / speed)

    earliest = max(robot_speed * meet, 1.0)
    latest = length - goal_clearance
    if latest <= earliest:
        return None
    along = rng.uniform(earliest, latest)
    meet_x = start[0] + along * math.cos(heading)
    meet_y = start[1] + along * math.sin(heading)
    walk = heading + phi
    lead = speed * meet
    spawn = (meet_x - lead * math.cos(walk), meet_y - lead * math.sin(walk))
    end = (meet_x + after_meet * math.cos(walk),
           meet_y + after_meet * math.sin(walk))
    trigger = along - robot_speed * meet
    robot_at_spawn = (start[0] + trigger * math.cos(heading),
                      start[1] + trigger * math.sin(heading))
    if (math.dist(robot_at_spawn, spawn) < 1.0
            or math.dist(spawn, goal) < 0.8 or math.dist(end, goal) < 0.5
            or not path_is_clear(spawn, end)):
        return None
    return {'category': category['name'], 'phi': math.degrees(phi),
            'speed': speed, 'meet_time': meet, 'meet': (meet_x, meet_y),
            'spawn': spawn, 'end': end, 'trigger': trigger,
            'start': tuple(start), 'goal': tuple(goal)}
