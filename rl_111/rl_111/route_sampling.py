"""`walking` encounter sampling, ported from social_rl/route_sampling.py.

Kept identical to social_rl's copy on purpose: rl_111 is the no-VLM baseline
that is compared against social_rl, so both have to meet walkers drawn by the
same algorithm from the same distributions.
"""

import math
import random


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
