"""Reward and episode termination for the person-avoidance task.

Reward uses terminal events, goal progress, proximity and sustained-idle penalties:

    r(s_t, a_t) =
        -20                              if d_min < 0 (person safety violation)
        +10                              nếu d_goal <= ρ_robot  (đến đích)
        2 * (d_goal_prev - d_goal_curr) + r_proximity + r_obstacle_proximity
        + r_stationary otherwise

    r_proximity = proximity_gain * (d_min - proximity_zone)
                  if 0 <= d_min < proximity_zone, else 0.
    The terminal person boundary is 0.25 m and soft charging starts at 0.70 m.
    Robot radius is not added to the person-distance reward.
    r_stationary = -0.05 after more than 2 s below 0.02 m/s, else 0.
    r_obstacle_proximity = obstacle_proximity_gain * (c - obstacle_proximity_zone)
                  if 0 <= c < obstacle_proximity_zone, else 0,
                  c = minimum_scan - obstacle_collision_distance.

    Trong đó:
        d_min   = nearest_person_distance - person_safety_distance
        person_safety_distance = person_collision_distance + safety_margin
                  (clearance from the protected region, not measured body contact)
        d_goal  = khoảng cách Euclidean từ robot đến goal
        ρ_robot = goal_distance (ngưỡng "đến đích")

Va chạm tường/bàn (từ laser) vẫn là terminal riêng với penalty -10,
tách biệt khỏi người để policy học phân biệt hai loại vật cản.

Đã bỏ so với phiên bản cũ:
    - step_penalty:   replaced by a penalty only after sustained idle;
                      brief stops and turns remain uncharged.
    - heading_gain:   phạt ngầm hành vi né người (robot phải xoay ra khỏi
                      hướng goal khi né → bị trừ điểm → tránh học né).
    - social field:   constraint field phức tạp, giờ dùng proximity đơn giản.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RewardConfig:
    """Trọng số và ngưỡng khoảng cách. Tất cả khoảng cách tính bằng mét."""

    # ------------------------------------------------------------------ #
    # Terminal: đến đích                                                   #
    # ------------------------------------------------------------------ #
    # Reward khi robot đến đủ gần goal. Đủ lớn để policy luôn ưu tiên
    # hoàn thành nhiệm vụ hơn là farming progress shaping.
    goal_reward: float = 10.0

    # Khoảng cách tính là "đến đích" (ρ_robot). Khớp với robot_radius
    # trong nav_sim.yaml để goal không cần robot đứng chính xác tâm.
    goal_distance: float = 0.35

    # ------------------------------------------------------------------ #
    # Terminal: va chạm người                                              #
    # ------------------------------------------------------------------ #
    # Entering the protected person region ends an episode; this is a
    # training safety rule, not proof that the Gazebo meshes made contact.
    # -20 (gấp đôi va tường) để policy học ưu tiên tránh người hơn tường.
    person_collision_penalty: float = -20.0

    # Person protected radius in metres, finite >= 0; default 0.25.
    # With safety_margin=0 this is the original centre-distance limit.
    person_collision_distance: float = 0.25
    # Extra centre-distance buffer in metres, finite >= 0; default 0 (no buffer).
    # Increasing it moves both the terminal and soft boundaries outward.
    safety_margin: float = 0.0

    # ------------------------------------------------------------------ #
    # Proximity penalty (vùng gần người, chưa collision)                   #
    # ------------------------------------------------------------------ #
    # Khi 0 <= d_min < proximity_zone:
    #   r_proximity = proximity_gain * (d_min - proximity_zone)
    #
    # Soft charging starts at person_safety_distance + proximity_zone.
    # Defaults and training YAML: 0.25 + 0.45 = 0.70 m.
    # The peak soft penalty is -proximity_gain * proximity_zone per step.
    # Zone width: metres, > 0; default 0.45, measured from the hard boundary.
    proximity_zone: float = 0.45
    # Gain: reward per metre per step, >= 0; default 1.39, 0 disables
    # the soft penalty. Larger values encourage more clearance.
    proximity_gain: float = 1.39

    # ------------------------------------------------------------------ #
    # Terminal: va chạm vật cản cứng (tường, bàn) qua laser               #
    # ------------------------------------------------------------------ #
    # Nhỏ hơn person_collision_penalty (-10 vs -20) để policy học phân
    # biệt: người quan trọng hơn tường trong bài toán social navigation.
    # Laser xuyên qua actor nên rule này không bao giờ fire trên người.
    obstacle_collision_penalty: float = -10.0

    # 0.30 m = robot_radius + margin nhỏ. Episode kết thúc trước khi
    # mesh thật chạm nhau, lúc đó recovery đã không còn khả thi.
    obstacle_collision_distance: float = 0.30

    # ------------------------------------------------------------------ #
    # Obstacle proximity (vùng gần vật cản, chưa va chạm)                  #
    # ------------------------------------------------------------------ #
    # 10-12-2026: hit_obstacle alone is a cliff -- 0.31 m from a wall cost
    # nothing, 0.30 m cost -10. With a graded person penalty on one side and
    # nothing on the other, a 2.5 m corridor with a person in the middle
    # squeezed the policy against the wall and the real robot hit it.
    # Same shape as the person term, measured on the same minimum_scan:
    #   0 <= c < obstacle_proximity_zone, c = minimum_scan - obstacle_collision_distance
    #   r_obstacle_proximity = obstacle_proximity_gain * (c - obstacle_proximity_zone)
    # Zone width: metres beyond the hit threshold, > 0.
    obstacle_proximity_zone: float = 0.20
    # Gain: reward per metre per step, >= 0. Default 0 keeps configs written
    # before this term (and the checkpoints trained on them) unchanged.
    obstacle_proximity_gain: float = 0.0

    # ------------------------------------------------------------------ #
    # Progress shaping                                                     #
    # ------------------------------------------------------------------ #
    # r_progress = progress_gain * (d_goal_prev - d_goal_curr)
    #
    # Một bước đi đủ tốc độ (0.1 m/step) kiếm:
    #   2.0 * 0.1 = +0.2/step
    # This term alone gives zero for idle; the separate stationary term below
    # charges prolonged idle while preserving brief stops for avoidance.
    #
    # Bằng goal_reward / 50 để farming shaping 250 bước liên tiếp không
    # bằng một lần đến đích (50 steps * 0.2 = 10 = goal_reward).
    progress_gain: float = 2.0

    # Measured absolute linear speed in m/s, >= 0; default 0.02.
    # Below this threshold counts as stationary, regardless of goal progress,
    # so a moving detour away from the goal is not mistaken for idle.
    stationary_speed_threshold: float = 0.02
    # Simulated seconds without translation, >= 0; default 2.0.
    # Allows brief waits/turns; sustained spinning still counts as idle.
    stationary_grace_period: float = 2.0
    # Reward per idle step, <= 0; default -0.05, 0 disables this penalty.
    # Encourages leaving prolonged stops without changing collision rules.
    stationary_penalty: float = -0.05

    def __post_init__(self):
        for name in ('person_collision_distance', 'safety_margin'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f'{name} must be finite and non-negative')
        if not (math.isfinite(self.obstacle_proximity_zone)
                and self.obstacle_proximity_zone > 0.0):
            raise ValueError('obstacle_proximity_zone must be finite and > 0')
        if not (math.isfinite(self.obstacle_proximity_gain)
                and self.obstacle_proximity_gain >= 0.0):
            raise ValueError('obstacle_proximity_gain must be finite and >= 0')

    @property
    def person_safety_distance(self) -> float:
        """Protected person centre distance in metres, shared by train/eval."""
        return self.person_collision_distance + self.safety_margin

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> 'RewardConfig':
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f'unknown reward keys: {sorted(unknown)}. '
                f'Valid keys: {sorted(known)}')
        return cls(**values)


@dataclass
class StepOutcome:
    reward: float
    terminated: bool
    reason: str        # '' = chưa kết thúc, 'goal'/'hit_person'/'hit_obstacle'
    components: dict   # breakdown các term để log/debug


@dataclass
class StationaryTracker:
    """Track continuous idle using /odom speed and elapsed simulation seconds."""

    duration: float = 0.0

    def update(self, config: RewardConfig, *, linear_speed: float,
               elapsed: float) -> float:
        # Use measured motion: a nonzero command against a wall is still idle.
        # Reverse motion also resets the timer if it is enabled by the env.
        if abs(linear_speed) < config.stationary_speed_threshold:
            self.duration += max(0.0, elapsed)
        else:
            self.duration = 0.0
        return self.duration


def evaluate_step(config: RewardConfig, *,
                  goal_distance: float,
                  previous_goal_distance: float,
                  minimum_scan: float,
                  nearest_person_distance: float,
                  stationary_duration: float = 0.0) -> StepOutcome:
    """Tính reward và quyết định kết thúc episode cho một bước điều khiển.

    Áp dụng đúng 4 case theo công thức eq. 9, theo thứ tự ưu tiên:
      1. Va chạm người   (terminal, nặng nhất)
      2. Va chạm tường   (terminal)
      3. Đến đích        (terminal, tích cực)
      4. Progress shaping + person/obstacle proximity + stationary penalties
         (non-terminal)
    """
    # ------------------------------------------------------------------ #
    # Coordinates supply centre-to-centre distance in metres. Subtract the
    # protected person radius and buffer, without a robot radius. Negative
    # clearance is a safety violation and remains logged as hit_person.
    # ------------------------------------------------------------------ #
    d_min = nearest_person_distance - config.person_safety_distance
    # Decimal metre values can differ by floating-point roundoff at a boundary.
    # A 1e-12 m tolerance prevents exact contact being labelled penetration.
    if math.isclose(d_min, 0.0, rel_tol=0.0, abs_tol=1e-12):
        d_min = 0.0

    # Case 1: Va chạm người — ưu tiên kiểm tra trước tường vì penalty
    # nặng hơn và cần policy học phân biệt rõ hai loại vật cản.
    if d_min < 0.0:
        return StepOutcome(
            reward=config.person_collision_penalty,
            terminated=True,
            reason='hit_person',
            components={'collision_person': config.person_collision_penalty})

    # Case 2: Va chạm tường/bàn từ laser scan.
    # Laser xuyên qua actor nên case này không bao giờ fire trên người.
    if minimum_scan <= config.obstacle_collision_distance:
        return StepOutcome(
            reward=config.obstacle_collision_penalty,
            terminated=True,
            reason='hit_obstacle',
            components={'collision_obstacle': config.obstacle_collision_penalty})

    # Case 3: Đến đích.
    if goal_distance <= config.goal_distance:
        return StepOutcome(
            reward=config.goal_reward,
            terminated=True,
            reason='goal',
            components={'goal': config.goal_reward})

    # Case 4: Non-terminal — progress, proximity and sustained idle.
    components = {}

    # Progress: thưởng mỗi mét tiến gần goal. Đứng yên = 0, lùi = âm.
    components['progress'] = config.progress_gain * (
        previous_goal_distance - goal_distance)

    # Only charge prolonged lack of translation. Short stops for avoidance
    # remain possible; terminal outcomes keep their original rewards.
    if stationary_duration > config.stationary_grace_period:
        components['stationary'] = config.stationary_penalty

    # Proximity: penalty tuyến tính khi vào vùng 0 <= d_min < proximity_zone.
    # Gradient liên tục (không cliff) giúp policy học giữ khoảng cách đều.
    if (d_min < config.proximity_zone
            and not math.isclose(d_min, config.proximity_zone,
                                 rel_tol=0.0, abs_tol=1e-12)):
        components['proximity'] = config.proximity_gain * (
            d_min - config.proximity_zone)

    # Obstacle proximity: same linear ramp, against the laser. minimum_scan is
    # above obstacle_collision_distance here, Case 2 returned otherwise.
    obstacle_clearance = minimum_scan - config.obstacle_collision_distance
    if (config.obstacle_proximity_gain > 0.0
            and obstacle_clearance < config.obstacle_proximity_zone):
        components['obstacle_proximity'] = config.obstacle_proximity_gain * (
            obstacle_clearance - config.obstacle_proximity_zone)

    return StepOutcome(
        reward=float(sum(components.values())),
        terminated=False,
        reason='',
        components=components)
