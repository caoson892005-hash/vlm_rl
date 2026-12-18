"""Regression coverage for the dense person-clearance penalty."""

import pytest

from rl_111.reward import RewardConfig, evaluate_step


def _outcome(nearest_person_distance):
    """Use zero shaping so this test isolates the clearance penalty."""
    config = RewardConfig(
        person_collision_distance=0.45,
        discomfort_distance=0.25,
        discomfort_gain=4.0,
        progress_gain=0.0,
        heading_gain=0.0,
        step_penalty=0.0,
    )
    return evaluate_step(
        config,
        goal_distance=2.0,
        previous_goal_distance=2.0,
        goal_bearing=0.0,
        previous_goal_bearing=0.0,
        minimum_scan=2.0,
        nearest_person_distance=nearest_person_distance,
    )


def test_discomfort_starts_at_outer_clearance_boundary():
    """No penalty exists at or beyond the 0.45 m + 0.25 m boundary."""
    outcome = _outcome(0.70)

    assert not outcome.terminated
    assert 'discomfort' not in outcome.components


def test_discomfort_increases_linearly_toward_person():
    """0.60 m centre distance gives 0.15 m clearance and a -0.4 penalty."""
    outcome = _outcome(0.60)

    assert not outcome.terminated
    assert outcome.components['discomfort'] == pytest.approx(-0.4)
    assert outcome.reward == pytest.approx(-0.4)


def test_person_collision_remains_terminal_inside_hard_boundary():
    """The dense term never replaces the hard safety boundary."""
    outcome = _outcome(0.44)

    assert outcome.terminated
    assert outcome.reason == 'hit_person'
    assert outcome.reward == pytest.approx(-10.0)
