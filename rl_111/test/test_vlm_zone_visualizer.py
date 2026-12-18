"""Regression tests for individual rings and the visualization-only zone hold."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

from social_perception.msg import People, Person
from visualization_msgs.msg import Marker

from rl_111.constraint_field import ConstraintFieldConfig
from rl_111.semantic_fusion import VlmStateCache
from rl_111.vlm_zone_visualizer import (
    VlmZoneVisualizer, ZoneMarkerHold, person_phantom_markers)


def test_confirmed_zone_is_kept_for_three_seconds_after_labels_disappear():
    hold = ZoneMarkerHold(3.0)
    source_message = object()
    source_zones = ['talking-zone']

    hold.update(source_message, source_zones, 1_000_000_000)
    hold.update(object(), [], 2_000_000_000)

    assert hold.active(3_999_999_999) == (source_message, ('talking-zone',))
    assert hold.active(4_000_000_001) == (None, ())


def test_new_confirmed_zone_restarts_the_hold_window():
    hold = ZoneMarkerHold(3.0)
    first_message = object()
    latest_message = object()

    hold.update(first_message, ['first-zone'], 0)
    hold.update(latest_message, ['latest-zone'], 2_000_000_000)

    assert hold.active(4_999_999_999) == (latest_message, ('latest-zone',))
    assert hold.active(5_000_000_001) == (None, ())


def two_people():
    message = People()
    message.header.frame_id = 'world'
    message.header.stamp.sec = 12
    for index, (x, y) in enumerate(((1.0, 0.8), (1.0, -0.8))):
        person = Person()
        person.id = str(index)
        person.pose.position.x = x
        person.pose.position.y = y
        message.people.append(person)
    return message


def test_two_rings_match_people_centres_radius_and_source_frame():
    message = two_people()
    markers = person_phantom_markers(message, 0.25)
    assert len(markers) == 2
    assert len({(marker.ns, marker.id) for marker in markers}) == 2
    for person, marker in zip(message.people, markers):
        assert marker.header == message.header
        assert marker.type == Marker.LINE_STRIP
        assert marker.points[0] == marker.points[-1]
        for point in marker.points:
            distance = math.hypot(point.x - person.pose.position.x,
                                  point.y - person.pose.position.y)
            assert math.isclose(distance, 0.25)
            assert point.z > 0.0


def test_ring_size_tracks_checkpoint_and_zero_radius_disables_drawing():
    message = two_people()
    assert person_phantom_markers(message, 0.0) == []
    point = person_phantom_markers(message, 0.4)[0].points[0]
    assert math.isclose(point.x - message.people[0].pose.position.x, 0.4)


def test_callback_draws_without_vlm_and_clears_departed_people():
    node = SimpleNamespace(
        states=VlmStateCache(25.0), field_config=ConstraintFieldConfig(),
        person_phantom_radius=0.25, zone_marker_hold=ZoneMarkerHold(3.0),
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(nanoseconds=12_000_000_000)),
        marker_pub=Mock(), set_lifetime=Mock())
    VlmZoneVisualizer.people_callback(node, two_people())
    output = node.marker_pub.publish.call_args.args[0]
    assert output.markers[0].action == Marker.DELETEALL
    assert len(output.markers) == 3
    assert all(marker.ns == 'rl_person_phantom' for marker in output.markers[1:])
    VlmZoneVisualizer.people_callback(node, People())
    output = node.marker_pub.publish.call_args.args[0]
    assert len(output.markers) == 1
    assert output.markers[0].action == Marker.DELETEALL
