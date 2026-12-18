"""Regression test for the fixed tracked-person coordinate tensor."""

import numpy as np

from rl_111.observation import ObservationConfig, RelativeEntity, people_coordinate_tensor


def test_people_coordinates_are_nearest_first_and_normalised():
    """The tensor has fixed shape and preserves the nearest tracked people."""
    config = ObservationConfig(grid_size=10, grid_resolution=1.0, max_people=2)
    people = [RelativeEntity(4.0, 0.0), RelativeEntity(1.0, -2.0), RelativeEntity(2.0, 1.0)]
    tensor = people_coordinate_tensor(people, config)

    assert tensor.shape == (2, 2)
    np.testing.assert_allclose(tensor, [[0.2, -0.4], [0.4, 0.2]])
