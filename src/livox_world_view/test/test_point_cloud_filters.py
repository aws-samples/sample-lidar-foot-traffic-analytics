# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import numpy as np
import pytest

from livox_world_view.point_cloud_filters import (
    filter_points_aabb,
    validate_aabb_bounds,
)


BOUNDS = (float('-inf'), 8.0, -8.0, 8.0, -0.5, 2.5)


def test_filter_points_aabb_uses_world_coordinate_bounds():
    points = np.array(
        [
            [-100.0, 0.0, 0.0],
            [7.999, -7.999, -0.499],
            [7.999, 7.999, 2.499],
            [8.0, 0.0, 0.0],
            [0.0, -8.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 0.0, -0.5],
            [0.0, 0.0, 2.5],
        ],
        dtype=np.float32,
    )

    filtered = filter_points_aabb(points, BOUNDS)

    np.testing.assert_array_equal(filtered, points[:3])


@pytest.mark.parametrize(
    'bounds',
    [
        (1.0, 1.0, -8.0, 8.0, -0.5, 2.5),
        (float('-inf'), 8.0, 8.0, -8.0, -0.5, 2.5),
        (float('-inf'), 8.0, -8.0, 8.0, 2.5, -0.5),
    ],
)
def test_validate_aabb_bounds_rejects_empty_ranges(bounds):
    with pytest.raises(ValueError):
        validate_aabb_bounds(bounds)
