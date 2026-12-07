# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from typing import Tuple

import numpy as np


AabbBounds = Tuple[float, float, float, float, float, float]


def validate_aabb_bounds(bounds: AabbBounds) -> None:
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    for axis, lower, upper in (
        ('x', min_x, max_x),
        ('y', min_y, max_y),
        ('z', min_z, max_z),
    ):
        if lower >= upper:
            raise ValueError(
                f'AABB {axis} minimum must be less than maximum: '
                f'{lower} >= {upper}'
            )


def filter_points_aabb(points: np.ndarray, bounds: AabbBounds) -> np.ndarray:
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    mask = (
        (points[:, 0] > min_x)
        & (points[:, 0] < max_x)
        & (points[:, 1] > min_y)
        & (points[:, 1] < max_y)
        & (points[:, 2] > min_z)
        & (points[:, 2] < max_z)
    )
    return points[mask]
