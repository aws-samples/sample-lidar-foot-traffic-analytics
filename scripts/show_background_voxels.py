#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Display a saved Phase 1 Livox background model as RViz markers."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


TOPIC = '/background_voxels'
PERSON_BLOB_TOPIC = '/traffic/person_blobs'
TRANSLUCENT_BLOB_TOPIC = '/traffic/person_blobs_translucent'
DEFAULT_HEIGHT_RANGE = (0.0, 4.0)
DEFAULT_FLOOR_BAND = 0.075
FLOOR_COLOR = (0.65, 0.69, 0.73)
HEIGHT_PALETTE = np.array([
    [0.15, 0.36, 0.88],  # Blue at the lower limit
    [0.10, 0.67, 0.70],  # Teal
    [0.48, 0.78, 0.34],  # Green
    [1.00, 0.88, 0.18],  # Yellow at the upper limit
])


def make_marker(frame, namespace, geometry, diameter, color, positions=()):
    marker = Marker()
    marker.header.frame_id = frame
    marker.ns = namespace
    marker.type = geometry
    marker.action = Marker.ADD
    marker.pose.orientation.w = 1.0
    marker.scale.x = marker.scale.y = marker.scale.z = diameter
    marker.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
    marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in positions]
    return marker


def voxel_height_colors(cube_centers, ground_plane, height_range, floor_band):
    normal = ground_plane[:3]
    normal_length = np.linalg.norm(normal)
    if not np.isfinite(ground_plane).all() or normal_length == 0:
        raise ValueError('ground_plane must define a finite plane with a nonzero normal')
    if normal[2] < 0:
        ground_plane = -ground_plane
        normal = ground_plane[:3]
    heights = (cube_centers @ normal + ground_plane[3]) / normal_length
    low, high = height_range
    stops = np.linspace(low, high, len(HEIGHT_PALETTE))
    colors = np.column_stack([
        np.interp(heights, stops, channel) for channel in HEIGHT_PALETTE.T
    ])
    colors[np.abs(heights) < floor_band] = FLOOR_COLOR
    return [ColorRGBA(r=r, g=g, b=b, a=1.0) for r, g, b in colors.tolist()]


def make_roi_border(model_path, frame, ground_plane, min_x, voxel_size, floor_band):
    metadata_path = model_path.with_name('phase1_metadata.json')
    bounds = json.loads(metadata_path.read_text(encoding='utf-8'))['world_frame_aabb_m']
    left, right = float(bounds['min_x']), float(bounds['max_x'])
    near, far = float(bounds['min_y']), float(bounds['max_y'])
    if min_x is not None:
        left = max(left, min_x)
    if not np.isfinite([left, right, near, far]).all() or left >= right or near >= far:
        raise ValueError('ROI border needs finite, ordered X and Y bounds; set --min-x if X is unbounded')

    a, b, c, d = ground_plane
    if abs(c) < 1e-6:
        raise ValueError('ROI border needs a floor plane with a nonzero Z normal')
    # Lift the outline above the gray voxel band so nearby cubes do not hide it.
    lift = floor_band + voxel_size
    corners = [(left, near), (right, near), (right, far), (left, far), (left, near)]
    positions = [(x, y, -(a * x + b * y + d) / c + lift) for x, y in corners]
    return make_marker(frame, 'roi_border', Marker.LINE_STRIP, 0.04,
                       (1.0, 1.0, 1.0, 1.0), positions)


def load_markers(model_path, frame, height_range=DEFAULT_HEIGHT_RANGE, *,
                 min_x=None, floor_band=DEFAULT_FLOOR_BAND, show_roi=False):
    with np.load(model_path, allow_pickle=False) as model:
        indices = model['voxel_indices']
        means = model['voxel_centers']
        size = float(model['voxel_size'].item())
        ground_plane = model['ground_plane']

    # The mean XYZ saved by Phase 1 can lie anywhere inside its cell.
    cube_centers = (indices.astype(np.float64) + 0.5) * size
    if min_x is not None:
        visible = cube_centers[:, 0] >= min_x
        cube_centers = cube_centers[visible]
        means = means[visible]

    cubes = make_marker(
        frame, 'occupied_cells', Marker.CUBE_LIST, size,
        (1.0, 1.0, 1.0, 1.0), cube_centers,
    )
    cubes.colors = voxel_height_colors(cube_centers, ground_plane, height_range, floor_band)
    points = make_marker(
        frame, 'mean_returns', Marker.SPHERE_LIST, size * 0.22,
        (1.0, 0.72, 0.12, 1.0), means,
    )
    markers = [cubes, points]
    if show_roi:
        markers.append(make_roi_border(model_path, frame, ground_plane, min_x, size, floor_band))
    return MarkerArray(markers=markers)


def make_lidar_markers(frame, position):
    x, y, z = position
    sensor = make_marker(frame, 'lidar_location', Marker.SPHERE, 0.20, (1.0, 0.15, 0.55, 1.0))
    sensor.pose.position = Point(x=x, y=y, z=z)
    label = make_marker(frame, 'lidar_location', Marker.TEXT_VIEW_FACING, 0.36, (1.0, 1.0, 1.0, 1.0))
    label.id = 1
    label.pose.position = Point(x=x, y=y, z=z + 0.45)
    label.text = 'LiDAR'
    return [sensor, label]


def add_person_footprints(message, alpha, frame, floor_plane, lift):
    markers = []
    normal = floor_plane[:3]
    for marker in message.markers:
        markers.append(marker)
        if marker.ns != 'person_blobs':
            continue
        if marker.action == Marker.DELETE:
            footprint = deepcopy(marker)
            footprint.ns = 'person_footprints'
            markers.append(footprint)
        if marker.type != Marker.CYLINDER or marker.action != Marker.ADD:
            continue

        marker.color.a = alpha
        if marker.header.frame_id != frame:
            continue

        position = marker.pose.position
        center = np.array([position.x, position.y, position.z])
        height = center @ normal + floor_plane[3]
        floor_center = center - (height - lift) * normal

        # Phase 2 aligns the cylinder's local Z axis to the fitted floor normal.
        footprint = deepcopy(marker)
        footprint.ns = 'person_footprints'
        footprint.pose.position = Point(x=float(floor_center[0]), y=float(floor_center[1]),
                                        z=float(floor_center[2]))
        footprint.scale.z = 0.015
        footprint.color.a = 1.0
        markers.append(footprint)
    return MarkerArray(markers=markers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='Path to Phase 1 background_model.npz')
    parser.add_argument('--frame', default='world_frame', help='Frame of the saved model')
    parser.add_argument('--lidar-frame', default='livox_frame', help='Sensor frame to look up in TF')
    parser.add_argument('--lidar-position', nargs=3, type=float, metavar=('X', 'Y', 'Z'),
                        help='Sensor position in the model frame, in meters, for offline viewing')
    parser.add_argument('--height-range', nargs=2, type=float, metavar=('MIN', 'MAX'),
                        default=DEFAULT_HEIGHT_RANGE, help='Color range in meters above the floor (default: 0 4)')
    parser.add_argument('--min-x', type=float, metavar='X',
                        help='Show cells whose center is at or above this X in the model frame')
    parser.add_argument('--floor-band', type=float, default=DEFAULT_FLOOR_BAND, metavar='METERS',
                        help='Color cells this close to the floor gray (default: 0.075, 0 disables)')
    parser.add_argument('--show-roi', action='store_true',
                        help='Outline the ROI footprint using the model metadata and --min-x')
    parser.add_argument('--person-alpha', type=float, metavar='ALPHA',
                        help=f'Relay Phase 2 person cylinders to {TRANSLUCENT_BLOB_TOPIC} '
                             'with this opacity (0 to 1) and show solid floor footprints')
    args = parser.parse_args()
    if not np.isfinite(args.height_range).all() or args.height_range[0] >= args.height_range[1]:
        parser.error('--height-range requires finite values with MIN < MAX')
    if args.lidar_position is not None and not np.isfinite(args.lidar_position).all():
        parser.error('--lidar-position requires finite coordinates')
    if args.min_x is not None and not np.isfinite(args.min_x):
        parser.error('--min-x requires a finite coordinate')
    if not np.isfinite(args.floor_band) or args.floor_band < 0:
        parser.error('--floor-band requires a finite, nonnegative distance')
    if args.person_alpha is not None and not 0 <= args.person_alpha <= 1:
        parser.error('--person-alpha requires a value from 0 to 1')

    try:
        markers = load_markers(
            args.model, args.frame, args.height_range,
            min_x=args.min_x, floor_band=args.floor_band, show_roi=args.show_roi,
        )
        if args.person_alpha is not None:
            with np.load(args.model, allow_pickle=False) as model:
                floor_plane = model['ground_plane'].astype(np.float64)
            floor_plane /= np.linalg.norm(floor_plane[:3])
            if floor_plane[2] < 0:
                floor_plane = -floor_plane
    except (OSError, KeyError, ValueError) as error:
        parser.error(f'could not load {args.model}: {error}')

    rclpy.init(args=[])
    node = Node('background_voxel_visualizer')
    publisher = node.create_publisher(MarkerArray, TOPIC, 1)
    if args.person_alpha is not None:
        blob_publisher = node.create_publisher(MarkerArray, TRANSLUCENT_BLOB_TOPIC, 5)
        lift = args.floor_band + markers.markers[0].scale.z

        def publish_translucent_blobs(message):
            blob_publisher.publish(
                add_person_footprints(message, args.person_alpha, args.frame, floor_plane, lift)
            )

        node.create_subscription(MarkerArray, PERSON_BLOB_TOPIC, publish_translucent_blobs, 5)

    tf_listener = None
    lidar_markers = []
    if args.lidar_position is None:
        tf_buffer = Buffer()
        tf_listener = TransformListener(tf_buffer, node)
        node.get_logger().info(f'Looking up {args.lidar_frame} in {args.frame} for the LiDAR marker')
    else:
        lidar_markers = make_lidar_markers(args.frame, args.lidar_position)

    def publish():
        nonlocal lidar_markers
        if tf_listener is not None:
            try:
                transform = tf_buffer.lookup_transform(args.frame, args.lidar_frame, Time())
            except TransformException:
                pass  # Publish the voxel layers while waiting for TF.
            else:
                translation = transform.transform.translation
                lidar_markers = make_lidar_markers(
                    args.frame, (translation.x, translation.y, translation.z)
                )
        publisher.publish(MarkerArray(markers=markers.markers + lidar_markers))

    # Republish so RViz can subscribe after this script has started.
    node.create_timer(1.0, publish)
    node.get_logger().info(f'Publishing {len(markers.markers[0].points)} voxels on {TOPIC}')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if tf_listener is not None:
            tf_listener.unregister()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
