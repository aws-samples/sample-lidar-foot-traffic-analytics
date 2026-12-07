# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

from livox_world_view.point_cloud_filters import (
    filter_points_aabb,
    validate_aabb_bounds,
)


class Phase1BackgroundModeler(Node):
    """Record a static scene and save a ground plane plus voxel background."""

    def __init__(self):
        super().__init__('phase1_background_modeler')

        self.declare_parameter('pointcloud_topic', '/livox/lidar')
        self.declare_parameter('frame_id', 'world_frame')
        self.declare_parameter('record_seconds', 10.0)
        self.declare_parameter('output_dir', 'phase1_background')
        self.declare_parameter('voxel_size', 0.10)
        self.declare_parameter('aabb_min_x_m', float('-inf'))
        self.declare_parameter('aabb_max_x_m', 8.0)
        self.declare_parameter('aabb_min_y_m', -8.0)
        self.declare_parameter('aabb_max_y_m', 8.0)
        self.declare_parameter('aabb_min_z_m', -0.5)
        self.declare_parameter('aabb_max_z_m', 2.5)
        self.declare_parameter('min_voxel_observations', 3)
        self.declare_parameter('max_points_per_frame', 40000)
        self.declare_parameter('max_accumulated_points', 1000000)
        self.declare_parameter('ground_candidate_z_abs', 1.0)
        self.declare_parameter('ransac_iterations', 300)
        self.declare_parameter('ransac_distance_threshold', 0.06)
        self.declare_parameter('ransac_max_points', 120000)
        self.declare_parameter('random_seed', 7)

        self.pointcloud_topic = self.get_parameter('pointcloud_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.record_seconds = float(self.get_parameter('record_seconds').value)
        self.output_dir = Path(str(self.get_parameter('output_dir').value)).expanduser()
        self.voxel_size = float(self.get_parameter('voxel_size').value)
        self.aabb_bounds = (
            float(self.get_parameter('aabb_min_x_m').value),
            float(self.get_parameter('aabb_max_x_m').value),
            float(self.get_parameter('aabb_min_y_m').value),
            float(self.get_parameter('aabb_max_y_m').value),
            float(self.get_parameter('aabb_min_z_m').value),
            float(self.get_parameter('aabb_max_z_m').value),
        )
        validate_aabb_bounds(self.aabb_bounds)
        self.min_voxel_observations = int(
            self.get_parameter('min_voxel_observations').value
        )
        self.max_points_per_frame = int(self.get_parameter('max_points_per_frame').value)
        self.max_accumulated_points = int(
            self.get_parameter('max_accumulated_points').value
        )
        self.ground_candidate_z_abs = float(
            self.get_parameter('ground_candidate_z_abs').value
        )
        self.ransac_iterations = int(self.get_parameter('ransac_iterations').value)
        self.ransac_distance_threshold = float(
            self.get_parameter('ransac_distance_threshold').value
        )
        self.ransac_max_points = int(self.get_parameter('ransac_max_points').value)
        self.rng = np.random.default_rng(int(self.get_parameter('random_seed').value))

        qos = QoSProfile(
            depth=5,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.subscription = self.create_subscription(
            PointCloud2, self.pointcloud_topic, self.pointcloud_callback, qos
        )
        self.watchdog = self.create_timer(0.5, self.finish_if_ready)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.started_at: Optional[rclpy.time.Time] = None
        self.frame_count = 0
        self.accumulated_points = []
        self.finished = False

        self.get_logger().info(
            'Recording static Livox background for '
            f'{self.record_seconds:.1f}s from {self.pointcloud_topic} '
            f'in {self.frame_id}; AABB={self.format_aabb_bounds()}'
        )

    def pointcloud_callback(self, msg: PointCloud2) -> None:
        if self.finished:
            return

        now = self.get_clock().now()
        if self.started_at is None:
            self.started_at = now
            self.get_logger().info('First point cloud received; recording started.')

        points = self.pointcloud2_to_xyz(msg)
        if points.size == 0:
            return

        points = self.transform_points_to_frame(points, msg.header.frame_id)
        if points is None:
            return

        points = filter_points_aabb(points, self.aabb_bounds)
        if points.size == 0:
            return

        points = self.sample_points(points, self.max_points_per_frame)
        self.accumulated_points.append(points.astype(np.float32, copy=False))
        self.frame_count += 1

        if self.frame_count % 20 == 0:
            elapsed = (now - self.started_at).nanoseconds / 1e9
            self.get_logger().info(
                f'Recorded {self.frame_count} frames over {elapsed:.1f}s'
            )

        self.finish_if_ready()

    def finish_if_ready(self) -> None:
        if self.finished or self.started_at is None:
            return

        elapsed = (self.get_clock().now() - self.started_at).nanoseconds / 1e9
        if elapsed < self.record_seconds:
            return

        self.finished = True
        self.get_logger().info('Recording complete; building Phase 1 model.')

        if not self.accumulated_points:
            self.get_logger().error('No usable points were recorded.')
            self.exit_process(1)

        points = np.concatenate(self.accumulated_points, axis=0)
        points = self.sample_points(points, self.max_accumulated_points)

        plane = self.estimate_ground_plane(points)
        if plane is None:
            self.get_logger().error('Failed to estimate a ground plane.')
            self.exit_process(1)

        voxel_indices, voxel_centers, voxel_counts = self.build_voxel_background(points)
        self.save_outputs(points, plane, voxel_indices, voxel_centers, voxel_counts)

        self.get_logger().info(
            'Phase 1 outputs saved. Shutting down this node.'
        )
        self.exit_process(0)

    @staticmethod
    def exit_process(exit_code: int) -> None:
        raise SystemExit(exit_code)

    def pointcloud2_to_xyz(self, msg: PointCloud2) -> np.ndarray:
        fields = {field.name: field for field in msg.fields}
        xyz_fields = [fields.get(name) for name in ('x', 'y', 'z')]

        if all(
            field is not None
            and field.datatype == PointField.FLOAT32
            and field.count == 1
            for field in xyz_fields
        ):
            return self.pointcloud2_float32_xyz(msg, xyz_fields)

        points_iter = point_cloud2.read_points(
            msg, field_names=('x', 'y', 'z'), skip_nans=True
        )
        return np.asarray(list(points_iter), dtype=np.float32).reshape(-1, 3)

    @staticmethod
    def pointcloud2_float32_xyz(
        msg: PointCloud2, xyz_fields: Tuple[PointField, PointField, PointField]
    ) -> np.ndarray:
        dtype = np.dtype('>f4' if msg.is_bigendian else '<f4')
        shape = (msg.height, msg.width)
        strides = (msg.row_step, msg.point_step)

        channels = [
            np.ndarray(
                shape=shape,
                dtype=dtype,
                buffer=msg.data,
                offset=field.offset,
                strides=strides,
            ).reshape(-1)
            for field in xyz_fields
        ]

        points = np.empty((msg.height * msg.width, 3), dtype=np.float32)
        points[:, 0] = channels[0]
        points[:, 1] = channels[1]
        points[:, 2] = channels[2]
        return points[np.isfinite(points).all(axis=1)]

    def transform_points_to_frame(
        self, points: np.ndarray, source_frame_id: str
    ) -> Optional[np.ndarray]:
        if source_frame_id == self.frame_id:
            return points

        try:
            transform = self.tf_buffer.lookup_transform(
                self.frame_id,
                source_frame_id,
                rclpy.time.Time(),
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Waiting for transform {self.frame_id} <- '
                f'{source_frame_id}: {exc}',
                throttle_duration_sec=2.0,
            )
            return None

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        rot = self.quaternion_to_rotation_matrix(
            rotation.x, rotation.y, rotation.z, rotation.w
        )
        trans = np.array(
            [translation.x, translation.y, translation.z], dtype=np.float32
        )
        return points @ rot.T + trans

    def sample_points(self, points: np.ndarray, max_points: int) -> np.ndarray:
        if max_points <= 0 or len(points) <= max_points:
            return points
        indices = self.rng.choice(len(points), size=max_points, replace=False)
        return points[indices]

    def format_aabb_bounds(self) -> str:
        min_x, max_x, min_y, max_y, min_z, max_z = self.aabb_bounds
        return (
            f'x=({min_x}, {max_x}), y=({min_y}, {max_y}), '
            f'z=({min_z}, {max_z})'
        )

    @staticmethod
    def quaternion_to_rotation_matrix(
        x: float, y: float, z: float, w: float
    ) -> np.ndarray:
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-9:
            return np.eye(3, dtype=np.float32)
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        return np.array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float32,
        )

    def estimate_ground_plane(self, points: np.ndarray) -> Optional[np.ndarray]:
        candidates = points[np.abs(points[:, 2]) <= self.ground_candidate_z_abs]
        if len(candidates) < 3:
            self.get_logger().warn(
                'Few points near z=0; falling back to all points for RANSAC.'
            )
            candidates = points

        candidates = self.sample_points(candidates, self.ransac_max_points)
        if len(candidates) < 3:
            return None

        best_plane = None
        best_inliers = None
        best_count = 0

        for _ in range(self.ransac_iterations):
            sample = candidates[self.rng.choice(len(candidates), size=3, replace=False)]
            plane = self.plane_from_points(sample)
            if plane is None:
                continue

            distances = np.abs(candidates @ plane[:3] + plane[3])
            inliers = distances <= self.ransac_distance_threshold
            inlier_count = int(np.count_nonzero(inliers))
            if inlier_count > best_count:
                best_count = inlier_count
                best_plane = plane
                best_inliers = inliers

        if best_plane is None or best_inliers is None:
            return None

        refined = self.fit_plane_least_squares(candidates[best_inliers])
        plane = refined if refined is not None else best_plane

        # Keep the normal direction stable for downstream code.
        if plane[2] < 0.0:
            plane = -plane

        self.get_logger().info(
            'Ground plane ax + by + cz + d = 0: '
            f'a={plane[0]:.6f}, b={plane[1]:.6f}, '
            f'c={plane[2]:.6f}, d={plane[3]:.6f}; '
            f'inliers={best_count}/{len(candidates)}'
        )
        return plane.astype(np.float32)

    @staticmethod
    def plane_from_points(points: np.ndarray) -> Optional[np.ndarray]:
        v1 = points[1] - points[0]
        v2 = points[2] - points[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            return None
        normal = normal / norm
        d = -float(np.dot(normal, points[0]))
        return np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)

    @staticmethod
    def fit_plane_least_squares(points: np.ndarray) -> Optional[np.ndarray]:
        if len(points) < 3:
            return None
        centroid = np.mean(points, axis=0)
        _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
        normal = vh[-1]
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            return None
        normal = normal / norm
        d = -float(np.dot(normal, centroid))
        return np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)

    def build_voxel_background(
        self, points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        voxel_indices = np.floor(points / self.voxel_size).astype(np.int32)
        unique_indices, inverse, counts = np.unique(
            voxel_indices, axis=0, return_inverse=True, return_counts=True
        )

        valid = counts >= self.min_voxel_observations
        valid_voxels = unique_indices[valid]
        valid_counts = counts[valid].astype(np.int32)
        valid_mask = valid[inverse]

        sums = np.zeros((len(unique_indices), 3), dtype=np.float64)
        np.add.at(sums, inverse, points)
        centers = sums[valid] / counts[valid, None]

        self.get_logger().info(
            f'Voxel background kept {len(valid_voxels)} occupied voxels '
            f'from {np.count_nonzero(valid_mask)} non-isolated points.'
        )
        return valid_voxels, centers.astype(np.float32), valid_counts

    def save_outputs(
        self,
        points: np.ndarray,
        plane: np.ndarray,
        voxel_indices: np.ndarray,
        voxel_centers: np.ndarray,
        voxel_counts: np.ndarray,
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            self.output_dir / 'background_model.npz',
            voxel_indices=voxel_indices,
            voxel_centers=voxel_centers,
            voxel_counts=voxel_counts,
            voxel_size=np.array([self.voxel_size], dtype=np.float32),
            ground_plane=plane,
        )

        metadata = {
            'pointcloud_topic': self.pointcloud_topic,
            'frame_id': self.frame_id,
            'record_seconds': self.record_seconds,
            'recorded_frames': self.frame_count,
            'sampled_accumulated_points': int(len(points)),
            'world_frame_aabb_m': {
                'min_x': (
                    self.aabb_bounds[0]
                    if np.isfinite(self.aabb_bounds[0])
                    else str(self.aabb_bounds[0])
                ),
                'max_x': self.aabb_bounds[1],
                'min_y': self.aabb_bounds[2],
                'max_y': self.aabb_bounds[3],
                'min_z': self.aabb_bounds[4],
                'max_z': self.aabb_bounds[5],
                'bounds_are_exclusive': True,
            },
            'ground_plane': {
                'equation': 'ax + by + cz + d = 0',
                'a': float(plane[0]),
                'b': float(plane[1]),
                'c': float(plane[2]),
                'd': float(plane[3]),
                'normal_is_unit_length': True,
            },
            'background_model': {
                'file': 'background_model.npz',
                'voxel_size_m': self.voxel_size,
                'occupied_voxels': int(len(voxel_indices)),
                'min_voxel_observations': self.min_voxel_observations,
                'arrays': {
                    'voxel_indices': '[N, 3] int32 grid coordinates',
                    'voxel_centers': '[N, 3] float32 mean xyz per occupied voxel',
                    'voxel_counts': '[N] int32 observation counts per occupied voxel',
                    'ground_plane': '[4] float32 normalized [a, b, c, d]',
                },
            },
        }
        with (self.output_dir / 'phase1_metadata.json').open('w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        self.get_logger().info(f'Wrote {self.output_dir / "phase1_metadata.json"}')
        self.get_logger().info(f'Wrote {self.output_dir / "background_model.npz"}')


def main(args=None):
    rclpy.init(args=args)
    node = Phase1BackgroundModeler()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
