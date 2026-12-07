# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import colorsys
import heapq
import json
import shutil
import ssl
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from sklearn.cluster import DBSCAN, KMeans
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from livox_world_view.point_cloud_filters import (
    filter_points_aabb,
    validate_aabb_bounds,
)

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


@dataclass
class KalmanTrack:
    track_id: int
    state: np.ndarray
    covariance: np.ndarray
    missed_count: int = 0
    hit_count: int = 1
    public_id: Optional[int] = None
    last_center: Optional[np.ndarray] = None
    last_size_xy: Optional[np.ndarray] = None
    last_height: float = 0.45


class Phase2TrafficMapper(Node):
    """Remove static background and publish tracked person blobs."""

    def __init__(self):
        super().__init__('phase2_traffic_mapper')

        self.declare_parameter('pointcloud_topic', '/livox/lidar')
        self.declare_parameter('background_model_path', 'phase1_background/background_model.npz')
        self.declare_parameter(
            'aabb_filtered_cloud_topic',
            '/traffic/aabb_filtered_points',
        )
        self.declare_parameter('publish_aabb_filtered_cloud', False)
        self.declare_parameter('foreground_cloud_topic', '/traffic/foreground_points')
        self.declare_parameter('person_blobs_topic', '/traffic/person_blobs')
        self.declare_parameter(
            'all_tracked_people_markers_topic',
            '/traffic/all_tracked_people_markers',
        )
        self.declare_parameter('write_tracked_locations_json', False)
        self.declare_parameter('tracked_locations_output_dir', 'out_tracked_locations')
        self.declare_parameter('clear_tracked_locations_output_dir', True)
        self.declare_parameter('publish_person_blobs', True)
        self.declare_parameter('frame_id', 'world_frame')
        self.declare_parameter('map_resolution', 0.20)
        self.declare_parameter('min_height', 0.30)
        self.declare_parameter('max_height', 2.00)
        self.declare_parameter('min_human_height_m', 0.30)
        self.declare_parameter('max_human_height_m', 2.00)
        self.declare_parameter('background_distance_threshold_m', 0.30)
        self.declare_parameter('aabb_min_x_m', float('-inf'))
        self.declare_parameter('aabb_max_x_m', 8.0)
        self.declare_parameter('aabb_min_y_m', -8.0)
        self.declare_parameter('aabb_max_y_m', 8.0)
        self.declare_parameter('aabb_min_z_m', -0.5)
        self.declare_parameter('aabb_max_z_m', 2.5)
        self.declare_parameter('max_points_per_frame', 50000)
        self.declare_parameter('random_seed', 11)
        self.declare_parameter('blob_cluster_eps_m', 0.18)
        self.declare_parameter('blob_cluster_min_samples', 7)
        self.declare_parameter('expected_human_width', 1.2)
        self.declare_parameter('second_pass_eps', 0.12)
        self.declare_parameter('enable_oval_fit_split', True)
        self.declare_parameter('oval_fit_target_major_axis_m', 0.70)
        self.declare_parameter('oval_fit_target_minor_axis_m', 0.50)
        self.declare_parameter('oval_fit_cluster_count_penalty', 0.01)
        self.declare_parameter('oval_fit_max_people', 5)
        self.declare_parameter('person_blob_min_points', 10)
        self.declare_parameter('person_blob_min_height_m', 0.30)
        self.declare_parameter('person_blob_max_major_axis_m', 0.80)
        self.declare_parameter('person_blob_max_minor_axis_m', 0.70)
        self.declare_parameter('person_blob_padding_m', 0.20)
        self.declare_parameter('enable_kalman_tracking', True)
        self.declare_parameter('tracking_start_min_x_m', 0.1)
        self.declare_parameter('tracking_max_association_distance_m', 1.5)
        self.declare_parameter('tracking_association_growth_per_missed_frame_m', 0.08)
        self.declare_parameter('tracking_max_dynamic_association_distance_m', 2.5)
        self.declare_parameter('tracking_max_missed_frames', 5)
        self.declare_parameter('tracking_min_confirmed_hits', 2)
        self.declare_parameter('tracking_process_noise', 3.0)
        self.declare_parameter('tracking_measurement_noise', 0.08)
        self.declare_parameter('publish_wall_marker', True)
        self.declare_parameter('wall_marker_min_x_m', -0.1)
        self.declare_parameter('wall_marker_max_x_m', 0.1)
        self.declare_parameter('wall_marker_min_y_m', -2.5)
        self.declare_parameter('wall_marker_max_y_m', 2.5)
        self.declare_parameter('aws_iot_enabled', False)
        self.declare_parameter(
            'aws_iot_endpoint',
            '',
        )
        self.declare_parameter('aws_iot_cert_path', '~/iot-cert/device-cert.pem')
        self.declare_parameter('aws_iot_key_path', '~/iot-cert/device-private-key.pem')
        self.declare_parameter('aws_iot_ca_path', '~/iot-cert/amazon-root-ca-1.pem')
        self.declare_parameter('aws_iot_client_id', '')
        self.declare_parameter('aws_iot_topic', 'jetson/data')
        self.declare_parameter('aws_iot_qos', 1)
        self.declare_parameter('aws_iot_publish_interval_sec', 1.0)

        self.pointcloud_topic = self.get_parameter('pointcloud_topic').value
        self.model_path = Path(
            str(self.get_parameter('background_model_path').value)
        ).expanduser()
        self.aabb_filtered_cloud_topic = self.get_parameter(
            'aabb_filtered_cloud_topic'
        ).value
        self.publish_aabb_filtered_cloud = self.parameter_as_bool(
            'publish_aabb_filtered_cloud'
        )
        self.foreground_cloud_topic = self.get_parameter('foreground_cloud_topic').value
        self.person_blobs_topic = self.get_parameter('person_blobs_topic').value
        self.all_tracked_people_markers_topic = self.get_parameter(
            'all_tracked_people_markers_topic'
        ).value
        self.write_tracked_locations_json_enabled = self.parameter_as_bool(
            'write_tracked_locations_json'
        )
        self.tracked_locations_output_dir = Path(
            str(self.get_parameter('tracked_locations_output_dir').value)
        ).expanduser()
        self.clear_tracked_locations_output_dir = self.parameter_as_bool(
            'clear_tracked_locations_output_dir'
        )
        if self.write_tracked_locations_json_enabled:
            if self.clear_tracked_locations_output_dir:
                self.clear_directory(self.tracked_locations_output_dir)
            self.tracked_locations_output_dir.mkdir(parents=True, exist_ok=True)
        self.publish_person_blobs = self.parameter_as_bool(
            'publish_person_blobs'
        )
        self.map_frame_id = self.get_parameter('frame_id').value
        self.map_resolution = float(self.get_parameter('map_resolution').value)
        min_height = float(self.get_parameter('min_height').value)
        max_height = float(self.get_parameter('max_height').value)
        legacy_min_height = float(self.get_parameter('min_human_height_m').value)
        legacy_max_height = float(self.get_parameter('max_human_height_m').value)
        if min_height == 0.30 and legacy_min_height != 0.30:
            min_height = legacy_min_height
        if max_height == 2.00 and legacy_max_height != 2.00:
            max_height = legacy_max_height
        self.min_human_height_m = min_height
        self.max_human_height_m = max_height
        self.background_distance_threshold_m = float(
            self.get_parameter('background_distance_threshold_m').value
        )
        self.aabb_bounds = (
            float(self.get_parameter('aabb_min_x_m').value),
            float(self.get_parameter('aabb_max_x_m').value),
            float(self.get_parameter('aabb_min_y_m').value),
            float(self.get_parameter('aabb_max_y_m').value),
            float(self.get_parameter('aabb_min_z_m').value),
            float(self.get_parameter('aabb_max_z_m').value),
        )
        validate_aabb_bounds(self.aabb_bounds)
        self.max_points_per_frame = int(self.get_parameter('max_points_per_frame').value)
        self.random_seed = int(self.get_parameter('random_seed').value)
        self.rng = np.random.default_rng(self.random_seed)
        self.blob_cluster_eps_m = float(
            self.get_parameter('blob_cluster_eps_m').value
        )
        self.blob_cluster_min_samples = int(
            self.get_parameter('blob_cluster_min_samples').value
        )
        self.expected_human_width = float(
            self.get_parameter('expected_human_width').value
        )
        self.second_pass_eps = float(self.get_parameter('second_pass_eps').value)
        self.enable_oval_fit_split = self.parameter_as_bool('enable_oval_fit_split')
        self.oval_fit_target_major_axis_m = float(
            self.get_parameter('oval_fit_target_major_axis_m').value
        )
        self.oval_fit_target_minor_axis_m = float(
            self.get_parameter('oval_fit_target_minor_axis_m').value
        )
        self.oval_fit_cluster_count_penalty = float(
            self.get_parameter('oval_fit_cluster_count_penalty').value
        )
        self.oval_fit_max_people = int(
            self.get_parameter('oval_fit_max_people').value
        )
        self.person_blob_min_points = int(
            self.get_parameter('person_blob_min_points').value
        )
        self.person_blob_min_height_m = float(
            self.get_parameter('person_blob_min_height_m').value
        )
        self.person_blob_max_major_axis_m = float(
            self.get_parameter('person_blob_max_major_axis_m').value
        )
        self.person_blob_max_minor_axis_m = float(
            self.get_parameter('person_blob_max_minor_axis_m').value
        )
        self.person_blob_padding_m = float(
            self.get_parameter('person_blob_padding_m').value
        )
        self.enable_kalman_tracking = self.parameter_as_bool(
            'enable_kalman_tracking'
        )
        self.tracking_start_min_x_m = float(
            self.get_parameter('tracking_start_min_x_m').value
        )
        self.tracking_max_association_distance_m = float(
            self.get_parameter('tracking_max_association_distance_m').value
        )
        self.tracking_association_growth_per_missed_frame_m = float(
            self.get_parameter('tracking_association_growth_per_missed_frame_m').value
        )
        self.tracking_max_dynamic_association_distance_m = float(
            self.get_parameter('tracking_max_dynamic_association_distance_m').value
        )
        self.tracking_max_missed_frames = int(
            self.get_parameter('tracking_max_missed_frames').value
        )
        self.tracking_min_confirmed_hits = int(
            self.get_parameter('tracking_min_confirmed_hits').value
        )
        self.tracking_process_noise = float(
            self.get_parameter('tracking_process_noise').value
        )
        self.tracking_measurement_noise = float(
            self.get_parameter('tracking_measurement_noise').value
        )
        self.publish_wall_marker = self.parameter_as_bool('publish_wall_marker')
        self.wall_marker_min_x_m = float(
            self.get_parameter('wall_marker_min_x_m').value
        )
        self.wall_marker_max_x_m = float(
            self.get_parameter('wall_marker_max_x_m').value
        )
        self.wall_marker_min_y_m = float(
            self.get_parameter('wall_marker_min_y_m').value
        )
        self.wall_marker_max_y_m = float(
            self.get_parameter('wall_marker_max_y_m').value
        )
        self.aws_iot_enabled = self.parameter_as_bool('aws_iot_enabled')
        self.aws_iot_endpoint = self.get_parameter('aws_iot_endpoint').value
        self.aws_iot_cert_path = str(
            Path(str(self.get_parameter('aws_iot_cert_path').value)).expanduser()
        )
        self.aws_iot_key_path = str(
            Path(str(self.get_parameter('aws_iot_key_path').value)).expanduser()
        )
        self.aws_iot_ca_path = str(
            Path(str(self.get_parameter('aws_iot_ca_path').value)).expanduser()
        )
        self.aws_iot_client_id = self.get_parameter('aws_iot_client_id').value
        if not self.aws_iot_client_id:
            self.aws_iot_client_id = f'jetson-nano-{str(uuid.uuid4())[:8]}'
        self.aws_iot_topic = self.get_parameter('aws_iot_topic').value
        self.aws_iot_qos = int(self.get_parameter('aws_iot_qos').value)
        self.aws_iot_publish_interval_sec = max(
            0.0,
            float(self.get_parameter('aws_iot_publish_interval_sec').value),
        )
        self.aws_iot_client = None
        self.aws_iot_connected = False
        self.latest_aws_iot_persons: List[dict] = []
        self.aws_iot_publish_timer = None

        self.ground_plane, self.voxel_size, self.background_points = self.load_phase1_model()
        self.normal = self.ground_plane[:3].astype(np.float64)
        self.d = float(self.ground_plane[3])
        self.background_tree = self.build_background_tree(self.background_points)
        self.plane_origin, self.u_axis, self.v_axis = self.make_ground_basis()
        self.marker_orientation = self.quaternion_from_rotation_matrix(
            np.column_stack((self.u_axis, self.v_axis, self.normal))
        )
        self.blob_clusterer = DBSCAN(
            eps=max(0.0, self.blob_cluster_eps_m),
            min_samples=max(1, self.blob_cluster_min_samples),
        )
        self.second_pass_clusterer = DBSCAN(
            eps=max(0.0, self.second_pass_eps),
            min_samples=max(1, self.blob_cluster_min_samples),
        )
        self.clusterer_name = (
            f'DBSCAN(eps={self.blob_cluster_eps_m:.2f}, '
            f'min_samples={self.blob_cluster_min_samples}); '
            f'second pass eps={self.second_pass_eps:.2f}m for blobs wider than '
            f'{self.expected_human_width:.2f}m; '
            f'oval max axes={self.person_blob_max_major_axis_m:.2f}x'
            f'{self.person_blob_max_minor_axis_m:.2f}m; '
            f'oval fit target={self.oval_fit_target_major_axis_m:.2f}x'
            f'{self.oval_fit_target_minor_axis_m:.2f}m, '
            f'count penalty={self.oval_fit_cluster_count_penalty:.2f}'
        )

        self.tracks: Dict[int, KalmanTrack] = {}
        self.next_track_id = 1
        self.next_public_track_id = 1
        self.available_public_track_ids: List[int] = []
        self.last_tracking_stamp_sec: Optional[float] = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = QoSProfile(
            depth=5,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.subscription = self.create_subscription(
            PointCloud2, self.pointcloud_topic, self.pointcloud_callback, qos
        )
        self.aabb_filtered_pub = None
        if self.publish_aabb_filtered_cloud:
            self.aabb_filtered_pub = self.create_publisher(
                PointCloud2, self.aabb_filtered_cloud_topic, 5
            )
        self.foreground_pub = self.create_publisher(
            PointCloud2, self.foreground_cloud_topic, 5
        )
        self.all_tracked_people_markers_pub = self.create_publisher(
            MarkerArray, self.all_tracked_people_markers_topic, 5
        )
        self.person_blobs_pub = None
        if self.publish_person_blobs:
            self.person_blobs_pub = self.create_publisher(
                MarkerArray, self.person_blobs_topic, 5
            )
        self.connect_aws_iot()
        if self.aws_iot_enabled and self.aws_iot_publish_interval_sec > 0.0:
            self.aws_iot_publish_timer = self.create_timer(
                self.aws_iot_publish_interval_sec,
                self.publish_latest_aws_iot_payload,
            )
        self.get_logger().info(
            f'Loaded Phase 1 model from {self.model_path}; '
            f'background points={len(self.background_points)}; '
            f'background threshold={self.background_distance_threshold_m:.2f}m; '
            f'map frame={self.map_frame_id}; '
            f'AABB={self.format_aabb_bounds()}; '
            f'publish AABB cloud={self.publish_aabb_filtered_cloud}; '
            f'blob clustering={self.clusterer_name}; '
            f'listening on {self.pointcloud_topic}'
        )

    def on_aws_iot_connect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            self.aws_iot_connected = True
            self.get_logger().info(
                f'Connected to AWS IoT Core; publishing to {self.aws_iot_topic}'
            )
        else:
            self.aws_iot_connected = False
            self.get_logger().error(
                f'AWS IoT connection failed with reason_code={reason_code}'
            )

    def on_aws_iot_disconnect(
        self,
        client,
        userdata,
        disconnect_flags=None,
        reason_code=0,
        properties=None,
    ):
        self.aws_iot_connected = False
        self.get_logger().info(
            f'Disconnected from AWS IoT Core with reason_code={reason_code}'
        )

    def connect_aws_iot(self) -> None:
        if not self.aws_iot_enabled:
            return
        if not self.aws_iot_endpoint:
            self.get_logger().error('Set aws_iot_endpoint to enable AWS IoT publishing.')
            return
        if mqtt is None:
            self.get_logger().error(
                'aws_iot_enabled is true, but paho-mqtt is not installed.'
            )
            return

        try:
            self.aws_iot_client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.aws_iot_client_id,
            )
            self.aws_iot_client.on_connect = self.on_aws_iot_connect
            self.aws_iot_client.on_disconnect = self.on_aws_iot_disconnect
            self.aws_iot_client.tls_set(
                ca_certs=self.aws_iot_ca_path,
                certfile=self.aws_iot_cert_path,
                keyfile=self.aws_iot_key_path,
                cert_reqs=ssl.CERT_REQUIRED,
                tls_version=ssl.PROTOCOL_TLSv1_2,
                ciphers=None,
            )
            self.get_logger().info(
                f'Connecting to AWS IoT endpoint {self.aws_iot_endpoint} '
                f'as {self.aws_iot_client_id}'
            )
            self.aws_iot_client.connect(self.aws_iot_endpoint, 8883, 60)
            self.aws_iot_client.loop_start()

            timeout = 10.0
            while not self.aws_iot_connected and timeout > 0.0:
                time.sleep(0.1)
                timeout -= 0.1
            if not self.aws_iot_connected:
                self.get_logger().error('Timed out connecting to AWS IoT Core.')
        except Exception as exc:
            self.aws_iot_client = None
            self.aws_iot_connected = False
            self.get_logger().error(f'Failed to connect to AWS IoT Core: {exc}')

    def disconnect_aws_iot(self) -> None:
        if self.aws_iot_client is None:
            return
        self.aws_iot_client.loop_stop()
        self.aws_iot_client.disconnect()
        self.aws_iot_connected = False

    def publish_aws_iot_payload(self, payload: dict) -> None:
        if not self.aws_iot_enabled:
            return
        if self.aws_iot_client is None or not self.aws_iot_connected:
            self.get_logger().warn(
                'Skipping AWS IoT publish because MQTT is not connected.',
                throttle_duration_sec=5.0,
            )
            return
        mqtt_payload = self.format_aws_iot_payload(payload)
        try:
            result = self.aws_iot_client.publish(
                self.aws_iot_topic,
                json.dumps(mqtt_payload, separators=(',', ':')),
                qos=self.aws_iot_qos,
            )
            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                self.get_logger().error(
                    f'AWS IoT publish failed with rc={result.rc}'
                )
        except Exception as exc:
            self.get_logger().error(f'Failed to publish to AWS IoT Core: {exc}')

    def publish_latest_aws_iot_payload(self) -> None:
        self.publish_aws_iot_payload({
            'persons': self.latest_aws_iot_persons,
        })

    def format_aws_iot_payload(self, payload: dict) -> dict:
        persons = payload.get('persons', [])
        centroids = [
            [float(person['x']), float(person['y'])]
            for person in persons
        ]
        tracked_objects = [
            {
                'trackId': int(person['track_id']),
                'centroid': [float(person['x']), float(person['y'])],
            }
            for person in persons
        ]
        return {
            'timeOfCapture': datetime.now(timezone.utc).isoformat().replace(
                '+00:00',
                'Z',
            ),
            'centroids': centroids,
            'trackedObjects': tracked_objects,
        }

    def parameter_as_bool(self, name: str) -> bool:
        value = self.get_parameter(name).value
        if isinstance(value, str):
            return value.strip().lower() in ('1', 'true', 'yes', 'on')
        return bool(value)

    @staticmethod
    def clear_directory(directory: Path) -> None:
        if not directory.exists():
            return
        if not directory.is_dir():
            raise ValueError(f'Heatmap output path is not a directory: {directory}')
        for child in directory.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    def load_phase1_model(self) -> Tuple[np.ndarray, float, np.ndarray]:
        if not self.model_path.exists():
            raise FileNotFoundError(f'Background model not found: {self.model_path}')

        model = np.load(self.model_path)
        plane = np.asarray(model['ground_plane'], dtype=np.float64).reshape(4)
        normal_norm = np.linalg.norm(plane[:3])
        if normal_norm < 1e-6:
            raise ValueError('Ground plane normal is too small.')
        plane = plane / normal_norm

        voxel_size = float(np.asarray(model['voxel_size']).reshape(-1)[0])
        if 'voxel_centers' in model:
            background_points = np.asarray(
                model['voxel_centers'], dtype=np.float32
            ).reshape(-1, 3)
        else:
            voxels = np.asarray(model['voxel_indices'], dtype=np.float32).reshape(-1, 3)
            background_points = (voxels + 0.5) * voxel_size
        return plane, voxel_size, background_points

    def build_background_tree(self, background_points: np.ndarray):
        if len(background_points) == 0:
            raise ValueError('Phase 1 background model has no background points.')
        if cKDTree is None:
            self.get_logger().warn(
                'scipy.spatial.cKDTree is unavailable; using slower NumPy '
                'background distance checks.'
            )
            return None
        return cKDTree(background_points)

    def make_ground_basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        origin = -self.d * self.normal
        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(reference, self.normal))) > 0.90:
            reference = np.array([0.0, 1.0, 0.0])

        u_axis = reference - np.dot(reference, self.normal) * self.normal
        u_axis = u_axis / np.linalg.norm(u_axis)
        v_axis = np.cross(self.normal, u_axis)
        v_axis = v_axis / np.linalg.norm(v_axis)
        return origin, u_axis, v_axis

    def pointcloud_callback(self, msg: PointCloud2) -> None:
        stamp_sec = self.stamp_to_seconds(msg.header.stamp)
        points = self.pointcloud2_to_xyz(msg)
        if points.size == 0:
            if self.enable_kalman_tracking:
                self.update_blob_tracks([], stamp_sec)
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, [])
            return

        world_points = self.transform_points_to_map_frame(points, msg.header.frame_id)
        if world_points is None:
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, [])
            return

        world_points = filter_points_aabb(world_points, self.aabb_bounds)
        if self.aabb_filtered_pub is not None:
            self.publish_cloud(
                self.aabb_filtered_pub,
                msg.header.stamp,
                self.map_frame_id,
                world_points.astype(np.float32, copy=False),
            )
        world_points = self.sample_points(
            world_points, self.max_points_per_frame
        )
        if world_points.size == 0:
            if self.enable_kalman_tracking:
                self.update_blob_tracks([], stamp_sec)
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, [])
            self.publish_cloud(
                self.foreground_pub,
                msg.header.stamp,
                self.map_frame_id,
                world_points.astype(np.float32),
            )
            return

        foreground = self.remove_background(world_points)
        if foreground.size == 0:
            if self.enable_kalman_tracking:
                self.update_blob_tracks([], stamp_sec)
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, [])
            return

        foreground_distances = foreground @ self.normal + self.d
        # Leg points usually create the bridge between two nearby humans.
        human_mask = (
            (foreground_distances >= self.min_human_height_m)
            & (foreground_distances <= self.max_human_height_m)
        )
        foreground = foreground[human_mask]
        foreground_distances = foreground_distances[human_mask]
        if foreground.size == 0:
            if self.enable_kalman_tracking:
                self.update_blob_tracks([], stamp_sec)
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, [])
            return

        projected = foreground - foreground_distances[:, None] * self.normal
        map_xy = self.project_to_map_xy(projected)

        if self.publish_person_blobs or self.enable_kalman_tracking:
            blobs = self.detect_person_blobs(foreground, foreground_distances, map_xy)
            if self.enable_kalman_tracking:
                self.update_blob_tracks(blobs, stamp_sec)
                json_blobs = blobs
            else:
                json_blobs = []
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, json_blobs)
            if self.publish_person_blobs:
                self.publish_person_blobs_markers(msg.header.stamp, blobs)
        else:
            self.write_tracked_locations_json(msg.header.stamp, stamp_sec, [])
        self.publish_cloud(
            self.foreground_pub,
            msg.header.stamp,
            self.map_frame_id,
            foreground.astype(np.float32),
        )

    def transform_points_to_map_frame(
        self, points: np.ndarray, source_frame_id: str
    ) -> Optional[np.ndarray]:
        if source_frame_id == self.map_frame_id:
            return points

        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_frame_id,
                source_frame_id,
                rclpy.time.Time(),
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Waiting for transform {self.map_frame_id} <- '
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

    def format_aabb_bounds(self) -> str:
        min_x, max_x, min_y, max_y, min_z, max_z = self.aabb_bounds
        return (
            f'x=({min_x}, {max_x}), y=({min_y}, {max_y}), '
            f'z=({min_z}, {max_z})'
        )

    def remove_background(self, points: np.ndarray) -> np.ndarray:
        if self.background_tree is not None:
            distances, _ = self.background_tree.query(points, k=1, workers=-1)
        else:
            distances = self.nearest_background_distances_numpy(points)
        static_mask = distances <= self.background_distance_threshold_m
        return points[~static_mask]

    def nearest_background_distances_numpy(self, points: np.ndarray) -> np.ndarray:
        distances = np.empty(len(points), dtype=np.float32)
        chunk_size = 2048
        background = self.background_points.astype(np.float32, copy=False)
        for start in range(0, len(points), chunk_size):
            stop = min(start + chunk_size, len(points))
            diff = points[start:stop, None, :] - background[None, :, :]
            squared = np.einsum('ijk,ijk->ij', diff, diff)
            distances[start:stop] = np.sqrt(np.min(squared, axis=1))
        return distances

    def project_to_map_xy(self, projected_points: np.ndarray) -> np.ndarray:
        centered = projected_points - self.plane_origin
        return np.column_stack((centered @ self.u_axis, centered @ self.v_axis))

    def detect_person_blobs(
        self,
        points: np.ndarray,
        heights: np.ndarray,
        map_xy: np.ndarray,
    ) -> List[dict]:
        labels = self.cluster_ground_points(map_xy.astype(np.float64, copy=False))
        blobs = []
        for label, mask in self.iter_cluster_masks(labels):
            cluster_xy = map_xy[mask]
            footprint = self.fit_oval_footprint(cluster_xy)
            major_axis_m = footprint['major_axis_m']
            minor_axis_m = footprint['minor_axis_m']
            should_try_split = (
                major_axis_m > self.expected_human_width
                or major_axis_m > self.person_blob_max_major_axis_m
                or minor_axis_m > self.person_blob_max_minor_axis_m
            )

            if should_try_split:
                cluster_indices = np.flatnonzero(mask)
                if self.enable_oval_fit_split:
                    oval_blobs = self.split_blob_by_oval_fit(
                        int(label),
                        cluster_indices,
                        map_xy,
                        heights,
                    )
                    if oval_blobs:
                        blobs.extend(oval_blobs)
                        continue

                second_labels = self.cluster_ground_points_second_pass(
                    cluster_xy.astype(np.float64, copy=False)
                )
                second_blobs = []
                for second_label, second_mask in self.iter_cluster_masks(second_labels):
                    blob = self.make_person_blob(
                        int(label) * 1000 + int(second_label),
                        cluster_indices[second_mask],
                        map_xy,
                        heights,
                        split_from_second_pass=True,
                    )
                    if blob is not None:
                        second_blobs.append(blob)
                if second_blobs:
                    blobs.extend(second_blobs)
                else:
                    blob = self.make_person_blob(
                        int(label),
                        cluster_indices,
                        map_xy,
                        heights,
                        allow_oversized_axes=True,
                    )
                    if blob is not None:
                        blobs.append(blob)
                continue

            blob = self.make_person_blob(int(label), np.flatnonzero(mask), map_xy, heights)
            if blob is not None:
                blobs.append(blob)
        return blobs

    def cluster_ground_points(self, map_xy: np.ndarray) -> np.ndarray:
        if len(map_xy) < self.blob_cluster_min_samples:
            return np.full(len(map_xy), -1, dtype=np.int32)

        return self.blob_clusterer.fit_predict(map_xy).astype(np.int32)

    def cluster_ground_points_second_pass(self, map_xy: np.ndarray) -> np.ndarray:
        if len(map_xy) < self.blob_cluster_min_samples:
            return np.full(len(map_xy), -1, dtype=np.int32)

        return self.second_pass_clusterer.fit_predict(map_xy).astype(np.int32)

    def iter_cluster_masks(self, labels: np.ndarray):
        for label in sorted(set(labels.tolist())):
            if label >= 0:
                yield label, labels == label

    def split_blob_by_oval_fit(
        self,
        label: int,
        indices: np.ndarray,
        map_xy: np.ndarray,
        heights: np.ndarray,
    ) -> List[dict]:
        if len(indices) < 2 * self.person_blob_min_points:
            return []

        cluster_xy = map_xy[indices]
        footprint = self.fit_oval_footprint(cluster_xy)
        target_major = max(
            self.oval_fit_target_major_axis_m,
            self.map_resolution,
        )
        target_minor = max(
            self.oval_fit_target_minor_axis_m,
            self.map_resolution,
        )
        estimated_people = int(np.ceil(footprint['major_axis_m'] / target_major))
        unique_points = np.unique(cluster_xy, axis=0)
        max_people = min(
            max(2, self.oval_fit_max_people),
            max(1, len(indices) // max(1, self.person_blob_min_points)),
            len(unique_points),
        )
        candidate_max = min(max_people, max(2, estimated_people + 1))
        if candidate_max < 2:
            return []

        original_score = self.oval_fit_score(footprint, target_major, target_minor)
        best_score = None
        best_blobs = []
        for candidate_count in range(2, candidate_max + 1):
            kmeans = KMeans(
                n_clusters=candidate_count,
                n_init=5,
                random_state=self.random_seed,
            )
            try:
                candidate_labels = kmeans.fit_predict(cluster_xy)
            except ValueError:
                continue

            candidate_score = 0.0
            candidate_blobs = []
            for candidate_label in range(candidate_count):
                candidate_mask = candidate_labels == candidate_label
                candidate_indices = indices[candidate_mask]
                if len(candidate_indices) < self.person_blob_min_points:
                    candidate_blobs = []
                    break

                candidate_footprint = self.fit_oval_footprint(map_xy[candidate_indices])
                candidate_score += self.oval_fit_score(
                    candidate_footprint,
                    target_major,
                    target_minor,
                )
                blob = self.make_person_blob(
                    label * 1000 + candidate_label,
                    candidate_indices,
                    map_xy,
                    heights,
                    split_from_second_pass=True,
                )
                if blob is None:
                    candidate_blobs = []
                    break
                candidate_blobs.append(blob)

            if len(candidate_blobs) < 2:
                continue

            average_score = candidate_score / float(len(candidate_blobs))
            score = (
                average_score
                + self.oval_fit_cluster_count_penalty * float(candidate_count)
            )
            if best_score is None or score < best_score:
                best_score = score
                best_blobs = candidate_blobs

        if best_score is not None and best_score < original_score:
            return best_blobs
        return []

    def oval_fit_score(
        self,
        footprint: dict,
        target_major: float,
        target_minor: float,
    ) -> float:
        major_error = (footprint['major_axis_m'] - target_major) / target_major
        minor_error = (footprint['minor_axis_m'] - target_minor) / target_minor
        return float(major_error * major_error + minor_error * minor_error)

    def fit_oval_footprint(self, cluster_xy: np.ndarray) -> dict:
        centroid_xy = np.mean(cluster_xy, axis=0)
        centered = cluster_xy - centroid_xy
        major_axis_xy = np.array([1.0, 0.0], dtype=np.float64)

        if len(cluster_xy) >= 2:
            covariance = centered.T @ centered / float(len(cluster_xy))
            if np.all(np.isfinite(covariance)) and np.linalg.norm(covariance) > 1e-9:
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                major_axis_xy = eigenvectors[:, int(np.argmax(eigenvalues))]

        if major_axis_xy[0] < 0.0:
            major_axis_xy = -major_axis_xy
        major_axis_xy = major_axis_xy / max(np.linalg.norm(major_axis_xy), 1e-9)
        minor_axis_xy = np.array([-major_axis_xy[1], major_axis_xy[0]])
        projected = np.column_stack((
            centered @ major_axis_xy,
            centered @ minor_axis_xy,
        ))
        major_axis_m = float(np.ptp(projected[:, 0]))
        minor_axis_m = float(np.ptp(projected[:, 1]))

        major_axis = major_axis_xy[0] * self.u_axis + major_axis_xy[1] * self.v_axis
        major_axis = major_axis / max(np.linalg.norm(major_axis), 1e-9)
        minor_axis = np.cross(self.normal, major_axis)
        minor_axis = minor_axis / max(np.linalg.norm(minor_axis), 1e-9)
        orientation = self.quaternion_from_rotation_matrix(
            np.column_stack((major_axis, minor_axis, self.normal))
        )
        return {
            'centroid_xy': centroid_xy,
            'major_axis_m': major_axis_m,
            'minor_axis_m': minor_axis_m,
            'orientation': orientation,
        }

    def make_person_blob(
        self,
        label: int,
        indices: np.ndarray,
        map_xy: np.ndarray,
        heights: np.ndarray,
        split_from_second_pass: bool = False,
        allow_oversized_axes: bool = False,
    ) -> Optional[dict]:
        if len(indices) == 0:
            return None

        cluster_xy = map_xy[indices]
        cluster_heights = heights[indices]
        footprint = self.fit_oval_footprint(cluster_xy)
        major_axis_m = footprint['major_axis_m']
        minor_axis_m = footprint['minor_axis_m']
        height = float(np.max(cluster_heights) - np.min(cluster_heights))
        if len(indices) < self.person_blob_min_points:
            return None
        if height < self.person_blob_min_height_m:
            return None
        if major_axis_m > self.person_blob_max_major_axis_m and not allow_oversized_axes:
            return None
        if minor_axis_m > self.person_blob_max_minor_axis_m and not allow_oversized_axes:
            return None

        centroid_xy = footprint['centroid_xy']
        ground_center = (
            self.plane_origin
            + centroid_xy[0] * self.u_axis
            + centroid_xy[1] * self.v_axis
        )
        min_height = float(np.min(cluster_heights))
        max_height = float(np.max(cluster_heights))
        return {
            'label': label,
            'count': int(len(indices)),
            'center': ground_center + self.normal * ((min_height + max_height) * 0.5),
            'orientation': footprint['orientation'],
            'size_xy': np.maximum(
                np.array([major_axis_m, minor_axis_m]) + self.person_blob_padding_m,
                self.map_resolution,
            ),
            'height': max(height + self.person_blob_padding_m, self.map_resolution),
            'split_from_second_pass': split_from_second_pass,
        }

    def update_blob_tracks(self, blobs: List[dict], stamp_sec: float) -> None:
        dt = 0.0
        if self.last_tracking_stamp_sec is not None:
            dt = max(0.0, min(stamp_sec - self.last_tracking_stamp_sec, 1.0))
        self.last_tracking_stamp_sec = stamp_sec

        for track in self.tracks.values():
            self.predict_track(track, dt)
            track.missed_count += 1

        unmatched_tracks = set(self.tracks.keys())
        unmatched_detections = {
            index for index, blob in enumerate(blobs)
            if self.blob_is_in_tracking_start_gate(blob)
        }
        matches = []

        while unmatched_tracks and unmatched_detections:
            best_pair = None
            best_distance = None
            for track_id in unmatched_tracks:
                track = self.tracks[track_id]
                track_xy = track.state[:2]
                max_distance = self.association_distance_for_track(track)
                for detection_index in unmatched_detections:
                    detection_xy = self.blob_center_xy(blobs[detection_index])
                    distance = float(np.linalg.norm(track_xy - detection_xy))
                    if distance <= max_distance and (
                        best_distance is None or distance < best_distance
                    ):
                        best_distance = distance
                        best_pair = (track_id, detection_index)

            if best_pair is None:
                break

            track_id, detection_index = best_pair
            matches.append(best_pair)
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(detection_index)

        for track_id, detection_index in matches:
            track = self.tracks[track_id]
            self.update_track(track, self.blob_center_xy(blobs[detection_index]))
            track.missed_count = 0
            track.hit_count += 1
            became_confirmed = self.confirm_track_if_ready(track)
            if track.public_id is not None:
                self.apply_track_to_blob(blobs[detection_index], track)
                if became_confirmed:
                    blobs[detection_index]['new_track'] = True

        for detection_index in sorted(unmatched_detections):
            if not self.blob_is_in_tracking_start_gate(blobs[detection_index]):
                continue
            track = self.create_track(self.blob_center_xy(blobs[detection_index]))
            self.tracks[track.track_id] = track
            if self.confirm_track_if_ready(track):
                self.apply_track_to_blob(blobs[detection_index], track)
                blobs[detection_index]['new_track'] = True

        stale_ids = [
            track_id for track_id, track in self.tracks.items()
            if (
                track.missed_count > self.tracking_max_missed_frames
                or track.state[0] < self.tracking_start_min_x_m
            )
        ]
        for track_id in stale_ids:
            track = self.tracks.pop(track_id)
            if track.public_id is not None:
                heapq.heappush(self.available_public_track_ids, track.public_id)

    def association_distance_for_track(self, track: KalmanTrack) -> float:
        base_distance = max(0.0, self.tracking_max_association_distance_m)
        growth = max(0.0, self.tracking_association_growth_per_missed_frame_m)
        cap = max(base_distance, self.tracking_max_dynamic_association_distance_m)
        distance = base_distance + growth * float(max(0, track.missed_count))
        return min(distance, cap)

    def blob_is_in_tracking_start_gate(self, blob: dict) -> bool:
        x = float(blob['center'][0])
        return x >= self.tracking_start_min_x_m

    @staticmethod
    def blob_center_xy(blob: dict) -> np.ndarray:
        center = blob['center']
        return np.array([float(center[0]), float(center[1])], dtype=np.float64)

    def create_track(self, measurement_xy: np.ndarray) -> KalmanTrack:
        track_id = self.next_track_id
        self.next_track_id += 1
        state = np.array(
            [measurement_xy[0], measurement_xy[1], 0.0, 0.0],
            dtype=np.float64,
        )
        covariance = np.diag([0.10, 0.10, 1.0, 1.0]).astype(np.float64)
        return KalmanTrack(track_id=track_id, state=state, covariance=covariance)

    def confirm_track_if_ready(self, track: KalmanTrack) -> bool:
        if track.public_id is not None:
            return False
        min_hits = max(1, self.tracking_min_confirmed_hits)
        if track.hit_count < min_hits:
            return False
        if self.available_public_track_ids:
            track.public_id = heapq.heappop(self.available_public_track_ids)
        else:
            track.public_id = self.next_public_track_id
            self.next_public_track_id += 1
        return True

    def predict_track(self, track: KalmanTrack, dt: float) -> None:
        if dt <= 0.0:
            return

        transition = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        process_noise = max(0.0, self.tracking_process_noise)
        process = process_noise * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        track.state = transition @ track.state
        track.covariance = transition @ track.covariance @ transition.T + process
        if track.last_center is not None:
            track.last_center[0] = track.state[0]
            track.last_center[1] = track.state[1]

    def update_track(self, track: KalmanTrack, measurement_xy: np.ndarray) -> None:
        observation = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        measurement_noise = max(1e-6, self.tracking_measurement_noise)
        noise = measurement_noise * np.eye(2, dtype=np.float64)
        innovation = measurement_xy - observation @ track.state
        innovation_covariance = observation @ track.covariance @ observation.T + noise
        gain = track.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        track.state = track.state + gain @ innovation
        identity = np.eye(4, dtype=np.float64)
        track.covariance = (identity - gain @ observation) @ track.covariance

    def apply_track_to_blob(self, blob: dict, track: KalmanTrack) -> None:
        if track.public_id is None:
            return
        blob['track_id'] = track.public_id
        blob['track_color'] = self.color_for_track(track.public_id)
        center = np.array(blob['center'], dtype=np.float64, copy=True)
        center[0] = track.state[0]
        center[1] = track.state[1]
        blob['center'] = center
        track.last_center = center.copy()
        track.last_size_xy = np.array(blob['size_xy'], dtype=np.float64, copy=True)
        track.last_height = float(blob['height'])

    @staticmethod
    def color_for_track(track_id: int) -> Tuple[float, float, float]:
        hue = (0.58 + float(track_id) * 0.61803398875) % 1.0
        if 0.05 <= hue <= 0.16:
            hue = (hue + 0.18) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.82, 1.0)
        return float(red), float(green), float(blue)

    def publish_cloud(self, publisher, stamp, frame_id: str, points: np.ndarray) -> None:
        if publisher is None:
            return
        cloud_header = Header()
        cloud_header.stamp = stamp
        cloud_header.frame_id = frame_id
        msg = point_cloud2.create_cloud_xyz32(cloud_header, points.tolist())
        publisher.publish(msg)

    def publish_person_blobs_markers(self, stamp, blobs: List[dict]) -> None:
        if self.person_blobs_pub is None:
            return

        markers = MarkerArray()
        delete_all = Marker()
        delete_all.header.stamp = stamp
        delete_all.header.frame_id = self.map_frame_id
        delete_all.ns = 'person_blobs'
        delete_all.action = Marker.DELETEALL
        markers.markers.append(delete_all)

        for index, blob in enumerate(blobs):
            split_from_second_pass = bool(blob.get('split_from_second_pass', False))
            track_id = blob.get('track_id')
            track_color = blob.get('track_color')
            marker = Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = self.map_frame_id
            marker.ns = 'person_blobs'
            marker.id = int(track_id) if track_id is not None else 100000 + index
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = float(blob['center'][0])
            marker.pose.position.y = float(blob['center'][1])
            marker.pose.position.z = float(blob['center'][2])
            marker.pose.orientation = blob.get('orientation', self.marker_orientation)
            marker.scale.x = float(blob['size_xy'][0])
            marker.scale.y = float(blob['size_xy'][1])
            marker.scale.z = float(blob['height'])
            if track_color is not None:
                marker.color.r = float(track_color[0])
                marker.color.g = float(track_color[1])
                marker.color.b = float(track_color[2])
                marker.color.a = 0.70
            elif split_from_second_pass:
                marker.color.r = 1.0
                marker.color.g = 0.62
                marker.color.b = 0.05
                marker.color.a = 0.75
            else:
                marker.color.r = 0.1
                marker.color.g = 0.85
                marker.color.b = 1.0
                marker.color.a = 0.55
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = 300000000
            markers.markers.append(marker)

            if track_id is not None:
                label_y_offset = 0.5 * float(blob['size_xy'][1]) + 0.10
                label_marker = Marker()
                label_marker.header.stamp = stamp
                label_marker.header.frame_id = self.map_frame_id
                label_marker.ns = 'person_blob_track_ids'
                label_marker.id = int(track_id)
                label_marker.type = Marker.TEXT_VIEW_FACING
                label_marker.action = Marker.ADD
                label_marker.pose.position.x = float(blob['center'][0])
                label_marker.pose.position.y = float(blob['center'][1]) + label_y_offset
                label_marker.pose.position.z = (
                    float(blob['center'][2]) + 0.5 * float(blob['height']) + 0.35
                )
                label_marker.pose.orientation.w = 1.0
                label_marker.scale.z = 0.32
                label_marker.color.r = float(track_color[0])
                label_marker.color.g = float(track_color[1])
                label_marker.color.b = float(track_color[2])
                label_marker.color.a = 1.0
                label_marker.text = str(track_id)
                label_marker.lifetime.sec = 0
                label_marker.lifetime.nanosec = 300000000
                markers.markers.append(label_marker)

                if bool(blob.get('new_track', False)):
                    square_marker = Marker()
                    square_marker.header.stamp = stamp
                    square_marker.header.frame_id = self.map_frame_id
                    square_marker.ns = 'new_person_track_id_boxes'
                    square_marker.id = int(track_id)
                    square_marker.type = Marker.LINE_STRIP
                    square_marker.action = Marker.ADD
                    square_marker.pose.orientation.w = 1.0
                    square_marker.scale.x = 0.035
                    square_marker.color.r = float(track_color[0])
                    square_marker.color.g = float(track_color[1])
                    square_marker.color.b = float(track_color[2])
                    square_marker.color.a = 1.0
                    square_marker.lifetime.sec = 0
                    square_marker.lifetime.nanosec = 300000000
                    box_center_x = label_marker.pose.position.x
                    box_center_y = label_marker.pose.position.y
                    box_z = label_marker.pose.position.z + 0.02
                    box_half_width = max(0.16, 0.06 * len(str(track_id)))
                    box_half_height = 0.14
                    square_marker.points = [
                        Point(
                            x=box_center_x - box_half_width,
                            y=box_center_y - box_half_height,
                            z=box_z,
                        ),
                        Point(
                            x=box_center_x + box_half_width,
                            y=box_center_y - box_half_height,
                            z=box_z,
                        ),
                        Point(
                            x=box_center_x + box_half_width,
                            y=box_center_y + box_half_height,
                            z=box_z,
                        ),
                        Point(
                            x=box_center_x - box_half_width,
                            y=box_center_y + box_half_height,
                            z=box_z,
                        ),
                        Point(
                            x=box_center_x - box_half_width,
                            y=box_center_y - box_half_height,
                            z=box_z,
                        ),
                    ]
                    markers.markers.append(square_marker)

            if split_from_second_pass:
                star_marker = Marker()
                star_marker.header.stamp = stamp
                star_marker.header.frame_id = self.map_frame_id
                star_marker.ns = 'person_blob_split_centers'
                star_marker.id = index
                star_marker.type = Marker.TEXT_VIEW_FACING
                star_marker.action = Marker.ADD
                star_marker.pose.position.x = float(blob['center'][0])
                star_marker.pose.position.y = float(blob['center'][1])
                star_marker.pose.position.z = (
                    float(blob['center'][2]) + 0.5 * float(blob['height']) + 0.20
                )
                star_marker.pose.orientation.w = 1.0
                star_marker.scale.z = 0.45
                star_marker.color.r = 1.0
                star_marker.color.g = 1.0
                star_marker.color.b = 0.1
                star_marker.color.a = 1.0
                star_marker.text = '*'
                star_marker.lifetime.sec = 0
                star_marker.lifetime.nanosec = 300000000
                markers.markers.append(star_marker)

        self.append_lost_track_markers(markers, stamp, blobs)
        self.append_wall_marker(markers, stamp)
        self.person_blobs_pub.publish(markers)

    def append_lost_track_markers(
        self,
        markers: MarkerArray,
        stamp,
        active_blobs: List[dict],
    ) -> None:
        for track in self.tracks.values():
            if track.public_id is None:
                continue
            if track.missed_count <= 0 or track.last_center is None:
                continue
            if track.missed_count > self.tracking_max_missed_frames:
                continue
            if self.lost_track_overlaps_active_blob(track, active_blobs):
                continue

            color = self.color_for_track(track.public_id)
            size_xy = track.last_size_xy
            if size_xy is None:
                size_xy = np.array([0.45, 0.45], dtype=np.float64)
            diameter = max(0.35, min(0.65, float(np.max(size_xy))))
            z = float(track.last_center[2]) + 0.5 * track.last_height + 0.08

            circle_marker = Marker()
            circle_marker.header.stamp = stamp
            circle_marker.header.frame_id = self.map_frame_id
            circle_marker.ns = 'lost_person_tracks'
            circle_marker.id = int(track.public_id)
            circle_marker.type = Marker.CYLINDER
            circle_marker.action = Marker.ADD
            circle_marker.pose.position.x = float(track.last_center[0])
            circle_marker.pose.position.y = float(track.last_center[1])
            circle_marker.pose.position.z = z
            circle_marker.pose.orientation.w = 1.0
            circle_marker.scale.x = diameter
            circle_marker.scale.y = diameter
            circle_marker.scale.z = 0.03
            circle_marker.color.r = float(color[0])
            circle_marker.color.g = float(color[1])
            circle_marker.color.b = float(color[2])
            circle_marker.color.a = 0.35
            circle_marker.lifetime.sec = 0
            circle_marker.lifetime.nanosec = 300000000
            markers.markers.append(circle_marker)

            label_marker = Marker()
            label_marker.header.stamp = stamp
            label_marker.header.frame_id = self.map_frame_id
            label_marker.ns = 'lost_person_track_ids'
            label_marker.id = int(track.public_id)
            label_marker.type = Marker.TEXT_VIEW_FACING
            label_marker.action = Marker.ADD
            label_marker.pose.position.x = float(track.last_center[0])
            label_marker.pose.position.y = float(track.last_center[1])
            label_marker.pose.position.z = z + 0.04
            label_marker.pose.orientation.w = 1.0
            label_marker.scale.z = 0.26
            label_marker.color.r = 1.0
            label_marker.color.g = 1.0
            label_marker.color.b = 1.0
            label_marker.color.a = 1.0
            label_marker.text = str(track.public_id)
            label_marker.lifetime.sec = 0
            label_marker.lifetime.nanosec = 300000000
            markers.markers.append(label_marker)

    @staticmethod
    def lost_track_overlaps_active_blob(
        track: KalmanTrack,
        active_blobs: List[dict],
    ) -> bool:
        if track.last_center is None:
            return False

        track_xy = np.array(
            [float(track.last_center[0]), float(track.last_center[1])],
            dtype=np.float64,
        )
        for blob in active_blobs:
            center_xy = Phase2TrafficMapper.blob_center_xy(blob)
            size_xy = np.asarray(blob['size_xy'], dtype=np.float64)
            overlap_radius = 0.5 * max(float(np.max(size_xy)), 0.35)
            if float(np.linalg.norm(track_xy - center_xy)) <= overlap_radius:
                return True
        return False

    def append_wall_marker(self, markers: MarkerArray, stamp) -> None:
        if not self.publish_wall_marker:
            return

        min_x = min(self.wall_marker_min_x_m, self.wall_marker_max_x_m)
        max_x = max(self.wall_marker_min_x_m, self.wall_marker_max_x_m)
        min_y = min(self.wall_marker_min_y_m, self.wall_marker_max_y_m)
        max_y = max(self.wall_marker_min_y_m, self.wall_marker_max_y_m)
        center_x = 0.5 * (min_x + max_x)
        center_y = 0.5 * (min_y + max_y)

        wall_marker = Marker()
        wall_marker.header.stamp = stamp
        wall_marker.header.frame_id = self.map_frame_id
        wall_marker.ns = 'wall_region'
        wall_marker.id = 0
        wall_marker.type = Marker.CUBE
        wall_marker.action = Marker.ADD
        wall_marker.pose.position.x = float(center_x)
        wall_marker.pose.position.y = float(center_y)
        wall_marker.pose.position.z = 1.0
        wall_marker.pose.orientation.w = 1.0
        wall_marker.scale.x = float(max_x - min_x)
        wall_marker.scale.y = float(max_y - min_y)
        wall_marker.scale.z = 2.0
        wall_marker.color.r = 0.75
        wall_marker.color.g = 0.75
        wall_marker.color.b = 0.80
        wall_marker.color.a = 0.28
        wall_marker.lifetime.sec = 0
        wall_marker.lifetime.nanosec = 300000000
        markers.markers.append(wall_marker)

    def write_tracked_locations_json(
        self,
        stamp,
        stamp_sec: float,
        blobs: List[dict],
    ) -> None:
        all_persons = self.tracked_persons_from_blobs(blobs)
        payload = {
            'stamp': {
                'sec': int(stamp.sec),
                'nanosec': int(stamp.nanosec),
                'seconds': float(stamp_sec),
            },
            'frame_id': self.map_frame_id,
            'persons': all_persons,
        }
        self.publish_all_tracked_people_markers(stamp, all_persons)

        self.latest_aws_iot_persons = all_persons
        if self.aws_iot_publish_interval_sec <= 0.0:
            self.publish_aws_iot_payload(payload)
        if not all_persons or not self.write_tracked_locations_json_enabled:
            return

        output_path = self.tracked_locations_output_dir / (
            f'{int(stamp.sec)}_{int(stamp.nanosec):09d}.json'
        )
        with output_path.open('w', encoding='utf-8') as output_file:
            json.dump(payload, output_file, indent=2)
            output_file.write('\n')

    @staticmethod
    def tracked_persons_from_blobs(blobs: List[dict]) -> List[dict]:
        persons = []
        for blob in blobs:
            track_id = blob.get('track_id')
            if track_id is None:
                continue
            center = blob['center']
            persons.append({
                'track_id': int(track_id),
                'x': float(center[0]),
                'y': float(center[1]),
                'z': float(center[2]),
            })

        persons.sort(key=lambda person: person['track_id'])
        return persons

    def publish_all_tracked_people_markers(self, stamp, persons: List[dict]) -> None:
        markers = MarkerArray()
        delete_all = Marker()
        delete_all.header.stamp = stamp
        delete_all.header.frame_id = self.map_frame_id
        delete_all.action = Marker.DELETEALL
        markers.markers.append(delete_all)

        for person in persons:
            track_id = int(person['track_id'])
            red, green, blue = self.color_for_track(track_id)

            person_marker = Marker()
            person_marker.header.stamp = stamp
            person_marker.header.frame_id = self.map_frame_id
            person_marker.ns = 'all_tracked_people'
            person_marker.id = track_id
            person_marker.type = Marker.SPHERE
            person_marker.action = Marker.ADD
            person_marker.pose.position.x = float(person['x'])
            person_marker.pose.position.y = float(person['y'])
            person_marker.pose.position.z = float(person['z'])
            person_marker.pose.orientation.w = 1.0
            person_marker.scale.x = 0.35
            person_marker.scale.y = 0.35
            person_marker.scale.z = 0.35
            person_marker.color.r = red
            person_marker.color.g = green
            person_marker.color.b = blue
            person_marker.color.a = 1.0
            markers.markers.append(person_marker)

            label_marker = Marker()
            label_marker.header.stamp = stamp
            label_marker.header.frame_id = self.map_frame_id
            label_marker.ns = 'all_tracked_people_ids'
            label_marker.id = track_id
            label_marker.type = Marker.TEXT_VIEW_FACING
            label_marker.action = Marker.ADD
            label_marker.pose.position.x = float(person['x'])
            label_marker.pose.position.y = float(person['y'])
            label_marker.pose.position.z = float(person['z']) + 0.28
            label_marker.pose.orientation.w = 1.0
            label_marker.scale.z = 0.20
            label_marker.color.r = red
            label_marker.color.g = green
            label_marker.color.b = blue
            label_marker.color.a = 1.0
            label_marker.text = str(track_id)
            markers.markers.append(label_marker)

        self.all_tracked_people_markers_pub.publish(markers)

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

    def sample_points(self, points: np.ndarray, max_points: int) -> np.ndarray:
        if max_points <= 0 or len(points) <= max_points:
            return points
        indices = self.rng.choice(len(points), size=max_points, replace=False)
        return points[indices]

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

    @staticmethod
    def quaternion_from_rotation_matrix(rot: np.ndarray) -> Quaternion:
        trace = float(np.trace(rot))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            w = 0.25 * scale
            x = (rot[2, 1] - rot[1, 2]) / scale
            y = (rot[0, 2] - rot[2, 0]) / scale
            z = (rot[1, 0] - rot[0, 1]) / scale
        else:
            axis = int(np.argmax(np.diag(rot)))
            if axis == 0:
                scale = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
                w = (rot[2, 1] - rot[1, 2]) / scale
                x = 0.25 * scale
                y = (rot[0, 1] + rot[1, 0]) / scale
                z = (rot[0, 2] + rot[2, 0]) / scale
            elif axis == 1:
                scale = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
                w = (rot[0, 2] - rot[2, 0]) / scale
                x = (rot[0, 1] + rot[1, 0]) / scale
                y = 0.25 * scale
                z = (rot[1, 2] + rot[2, 1]) / scale
            else:
                scale = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
                w = (rot[1, 0] - rot[0, 1]) / scale
                x = (rot[0, 2] + rot[2, 0]) / scale
                y = (rot[1, 2] + rot[2, 1]) / scale
                z = 0.25 * scale
        return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))

    @staticmethod
    def stamp_to_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    @staticmethod
    def rotation_matrix_to_quaternion(rotation: np.ndarray) -> Quaternion:
        trace = float(np.trace(rotation))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * scale
            qx = (rotation[2, 1] - rotation[1, 2]) / scale
            qy = (rotation[0, 2] - rotation[2, 0]) / scale
            qz = (rotation[1, 0] - rotation[0, 1]) / scale
        else:
            axis = int(np.argmax(np.diag(rotation)))
            if axis == 0:
                scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
                qw = (rotation[2, 1] - rotation[1, 2]) / scale
                qx = 0.25 * scale
                qy = (rotation[0, 1] + rotation[1, 0]) / scale
                qz = (rotation[0, 2] + rotation[2, 0]) / scale
            elif axis == 1:
                scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
                qw = (rotation[0, 2] - rotation[2, 0]) / scale
                qx = (rotation[0, 1] + rotation[1, 0]) / scale
                qy = 0.25 * scale
                qz = (rotation[1, 2] + rotation[2, 1]) / scale
            else:
                scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
                qw = (rotation[1, 0] - rotation[0, 1]) / scale
                qx = (rotation[0, 2] + rotation[2, 0]) / scale
                qy = (rotation[1, 2] + rotation[2, 1]) / scale
                qz = 0.25 * scale

        quat = np.array([qx, qy, qz, qw], dtype=np.float64)
        quat = quat / np.linalg.norm(quat)
        return Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3]))


def main(args=None):
    rclpy.init(args=args)
    node = Phase2TrafficMapper()
    try:
        rclpy.spin(node)
    finally:
        node.disconnect_aws_iot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
