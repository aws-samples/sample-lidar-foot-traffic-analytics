# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pointcloud_topic = LaunchConfiguration('pointcloud_topic')
    background_model_path = LaunchConfiguration('background_model_path')
    aabb_filtered_cloud_topic = LaunchConfiguration('aabb_filtered_cloud_topic')
    publish_aabb_filtered_cloud = LaunchConfiguration(
        'publish_aabb_filtered_cloud'
    )
    foreground_cloud_topic = LaunchConfiguration('foreground_cloud_topic')
    person_blobs_topic = LaunchConfiguration('person_blobs_topic')
    all_tracked_people_markers_topic = LaunchConfiguration(
        'all_tracked_people_markers_topic'
    )
    write_tracked_locations_json = LaunchConfiguration('write_tracked_locations_json')
    tracked_locations_output_dir = LaunchConfiguration('tracked_locations_output_dir')
    clear_tracked_locations_output_dir = LaunchConfiguration(
        'clear_tracked_locations_output_dir'
    )
    fixed_frame_id = LaunchConfiguration('fixed_frame_id')
    lidar_frame_id = LaunchConfiguration('lidar_frame_id')
    output_frame_id = LaunchConfiguration('output_frame_id')
    min_height = LaunchConfiguration('min_height')
    max_height = LaunchConfiguration('max_height')
    background_distance_threshold_m = LaunchConfiguration(
        'background_distance_threshold_m'
    )
    aabb_min_x_m = LaunchConfiguration('aabb_min_x_m')
    aabb_max_x_m = LaunchConfiguration('aabb_max_x_m')
    aabb_min_y_m = LaunchConfiguration('aabb_min_y_m')
    aabb_max_y_m = LaunchConfiguration('aabb_max_y_m')
    aabb_min_z_m = LaunchConfiguration('aabb_min_z_m')
    aabb_max_z_m = LaunchConfiguration('aabb_max_z_m')
    blob_cluster_eps_m = LaunchConfiguration('blob_cluster_eps_m')
    blob_cluster_min_samples = LaunchConfiguration('blob_cluster_min_samples')
    expected_human_width = LaunchConfiguration('expected_human_width')
    second_pass_eps = LaunchConfiguration('second_pass_eps')
    enable_oval_fit_split = LaunchConfiguration('enable_oval_fit_split')
    oval_fit_target_major_axis_m = LaunchConfiguration(
        'oval_fit_target_major_axis_m'
    )
    oval_fit_target_minor_axis_m = LaunchConfiguration(
        'oval_fit_target_minor_axis_m'
    )
    oval_fit_cluster_count_penalty = LaunchConfiguration(
        'oval_fit_cluster_count_penalty'
    )
    oval_fit_max_people = LaunchConfiguration('oval_fit_max_people')
    person_blob_min_points = LaunchConfiguration('person_blob_min_points')
    person_blob_max_major_axis_m = LaunchConfiguration(
        'person_blob_max_major_axis_m'
    )
    person_blob_max_minor_axis_m = LaunchConfiguration(
        'person_blob_max_minor_axis_m'
    )
    enable_kalman_tracking = LaunchConfiguration('enable_kalman_tracking')
    tracking_start_min_x_m = LaunchConfiguration('tracking_start_min_x_m')
    tracking_max_association_distance_m = LaunchConfiguration(
        'tracking_max_association_distance_m'
    )
    tracking_association_growth_per_missed_frame_m = LaunchConfiguration(
        'tracking_association_growth_per_missed_frame_m'
    )
    tracking_max_dynamic_association_distance_m = LaunchConfiguration(
        'tracking_max_dynamic_association_distance_m'
    )
    tracking_max_missed_frames = LaunchConfiguration('tracking_max_missed_frames')
    tracking_min_confirmed_hits = LaunchConfiguration('tracking_min_confirmed_hits')
    tracking_process_noise = LaunchConfiguration('tracking_process_noise')
    tracking_measurement_noise = LaunchConfiguration('tracking_measurement_noise')
    publish_wall_marker = LaunchConfiguration('publish_wall_marker')
    wall_marker_min_x_m = LaunchConfiguration('wall_marker_min_x_m')
    wall_marker_max_x_m = LaunchConfiguration('wall_marker_max_x_m')
    wall_marker_min_y_m = LaunchConfiguration('wall_marker_min_y_m')
    wall_marker_max_y_m = LaunchConfiguration('wall_marker_max_y_m')
    aws_iot_enabled = LaunchConfiguration('aws_iot_enabled')
    aws_iot_endpoint = LaunchConfiguration('aws_iot_endpoint')
    aws_iot_cert_path = LaunchConfiguration('aws_iot_cert_path')
    aws_iot_key_path = LaunchConfiguration('aws_iot_key_path')
    aws_iot_ca_path = LaunchConfiguration('aws_iot_ca_path')
    aws_iot_client_id = LaunchConfiguration('aws_iot_client_id')
    aws_iot_topic = LaunchConfiguration('aws_iot_topic')
    aws_iot_qos = LaunchConfiguration('aws_iot_qos')
    aws_iot_publish_interval_sec = LaunchConfiguration(
        'aws_iot_publish_interval_sec'
    )
    use_rviz = LaunchConfiguration('use_rviz')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    z = LaunchConfiguration('z')
    roll_deg = LaunchConfiguration('roll')
    pitch_deg = LaunchConfiguration('pitch')
    yaw_deg = LaunchConfiguration('yaw')

    deg_to_rad = ' * 0.017453292519943295'
    roll = PythonExpression([roll_deg, deg_to_rad])
    pitch = PythonExpression([pitch_deg, deg_to_rad])
    yaw = PythonExpression([yaw_deg, deg_to_rad])

    rviz_config = PathJoinSubstitution([
        FindPackageShare('livox_world_view'),
        'rviz',
        'phase2_traffic_map.rviz',
    ])

    return LaunchDescription([
        DeclareLaunchArgument('pointcloud_topic', default_value='/livox/lidar'),
        DeclareLaunchArgument(
            'background_model_path',
            default_value='phase1_background/background_model.npz',
        ),
        DeclareLaunchArgument(
            'aabb_filtered_cloud_topic',
            default_value='/traffic/aabb_filtered_points',
        ),
        DeclareLaunchArgument(
            'publish_aabb_filtered_cloud',
            default_value='false',
        ),
        DeclareLaunchArgument(
            'foreground_cloud_topic',
            default_value='/traffic/foreground_points',
        ),
        DeclareLaunchArgument(
            'person_blobs_topic',
            default_value='/traffic/person_blobs',
        ),
        DeclareLaunchArgument(
            'all_tracked_people_markers_topic',
            default_value='/traffic/all_tracked_people_markers',
        ),
        DeclareLaunchArgument('write_tracked_locations_json', default_value='false'),
        DeclareLaunchArgument(
            'tracked_locations_output_dir',
            default_value='out_tracked_locations',
        ),
        DeclareLaunchArgument(
            'clear_tracked_locations_output_dir',
            default_value='true',
        ),
        DeclareLaunchArgument('fixed_frame_id', default_value='world_frame'),
        DeclareLaunchArgument('lidar_frame_id', default_value='livox_frame'),
        DeclareLaunchArgument(
            'output_frame_id',
            default_value='world_frame',
            description='Frame used for Phase 2 foreground output.',
        ),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='2.4'),
        DeclareLaunchArgument('roll', default_value='0.0', description='Livox roll in degrees'),
        DeclareLaunchArgument('pitch', default_value='-60.0', description='Livox pitch in degrees'),
        DeclareLaunchArgument('yaw', default_value='180.0', description='Livox yaw in degrees'),
        DeclareLaunchArgument('min_height', default_value='0.3'),
        DeclareLaunchArgument('max_height', default_value='2.0'),
        DeclareLaunchArgument('background_distance_threshold_m', default_value='0.3'),
        DeclareLaunchArgument('aabb_min_x_m', default_value='-inf'),
        DeclareLaunchArgument('aabb_max_x_m', default_value='8.0'),
        DeclareLaunchArgument('aabb_min_y_m', default_value='-8.0'),
        DeclareLaunchArgument('aabb_max_y_m', default_value='8.0'),
        DeclareLaunchArgument('aabb_min_z_m', default_value='-0.5'),
        DeclareLaunchArgument('aabb_max_z_m', default_value='2.5'),
        DeclareLaunchArgument('blob_cluster_eps_m', default_value='0.18'),
        DeclareLaunchArgument('blob_cluster_min_samples', default_value='7'),
        DeclareLaunchArgument('expected_human_width', default_value='1.2'),
        DeclareLaunchArgument('second_pass_eps', default_value='0.12'),
        DeclareLaunchArgument('enable_oval_fit_split', default_value='true'),
        DeclareLaunchArgument('oval_fit_target_major_axis_m', default_value='0.7'),
        DeclareLaunchArgument('oval_fit_target_minor_axis_m', default_value='0.5'),
        DeclareLaunchArgument('oval_fit_cluster_count_penalty', default_value='0.01'),
        DeclareLaunchArgument('oval_fit_max_people', default_value='5'),
        DeclareLaunchArgument('person_blob_min_points', default_value='10'),
        DeclareLaunchArgument('person_blob_max_major_axis_m', default_value='0.8'),
        DeclareLaunchArgument('person_blob_max_minor_axis_m', default_value='0.7'),
        DeclareLaunchArgument('enable_kalman_tracking', default_value='true'),
        DeclareLaunchArgument('tracking_start_min_x_m', default_value='0.1'),
        DeclareLaunchArgument(
            'tracking_max_association_distance_m',
            default_value='1.5',
        ),
        DeclareLaunchArgument(
            'tracking_association_growth_per_missed_frame_m',
            default_value='0.08',
        ),
        DeclareLaunchArgument(
            'tracking_max_dynamic_association_distance_m',
            default_value='2.5',
        ),
        DeclareLaunchArgument('tracking_max_missed_frames', default_value='5'),
        DeclareLaunchArgument('tracking_min_confirmed_hits', default_value='2'),
        DeclareLaunchArgument('tracking_process_noise', default_value='3.0'),
        DeclareLaunchArgument('tracking_measurement_noise', default_value='0.08'),
        DeclareLaunchArgument('publish_wall_marker', default_value='true'),
        DeclareLaunchArgument('wall_marker_min_x_m', default_value='-0.1'),
        DeclareLaunchArgument('wall_marker_max_x_m', default_value='0.1'),
        DeclareLaunchArgument('wall_marker_min_y_m', default_value='-2.5'),
        DeclareLaunchArgument('wall_marker_max_y_m', default_value='2.5'),
        DeclareLaunchArgument('aws_iot_enabled', default_value='false'),
        DeclareLaunchArgument(
            'aws_iot_endpoint',
            default_value='',
        ),
        DeclareLaunchArgument(
            'aws_iot_cert_path',
            default_value='~/iot-cert/device-cert.pem',
        ),
        DeclareLaunchArgument(
            'aws_iot_key_path',
            default_value='~/iot-cert/device-private-key.pem',
        ),
        DeclareLaunchArgument(
            'aws_iot_ca_path',
            default_value='~/iot-cert/amazon-root-ca-1.pem',
        ),
        DeclareLaunchArgument('aws_iot_client_id', default_value=''),
        DeclareLaunchArgument('aws_iot_topic', default_value='jetson/data'),
        DeclareLaunchArgument('aws_iot_qos', default_value='1'),
        DeclareLaunchArgument('aws_iot_publish_interval_sec', default_value='1.0'),
        DeclareLaunchArgument('use_rviz', default_value='false'),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='world_to_livox_static_tf',
            arguments=[
                '--x', x,
                '--y', y,
                '--z', z,
                '--roll', roll,
                '--pitch', pitch,
                '--yaw', yaw,
                '--frame-id', fixed_frame_id,
                '--child-frame-id', lidar_frame_id,
            ],
            output='screen',
        ),
        Node(
            package='livox_world_view',
            executable='phase2_traffic_mapper',
            name='phase2_foreground_mapper',
            output='screen',
            parameters=[{
                'pointcloud_topic': pointcloud_topic,
                'background_model_path': background_model_path,
                'aabb_filtered_cloud_topic': aabb_filtered_cloud_topic,
                'publish_aabb_filtered_cloud': publish_aabb_filtered_cloud,
                'foreground_cloud_topic': foreground_cloud_topic,
                'person_blobs_topic': person_blobs_topic,
                'all_tracked_people_markers_topic':
                    all_tracked_people_markers_topic,
                'write_tracked_locations_json': write_tracked_locations_json,
                'tracked_locations_output_dir': tracked_locations_output_dir,
                'clear_tracked_locations_output_dir':
                    clear_tracked_locations_output_dir,
                'frame_id': output_frame_id,
                'min_height': min_height,
                'max_height': max_height,
                'background_distance_threshold_m': background_distance_threshold_m,
                'aabb_min_x_m': aabb_min_x_m,
                'aabb_max_x_m': aabb_max_x_m,
                'aabb_min_y_m': aabb_min_y_m,
                'aabb_max_y_m': aabb_max_y_m,
                'aabb_min_z_m': aabb_min_z_m,
                'aabb_max_z_m': aabb_max_z_m,
                'blob_cluster_eps_m': blob_cluster_eps_m,
                'blob_cluster_min_samples': blob_cluster_min_samples,
                'expected_human_width': expected_human_width,
                'second_pass_eps': second_pass_eps,
                'enable_oval_fit_split': enable_oval_fit_split,
                'oval_fit_target_major_axis_m': oval_fit_target_major_axis_m,
                'oval_fit_target_minor_axis_m': oval_fit_target_minor_axis_m,
                'oval_fit_cluster_count_penalty': oval_fit_cluster_count_penalty,
                'oval_fit_max_people': oval_fit_max_people,
                'person_blob_min_points': person_blob_min_points,
                'person_blob_max_major_axis_m': person_blob_max_major_axis_m,
                'person_blob_max_minor_axis_m': person_blob_max_minor_axis_m,
                'enable_kalman_tracking': enable_kalman_tracking,
                'tracking_start_min_x_m': tracking_start_min_x_m,
                'tracking_max_association_distance_m':
                    tracking_max_association_distance_m,
                'tracking_association_growth_per_missed_frame_m':
                    tracking_association_growth_per_missed_frame_m,
                'tracking_max_dynamic_association_distance_m':
                    tracking_max_dynamic_association_distance_m,
                'tracking_max_missed_frames': tracking_max_missed_frames,
                'tracking_min_confirmed_hits': tracking_min_confirmed_hits,
                'tracking_process_noise': tracking_process_noise,
                'tracking_measurement_noise': tracking_measurement_noise,
                'publish_wall_marker': publish_wall_marker,
                'wall_marker_min_x_m': wall_marker_min_x_m,
                'wall_marker_max_x_m': wall_marker_max_x_m,
                'wall_marker_min_y_m': wall_marker_min_y_m,
                'wall_marker_max_y_m': wall_marker_max_y_m,
                'aws_iot_enabled': aws_iot_enabled,
                'aws_iot_endpoint': aws_iot_endpoint,
                'aws_iot_cert_path': aws_iot_cert_path,
                'aws_iot_key_path': aws_iot_key_path,
                'aws_iot_ca_path': aws_iot_ca_path,
                'aws_iot_client_id': aws_iot_client_id,
                'aws_iot_topic': aws_iot_topic,
                'aws_iot_qos': aws_iot_qos,
                'aws_iot_publish_interval_sec': aws_iot_publish_interval_sec,
            }],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='phase2_foreground_rviz',
            arguments=['-d', rviz_config],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
