# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pointcloud_topic = LaunchConfiguration('pointcloud_topic')
    fixed_frame_id = LaunchConfiguration('fixed_frame_id')
    lidar_frame_id = LaunchConfiguration('lidar_frame_id')
    output_frame_id = LaunchConfiguration('output_frame_id')
    record_seconds = LaunchConfiguration('record_seconds')
    output_dir = LaunchConfiguration('output_dir')
    voxel_size = LaunchConfiguration('voxel_size')
    aabb_min_x_m = LaunchConfiguration('aabb_min_x_m')
    aabb_max_x_m = LaunchConfiguration('aabb_max_x_m')
    aabb_min_y_m = LaunchConfiguration('aabb_min_y_m')
    aabb_max_y_m = LaunchConfiguration('aabb_max_y_m')
    aabb_min_z_m = LaunchConfiguration('aabb_min_z_m')
    aabb_max_z_m = LaunchConfiguration('aabb_max_z_m')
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

    return LaunchDescription([
        DeclareLaunchArgument('pointcloud_topic', default_value='/livox/lidar'),
        DeclareLaunchArgument('fixed_frame_id', default_value='world_frame'),
        DeclareLaunchArgument('lidar_frame_id', default_value='livox_frame'),
        DeclareLaunchArgument('output_frame_id', default_value='world_frame'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='2.4'),
        DeclareLaunchArgument('roll', default_value='0.0', description='Livox roll in degrees'),
        DeclareLaunchArgument('pitch', default_value='-60.0', description='Livox pitch in degrees'),
        DeclareLaunchArgument('yaw', default_value='180.0', description='Livox yaw in degrees'),
        DeclareLaunchArgument('record_seconds', default_value='10.0'),
        DeclareLaunchArgument('output_dir', default_value='phase1_background'),
        DeclareLaunchArgument('voxel_size', default_value='0.10'),
        DeclareLaunchArgument('aabb_min_x_m', default_value='-inf'),
        DeclareLaunchArgument('aabb_max_x_m', default_value='8.0'),
        DeclareLaunchArgument('aabb_min_y_m', default_value='-8.0'),
        DeclareLaunchArgument('aabb_max_y_m', default_value='8.0'),
        DeclareLaunchArgument('aabb_min_z_m', default_value='-0.5'),
        DeclareLaunchArgument('aabb_max_z_m', default_value='2.5'),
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
            executable='phase1_background_modeler',
            name='phase1_background_modeler',
            output='screen',
            parameters=[{
                'pointcloud_topic': pointcloud_topic,
                'frame_id': output_frame_id,
                'record_seconds': record_seconds,
                'output_dir': output_dir,
                'voxel_size': voxel_size,
                'aabb_min_x_m': aabb_min_x_m,
                'aabb_max_x_m': aabb_max_x_m,
                'aabb_min_y_m': aabb_min_y_m,
                'aabb_max_y_m': aabb_max_y_m,
                'aabb_min_z_m': aabb_min_z_m,
                'aabb_max_z_m': aabb_max_z_m,
            }],
        ),
    ])
