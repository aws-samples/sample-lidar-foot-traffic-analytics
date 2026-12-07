# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    frame_id = LaunchConfiguration('frame_id')
    child_frame_id = LaunchConfiguration('child_frame_id')
    pointcloud_topic = LaunchConfiguration('pointcloud_topic')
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
        'livox_world_frame.rviz',
    ])

    return LaunchDescription([
        DeclareLaunchArgument('frame_id', default_value='world_frame'),
        DeclareLaunchArgument('child_frame_id', default_value='livox_frame'),
        DeclareLaunchArgument('pointcloud_topic', default_value='/livox/lidar'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.0'),
        DeclareLaunchArgument('roll', default_value='0.0', description='Livox roll in degrees'),
        DeclareLaunchArgument('pitch', default_value='0.0', description='Livox pitch in degrees'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Livox yaw in degrees'),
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
                '--frame-id', frame_id,
                '--child-frame-id', child_frame_id,
            ],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config],
            remappings=[
                ('/livox/lidar', pointcloud_topic),
            ],
            output='screen',
        ),
    ])
