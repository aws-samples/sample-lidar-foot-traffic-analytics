# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from glob import glob
from setuptools import setup

package_name = 'livox_world_view'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Maintainer',
    description='Livox point cloud visualization and static background modeling tools.',
    license='MIT-0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'phase1_background_modeler = livox_world_view.phase1_background_modeler:main',
            'phase2_traffic_mapper = livox_world_view.phase2_traffic_mapper:main',
        ],
    },
)
