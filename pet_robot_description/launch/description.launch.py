from launch import LaunchDescription

from launch_ros.actions import Node

from launch.substitutions import Command

from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():

    package_directory = get_package_share_directory(
        'pet_robot_description'
    )

    urdf_file = os.path.join(
        package_directory,
        'urdf',
        'pet_robot.urdf'
    )

    with open(urdf_file, 'r') as file:
        robot_description = file.read()

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='pet_robot_state_publisher',
        output='screen',

        parameters=[
            {
                'robot_description': robot_description
            }
        ]
    )

    return LaunchDescription([
        robot_state_publisher
    ])
