from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():

    navigation_package = get_package_share_directory(
        'pet_robot_navigation'
    )

    nav2_bringup_package = get_package_share_directory(
        'nav2_bringup'
    )

    params_file = os.path.join(
        navigation_package,
        'config',
        'nav2_params.yaml'
    )

    map_file = os.path.join(
        navigation_package,
        'slam_toolbox.yaml'
    )

    bringup_launch = os.path.join(
        nav2_bringup_package,
        'launch',
        'bringup_launch.py'
    )

    return LaunchDescription([

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                bringup_launch
            ),
            launch_arguments={
                'map': map_file,
                'use_sim_time': 'False',
                'params_file': params_file,
                'autostart': 'True',
                'use_composition': 'False'
            }.items()
        )

    ])
