from launch import LaunchDescription

from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():

    # =====================================
    # 1. Optional depth argument
    # =====================================

    depth_arg = DeclareLaunchArgument(
        'use_depth',
        default_value='true',
        description='Enable depth preprocessing'
    )

    # =====================================
    # 2. LiDAR preprocessor
    # =====================================

    lidar_node = Node(

        package='sensor_preprocessor',
        executable='lidar_preprocessor',
        name='lidar_preprocessor',

        output='screen',

        parameters=[{
            'num_sectors': 36,
            'effective_max_range': 10.0
        }]
    )

    # =====================================
    # 3. RGB preprocessor
    # =====================================

    rgb_node = Node(

        package='sensor_preprocessor',
        executable='rgb_preprocessor',
        name='rgb_preprocessor',

        output='screen',

        parameters=[{
            'target_width': 224,
            'target_height': 126
        }]
    )

    # =====================================
    # 4. Optional depth preprocessor
    # =====================================

    depth_node = Node(

        package='sensor_preprocessor',
        executable='depth_preprocessor',
        name='depth_preprocessor',

        output='screen',

        condition=IfCondition(
            LaunchConfiguration('use_depth')
        ),

        parameters=[{
            'target_width': 224,
            'target_height': 126,
            'max_depth': 10.0
        }]
    )

    # =====================================
    # 5. Launch description
    # =====================================

    return LaunchDescription([

        depth_arg,

        lidar_node,
        rgb_node,
        depth_node

    ])