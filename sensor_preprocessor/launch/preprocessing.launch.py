from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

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

    depth_node = Node(
        package='sensor_preprocessor',
        executable='depth_preprocessor',
        name='depth_preprocessor',
        output='screen',
        parameters=[{
            'target_width': 224,
            'target_height': 126,
            'max_depth': 10.0
        }]
    )

    return LaunchDescription([
        lidar_node,
        rgb_node,
        depth_node
    ])