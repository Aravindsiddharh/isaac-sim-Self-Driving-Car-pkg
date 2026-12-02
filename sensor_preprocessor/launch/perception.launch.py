from pathlib import Path

from launch import LaunchDescription

from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    ExecuteProcess
)

from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution
)

from launch.launch_description_sources import (
    PythonLaunchDescriptionSource
)

from launch_ros.substitutions import (
    FindPackageShare
)


def generate_launch_description():

    # =====================================
    # 1. ML virtual environment
    # =====================================

    ml_python = str(
        Path.home()
        / 'venvs'
        / 'sdc_ml'
        / 'bin'
        / 'python3'
    )

    # =====================================
    # 2. Configurable launch arguments
    # =====================================

    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cpu'
    )

    depth_arg = DeclareLaunchArgument(
        'use_depth',
        default_value='true'
    )

    threads_arg = DeclareLaunchArgument(
        'cpu_threads',
        default_value='4'
    )

    tolerance_arg = DeclareLaunchArgument(
        'sync_tolerance',
        default_value='0.05'
    )

    # =====================================
    # 3. Locate preprocessing launch
    # =====================================

    preprocessing_launch = PathJoinSubstitution([
        FindPackageShare('sensor_preprocessor'),
        'launch',
        'preprocessing.launch.py'
    ])

    # =====================================
    # 4. Start sensor preprocessors
    # =====================================

    preprocessing = IncludeLaunchDescription(

        PythonLaunchDescriptionSource(
            preprocessing_launch
        ),

        launch_arguments={
            'use_depth': LaunchConfiguration('use_depth')
        }.items()
    )

    # =====================================
    # 5. Start sensor fusion node
    # =====================================

    fusion_node = ExecuteProcess(

        cmd=[
            ml_python,

            '-m',
            'sensor_preprocessor.sensor_fusion_node',

            '--ros-args',

            '-r',
            '__node:=sensor_fusion_node',

            '-p',
            ['device:=',
             LaunchConfiguration('device')],

            '-p',
            ['use_depth:=',
             LaunchConfiguration('use_depth')],

            '-p',
            ['cpu_threads:=',
             LaunchConfiguration('cpu_threads')],

            '-p',
            ['sync_tolerance:=',
             LaunchConfiguration('sync_tolerance')]
        ],

        output='screen'
    )

    # =====================================
    # 6. Return launch description
    # =====================================

    return LaunchDescription([

        device_arg,
        depth_arg,
        threads_arg,
        tolerance_arg,

        preprocessing,
        fusion_node

    ])
