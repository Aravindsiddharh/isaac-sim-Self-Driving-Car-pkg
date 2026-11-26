import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sensor_preprocessor'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),

        ('share/' + package_name, ['package.xml']),

        (os.path.join('share', package_name, 'launch'),
        glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='forsche-ai',
    maintainer_email='forsche-ai@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'lidar_preprocessor = sensor_preprocessor.lidar_preprocessor:main',
            'rgb_preprocessor = sensor_preprocessor.rgb_preprocessor:main',
            'depth_preprocessor = sensor_preprocessor.depth_preprocessor:main',
            'sensor_synchronizer = sensor_preprocessor.sensor_synchronizer:main',
        ],
    },
)
