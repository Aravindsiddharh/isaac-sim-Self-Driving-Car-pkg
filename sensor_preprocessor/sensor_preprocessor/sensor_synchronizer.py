import time
from dataclasses import dataclass

import numpy as np
import rclpy
import message_filters

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge, CvBridgeError


@dataclass
class SynchronizedSensorData:
    """Container for synchronized sensor inputs."""

    lidar: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    depth_mask: np.ndarray

    lidar_timestamp: int
    rgb_timestamp: int
    depth_timestamp: int

    timestamp_difference_ms: float


class DepthPair:
    """Combine depth and its corresponding validity mask."""

    def __init__(self, depth, mask):

        self.header = depth.header
        self.depth = depth
        self.mask = mask


def get_timestamp(msg):
    """Return message timestamp in nanoseconds."""

    return (
        msg.header.stamp.sec * 1_000_000_000
        + msg.header.stamp.nanosec
    )


class SensorSynchronizer(Node):

    def __init__(self):

        super().__init__('sensor_synchronizer')

        # Synchronization parameters
        self.declare_parameter('queue_size', 10)
        self.declare_parameter('sync_tolerance', 0.05)

        self.queue_size = self.get_parameter(
            'queue_size'
        ).value

        self.sync_tolerance = self.get_parameter(
            'sync_tolerance'
        ).value

        self.bridge = CvBridge()

        self.sample_count = 0
        self.start_time = None

        self.latest_data = None

        # Subscribe to preprocessed LiDAR
        self.lidar_sub = message_filters.Subscriber(
            self,
            LaserScan,
            '/preprocessed/lidar',
            qos_profile=qos_profile_sensor_data
        )

        # Subscribe to preprocessed RGB
        self.rgb_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/rgb',
            qos_profile=qos_profile_sensor_data
        )

        # Subscribe to preprocessed depth
        self.depth_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/depth',
            qos_profile=qos_profile_sensor_data
        )

        # Subscribe to depth validity mask
        self.mask_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/depth_mask',
            qos_profile=qos_profile_sensor_data
        )

        # Exact synchronization for depth and mask
        self.depth_pair_filter = (
            message_filters.SimpleFilter()
        )

        self.depth_sync = message_filters.TimeSynchronizer(
            [
                self.depth_sub,
                self.mask_sub
            ],
            queue_size=self.queue_size
        )

        self.depth_sync.registerCallback(
            self.depth_pair_callback
        )

        # Approximate synchronization across sensors
        self.sensor_sync = (
            message_filters.ApproximateTimeSynchronizer(
                [
                    self.lidar_sub,
                    self.rgb_sub,
                    self.depth_pair_filter
                ],
                queue_size=self.queue_size,
                slop=self.sync_tolerance
            )
        )

        self.sensor_sync.registerCallback(
            self.synchronized_callback
        )

        self.get_logger().info(
            'Sensor Synchronizer started'
        )

        self.get_logger().info(
            f'Queue size: {self.queue_size}'
        )

        self.get_logger().info(
            f'Synchronization tolerance: '
            f'{self.sync_tolerance * 1000:.1f} ms'
        )

    def depth_pair_callback(self, depth, mask):

        self.depth_pair_filter.signalMessage(
            DepthPair(depth, mask)
        )

    def synchronized_callback(
        self,
        lidar_msg,
        rgb_msg,
        depth_pair
    ):

        try:

            # 1. Convert LiDAR distances into features
            lidar = np.asarray(
                lidar_msg.ranges,
                dtype=np.float32
            )

            min_range = lidar_msg.range_min
            max_range = lidar_msg.range_max

            if (
                not np.isfinite(min_range)
                or not np.isfinite(max_range)
                or max_range <= min_range
            ):
                raise ValueError(
                    'Invalid LiDAR range limits'
                )

            lidar = (
                (lidar - min_range)
                / (max_range - min_range)
            )

            lidar = np.clip(
                lidar,
                0.0,
                1.0
            ).astype(np.float32)

            # 2. Decode normalized RGB image
            rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding='passthrough'
            ).astype(np.float32)

            # 3. Decode normalized depth image
            depth = self.bridge.imgmsg_to_cv2(
                depth_pair.depth,
                desired_encoding='passthrough'
            ).astype(np.float32)

            # 4. Decode and normalize validity mask
            mask = self.bridge.imgmsg_to_cv2(
                depth_pair.mask,
                desired_encoding='mono8'
            ).astype(np.float32) / 255.0

            # 5. Validate sensor shapes
            if lidar.shape != (36,):
                raise ValueError(
                    f'Invalid LiDAR shape: {lidar.shape}'
                )

            if rgb.shape != (126, 224, 3):
                raise ValueError(
                    f'Invalid RGB shape: {rgb.shape}'
                )

            if depth.shape != (126, 224):
                raise ValueError(
                    f'Invalid depth shape: {depth.shape}'
                )

            if mask.shape != (126, 224):
                raise ValueError(
                    f'Invalid mask shape: {mask.shape}'
                )

            # 6. Validate numeric ranges
            for name, array in [
                ('LiDAR', lidar),
                ('RGB', rgb),
                ('Depth', depth),
                ('Mask', mask)
            ]:

                if not np.all(np.isfinite(array)):
                    raise ValueError(
                        f'{name} contains invalid values'
                    )

                if not np.all(
                    (array >= 0.0) & (array <= 1.0)
                ):
                    raise ValueError(
                        f'{name} normalization failed'
                    )

            if not np.all((mask == 0.0) | (mask == 1.0)):
                raise ValueError('Mask is not binary')

            if not np.all(depth[mask == 0.0] == 0.0):
                raise ValueError('Invalid depth-mask pair')

            # 7. Calculate timestamp differences
            t_lidar = get_timestamp(lidar_msg)
            t_rgb = get_timestamp(rgb_msg)
            t_depth = get_timestamp(depth_pair.depth)

            timestamp_difference = (
                max(t_lidar, t_rgb, t_depth)
                - min(t_lidar, t_rgb, t_depth)
            ) / 1e6

            # 8. Create synchronized data container
            synchronized_data = SynchronizedSensorData(
                lidar=lidar,
                rgb=rgb,
                depth=depth,
                depth_mask=mask,
                lidar_timestamp=t_lidar,
                rgb_timestamp=t_rgb,
                depth_timestamp=t_depth,
                timestamp_difference_ms=timestamp_difference
            )

            # 9. Forward synchronized data
            self.process_synchronized_data(
                synchronized_data
            )

        except (
            CvBridgeError,
            ValueError
        ) as error:

            self.get_logger().warning(
                f'Synchronization processing failed: {error}'
            )

    def process_synchronized_data(self, data):

        self.latest_data = data

        self.sample_count += 1

        if self.start_time is None:
            self.start_time = time.monotonic()

        # Print first sample information
        if self.sample_count == 1:

            self.get_logger().info(
                '\n===== SYNCHRONIZED SENSOR DATA ====='
                f'\nLiDAR shape: {data.lidar.shape}'
                f'\nRGB shape: {data.rgb.shape}'
                f'\nDepth shape: {data.depth.shape}'
                f'\nMask shape: {data.depth_mask.shape}'
                f'\nLiDAR min: {data.lidar.min():.4f}'
                f'\nLiDAR max: {data.lidar.max():.4f}'
                f'\nTimestamp difference: '
                f'{data.timestamp_difference_ms:.2f} ms'
                '\n===================================='
            )

        # Print statistics every 100 samples
        if self.sample_count % 100 == 0:

            elapsed = (
                time.monotonic() - self.start_time
            )

            frequency = (
                (self.sample_count - 1)
                / max(elapsed, 0.001)
            )

            self.get_logger().info(
                f'Synchronized samples: {self.sample_count} | '
                f'Frequency: {frequency:.2f} Hz | '
                f'Timestamp difference: '
                f'{data.timestamp_difference_ms:.2f} ms'
            )


def main(args=None):

    rclpy.init(args=args)

    node = SensorSynchronizer()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':
    main()