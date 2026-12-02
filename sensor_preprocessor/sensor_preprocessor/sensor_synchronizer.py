import time
from dataclasses import dataclass
from typing import Optional
from std_srvs.srv import Trigger
import numpy as np
import rclpy
import message_filters

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge, CvBridgeError


@dataclass
class SynchronizedSensorData:
    """Container for synchronized sensor inputs."""

    lidar: np.ndarray
    rgb: np.ndarray

    depth: Optional[np.ndarray]
    depth_mask: Optional[np.ndarray]

    lidar_timestamp: int
    rgb_timestamp: int
    depth_timestamp: int

    timestamp_difference_ms: float


class DepthPair:
    """Combine depth and corresponding validity mask."""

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

        # =====================================
        # 1. Synchronization parameters
        # =====================================

        self.declare_parameter('queue_size', 10)
        self.declare_parameter('sync_tolerance', 0.05)

        self.declare_parameter(
            'use_depth',
            True,
            descriptor=ParameterDescriptor(
                description='Enable depth synchronization',
                read_only=True
            )
        )

        self.queue_size = self.get_parameter(
            'queue_size'
        ).value

        self.sync_tolerance = self.get_parameter(
            'sync_tolerance'
        ).value

        self.use_depth = self.get_parameter(
            'use_depth'
        ).value

        self.bridge = CvBridge()

        self.sample_count = 0
        self.start_time = None
        self.latest_data = None

        # Timestamp monotonicity protection
        self.last_accepted_timestamps = None

        self.rejected_timestamp_samples = 0
        self.timestamp_regression_count = 0
        self.timestamp_duplicate_count = 0

        # =====================================
        # 2. Mandatory LiDAR subscription
        # =====================================

        self.lidar_sub = message_filters.Subscriber(
            self,
            LaserScan,
            '/preprocessed/lidar',
            qos_profile=qos_profile_sensor_data
        )

        # =====================================
        # 3. Mandatory RGB subscription
        # =====================================

        self.rgb_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/rgb',
            qos_profile=qos_profile_sensor_data
        )

        sync_inputs = [
            self.lidar_sub,
            self.rgb_sub
        ]

        # =====================================
        # 4. Optional depth subscriptions
        # =====================================

        self.depth_sub = None
        self.mask_sub = None
        self.depth_pair_filter = None
        self.depth_sync = None

        if self.use_depth:

            self.depth_sub = message_filters.Subscriber(
                self,
                Image,
                '/preprocessed/depth',
                qos_profile=qos_profile_sensor_data
            )

            self.mask_sub = message_filters.Subscriber(
                self,
                Image,
                '/preprocessed/depth_mask',
                qos_profile=qos_profile_sensor_data
            )

            self.depth_pair_filter = (
                message_filters.SimpleFilter()
            )

            self.depth_sync = (
                message_filters.TimeSynchronizer(
                    [
                        self.depth_sub,
                        self.mask_sub
                    ],
                    queue_size=self.queue_size
                )
            )

            self.depth_sync.registerCallback(
                self.depth_pair_callback
            )

            sync_inputs.append(
                self.depth_pair_filter
            )

        # =====================================
        # 5. Approximate sensor synchronization
        # =====================================

        self.sensor_sync = (
            message_filters.ApproximateTimeSynchronizer(
                sync_inputs,
                queue_size=self.queue_size,
                slop=self.sync_tolerance
            )
        )

        self.sensor_sync.registerCallback(
            self.synchronized_callback
        )

        # Perception reset service
        self.reset_count = 0

        self.reset_service = self.create_service(
            Trigger,
            '~/reset_perception',
            self.reset_perception_callback
        )

        self.get_logger().info(
            'Perception reset service available'
        )

        # =====================================
        # 6. Startup diagnostics
        # =====================================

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

        self.get_logger().info(
            f'Depth synchronization: {self.use_depth}'
        )

        self.get_logger().info(
            'Synchronization mode: '
            + (
                'LiDAR + RGB + Depth'
                if self.use_depth
                else 'LiDAR + RGB'
            )
        )

    def clear_synchronizer_queues(self, synchronizer):

        if synchronizer is None:
            return

        with synchronizer.lock:

            for queue in synchronizer.queues:
                queue.clear()

    def reset_perception_callback(
        self,
        request,
        response
    ):

        try:

            # Clear depth and mask synchronization
            self.clear_synchronizer_queues(
                self.depth_sync
            )

            # Clear multi-sensor synchronization
            self.clear_synchronizer_queues(
                self.sensor_sync
            )

            # Clear timestamp protection history
            self.last_accepted_timestamps = None

            self.rejected_timestamp_samples = 0
            self.timestamp_regression_count = 0
            self.timestamp_duplicate_count = 0

            # Clear synchronized observations
            self.latest_data = None

            # Reset synchronization statistics
            self.sample_count = 0
            self.start_time = None

            # Reset subclass-specific state
            self.on_perception_reset()

            self.reset_count += 1

            self.get_logger().info(
                f'Perception reset completed | '
                f'Reset count: {self.reset_count}'
            )

            response.success = True

            response.message = (
                'Perception state cleared. '
                'Ready for new sensor data.'
            )

        except Exception as error:

            response.success = False

            response.message = (
                f'Perception reset failed: {error}'
            )

            self.get_logger().error(
                response.message
            )

        return response

    def on_perception_reset(self):

        # Subclasses may override this method.
        pass

    def validate_timestamp_order(self, timestamps):

        current = tuple(timestamps)

        if self.last_accepted_timestamps is None:
            return True

        previous = self.last_accepted_timestamps

        sensor_names = ['LiDAR', 'RGB']

        if self.use_depth:
            sensor_names.append('Depth')

        regressions = []
        duplicates = []

        for name, old, new in zip(
            sensor_names,
            previous,
            current
        ):

            if new < old:

                regressions.append(
                    f'{name}: {(new - old) / 1e6:.3f} ms'
                )

            elif new == old:

                duplicates.append(name)

        if regressions or duplicates:

            self.rejected_timestamp_samples += 1

            if regressions:

                self.timestamp_regression_count += 1

                self.get_logger().warning(
                    'Timestamp regression rejected: '
                    + ', '.join(regressions),
                    throttle_duration_sec=2.0
                )

            if duplicates:

                self.timestamp_duplicate_count += 1

                self.get_logger().warning(
                    'Duplicate timestamp rejected: '
                    + ', '.join(duplicates),
                    throttle_duration_sec=2.0
                )

            return False

        return True
    
    def depth_pair_callback(self, depth, mask):

        self.depth_pair_filter.signalMessage(
            DepthPair(depth, mask)
        )

    def synchronized_callback(
        self,
        lidar_msg,
        rgb_msg,
        depth_pair=None
    ):

        try:

            # =================================
            # 1. Normalize LiDAR distances
            # =================================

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

            if not np.all(np.isfinite(lidar)):

                raise ValueError(
                    'Invalid LiDAR distances'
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

            # =================================
            # 2. Decode normalized RGB
            # =================================

            if rgb_msg.encoding != '32FC3':

                raise ValueError(
                    f'Invalid RGB encoding: '
                    f'{rgb_msg.encoding}'
                )

            rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding='passthrough'
            ).astype(np.float32)

            # =================================
            # 3. Validate mandatory inputs
            # =================================

            if lidar.shape != (36,):

                raise ValueError(
                    f'Invalid LiDAR shape: {lidar.shape}'
                )

            if rgb.shape != (126, 224, 3):

                raise ValueError(
                    f'Invalid RGB shape: {rgb.shape}'
                )

            arrays = [
                ('LiDAR', lidar),
                ('RGB', rgb)
            ]

            # =================================
            # 4. Optional depth processing
            # =================================

            depth = None
            mask = None

            if self.use_depth:

                if depth_pair is None:

                    raise ValueError(
                        'Depth pair is required'
                    )

                if depth_pair.depth.encoding != '32FC1':

                    raise ValueError(
                        'Invalid depth encoding'
                    )

                if depth_pair.mask.encoding != 'mono8':

                    raise ValueError(
                        'Invalid mask encoding'
                    )

                depth = self.bridge.imgmsg_to_cv2(
                    depth_pair.depth,
                    desired_encoding='passthrough'
                ).astype(np.float32)

                mask = self.bridge.imgmsg_to_cv2(
                    depth_pair.mask,
                    desired_encoding='mono8'
                ).astype(np.float32) / 255.0

                if depth.shape != (126, 224):

                    raise ValueError(
                        f'Invalid depth shape: {depth.shape}'
                    )

                if mask.shape != (126, 224):

                    raise ValueError(
                        f'Invalid mask shape: {mask.shape}'
                    )

                arrays.extend([
                    ('Depth', depth),
                    ('Mask', mask)
                ])

            # =================================
            # 5. Validate numerical values
            # =================================

            for name, array in arrays:

                if not np.all(np.isfinite(array)):

                    raise ValueError(
                        f'{name} contains invalid values'
                    )

                if not np.all(
                    (array >= 0.0)
                    & (array <= 1.0)
                ):

                    raise ValueError(
                        f'{name} normalization failed'
                    )

            if self.use_depth:

                if not np.all(
                    (mask == 0.0)
                    | (mask == 1.0)
                ):

                    raise ValueError(
                        'Mask is not binary'
                    )

                if not np.all(
                    depth[mask == 0.0] == 0.0
                ):

                    raise ValueError(
                        'Invalid depth-mask pair'
                    )

            # =================================
            # 6. Calculate sensor timestamps
            # =================================

            t_lidar = get_timestamp(lidar_msg)
            t_rgb = get_timestamp(rgb_msg)

            # Zero indicates depth is disabled.
            t_depth = 0

            timestamps = [
                t_lidar,
                t_rgb
            ]

            if self.use_depth:

                t_depth = get_timestamp(
                    depth_pair.depth
                )

                timestamps.append(t_depth)

            timestamp_difference = (
                max(timestamps)
                - min(timestamps)
            ) / 1e6

            if timestamp_difference > (
                self.sync_tolerance * 1000.0
            ):

                raise ValueError(
                    'Synchronization tolerance exceeded'
                )
            # Reject duplicate or backward-moving timestamps
            if not self.validate_timestamp_order(timestamps):

                return
            
            # =================================
            # 7. Create synchronized container
            # =================================

            synchronized_data = SynchronizedSensorData(

                lidar=lidar,
                rgb=rgb,

                depth=depth,
                depth_mask=mask,

                lidar_timestamp=t_lidar,
                rgb_timestamp=t_rgb,
                depth_timestamp=t_depth,

                timestamp_difference_ms=(
                    timestamp_difference
                )
            )

            # =================================
            # 8. Forward synchronized sample
            # =================================

            # Store timestamps of the accepted synchronized sample
            self.last_accepted_timestamps = tuple(timestamps)

            # Forward validated synchronized data
            self.process_synchronized_data(
                synchronized_data
            )

        except (
            CvBridgeError,
            ValueError
        ) as error:

            self.get_logger().warning(
                f'Synchronization processing failed: '
                f'{error}'
            )

    def process_synchronized_data(self, data):

        self.latest_data = data

        self.sample_count += 1

        if self.start_time is None:

            self.start_time = time.monotonic()

        if self.sample_count == 1:

            depth_shape = (
                data.depth.shape
                if data.depth is not None
                else 'Disabled'
            )

            mask_shape = (
                data.depth_mask.shape
                if data.depth_mask is not None
                else 'Disabled'
            )

            self.get_logger().info(
                '\n===== SYNCHRONIZED SENSOR DATA ====='
                f'\nLiDAR shape: {data.lidar.shape}'
                f'\nRGB shape: {data.rgb.shape}'
                f'\nDepth shape: {depth_shape}'
                f'\nMask shape: {mask_shape}'
                f'\nLiDAR min: {data.lidar.min():.4f}'
                f'\nLiDAR max: {data.lidar.max():.4f}'
                f'\nTimestamp difference: '
                f'{data.timestamp_difference_ms:.2f} ms'
                '\n===================================='
            )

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

    node = None

    try:

        node = SensorSynchronizer()

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if node is not None:

            node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()
