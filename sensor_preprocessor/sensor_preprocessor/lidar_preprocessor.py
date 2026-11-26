import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan


def preprocess_lidar(
    ranges,
    range_min,
    range_max,
    num_sectors=36,
    effective_max_range=10.0
):
    """Convert raw LiDAR readings into normalized sectors."""

    if not np.isfinite(range_min) or range_min < 0:
        raise ValueError("Invalid minimum range")

    if not np.isfinite(range_max) or range_max <= range_min:
        raise ValueError("Invalid maximum range")

    if num_sectors <= 0:
        raise ValueError("Number of sectors must be positive")

    # Step 1: Convert raw ranges into NumPy array
    ranges = np.asarray(ranges, dtype=np.float32)

    if ranges.size < num_sectors:
        raise ValueError("Insufficient LiDAR readings")

    # Step 2: Determine effective maximum range
    max_range = min(range_max, effective_max_range)

    if not np.isfinite(max_range) or max_range <= range_min:
        raise ValueError("Invalid effective maximum range")

    # Step 3: Replace invalid readings
    cleaned = np.nan_to_num(
        ranges,
        nan=range_min,
        posinf=max_range,
        neginf=range_min
    )

    # Step 4: Clamp distances
    cleaned = np.clip(
        cleaned,
        range_min,
        max_range
    )

    # Step 5: Divide into sectors
    sectors = np.array_split(
        cleaned,
        num_sectors
    )

    # Step 6: Minimum-distance pooling
    sector_distances = np.array(
        [np.min(sector) for sector in sectors],
        dtype=np.float32
    )

    # Step 7: Normalize distances
    features = (
        (sector_distances - range_min)
        / (max_range - range_min)
    )

    # Step 8: Ensure output stays within [0, 1]
    features = np.clip(
        features,
        0.0,
        1.0
    ).astype(np.float32)

    return features


class LidarPreprocessor(Node):

    def __init__(self):
        super().__init__('lidar_preprocessor')

        # Configurable ROS parameters
        self.declare_parameter('num_sectors', 36)
        self.declare_parameter('effective_max_range', 10.0)

        self.num_sectors = self.get_parameter(
            'num_sectors'
        ).value

        self.effective_max_range = self.get_parameter(
            'effective_max_range'
        ).value

        # Subscriber
        self.scan_subscriber = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile_sensor_data
        )

        # Publisher
        self.feature_publisher = self.create_publisher(
            LaserScan,
            '/preprocessed/lidar',
            10
        )

        self.first_scan = True

        self.get_logger().info(
            'LiDAR Preprocessor started'
        )

        self.get_logger().info(
            f'Number of sectors: {self.num_sectors}'
        )

        self.get_logger().info(
            f'Effective maximum range: '
            f'{self.effective_max_range} m'
        )

    def scan_callback(self, msg):

        try:
            features = preprocess_lidar(
                ranges=msg.ranges,
                range_min=msg.range_min,
                range_max=msg.range_max,
                num_sectors=self.num_sectors,
                effective_max_range=self.effective_max_range
            )

        except ValueError as error:
            self.get_logger().warning(str(error))
            return

        # Publish sector distances in metres using LaserScan.
        # Preserve header timestamps for future synchronization.
        max_range = min(
            msg.range_max,
            self.effective_max_range
        )

        distances = (
            features * (max_range - msg.range_min)
            + msg.range_min
        )

        output = LaserScan()
        output.header = msg.header

        rays_per_sector = len(msg.ranges) / self.num_sectors

        output.angle_increment = float(
            msg.angle_increment * rays_per_sector
        )

        output.angle_min = float(
            msg.angle_min
            + (rays_per_sector - 1.0)
            * msg.angle_increment / 2.0
        )

        output.angle_max = float(
            output.angle_min
            + (self.num_sectors - 1)
            * output.angle_increment
        )

        output.range_min = msg.range_min
        output.range_max = float(max_range)
        output.scan_time = msg.scan_time
        output.time_increment = 0.0

        output.ranges = distances.tolist()

        self.feature_publisher.publish(output)

        # Print diagnostics for first valid scan
        if self.first_scan:

            self.get_logger().info(
                f'Raw rays: {len(msg.ranges)}'
            )

            self.get_logger().info(
                f'Output feature count: {len(features)}'
            )

            self.get_logger().info(
                f'Minimum normalized value: '
                f'{features.min():.4f}'
            )

            self.get_logger().info(
                f'Maximum normalized value: '
                f'{features.max():.4f}'
            )

            self.get_logger().info(
                f'Normalized features:\n'
                f'{np.round(features, 4)}'
            )

            self.first_scan = False


def main(args=None):

    rclpy.init(args=args)

    node = LidarPreprocessor()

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