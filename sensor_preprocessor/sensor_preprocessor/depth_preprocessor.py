import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError


def min_pool_2d(image, target_width, target_height):
    """Downsample using minimum-distance pooling."""

    height, width = image.shape

    if not (
        0 < target_width <= width
        and 0 < target_height <= height
    ):
        raise ValueError("Invalid target dimensions")

    row_starts = (
        np.arange(target_height) * height
        // target_height
    )

    col_starts = (
        np.arange(target_width) * width
        // target_width
    )

    # Minimum pooling across rows
    pooled_rows = np.minimum.reduceat(
        image,
        row_starts,
        axis=0
    )

    # Minimum pooling across columns
    pooled = np.minimum.reduceat(
        pooled_rows,
        col_starts,
        axis=1
    )

    return pooled


def preprocess_depth(
    depth,
    target_width=224,
    target_height=126,
    max_depth=10.0
):
    """Clean, downsample and normalize depth data."""

    if depth is None or depth.size == 0:
        raise ValueError("Empty depth image")

    if depth.ndim != 2:
        raise ValueError("Expected single-channel depth image")

    if not np.isfinite(max_depth) or max_depth <= 0:
        raise ValueError("Invalid maximum depth")

    depth = np.asarray(
        depth,
        dtype=np.float32
    )

    # Step 1: Generate validity mask
    valid_mask = (
        np.isfinite(depth) &
        (depth > 0.0)
    )

    # Step 2: Handle invalid measurements
    # Invalid depth is conservatively treated
    # as a potentially occupied region.
    cleaned = np.where(
        valid_mask,
        depth,
        0.0
    ).astype(np.float32)

    # Step 3: Clip distances
    cleaned = np.clip(
        cleaned,
        0.0,
        max_depth
    )

    # Step 4: Minimum-distance pooling
    pooled_depth = min_pool_2d(
        cleaned,
        target_width,
        target_height
    )

    # Step 5: Downsample validity mask
    pooled_mask = min_pool_2d(
        valid_mask.astype(np.uint8),
        target_width,
        target_height
    )

    # Step 6: Normalize
    normalized = pooled_depth / max_depth

    normalized = np.clip(
        normalized,
        0.0,
        1.0
    ).astype(np.float32)

    return normalized, pooled_mask


class DepthPreprocessor(Node):

    def __init__(self):
        super().__init__('depth_preprocessor')

        self.declare_parameter('target_width', 224)
        self.declare_parameter('target_height', 126)
        self.declare_parameter('max_depth', 10.0)

        self.target_width = self.get_parameter(
            'target_width'
        ).value

        self.target_height = self.get_parameter(
            'target_height'
        ).value

        self.max_depth = self.get_parameter(
            'max_depth'
        ).value

        self.bridge = CvBridge()

        # Subscribe to raw depth
        self.depth_subscriber = self.create_subscription(
            Image,
            '/camera/depth',
            self.depth_callback,
            qos_profile_sensor_data
        )

        # Publish normalized depth
        self.depth_publisher = self.create_publisher(
            Image,
            '/preprocessed/depth',
            qos_profile_sensor_data
        )

        # Publish validity mask
        self.mask_publisher = self.create_publisher(
            Image,
            '/preprocessed/depth_mask',
            qos_profile_sensor_data
        )

        self.first_image = True

        self.get_logger().info(
            'Depth Preprocessor started'
        )

        self.get_logger().info(
            f'Target resolution: '
            f'{self.target_width} x {self.target_height}'
        )

        self.get_logger().info(
            f'Maximum depth: {self.max_depth} m'
        )

    def depth_callback(self, msg):

        try:

            raw_depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

            # Convert supported encodings to metres
            if msg.encoding == '32FC1':

                raw_depth = raw_depth.astype(np.float32)

            elif msg.encoding == '16UC1':

                raw_depth = (
                    raw_depth.astype(np.float32) / 1000.0
                )

            else:

                raise ValueError(
                    f'Unsupported encoding: {msg.encoding}'
                )

            processed_depth, valid_mask = preprocess_depth(
                raw_depth,
                self.target_width,
                self.target_height,
                self.max_depth
            )

            # Create normalized depth message
            depth_msg = self.bridge.cv2_to_imgmsg(
                processed_depth,
                encoding='32FC1'
            )

            depth_msg.header = msg.header

            # Create validity mask message
            mask_msg = self.bridge.cv2_to_imgmsg(
                valid_mask * 255,
                encoding='mono8'
            )

            mask_msg.header = msg.header

            # Publish both outputs
            self.depth_publisher.publish(depth_msg)
            self.mask_publisher.publish(mask_msg)

            if self.first_image:

                self.get_logger().info(
                    f'Raw depth shape: {raw_depth.shape}'
                )

                self.get_logger().info(
                    f'Processed shape: {processed_depth.shape}'
                )

                self.get_logger().info(
                    f'Data type: {processed_depth.dtype}'
                )

                self.get_logger().info(
                    f'Minimum normalized depth: '
                    f'{processed_depth.min():.4f}'
                )

                self.get_logger().info(
                    f'Maximum normalized depth: '
                    f'{processed_depth.max():.4f}'
                )

                self.get_logger().info(
                    f'Valid pooled regions: '
                    f'{valid_mask.mean() * 100:.2f}%'
                )

                self.first_image = False

        except (CvBridgeError, ValueError) as error:

            self.get_logger().warning(
                f'Depth preprocessing failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = DepthPreprocessor()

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