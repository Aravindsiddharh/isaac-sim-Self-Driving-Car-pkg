import numpy as np
import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError


def preprocess_rgb(image, target_width=224, target_height=126):
    """Resize and normalize an RGB image."""

    # Step 1: Validate input image
    if image is None or image.size == 0:
        raise ValueError("Empty RGB image")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel RGB image")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")

    if target_width <= 0 or target_height <= 0:
        raise ValueError("Invalid target dimensions")

    # Step 2: Resize image
    resized = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA
    )

    # Step 3: Convert to Float32
    normalized = resized.astype(np.float32)

    # Step 4: Normalize into [0, 1]
    normalized /= 255.0

    # Step 5: Ensure valid pixel range
    normalized = np.clip(normalized, 0.0, 1.0)

    return normalized


class RGBPreprocessor(Node):

    def __init__(self):
        super().__init__('rgb_preprocessor')

        # Configurable parameters
        self.declare_parameter('target_width', 224)
        self.declare_parameter('target_height', 126)

        self.target_width = self.get_parameter(
            'target_width'
        ).value

        self.target_height = self.get_parameter(
            'target_height'
        ).value

        # Initialize CV Bridge
        self.bridge = CvBridge()

        # Subscribe to raw RGB images
        self.image_subscriber = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        # Publish normalized RGB images
        self.image_publisher = self.create_publisher(
            Image,
            '/preprocessed/rgb',
            qos_profile_sensor_data
        )

        self.first_image = True

        self.get_logger().info(
            'RGB Preprocessor started'
        )

        self.get_logger().info(
            f'Target resolution: '
            f'{self.target_width} x {self.target_height}'
        )

    def image_callback(self, msg):

        try:

            # Convert ROS image to RGB NumPy array
            raw_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='rgb8'
            )

            # Preprocess image
            processed_image = preprocess_rgb(
                raw_image,
                self.target_width,
                self.target_height
            )

            # Convert processed array to ROS image
            output_msg = self.bridge.cv2_to_imgmsg(
                processed_image,
                encoding='32FC3'
            )

            # Preserve original timestamp and frame ID
            output_msg.header = msg.header

            # Publish preprocessed image
            self.image_publisher.publish(output_msg)

            # Print diagnostics for first image
            if self.first_image:

                self.get_logger().info(
                    f'Raw image shape: {raw_image.shape}'
                )

                self.get_logger().info(
                    f'Processed image shape: '
                    f'{processed_image.shape}'
                )

                self.get_logger().info(
                    f'Data type: {processed_image.dtype}'
                )

                self.get_logger().info(
                    f'Minimum pixel value: '
                    f'{processed_image.min():.4f}'
                )

                self.get_logger().info(
                    f'Maximum pixel value: '
                    f'{processed_image.max():.4f}'
                )

                self.first_image = False

        except (CvBridgeError, ValueError, cv2.error) as error:

            self.get_logger().warning(
                f'RGB preprocessing failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = RGBPreprocessor()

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