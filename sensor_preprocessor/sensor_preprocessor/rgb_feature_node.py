import time
import numpy as np
import torch
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge, CvBridgeError

from sensor_preprocessor.camera_feature_extractor import (
    RGBFeatureExtractor
)


class RGBFeatureNode(Node):

    def __init__(self):

        super().__init__('rgb_feature_node')

        # Configurable parameters
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('feature_dim', 128)

        requested_device = self.get_parameter(
            'device'
        ).value

        self.feature_dim = self.get_parameter(
            'feature_dim'
        ).value

        if requested_device == 'cuda':

            if not torch.cuda.is_available():
                raise RuntimeError(
                    'CUDA requested but unavailable'
                )

        self.device = torch.device(requested_device)

        self.bridge = CvBridge()

        # Initialize CNN
        torch.manual_seed(42)

        self.model = RGBFeatureExtractor(
            feature_dim=self.feature_dim
        ).to(self.device)

        self.model.eval()

        # Warm up CNN before live processing
        dummy_image = np.zeros(
            (126, 224, 3),
            dtype=np.float32
        )

        for _ in range(10):
            self.model.extract_features(dummy_image)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        # Performance statistics
        self.frame_count = 0
        self.start_time = None
        self.latencies = []

        # Subscribe to preprocessed RGB images
        self.rgb_subscriber = self.create_subscription(
            Image,
            '/preprocessed/rgb',
            self.rgb_callback,
            qos_profile_sensor_data
        )

        # Publish extracted RGB features
        self.feature_publisher = self.create_publisher(
            Float32MultiArray,
            '/features/rgb',
            10
        )

        self.get_logger().info(
            'RGB Feature Node started'
        )

        self.get_logger().info(
            f'Inference device: {self.device}'
        )

        self.get_logger().info(
            f'Feature dimension: {self.feature_dim}'
        )

    def rgb_callback(self, msg):

        try:

            if msg.encoding != '32FC3':
                raise ValueError(
                    f'Unexpected encoding: {msg.encoding}'
                )

            # Decode normalized RGB image
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

            # Measure CNN extraction latency
            start = time.perf_counter()

            features = self.model.extract_features(
                image
            )

            if self.device.type == 'cuda':
                torch.cuda.synchronize()

            latency_ms = (
                time.perf_counter() - start
            ) * 1000.0

            # Validate extracted features
            if features.shape != (self.feature_dim,):
                raise ValueError(
                    f'Invalid feature shape: {features.shape}'
                )

            if not np.all(np.isfinite(features)):
                raise ValueError(
                    'CNN produced invalid features'
                )

            # Publish features
            output = Float32MultiArray()
            output.data = features.tolist()

            self.feature_publisher.publish(output)

            # Update statistics
            self.frame_count += 1
            self.latencies.append(latency_ms)

            if self.start_time is None:
                self.start_time = time.monotonic()

            # First frame diagnostics
            if self.frame_count == 1:

                self.get_logger().info(
                    '\n===== LIVE RGB FEATURES ====='
                    f'\nInput shape: {image.shape}'
                    f'\nFeature shape: {features.shape}'
                    f'\nData type: {features.dtype}'
                    f'\nMinimum: {features.min():.4f}'
                    f'\nMaximum: {features.max():.4f}'
                    f'\nMean: {features.mean():.4f}'
                    f'\nInference latency: {latency_ms:.2f} ms'
                    f'\nFirst 10 features: {features[:10]}'
                    '\n============================='
                )

            # Performance diagnostics
            if self.frame_count % 100 == 0:

                elapsed = (
                    time.monotonic() - self.start_time
                )

                frequency = (
                    (self.frame_count - 1)
                    / max(elapsed, 0.001)
                )

                self.get_logger().info(
                    f'Frames: {self.frame_count} | '
                    f'Rate: {frequency:.2f} Hz | '
                    f'Average latency: '
                    f'{np.mean(self.latencies):.2f} ms | '
                    f'P95 latency: '
                    f'{np.percentile(self.latencies, 95):.2f} ms | '
                    f'Max latency: '
                    f'{np.max(self.latencies):.2f} ms'
                )

                self.latencies.clear()

        except (
            CvBridgeError,
            ValueError,
            RuntimeError
        ) as error:

            self.get_logger().warning(
                f'Feature extraction failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = RGBFeatureNode()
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
