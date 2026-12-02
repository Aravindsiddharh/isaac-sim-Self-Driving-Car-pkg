import time
import numpy as np
import torch
import rclpy
import message_filters

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge, CvBridgeError

from sensor_preprocessor.depth_feature_extractor import (
    DepthFeatureExtractor
)


class DepthFeatureNode(Node):

    def __init__(self):

        super().__init__('depth_feature_node')

        # Configurable parameters
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('feature_dim', 64)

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

        self.model = DepthFeatureExtractor(
            feature_dim=self.feature_dim
        ).to(self.device)

        self.model.eval()

        # Warm-up inference
        dummy_depth = np.full(
            (126, 224),
            0.5,
            dtype=np.float32
        )

        dummy_mask = np.ones(
            (126, 224),
            dtype=np.float32
        )

        for _ in range(10):

            self.model.extract_features(
                dummy_depth,
                dummy_mask
            )

        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        # Performance statistics
        self.frame_count = 0
        self.start_time = None
        self.latencies = []

        # Subscribe to normalized depth
        self.depth_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/depth',
            qos_profile=qos_profile_sensor_data
        )

        # Subscribe to validity mask
        self.mask_sub = message_filters.Subscriber(
            self,
            Image,
            '/preprocessed/depth_mask',
            qos_profile=qos_profile_sensor_data
        )

        # Exact timestamp synchronization
        self.sync = message_filters.TimeSynchronizer(
            [
                self.depth_sub,
                self.mask_sub
            ],
            queue_size=10
        )

        self.sync.registerCallback(
            self.depth_callback
        )

        # Publish depth features
        self.feature_publisher = self.create_publisher(
            Float32MultiArray,
            '/features/depth',
            10
        )

        self.get_logger().info(
            'Depth Feature Node started'
        )

        self.get_logger().info(
            f'Inference device: {self.device}'
        )

        self.get_logger().info(
            f'Feature dimension: {self.feature_dim}'
        )

    def depth_callback(self, depth_msg, mask_msg):

        try:

            # Verify expected encodings
            if depth_msg.encoding != '32FC1':

                raise ValueError(
                    'Unexpected depth encoding'
                )

            if mask_msg.encoding != 'mono8':

                raise ValueError(
                    'Unexpected mask encoding'
                )

            # Decode normalized depth
            depth = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding='passthrough'
            ).astype(np.float32)

            # Decode and normalize validity mask
            mask = self.bridge.imgmsg_to_cv2(
                mask_msg,
                desired_encoding='mono8'
            ).astype(np.float32) / 255.0

            # Measure feature extraction latency
            start = time.perf_counter()

            features = self.model.extract_features(
                depth,
                mask
            )

            if self.device.type == 'cuda':
                torch.cuda.synchronize()

            latency_ms = (
                time.perf_counter() - start
            ) * 1000.0

            # Validate feature vector
            if features.shape != (self.feature_dim,):

                raise ValueError(
                    f'Invalid feature shape: {features.shape}'
                )

            if not np.all(np.isfinite(features)):

                raise ValueError(
                    'Depth CNN produced invalid features'
                )

            # Publish features
            output = Float32MultiArray()
            output.data = features.tolist()

            self.feature_publisher.publish(output)

            # Update performance statistics
            self.frame_count += 1
            self.latencies.append(latency_ms)

            if self.start_time is None:
                self.start_time = time.monotonic()

            # First frame diagnostics
            if self.frame_count == 1:

                self.get_logger().info(
                    '\n===== LIVE DEPTH FEATURES ====='
                    f'\nDepth shape: {depth.shape}'
                    f'\nMask shape: {mask.shape}'
                    f'\nFeature shape: {features.shape}'
                    f'\nData type: {features.dtype}'
                    f'\nMinimum: {features.min():.4f}'
                    f'\nMaximum: {features.max():.4f}'
                    f'\nMean: {features.mean():.4f}'
                    f'\nValid depth: {mask.mean() * 100:.2f}%'
                    f'\nInference latency: {latency_ms:.2f} ms'
                    f'\nFirst 10 features: {features[:10]}'
                    '\n==============================='
                )

            # Performance statistics every 100 frames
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
                f'Depth feature extraction failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = DepthFeatureNode()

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
