import time
import numpy as np
import torch
import rclpy

from collections import deque
from rclpy.qos import qos_profile_sensor_data

from sensor_fusion_interfaces.msg import FusedFeatures

from sensor_preprocessor.sensor_synchronizer import (
    SensorSynchronizer
)

from sensor_preprocessor.camera_feature_extractor import (
    RGBFeatureExtractor
)

from sensor_preprocessor.depth_feature_extractor import (
    DepthFeatureExtractor
)

from sensor_preprocessor.sensor_fusion import (
    SensorFusion
)


class SensorFusionNode(SensorSynchronizer):

    def __init__(self):

        super().__init__()

        # =====================================
        # 1. ROS 2 parameters
        # =====================================

        self.declare_parameter('device', 'cpu')
        # self.declare_parameter('use_depth', True)
        self.declare_parameter('cpu_threads', 4)

        self.device = torch.device(
            self.get_parameter('device').value
        )

        # self.use_depth = self.get_parameter(
        #     'use_depth'
        # ).value

        cpu_threads = self.get_parameter(
            'cpu_threads'
        ).value

        if self.device.type == 'cuda':

            if not torch.cuda.is_available():

                raise RuntimeError(
                    'CUDA requested but unavailable'
                )

        torch.set_num_threads(cpu_threads)

        # =====================================
        # 2. Initialize RGB CNN
        # =====================================

        torch.manual_seed(42)

        self.rgb_model = RGBFeatureExtractor(
            feature_dim=128
        ).to(self.device)

        self.rgb_model.eval()

        # =====================================
        # 3. Initialize Depth CNN
        # =====================================

        self.depth_model = None

        if self.use_depth:

            torch.manual_seed(42)

            self.depth_model = DepthFeatureExtractor(
                feature_dim=64
            ).to(self.device)

            self.depth_model.eval()

        # =====================================
        # 4. Initialize sensor fusion
        # =====================================

        self.fusion = SensorFusion(
            use_depth=self.use_depth
        )

        # =====================================
        # 5. Create ROS 2 publisher
        # =====================================

        self.fused_publisher = self.create_publisher(
            FusedFeatures,
            '/features/fused',
            qos_profile_sensor_data
        )

        # =====================================
        # 6. Performance statistics
        # =====================================

        self.fused_count = 0

        self.latencies = deque(maxlen=100)

        self.arrival_times = deque(maxlen=100)

        self.timestamp_errors = deque(maxlen=100)

        self.latest_fused = None

        self.model_id = (
            'prototype_seed42_untrained_v1'
        )

        # =====================================
        # 7. Warm-up
        # =====================================

        self.warmup()

        self.get_logger().info(
            'Sensor Fusion Node started'
        )

        self.get_logger().info(
            f'Inference device: {self.device}'
        )

        self.get_logger().info(
            f'CPU threads: {cpu_threads}'
        )

        self.get_logger().info(
            f'Depth enabled: {self.use_depth}'
        )

        self.get_logger().info(
            f'Fused feature dimension: '
            f'{self.fusion.feature_dim}'
        )

    def on_perception_reset(self):

        # Clear cached fused observation
        self.latest_fused = None

        # Reset performance counters
        self.fused_count = 0

        self.latencies.clear()

        self.arrival_times.clear()

        self.timestamp_errors.clear()

        self.get_logger().info(
            'Fusion state and statistics cleared'
        )
        
    def warmup(self):

        rgb = np.zeros(
            (126, 224, 3),
            dtype=np.float32
        )

        depth = np.full(
            (126, 224),
            0.5,
            dtype=np.float32
        )

        mask = np.ones(
            (126, 224),
            dtype=np.float32
        )

        for _ in range(20):

            self.rgb_model.extract_features(rgb)

            if self.use_depth:

                self.depth_model.extract_features(
                    depth,
                    mask
                )

        if self.device.type == 'cuda':

            torch.cuda.synchronize(self.device)

        self.get_logger().info(
            'CNN warm-up completed'
        )

    def process_synchronized_data(self, data):

        try:

            start = time.perf_counter()

            # =================================
            # 1. LiDAR features
            # =================================

            lidar_features = data.lidar

            # =================================
            # 2. RGB CNN features
            # =================================

            rgb_features = (
                self.rgb_model.extract_features(
                    data.rgb
                )
            )

            # =================================
            # 3. Depth CNN features
            # =================================

            depth_features = None

            if self.use_depth:

                depth_features = (
                    self.depth_model.extract_features(
                        data.depth,
                        data.depth_mask
                    )
                )

            # =================================
            # 4. Feature-level fusion
            # =================================

            fused = self.fusion.fuse(
                lidar_features,
                rgb_features,
                depth_features
            )

            if self.device.type == 'cuda':

                torch.cuda.synchronize(
                    self.device
                )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000.0

            # =================================
            # 5. Create custom ROS message
            # =================================

            msg = FusedFeatures()

            msg.lidar_timestamp = int(
                data.lidar_timestamp
            )

            msg.rgb_timestamp = int(
                data.rgb_timestamp
            )

            msg.depth_timestamp = int(
                data.depth_timestamp
            )

            msg.timestamp_difference_ms = float(
                data.timestamp_difference_ms
            )

            msg.use_depth = self.use_depth

            msg.feature_dim = int(fused.size)

            msg.lidar_dim = 36

            msg.rgb_dim = 128

            msg.depth_dim = (
                64 if self.use_depth else 0
            )

            msg.feature_schema = (
                'lidar36_rgb128_depth64_v1'
                if self.use_depth
                else 'lidar36_rgb128_v1'
            )

            msg.model_id = self.model_id

            msg.processing_latency_ms = float(
                latency_ms
            )

            msg.features = fused.tolist()

            # =================================
            # 6. Publish fused features
            # =================================

            self.fused_publisher.publish(msg)

            self.latest_fused = fused

            # =================================
            # 7. Update statistics
            # =================================

            self.fused_count += 1

            self.latencies.append(latency_ms)

            self.arrival_times.append(
                time.monotonic()
            )

            self.timestamp_errors.append(
                data.timestamp_difference_ms
            )

            # =================================
            # 8. First fused sample
            # =================================

            if self.fused_count == 1:

                self.get_logger().info(
                    '\n===== LIVE SENSOR FUSION ====='
                    f'\nDevice: {self.device}'
                    f'\nLiDAR shape: {lidar_features.shape}'
                    f'\nRGB shape: {rgb_features.shape}'
                    f'\nDepth enabled: {self.use_depth}'
                    f'\nFused shape: {fused.shape}'
                    f'\nData type: {fused.dtype}'
                    f'\nMinimum: {fused.min():.4f}'
                    f'\nMaximum: {fused.max():.4f}'
                    f'\nMean: {fused.mean():.4f}'
                    f'\nFinite values: '
                    f'{np.all(np.isfinite(fused))}'
                    f'\nProcessing latency: '
                    f'{latency_ms:.2f} ms'
                    f'\nTimestamp difference: '
                    f'{data.timestamp_difference_ms:.2f} ms'
                    '\n=============================='
                )

            # =================================
            # 9. Performance diagnostics
            # =================================

            if self.fused_count % 100 == 0:

                elapsed = (
                    self.arrival_times[-1]
                    - self.arrival_times[0]
                )

                frequency = (
                    (len(self.arrival_times) - 1)
                    / max(elapsed, 0.001)
                )

                self.get_logger().info(
                    '\n===== SENSOR FUSION PERFORMANCE ====='
                    f'\nSamples: {self.fused_count}'
                    f'\nFeature dimension: {fused.size}'
                    f'\nPublishing rate: {frequency:.2f} Hz'
                    f'\nAverage latency: '
                    f'{np.mean(self.latencies):.2f} ms'
                    f'\nP95 latency: '
                    f'{np.percentile(self.latencies, 95):.2f} ms'
                    f'\nMaximum latency: '
                    f'{np.max(self.latencies):.2f} ms'
                    f'\nAverage timestamp difference: '
                    f'{np.mean(self.timestamp_errors):.2f} ms'
                    f'\nMaximum timestamp difference: '
                    f'{np.max(self.timestamp_errors):.2f} ms'
                    '\n====================================='
                )

        except (ValueError, RuntimeError) as error:

            self.get_logger().warning(
                f'Sensor fusion failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = SensorFusionNode()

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
