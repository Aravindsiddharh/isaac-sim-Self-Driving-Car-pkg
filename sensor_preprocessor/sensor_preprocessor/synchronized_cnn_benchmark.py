import time
import numpy as np
import torch
import rclpy

from collections import deque

from sensor_preprocessor.sensor_synchronizer import (
    SensorSynchronizer
)

from sensor_preprocessor.camera_feature_extractor import (
    RGBFeatureExtractor
)

from sensor_preprocessor.depth_feature_extractor import (
    DepthFeatureExtractor
)


class SynchronizedCNNBenchmark(SensorSynchronizer):

    def __init__(self):

        # Initialize existing sensor synchronizer
        super().__init__()

        self.declare_parameter('device', 'cuda')

        requested_device = self.get_parameter(
            'device'
        ).value

        if requested_device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError(
                    'CUDA requested but unavailable'
                )

        self.device = torch.device(requested_device)

        # Limit CPU threads for initial benchmarking
        torch.set_num_threads(4)

        # Initialize RGB CNN
        torch.manual_seed(42)

        self.rgb_model = RGBFeatureExtractor(
            feature_dim=128
        ).to(self.device)

        self.rgb_model.eval()

        # Initialize Depth CNN
        torch.manual_seed(42)

        self.depth_model = DepthFeatureExtractor(
            feature_dim=64
        ).to(self.device)

        self.depth_model.eval()

        # Benchmark statistics
        self.processed_count = 0

        self.rgb_latencies = deque(maxlen=100)
        self.depth_latencies = deque(maxlen=100)
        self.total_latencies = deque(maxlen=100)
        self.timestamp_errors = deque(maxlen=100)

        self.arrival_times = deque(maxlen=100)

        # Warm-up inference
        self.warmup()

        self.get_logger().info(
            'Synchronized CNN Benchmark started'
        )

        self.get_logger().info(
            f'Inference device: {self.device}'
        )

        self.get_logger().info(
            'RGB features: 128 | Depth features: 64'
        )

    def synchronize_device(self):

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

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

        self.get_logger().info(
            'Warming up both CNN models...'
        )

        for _ in range(20):

            self.rgb_model.extract_features(rgb)

            self.depth_model.extract_features(
                depth,
                mask
            )

        self.synchronize_device()

        self.get_logger().info(
            'CNN warm-up completed'
        )

    def process_synchronized_data(self, data):

        try:

            callback_start = time.perf_counter()

            # ===============================
            # 1. LiDAR features
            # ===============================

            lidar_features = data.lidar

            # ===============================
            # 2. RGB CNN inference
            # ===============================

            rgb_start = time.perf_counter()

            rgb_features = (
                self.rgb_model.extract_features(
                    data.rgb
                )
            )

            self.synchronize_device()

            rgb_latency = (
                time.perf_counter() - rgb_start
            ) * 1000.0

            # ===============================
            # 3. Depth CNN inference
            # ===============================

            depth_start = time.perf_counter()

            depth_features = (
                self.depth_model.extract_features(
                    data.depth,
                    data.depth_mask
                )
            )

            self.synchronize_device()

            depth_latency = (
                time.perf_counter() - depth_start
            ) * 1000.0

            # ===============================
            # 4. Validate feature dimensions
            # ===============================

            expected_shapes = [
                ('LiDAR', lidar_features, (36,)),
                ('RGB', rgb_features, (128,)),
                ('Depth', depth_features, (64,))
            ]

            for name, features, shape in expected_shapes:

                if features.shape != shape:

                    raise ValueError(
                        f'{name} feature shape invalid: '
                        f'{features.shape}'
                    )

                if not np.all(np.isfinite(features)):

                    raise ValueError(
                        f'{name} contains invalid features'
                    )

            # ===============================
            # 5. Combined processing latency
            # ===============================

            total_latency = (
                time.perf_counter() - callback_start
            ) * 1000.0

            # ===============================
            # 6. Store performance statistics
            # ===============================

            self.processed_count += 1

            self.rgb_latencies.append(rgb_latency)
            self.depth_latencies.append(depth_latency)
            self.total_latencies.append(total_latency)

            self.timestamp_errors.append(
                data.timestamp_difference_ms
            )

            self.arrival_times.append(
                time.monotonic()
            )

            # ===============================
            # 7. First synchronized sample
            # ===============================

            if self.processed_count == 1:

                self.get_logger().info(
                    '\n===== SYNCHRONIZED CNN FEATURES ====='
                    f'\nLiDAR shape: {lidar_features.shape}'
                    f'\nRGB shape: {rgb_features.shape}'
                    f'\nDepth shape: {depth_features.shape}'
                    f'\nLiDAR min: {lidar_features.min():.4f}'
                    f'\nLiDAR max: {lidar_features.max():.4f}'
                    f'\nRGB min: {rgb_features.min():.4f}'
                    f'\nRGB max: {rgb_features.max():.4f}'
                    f'\nDepth min: {depth_features.min():.4f}'
                    f'\nDepth max: {depth_features.max():.4f}'
                    f'\nRGB latency: {rgb_latency:.2f} ms'
                    f'\nDepth latency: {depth_latency:.2f} ms'
                    f'\nTotal latency: {total_latency:.2f} ms'
                    f'\nTimestamp difference: '
                    f'{data.timestamp_difference_ms:.2f} ms'
                    '\n====================================='
                )

            # ===============================
            # 8. Benchmark every 100 samples
            # ===============================

            if self.processed_count % 100 == 0:

                elapsed = (
                    self.arrival_times[-1]
                    - self.arrival_times[0]
                )

                frequency = (
                    (len(self.arrival_times) - 1)
                    / max(elapsed, 0.001)
                )

                self.get_logger().info(
                    '\n===== COMBINED CNN BENCHMARK ====='
                    f'\nDevice: {self.device}'
                    f'\nSamples: {self.processed_count}'
                    f'\nProcessing rate: {frequency:.2f} Hz'
                    f'\nRGB average: '
                    f'{np.mean(self.rgb_latencies):.2f} ms'
                    f'\nDepth average: '
                    f'{np.mean(self.depth_latencies):.2f} ms'
                    f'\nCombined average: '
                    f'{np.mean(self.total_latencies):.2f} ms'
                    f'\nCombined P95: '
                    f'{np.percentile(self.total_latencies, 95):.2f} ms'
                    f'\nCombined maximum: '
                    f'{np.max(self.total_latencies):.2f} ms'
                    f'\nAverage timestamp difference: '
                    f'{np.mean(self.timestamp_errors):.2f} ms'
                    f'\nMaximum timestamp difference: '
                    f'{np.max(self.timestamp_errors):.2f} ms'
                    '\n=================================='
                )

        except (ValueError, RuntimeError) as error:

            self.get_logger().warning(
                f'CNN benchmark failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = SynchronizedCNNBenchmark()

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
