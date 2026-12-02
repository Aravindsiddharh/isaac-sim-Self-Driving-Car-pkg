import numpy as np


class SensorFusion:
    """Feature-level fusion of LiDAR, RGB and depth."""

    def __init__(self, use_depth=True):

        self.use_depth = use_depth

        self.lidar_dim = 36
        self.rgb_dim = 128
        self.depth_dim = 64

        self.feature_dim = (
            self.lidar_dim + self.rgb_dim
        )

        if self.use_depth:
            self.feature_dim += self.depth_dim

    @staticmethod
    def validate_features(features, expected_dim, name):

        # Convert to Float32
        features = np.asarray(
            features,
            dtype=np.float32
        )

        # Validate feature dimensions
        if features.shape != (expected_dim,):

            raise ValueError(
                f'{name} feature shape must be '
                f'({expected_dim},), '
                f'but received {features.shape}'
            )

        # Validate numerical values
        if not np.all(np.isfinite(features)):

            raise ValueError(
                f'{name} contains invalid values'
            )

        return features

    def fuse(self, lidar, rgb, depth=None):

        # Validate LiDAR features
        lidar = self.validate_features(
            lidar,
            self.lidar_dim,
            'LiDAR'
        )

        # Verify normalized LiDAR values
        if not np.all(
            (lidar >= 0.0) & (lidar <= 1.0)
        ):

            raise ValueError(
                'LiDAR features must be in [0, 1]'
            )

        # Validate RGB features
        rgb = self.validate_features(
            rgb,
            self.rgb_dim,
            'RGB'
        )

        feature_list = [
            lidar,
            rgb
        ]

        # Optional depth fusion
        if self.use_depth:

            if depth is None:

                raise ValueError(
                    'Depth features are required'
                )

            depth = self.validate_features(
                depth,
                self.depth_dim,
                'Depth'
            )

            feature_list.append(depth)

        # Feature-level concatenation
        fused_features = np.concatenate(
            feature_list,
            axis=0
        ).astype(np.float32)

        # Validate final fused vector
        if fused_features.shape != (self.feature_dim,):

            raise ValueError(
                f'Invalid fused feature shape: '
                f'{fused_features.shape}'
            )

        if not np.all(np.isfinite(fused_features)):

            raise ValueError(
                'Fused features contain invalid values'
            )

        return fused_features

    def split(self, fused_features):

        # Validate fused vector
        fused_features = self.validate_features(
            fused_features,
            self.feature_dim,
            'Fused'
        )

        # Recover LiDAR features
        lidar = fused_features[0:36]

        # Recover RGB features
        rgb = fused_features[36:164]

        result = {
            'lidar': lidar,
            'rgb': rgb
        }

        # Recover depth features when enabled
        if self.use_depth:

            result['depth'] = fused_features[164:228]

        return result
