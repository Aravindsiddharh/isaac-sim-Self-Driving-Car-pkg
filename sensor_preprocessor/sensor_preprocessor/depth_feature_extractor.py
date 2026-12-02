import numpy as np
import torch
import torch.nn as nn


class DepthFeatureExtractor(nn.Module):
    """Extract compact features from depth and validity mask."""

    def __init__(self, feature_dim=64):

        super().__init__()

        self.feature_dim = feature_dim

        # Convolutional feature extractor
        self.backbone = nn.Sequential(

            # Layer 1
            nn.Conv2d(
                2, 16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            # Layer 2
            nn.Conv2d(
                16, 32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 3
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 4
            nn.Conv2d(
                64, 64,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Preserve coarse spatial information
        self.pool = nn.AdaptiveAvgPool2d((2, 4))

        # Reduce 512 features to 64
        self.projection = nn.Sequential(
            nn.Linear(64 * 2 * 4, feature_dim),
            nn.ReLU()
        )

    def forward(self, image):

        features = self.backbone(image)

        features = self.pool(features)

        features = torch.flatten(features, 1)

        features = self.projection(features)

        return features

    @torch.inference_mode()
    def extract_features(self, depth, mask):

        # Convert inputs to Float32
        depth = np.asarray(
            depth,
            dtype=np.float32
        )

        mask = np.asarray(
            mask,
            dtype=np.float32
        )

        # Validate shapes
        if depth.shape != (126, 224):

            raise ValueError(
                f'Invalid depth shape: {depth.shape}'
            )

        if mask.shape != (126, 224):

            raise ValueError(
                f'Invalid mask shape: {mask.shape}'
            )

        # Validate finite values
        if not np.all(np.isfinite(depth)):

            raise ValueError(
                'Depth contains invalid values'
            )

        if not np.all(np.isfinite(mask)):

            raise ValueError(
                'Mask contains invalid values'
            )

        # Validate normalized depth
        if not np.all(
            (depth >= 0.0) & (depth <= 1.0)
        ):

            raise ValueError(
                'Depth must be normalized to [0, 1]'
            )

        # Validate binary mask
        if not np.all(
            (mask == 0.0) | (mask == 1.0)
        ):

            raise ValueError(
                'Mask must contain only 0 or 1'
            )

        # Ensure consistency between depth and mask
        if not np.all(depth[mask == 0.0] == 0.0):

            raise ValueError(
                'Invalid depth-mask pair'
            )

        # Stack depth and mask channels
        combined = np.stack(
            [depth, mask],
            axis=0
        )

        # Determine model device
        device = next(self.parameters()).device

        # Convert to tensor
        tensor = torch.from_numpy(
            np.ascontiguousarray(combined)
        )

        tensor = tensor.unsqueeze(0)
        tensor = tensor.to(device)

        # CNN inference
        features = self.forward(tensor)

        # Convert back to NumPy
        features = (
            features.squeeze(0)
            .cpu()
            .numpy()
        )

        return features
