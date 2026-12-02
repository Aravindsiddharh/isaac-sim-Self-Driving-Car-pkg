import numpy as np
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


class RGBFeatureExtractor(nn.Module):
    """Extract compact RGB features using MobileNetV3-Small."""

    def __init__(self, feature_dim=128):

        super().__init__()

        self.feature_dim = feature_dim

        # Load pretrained ImageNet weights
        weights = MobileNet_V3_Small_Weights.DEFAULT

        model = mobilenet_v3_small(
            weights=weights
        )

        # Retain convolutional feature extraction layers
        self.backbone = model.features

        # Freeze pretrained backbone parameters
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Reduce 576 features to 128
        self.projection = nn.Sequential(
            nn.Linear(576, feature_dim),
            nn.ReLU()
        )

        # ImageNet normalization parameters
        self.register_buffer(
            'mean',
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            'std',
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32
            ).view(1, 3, 1, 1)
        )

        self.backbone.eval()

    def train(self, mode=True):

        super().train(mode)

        # Keep frozen backbone in evaluation mode
        self.backbone.eval()

        return self

    def extract_backbone(self, image):

        # Input shape: (batch, 3, height, width)

        # Apply ImageNet normalization
        image = (image - self.mean) / self.std

        # Extract pretrained convolutional features
        features = self.backbone(image)

        # Global average pooling
        features = self.pool(features)

        # Flatten to (batch, 576)
        features = torch.flatten(features, 1)

        return features

    def forward(self, image):

        features = self.extract_backbone(image)

        # Project to desired feature dimension
        features = self.projection(features)

        return features

    @torch.inference_mode()
    def extract_features(self, image):

        image = np.asarray(image, dtype=np.float32)

        # Validate input shape
        if image.shape != (126, 224, 3):
            raise ValueError(
                f'Invalid RGB image shape: {image.shape}'
            )

        # Validate numeric values
        if not np.all(np.isfinite(image)):
            raise ValueError(
                'RGB image contains invalid values'
            )

        if not np.all((image >= 0.0) & (image <= 1.0)):
            raise ValueError(
                'RGB image must be normalized to [0, 1]'
            )

        # Determine model device
        device = next(self.parameters()).device

        # Convert HWC to BCHW tensor
        tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        )

        tensor = tensor.permute(2, 0, 1)
        tensor = tensor.unsqueeze(0)
        tensor = tensor.to(device)

        # CNN inference
        features = self.forward(tensor)

        # Convert output into NumPy array
        features = (
            features.squeeze(0)
            .cpu()
            .numpy()
        )

        return features
