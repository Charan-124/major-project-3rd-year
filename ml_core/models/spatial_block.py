import torch
import torch.nn as nn

class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Ensure minimum of 1 channel for reduction
        reduced_channels = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced_channels)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(reduced_channels, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch, channels, _, _ = x.size()
        # Global average pooling
        y = x.view(batch, channels, -1).mean(dim=2)
        # FC layers with gating
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y).view(batch, channels, 1, 1)
        # Reshape and multiply to apply attention weights
        return x * y

class SpatialBlock(nn.Module):
    """CNN encoder with SE attention and residual connections"""
    def __init__(self, in_channels=1, num_filters=[32, 64, 128, 256]):
        super().__init__()
        self.layers = nn.ModuleList()
        current_channels = in_channels

        for out_channels in num_filters:
            # Conv block
            conv_layer = nn.Sequential(
                nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )
            # SE module
            se_layer = SqueezeExcitation(out_channels)
            # Pooling (Downsample frequency primarily)
            pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
            
            self.layers.append(nn.ModuleDict({
                'conv': conv_layer,
                'se': se_layer,
                'pool': pool_layer
            }))
            current_channels = out_channels

    def forward(self, x):
        # Input: (batch, 1, mel_bins, time_frames)
        for layer in self.layers:
            x = layer['conv'](x)
            x = layer['se'](x)
            x = layer['pool'](x)
        return x