import torch
import torch.nn as nn
from .spatial_block import SpatialBlock
from .temporal_block import TemporalBlock

class DeepAudioAdvanced(nn.Module):
    """Advanced hybrid CNN-Transformer model for audio classification"""
    def __init__(self, num_classes=10, embed_dim=64, num_heads=4, transformer_layers=2, dropout=0.1):
        super().__init__()
        
        # 1. Spatial feature extraction (CNN)
        self.spatial_block = SpatialBlock(in_channels=1, num_filters=[32, 64, 128, 256])
        
        # 2. Temporal sequence modeling (Transformer)
        # Note: The input_dim (1024 here) depends on your exact mel-spectrogram size 
        # and how the CNN pooling layers reduce it. Adjust if you change n_mels!
        self.temporal_block = TemporalBlock(
            input_dim=1024, # Expected CNN feature map flattening size
            embed_dim=embed_dim, 
            num_heads=num_heads, 
            num_layers=transformer_layers,
            dropout=dropout
        )
        
        # 3. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Input: (batch, 1, mel_bins, time_frames)
        batch_size = x.size(0)
        
        # Extract Spatial Features
        # Output shape: (batch, channels=256, freq_bins, time_frames)
        spatial_features = self.spatial_block(x)
        
        # Reshape for Temporal Block: Move time dimension to sequence length
        # (batch, time_frames, channels * freq_bins)
        b, c, f, t = spatial_features.size()
        temporal_input = spatial_features.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        
        # Process Temporally
        temporal_features = self.temporal_block(temporal_input)
        
        # Global Average Pooling (collapse time dimension)
        pooled = temporal_features.mean(dim=1) 
        
        # Final Classification
        logits = self.classifier(pooled)
        return logits

# Run this file directly to test the architecture's dimensions
if __name__ == "__main__":
    print("Testing DeepAudioAdvanced Architecture...")
    model = DeepAudioAdvanced(num_classes=10)
    
    # Simulate a log-mel spectrogram tensor
    # Batch=2, Channels=1, Mel-bins=64, Time-frames=173
    dummy_input = torch.randn(2, 1, 64, 173) 
    
    try:
        output = model(dummy_input)
        print(f"Success! Model output shape: {output.shape} (Expected: [2, 10])")
    except Exception as e:
        print(f"Architecture Error: {e}")