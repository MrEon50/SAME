import torch
import torch.nn as nn
from common_types import InputSignal

class SignatureExtractor(nn.Module):
    """
    Extracts an abstract 'fingerprint' (signature) from any input signal.
    Ensures fixed output dimension regardless of input size using Adaptive Pooling.
    """
    def __init__(self, input_dim: int = 512, signature_dim: int = 256):
        super().__init__()
        self.signature_dim = signature_dim
        
        # Universal adapter to handle variable input sizes
        # We target an intermediate dimension 'input_dim' before the final MLP
        self.adapter_pool = nn.AdaptiveAvgPool1d(input_dim)
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Dropout(0.1),
            nn.Linear(512, signature_dim),
            nn.Tanh() # Normalize to [-1, 1] range for stability
        )
        
    def forward(self, signal: InputSignal) -> torch.Tensor:
        """
        Processes InputSignal and returns a fixed-size signature vector.
        """
        data = signal.data
        
        # 1. Normalize shape to (1, C) or (1, L) for pooling
        if data.dim() == 0:
            x = data.view(1, 1)
        elif data.dim() == 1:
            x = data.view(1, -1) # (1, Length)
        else:
            # Flatten all but the last dimension? Or flattened completely?
            # For simplicity in this universal encoder, we flatten to (1, TotalFeatures)
            x = data.view(1, -1)
            
        # 2. Adaptive Pool to fixed size (this key for variable input handling)
        # AdaptiveAvgPool1d expects (Batch, Channels, Length) or (Batch, Channels)?
        # Actually it works on last dim.
        # Input x is (1, Features). We want to pool 'Features' down to 'input_dim'.
        # AdaptiveAvgPool1d takes (N, C, L) -> output (N, C, L_out).
        # We treat Features as 'L'. C=1.
        x = x.unsqueeze(1) # (1, 1, Features)
        x = self.adapter_pool(x) # (1, 1, input_dim)
        x = x.squeeze(1) # (1, input_dim)
        
        # 3. MLP Encoding
        signature = self.encoder(x)
        
        return signature.squeeze(0) # Return (signature_dim,)
