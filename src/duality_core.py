import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

class DualityAxis(nn.Module):
    """
    Represents a single axis of duality (e.g., Simple <-> Complex).
    Maintains two learnable 'pole' vectors (A and B) that define the extremes.
    """
    def __init__(self, embedding_dim: int):
        super().__init__()
        # Pole A (e.g., Simple)
        self.pole_a = nn.Parameter(torch.randn(embedding_dim))
        # Pole B (e.g., Complex)
        self.pole_b = nn.Parameter(torch.randn(embedding_dim))
        
    def measure(self, signature: torch.Tensor) -> float:
        """
        Determines the position on the axis [0, 1] for a given signature.
        0.0 means close to Pole A, 1.0 means close to Pole B.
        """
        # Calculate projection/similarity
        # Using dot product for now, followed by sigmoid to map to [0,1]
        
        # Normalize signature to ensure consistent scale
        sig_norm = torch.nn.functional.normalize(signature, p=2, dim=0)
        pole_a_norm = torch.nn.functional.normalize(self.pole_a, p=2, dim=0)
        pole_b_norm = torch.nn.functional.normalize(self.pole_b, p=2, dim=0)

        dist_a = torch.dot(sig_norm, pole_a_norm)
        dist_b = torch.dot(sig_norm, pole_b_norm)
        
        # The position is determined by the relative affinity
        # logic: (dist_b - dist_a) mapped to sigmoid
        # If matches B more than A -> positive -> sigmoid > 0.5
        # If matches A more than B -> negative -> sigmoid < 0.5
        raw_diff = dist_b - dist_a
        return torch.sigmoid(raw_diff * 5.0).item() # Scaling factor for sharper transitions

class DualityCore(nn.Module):
    """
    Core component that perceives the 'duality' of a problem.
    Maps an abstract signature to 8 fundamental axes.
    """
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.axis_names = [
            'simple_complex',
            'static_dynamic',
            'local_global',
            'exploration_exploitation',
            'fast_slow',
            'precise_fuzzy',
            'memorize_generalize',
            'conservative_creative'
        ]
        
        self.axes = nn.ModuleDict({
            name: DualityAxis(embedding_dim) for name in self.axis_names
        })
        
    def perceive(self, signature: torch.Tensor) -> Dict[str, float]:
        """
        Maps a signature tensor to a duality profile.
        
        Args:
            signature: Tensor of shape (embedding_dim,)
            
        Returns:
            Dictionary mapping axis names to float values [0, 1]
        """
        if signature.shape[0] != self.embedding_dim:
            raise ValueError(f"Signature dimension mismatch. Expected {self.embedding_dim}, got {signature.shape[0]}")
            
        profile = {}
        for name, axis in self.axes.items():
            profile[name] = axis.measure(signature)
            
        return profile
    
    def update_axes(self, feedback: Dict[str, Any]):
        """
        Updates axis definitions based on feedback.
        Placeholder for meta-learning update logic.
        """
        pass
