import torch
from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class InputSignal:
    """
    Standardized input representation for the SAME architecture.
    Ensures that all components (Perception, Memory, etc.) handle data consistently.
    """
    data: torch.Tensor
    metadata: Dict[str, Any]
    source_type: str = "unknown" # e.g., 'image', 'text', 'vector'
    
    def validate(self):
        if not isinstance(self.data, torch.Tensor):
            raise TypeError("InputSignal data must be a torch.Tensor")
        if self.data.nelement() == 0:
            raise ValueError("InputSignal data cannot be empty")
