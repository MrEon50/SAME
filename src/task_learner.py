import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any, Tuple, List
from strategy_generator import LearningStrategy

class TaskLearner(nn.Module):
    """
    A generic learner (e.g., MLP) that solves the inner task.
    Its training process is modulated by the LearningStrategy.
    """
    def __init__(self, input_dim: int = 10, output_dim: int = 1):
        super().__init__()
        # Simple MLP for demonstration
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
        self.strategy: LearningStrategy = None
        self.optimizer = None
        self.metrics = {"loss_history": []}
        
    def apply_strategy(self, strategy: LearningStrategy):
        """
        Configures the learner with the generated strategy.
        """
        self.strategy = strategy
        # Re-initialize optimizer with new LR
        # Note: In a real advanced setup, we might keep momentum or use meta-optimizer
        self.optimizer = optim.SGD(self.parameters(), lr=strategy.learning_rate)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
        
    def train_on_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        Performs a single training step using the applied strategy.
        """
        if not self.strategy:
            raise RuntimeError("Strategy not applied! Call apply_strategy() first.")
            
        self.train()
        self.optimizer.zero_grad()
        
        preds = self.forward(x)
        loss = nn.MSELoss()(preds, y)
        
        # Add regularization from strategy
        if self.strategy.regularization > 0:
            l2_reg = torch.tensor(0., device=x.device)
            for param in self.parameters():
                l2_reg += torch.norm(param)
            loss += self.strategy.regularization * l2_reg
            
        loss.backward()
        
        # Apply Gradient Mask (if applicable to this architecture)
        # Strategy mask is 64-dim. We need to map it to parameters.
        # For demo, we just mask the first layer's gradient if shapes align?
        # Or we project the mask?
        # Architecture says: "Gradient modyfikowany przez program".
        # Let's implementation a simplified masking:
        # If mask provided, multiply grads of the first linear layer's weight by mask?
        # First layer is (input_dim, 64). Mask is (64,).
        # We can mask the *neurons* (output channels of layer 1).
        if self.strategy.gradient_mask is not None:
             # Strategy mask is (64,)
             mask = self.strategy.gradient_mask.to(x.device)
             
             # Layer 0 weight is (64, input).
             # We can scale each of the 64 neurons' gradients.
             # Grads geometry: (64, input)
             # Mask geometry: (64,) -> broadcast to (64, 1) or (64, input)
             if self.net[0].weight.grad is not None:
                 if mask.shape[0] == 64:
                     # Element-wise multiply along dim 0
                     self.net[0].weight.grad *= mask.unsqueeze(1)
        
        self.optimizer.step()
        
        val = loss.item()
        self.metrics["loss_history"].append(val)
        return val

    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.eval()
        with torch.no_grad():
            preds = self.forward(x)
            # Accuracy or MSE? Let's return negative MSE (higher is better) or just MSE?
            # User wants "Accuracy" usually. For regression, negative MSE.
            # Let's assume regression for this simple task.
            mse = nn.MSELoss()(preds, y).item()
            # Return "Score" where 1.0 is perfect?
            # For MSE, maybe 1 / (1 + mse)
            return 1.0 / (1.0 + mse)
