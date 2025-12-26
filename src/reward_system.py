import torch
import numpy as np
from typing import Dict, Any, Tuple
from task_learner import TaskLearner
from strategy_generator import LearningStrategy

class RewardSystem:
    """
    Evaluates the performance of a TaskLearner and its associated Strategy.
    Calculates a multi-objective reward that balances quality, efficiency, and stability.
    """
    def __init__(self):
        # Weights for different reward components
        self.weights = {
            'performance': 0.5,      # Raw accuracy/score on the task
            'efficiency': 0.2,       # How quickly the loss decreased
            'stability': 0.1,        # Inverse of gradient/loss variance
            'strategy_fit': 0.2      # Alignment between duality profile and strategy params
        }

    def compute_reward(self, 
                       learner: TaskLearner, 
                       performance_score: float, 
                       duality_profile: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        """
        Calculates the final reward and provides a breakdown.
        
        Args:
            learner: The learner that performed the task.
            performance_score: The final evaluation score [0, 1].
            duality_profile: The duality profile of the current problem.
            
        Returns:
            A tuple of (total_reward, reward_breakdown).
        """
        breakdown = {}
        
        # 1. Performance Reward
        breakdown['performance'] = performance_score
        
        # 2. Efficiency Reward (Area Under Loss Curve)
        # Higher reward if loss dropped faster
        # Normalize by assuming loss starts at ~1.0 or similar
        history = learner.metrics.get('loss_history', [])
        if len(history) > 1:
            # Simple metric: ratio of final loss to initial loss
            initial_loss = history[0] + 1e-6
            final_loss = history[-1]
            # Reward is percentage improvement
            efficiency = max(0.0, 1.0 - (final_loss / initial_loss))
            breakdown['efficiency'] = efficiency
        else:
            breakdown['efficiency'] = 0.0
            
        # 3. Stability Reward
        # Reward for low variance in loss steps
        if len(history) > 2:
            variance = np.var(history)
            # Higher variance -> lower stability. Map to [0, 1]
            stability = np.exp(-variance * 10.0)
            breakdown['stability'] = stability
        else:
            breakdown['stability'] = 1.0 # Default stable if no data
            
        # 4. Strategy Fit Reward
        # Does the strategy 'make sense' for the problem?
        # Example heuristics: If simple_complex is high (0.8), LR should be low (< 1e-3)
        fit_score = self._calculate_fit(learner.strategy, duality_profile)
        breakdown['strategy_fit'] = fit_score
        
        # Total Weighted Reward
        total_reward = sum(breakdown[k] * self.weights[k] for k in self.weights)
        
        return float(total_reward), breakdown

    def _calculate_fit(self, strategy: LearningStrategy, duality: Dict[str, float]) -> float:
        """
        Heuristic evaluation of strategy suitability.
        Duality -> Expectation mapping.
        """
        if not strategy: return 0.0
        
        score = 1.0
        checks = 0
        
        # Rule 1: Complexity vs Learning Rate
        # High complexity (1.0) -> Low LR (< 0.001) preferred
        complex_val = duality.get('simple_complex', 0.5)
        if complex_val > 0.7:
            if strategy.learning_rate < 0.001: score += 0.2
            else: score -= 0.1
            checks += 1
            
        # Rule 2: Dynamic vs Exploration
        # High dynamic (1.0) -> High exploration (> 0.2)
        dynamic_val = duality.get('static_dynamic', 0.5)
        if dynamic_val > 0.7:
            if strategy.exploration > 0.2: score += 0.2
            else: score -= 0.1
            checks += 1
            
        # Normalize score
        return max(0.0, min(1.0, score / (1.0 + 0.1 * checks)))
