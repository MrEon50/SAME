import numpy as np
from typing import Dict, List, Any

class SystemCoordinator:
    """
    The 'Brain of Integration'.
    Monitors system performance and determines when to trigger updates for different modules.
    Ensures that the fundamental layers (like DualityCore) don't change too rapidly compared to TaskLearner.
    """
    def __init__(self):
        self.iteration = 0
        # Frequency of updates (every N meta-steps)
        self.frequencies = {
            'strategy_generator': 1,   # Update strategy brain often
            'duality_core': 50,        # Update perception axes slowly
            'pattern_memory_prune': 20 # Prune memory periodically
        }
        self.performance_history = []
        
    def plan_updates(self, rewards: List[float]) -> Dict[str, bool]:
        """
        Calculates which components should be updated in the current step.
        """
        self.iteration += 1
        avg_reward = np.mean(rewards) if rewards else 0.0
        self.performance_history.append(avg_reward)
        
        updates = {
            'strategy_generator': self.iteration % self.frequencies['strategy_generator'] == 0,
            'duality_core': self.iteration % self.frequencies['duality_core'] == 0,
            'pattern_memory_prune': self.iteration % self.frequencies['pattern_memory_prune'] == 0
        }
        
        # Adaptive logic: If performance is dropping, update perception more frequently?
        if len(self.performance_history) > 10:
            recent_trend = self.performance_history[-1] - self.performance_history[-10]
            if recent_trend < -0.1: # Significant drop
                updates['duality_core'] = True # Force perception update to look for new patterns
                
        return updates
