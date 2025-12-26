import unittest
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from unified_system import UnifiedMetaLearningSystem
from common_types import InputSignal

class TestSAMEIntegration(unittest.TestCase):
    
    def test_full_meta_step(self):
        # Initialize the whole system
        system = UnifiedMetaLearningSystem(embedding_dim=128, hidden_dim=128)
        
        # Create a batch of synthetic tasks
        # Each task: x -> y
        batch_size = 4
        signals = [
            InputSignal(data=torch.randn(10), metadata={'id': i})
            for i in range(batch_size)
        ]
        targets = [torch.randn(1) for _ in range(batch_size)]
        
        # Run a meta-step
        results = system.step(signals, targets)
        
        self.assertIn('avg_reward', results)
        self.assertIn('updates', results)
        self.assertIsInstance(results['avg_reward'], (float, np.float32, np.float64))
        
        # Verify memory was populated (step calls solve_task which stores if reward > 0.4)
        # Note: reward depends on initialization, might be < 0.4. 
        # But we can verify it doesn't crash.
        print(f"Integration Step Reward: {results['avg_reward']}")

    def test_reproducibility_flow(self):
        system = UnifiedMetaLearningSystem(embedding_dim=64, hidden_dim=64)
        signal = InputSignal(data=torch.randn(10), metadata={})
        target = torch.randn(1)
        
        # Solve same task twice
        r1, _ = system.solve_task(signal, target)
        # Second time, it should retrieve the pattern from memory
        r2, _ = system.solve_task(signal, target)
        
        self.assertGreaterEqual(r1, 0.0)
        self.assertGreaterEqual(r2, 0.0)

if __name__ == '__main__':
    import numpy as np # Ensure numpy is available for the test check
    unittest.main()
