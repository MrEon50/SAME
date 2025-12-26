import unittest
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from task_learner import TaskLearner
from reward_system import RewardSystem
from strategy_generator import LearningStrategy

class TestExecutionAndLearning(unittest.TestCase):
    
    def test_learner_training_flow(self):
        in_dim = 10
        learner = TaskLearner(input_dim=in_dim, output_dim=1)
        
        # Define a strategy
        strategy = LearningStrategy(
            learning_rate=0.1,
            exploration=0.1,
            batch_size=32,
            regularization=0.01,
            gradient_mask=torch.ones(64),
            attention_pattern=torch.ones(32)
        )
        
        learner.apply_strategy(strategy)
        
        # Dummy data
        x = torch.randn(10, in_dim)
        y = torch.randn(10, 1)
        
        initial_loss = learner.train_on_batch(x, y)
        
        # Train for a few steps
        for _ in range(5):
            learner.train_on_batch(x, y)
            
        final_loss = learner.metrics['loss_history'][-1]
        
        # Expect loss to decrease or stay low (random data might not always converge but check flow)
        self.assertEqual(len(learner.metrics['loss_history']), 6)
        self.assertIsInstance(final_loss, float)

    def test_reward_calculation(self):
        reward_sys = RewardSystem()
        learner = TaskLearner(input_dim=10)
        
        # Mock some training history
        learner.metrics['loss_history'] = [1.0, 0.8, 0.6, 0.4]
        learner.strategy = LearningStrategy(0.001, 0.1, 32, 0.0, torch.ones(64), torch.ones(32))
        
        duality = {'simple_complex': 0.8} # High complexity
        
        # Score where 1.0 is perfect
        total_reward, breakdown = reward_sys.compute_reward(learner, 0.9, duality)
        
        self.assertIsInstance(total_reward, float)
        self.assertTrue(0.0 <= total_reward <= 1.0)
        self.assertIn('performance', breakdown)
        self.assertIn('efficiency', breakdown)
        self.assertIn('strategy_fit', breakdown)
        
        # In this mock: efficiency should be positive as loss decreased
        self.assertGreater(breakdown['efficiency'], 0.0)

if __name__ == '__main__':
    unittest.main()
