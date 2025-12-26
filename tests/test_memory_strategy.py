import unittest
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from pattern_memory import PatternMemory
from strategy_generator import StrategyGenerator, LearningStrategy

class TestMemoryAndStrategy(unittest.TestCase):
    
    def test_pattern_memory_storage_and_retrieval(self):
        mem = PatternMemory(capacity=10)
        
        # Create dummy data
        sig1 = torch.tensor([1.0, 0.0, 0.0])
        sig2 = torch.tensor([0.0, 1.0, 0.0]) # Orthogonal
        
        strat_params = {
            'learning_rate': 0.01,
            'gradient_mask': [1.0] * 64
        }
        
        mem.store_pattern(sig1, {}, strat_params, performance=0.9)
        mem.store_pattern(sig2, {}, strat_params, performance=0.8)
        
        # Test exact match
        res = mem.find_similar(sig1, k=1)
        self.assertEqual(len(res), 1)
        self.assertTrue(torch.allclose(res[0]['signature'], sig1))
        
        # Test orthogonality (should retrieve sig2 as scone closest if asked for 2?)
        # Or if we search for sig1, sig2 should not be first.
        res = mem.find_similar(sig1, k=2)
        self.assertEqual(len(res), 2)
        self.assertTrue(torch.allclose(res[0]['signature'], sig1))

    def test_strategic_forgetting(self):
        # Small capacity
        mem = PatternMemory(capacity=5, decay_rate=0.1)
        
        # Fill memory
        for i in range(5):
             # High performance, old items
             mem.store_pattern(
                 torch.randn(10), {}, {'id': i}, performance=1.0
             )
        
        # Age them
        mem.store[0]['age'] = 100 # Very old
        
        # Add new item to trigger prune
        mem.store_pattern(torch.randn(10), {}, {'id': 99}, performance=1.0)
        
        # Check size
        self.assertLessEqual(len(mem.store), 5)
        
        # Ensure the oldest one (id=0) was likely removed due to decay
        # Score = 1.0 * (0.9)^100 << 1.0
        ids = [e['strategy_params']['id'] for e in mem.store]
        self.assertNotIn(0, ids)
        self.assertIn(99, ids) # New one should survive (age 0)

    def test_strategy_generation(self):
        gen = StrategyGenerator()
        
        duality = {
            'simple_complex': 0.5,
            'static_dynamic': 0.8,
            'local_global': 0.2,
            # ... others default to error? Code iterates keys.
            # Generator expects 8 specific keys OR keys are sorted.
            # My code: sorted(duality_profile.keys()) -> vector.
            # If keys missing, it crashes or just maps whatever keys present.
            # Wait, StrategyGenerator expects 8 keys specifically?
            # Code: `[duality_profile[k] for k in sorted_keys]` on user provided dict.
            # If user provides <8 keys, vector size <8 -> Linear(8, 64) crash.
        }
        # Fill missing keys for test
        all_axes = [
            'simple_complex', 'static_dynamic', 'local_global',
            'exploration_exploitation', 'fast_slow', 'precise_fuzzy',
            'memorize_generalize', 'conservative_creative'
        ]
        for a in all_axes:
            if a not in duality: duality[a] = 0.5
            
        patterns = [
            {
                'strategy_params': {
                    'learning_rate': 0.001,
                    'gradient_mask': torch.ones(64)
                }
            }
        ]
        
        strategy = gen(duality, patterns)
        
        self.assertIsInstance(strategy, LearningStrategy)
        self.assertGreaterEqual(strategy.learning_rate, 1e-6)
        self.assertLessEqual(strategy.learning_rate, 1.0)
        self.assertEqual(strategy.gradient_mask.shape[0], 64)

if __name__ == '__main__':
    unittest.main()
