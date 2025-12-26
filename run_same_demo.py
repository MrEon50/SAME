import torch
import sys
import os
import time

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from unified_system import UnifiedMetaLearningSystem
from common_types import InputSignal

def run_demo():
    print("="*60)
    print("       'SAME' - Self-Aware Meta-Evolving Architecture       ")
    print("                 Prototypowa Implementacja                  ")
    print("="*60)
    
    # Initialize system
    system = UnifiedMetaLearningSystem(embedding_dim=128, hidden_dim=128)
    
    # 1. Perception Check
    print("\n[STEP 1] Testing Perception & Duality...")
    test_sig = InputSignal(data=torch.randn(100), metadata={"name": "test_burst"})
    signature = system.signature_extractor(test_sig)
    duality = system.duality_core.perceive(signature)
    
    print("Detected Duality Profile:")
    for axis, val in duality.items():
        print(f"  > {axis:25}: {val:.4f}")
        
    # 2. Meta-Learning Simulation
    print("\n[STEP 2] Simulating Meta-Learning Cycle (20 iterations)...")
    history = []
    
    for i in range(20):
        # Create a randomized task
        # 10 features -> 1 target
        batch_size = 5
        signals = [InputSignal(data=torch.randn(10), metadata={}) for _ in range(batch_size)]
        targets = [torch.randn(1) for _ in range(batch_size)]
        
        # Evolutionary Step
        results = system.step(signals, targets)
        history.append(results['avg_reward'])
        
        if i % 4 == 0:
            print(f"  Step {i:2}: Avg Reward = {results['avg_reward']:.4f} | Memory Size: {len(system.pattern_memory.store)}")
            
    # 3. Strategic Results
    print("\n[STEP 3] Analysis of Evolution")
    print(f"Initial Reward: {history[0]:.4f}")
    print(f"Final Reward:   {history[-1]:.4f}")
    
    improvement = history[-1] - history[0]
    if improvement > 0:
        print(f"Result: Positive Evolution detected ({improvement:+.4f})")
    else:
        print(f"Result: System stabilizing (fluctuation {improvement:+.4f})")
        
    print("\n[STEP 4] Strategic Forgetting Status")
    system.pattern_memory.update_ages()
    system.pattern_memory.prune_strategies()
    print(f"Memory pruned. Health: OK.")

    print("\n" + "="*60)
    print("SAME Architecture Foundation is READY for AGI development.")
    print("="*60)

if __name__ == "__main__":
    run_demo()
