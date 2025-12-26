import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Any, Tuple
import numpy as np

from common_types import InputSignal
from signature_extractor import SignatureExtractor
from duality_core import DualityCore
from pattern_memory import PatternMemory
from strategy_generator import StrategyGenerator
from task_learner import TaskLearner
from reward_system import RewardSystem
from system_coordinator import SystemCoordinator

class UnifiedMetaLearningSystem(nn.Module):
    """
    The complete SAME Architecture implementation.
    Integrates all modules into a self-evolving meta-learning loop.
    """
    def __init__(self, embedding_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        # 1. Perception
        self.signature_extractor = SignatureExtractor(signature_dim=embedding_dim)
        self.duality_core = DualityCore(embedding_dim=embedding_dim)
        
        # 2. Memory & Strategy
        self.pattern_memory = PatternMemory(capacity=1000)
        self.strategy_generator = StrategyGenerator(hidden_dim=hidden_dim)
        
        # 3. Execution & Evaluation
        self.reward_system = RewardSystem()
        self.coordinator = SystemCoordinator()
        
        # Meta-Optimizer (optimizes the strategy generator and perception layer)
        self.meta_optimizer = optim.Adam(
            list(self.strategy_generator.parameters()) + 
            list(self.signature_extractor.parameters()), 
            lr=1e-4
        )
        
    def solve_task(self, signal: InputSignal, target: torch.Tensor, inner_steps: int = 10) -> Tuple[float, Dict]:
        """
        Executes a single meta-learning step for a specific task.
        1. Extract Signature
        2. Perceive Duality
        3. Retrieve/Generate Strategy
        4. Train TaskLearner
        5. Evaluate and return reward
        """
        # --- PHASE 1: Perception ---
        signature = self.signature_extractor(signal)
        duality_profile = self.duality_core.perceive(signature)
        
        # --- PHASE 2: Strategy ---
        similar_past = self.pattern_memory.find_similar(signature, k=3)
        strategy = self.strategy_generator(duality_profile, similar_past)
        
        # --- PHASE 3: Execution (Inner Loop) ---
        # TaskLearner is instantiated for each sub-problem or reused?
        # Typically inner loop uses a fresh or slightly adapted model.
        # Let's use a fresh one for pure meta-learning demonstration.
        learner = TaskLearner(input_dim=signal.data.shape[-1], output_dim=target.shape[-1])
        learner.apply_strategy(strategy)
        
        # Simple training
        for _ in range(inner_steps):
            learner.train_on_batch(signal.data, target)
            
        # Evaluation
        score = learner.evaluate(signal.data, target)
        
        # --- PHASE 4: Reward ---
        total_reward, breakdown = self.reward_system.compute_reward(learner, score, duality_profile)
        
        # --- Update Memory with successful strategies ---
        if total_reward > 0.4: # Only store 'decent' experiences
            self.pattern_memory.store_pattern(signature, duality_profile, strategy.to_dict(), total_reward)
            
        return total_reward, breakdown

    def meta_update(self, meta_loss: torch.Tensor):
        """
        Performs gradient step on the Meta-Brain.
        """
        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        self.meta_optimizer.step()

    def step(self, batch_signals: List[InputSignal], batch_targets: List[torch.Tensor]) -> Dict[str, Any]:
        """
        Main meta-step handling a batch of tasks.
        """
        rewards = []
        breakdowns = []
        
        for signal, target in zip(batch_signals, batch_targets):
            reward, breakdown = self.solve_task(signal, target)
            rewards.append(reward)
            breakdowns.append(breakdown)
            
        # Calculate Meta-Loss (we want to maximize total reward)
        # Use negative mean reward as loss
        avg_reward = np.mean(rewards)
        meta_loss = -torch.tensor(avg_reward, requires_grad=True) # Simplified for demo
        
        # Coordinator Decides updates
        planned_updates = self.coordinator.plan_updates(rewards)
        
        if planned_updates['strategy_generator']:
            self.meta_update(meta_loss)
            
        if planned_updates['pattern_memory_prune']:
            self.pattern_memory.update_ages()
            self.pattern_memory.prune_strategies()
            
        return {
            'avg_reward': avg_reward,
            'breakdown': breakdowns[0] if breakdowns else {},
            'updates': planned_updates
        }
