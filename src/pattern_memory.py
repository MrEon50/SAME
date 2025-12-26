import torch
import numpy as np
from collections import deque
from typing import Dict, List, Any, Tuple

class PatternMemory:
    """
    Stores successful learning strategies and retrieves them based on problem similarity.
    Implements 'Strategic Forgetting' to maintain a healthy population of strategies.
    """
    def __init__(self, capacity: int = 1000, decay_rate: float = 0.01):
        self.capacity = capacity
        # decay_rate: how fast value diminishes with age per update cycle
        self.decay_rate = decay_rate
        
        # Store entries as dicts:
        # {
        #   'signature': Tensor,
        #   'duality': Dict,
        #   'strategy_params': Dict,
        #   'performance': float,
        #   'age': int,
        #   'usage_count': int
        # }
        self.store: List[Dict[str, Any]] = []
        
    def store_pattern(self, 
                      signature: torch.Tensor, 
                      duality: Dict[str, float], 
                      strategy_params: Dict[str, Any], 
                      performance: float):
        """
        Saves a new pattern. If capacity is reached, triggers pruning.
        """
        entry = {
            'signature': signature.detach().cpu(), # Keep on CPU to save VRAM
            'duality': duality,
            'strategy_params': strategy_params,
            'performance': performance,
            'age': 0,
            'usage_count': 1
        }
        
        self.store.append(entry)
        
        if len(self.store) > self.capacity:
            self.prune_strategies()
            
    def find_similar(self, query_signature: torch.Tensor, k: int = 5) -> List[Dict[str, Any]]:
        """
        Finds k most similar patterns using Cosine Similarity.
        Updates usage_count for retrieved patterns.
        """
        if not self.store:
            return []
            
        # Prepare batch of signatures
        # Stack all signatures: (N, Dim)
        # Ensure query is (Dim,) or (1, Dim)
        q = query_signature.detach().cpu()
        if q.dim() == 1:
            q = q.unsqueeze(0)
            
        # Stack stored signatures
        sigs = torch.stack([e['signature'] for e in self.store])
        if sigs.dim() == 1: # Handle 1D case if stack failed (shouldn't happen if list not empty)
             sigs = sigs.unsqueeze(0)

        # Normalize
        q_norm = torch.nn.functional.normalize(q, p=2, dim=1)
        sigs_norm = torch.nn.functional.normalize(sigs, p=2, dim=1)
        
        # Cosine similarity: (N, 1)
        sims = torch.mm(sigs_norm, q_norm.t()).squeeze(1)
        
        # Top-k
        k = min(k, len(self.store))
        vals, indices = torch.topk(sims, k)
        
        results = []
        for idx in indices:
            item = self.store[idx.item()]
            item['usage_count'] += 1 # Boost usage
            results.append(item)
            
        return results
        
    def update_ages(self):
        """
        Increments age for all stored patterns.
        Should be called periodically (e.g., every epoch).
        """
        for entry in self.store:
            entry['age'] += 1
            
    def prune_strategies(self):
        """
        Strategic Forgetting: Removes strategies with lowest 'Survival Score'.
        Score = Performance * (1 - decay)^age * log(usage + 1)
        
        Modified from plan slightly: log(usage) to dampen super-frequent items dominating purely by usage.
        """
        # Calculate scores
        scores = []
        for i, entry in enumerate(self.store):
            perf = entry['performance']
            age = entry['age']
            usage = entry['usage_count']
            
            # Simple decay factor
            decay_factor = (1.0 - self.decay_rate) ** age
            
            # Usage bonus (logarithmic)
            usage_factor = np.log(usage + 1.0) + 1.0
            
            score = perf * decay_factor * usage_factor
            scores.append((score, i))
            
        # Sort by score ascending (lowest first)
        scores.sort(key=lambda x: x[0])
        
        # Remove bottom 10% or just enough to fit capacity?
        # Typically remove to get below capacity.
        # But proactive pruning (bottom 10%) ensures freshness.
        # Let's prune simple overflow + 5% buffer to avoid frequent pruning
        n_to_remove = len(self.store) - int(self.capacity * 0.95)
        n_to_remove = max(n_to_remove, 1)
        
        indices_to_remove = set(idx for _, idx in scores[:n_to_remove])
        
        # Rebuild store
        new_store = [e for i, e in enumerate(self.store) if i not in indices_to_remove]
        self.store = new_store
