import unittest
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from common_types import InputSignal
from signature_extractor import SignatureExtractor
from duality_core import DualityCore

class TestPerceptionLayer(unittest.TestCase):

    def test_input_signal_validation(self):
        # Valid signal
        sig = InputSignal(data=torch.randn(100), metadata={"type": "test"})
        sig.validate()
        
        # Invalid data type
        with self.assertRaises(TypeError):
            InputSignal(data=[1, 2, 3], metadata={}).validate()
            
        # Empty data
        with self.assertRaises(ValueError):
            InputSignal(data=torch.tensor([]), metadata={}).validate()

    def test_signature_extraction_shapes(self):
        extractor = SignatureExtractor(input_dim=64, signature_dim=128)
        
        # Tiny input
        sig_tiny = InputSignal(data=torch.randn(10), metadata={})
        out_tiny = extractor(sig_tiny)
        self.assertEqual(out_tiny.shape, (128,))
        
        # Huge input
        sig_huge = InputSignal(data=torch.randn(10000), metadata={})
        out_huge = extractor(sig_huge)
        self.assertEqual(out_huge.shape, (128,))
        
        # 2D input (flattening check)
        sig_2d = InputSignal(data=torch.randn(50, 50), metadata={})
        out_2d = extractor(sig_2d)
        self.assertEqual(out_2d.shape, (128,))

    def test_duality_core_mapping(self):
        core = DualityCore(embedding_dim=128)
        
        # Random signature
        signature = torch.randn(128)
        
        profile = core.perceive(signature)
        
        self.assertIsInstance(profile, dict)
        self.assertEqual(len(profile), 8)
        
        for axis, value in profile.items():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
            self.assertIsInstance(value, float)

    def test_pipeline_integration(self):
        # Create matching components
        dim = 256
        extractor = SignatureExtractor(signature_dim=dim)
        core = DualityCore(embedding_dim=dim)
        
        signal = InputSignal(data=torch.randn(500), metadata={})
        
        # Flow
        signature = extractor(signal)
        duality = core.perceive(signature)
        
        # print(f"Propagated Duality Profile: {duality}") # Removed print for clean output
        self.assertGreaterEqual(duality['simple_complex'], 0.0)

if __name__ == '__main__':
    unittest.main()
