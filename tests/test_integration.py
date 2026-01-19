# tests/test_integration.py

"""
Test that the layer works in realistic PyTorch workflows.
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch_quantum import QuantumLayer


class TestTrainingWorkflow:
    """Test actual training scenarios."""
    
    def test_optimizer_step(self):
        """Verify parameters update after optimizer step."""
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        
        # Wrap in nn.Module with trainable parameters
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.quantum = QuantumLayer(n_qubits=2, n_layers=1)
                self.theta = nn.Parameter(torch.randn(6, dtype=torch.float64))
            
            def forward(self):
                return self.quantum(self.theta)
        
        model = Model()
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        
        initial_theta = model.theta.clone()
        
        # Training step
        loss = model()
        loss.backward()
        optimizer.step()
        
        # Parameters should have changed
        assert not torch.equal(model.theta, initial_theta)
    
    def test_loss_decreases(self):
        """Verify loss decreases over multiple steps."""
        
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.quantum = QuantumLayer(n_qubits=2, n_layers=1)
                self.theta = nn.Parameter(torch.randn(6, dtype=torch.float64))
            
            def forward(self):
                return self.quantum(self.theta)
        
        model = Model()
        optimizer = optim.Adam(model.parameters(), lr=0.1)
        
        losses = []
        for _ in range(50):
            optimizer.zero_grad()
            loss = model()  # Minimize expectation value
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        # Loss should generally decrease (not strictly monotonic due to noise)
        assert losses[-1] < losses[0], "Loss didn't decrease over training"
    
    def test_hybrid_model(self):
        """Test quantum layer in hybrid classical-quantum model."""
        
        class HybridModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.classical1 = nn.Linear(4, 6)
                self.quantum = QuantumLayer(n_qubits=2, n_layers=1)
                self.classical2 = nn.Linear(1, 2)
            
            def forward(self, x):
                x = torch.tanh(self.classical1(x))
                x = self.quantum(x)
                x = self.classical2(x)
                return x
        
        model = HybridModel().double()
        x = torch.randn(8, 4, dtype=torch.float64)  # Batch of 8
        
        # Forward should work
        out = model(x)
        assert out.shape == (8, 2)
        
        # Backward should work
        loss = out.sum()
        loss.backward()
        
        # All parameters should have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} has no gradient"
    
    def test_model_save_load(self):
        """Test saving and loading model with quantum layer."""
        import tempfile
        import os
        
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.quantum = QuantumLayer(n_qubits=2, n_layers=1)
                self.theta = nn.Parameter(torch.randn(6, dtype=torch.float64))
            
            def forward(self):
                return self.quantum(self.theta)
        
        model = Model()
        original_output = model().item()
        
        # Save
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
            torch.save(model.state_dict(), f.name)
            
            # Load into new model
            model2 = Model()
            model2.load_state_dict(torch.load(f.name))
            
            loaded_output = model2().item()
            
            # Cleanup
            os.unlink(f.name)
        
        assert abs(original_output - loaded_output) < 1e-12


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_wrong_param_count_raises(self):
        """Should raise error if parameter count is wrong."""
        layer = QuantumLayer(n_qubits=2, n_layers=1)  # Expects 6 params
        theta = torch.randn(5, dtype=torch.float64)  # Wrong!
        
        with pytest.raises((ValueError, RuntimeError)):
            layer(theta)
    
    def test_cuda_raises_error(self):
        """Should raise clear error for CUDA tensors."""
        if not torch.cuda.is_available():
            pytest.skip("No CUDA available")
        
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        theta = torch.randn(6, device="cuda")
        
        with pytest.raises((RuntimeError, ValueError)):
            layer(theta)
    
    def test_invalid_qubit_count(self):
        """Should reject invalid qubit counts."""
        with pytest.raises(ValueError):
            QuantumLayer(n_qubits=0, n_layers=1)
        
        # Very large qubit count should also fail
        with pytest.raises((ValueError, RuntimeError)):
            QuantumLayer(n_qubits=50, n_layers=1)
    
    def test_nan_input_handling(self):
        """NaN inputs should propagate or raise, not crash."""
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        theta = torch.tensor([float('nan')] * 6, dtype=torch.float64)
        
        # Should either produce NaN output or raise—not crash
        try:
            out = layer(theta)
            assert torch.isnan(out).any(), "NaN input should produce NaN output"
        except (ValueError, RuntimeError):
            pass  # Raising is also acceptable


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
