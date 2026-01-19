# tests/test_gradient_oracle.py

"""
Compare your gradients against an independent implementation.
This catches bugs that gradcheck might miss.
"""

import pytest
import torch
import numpy as np
from torch_quantum import QuantumLayer


def parameter_shift_oracle(layer, theta):
    """
    Compute gradients using parameter-shift rule.
    This is an INDEPENDENT implementation—not using your C++ code.
    
    ∂f/∂θᵢ = [f(θᵢ + π/2) - f(θᵢ - π/2)] / 2
    """
    theta = theta.detach().clone()
    n_params = theta.numel()
    gradients = torch.zeros(n_params, dtype=theta.dtype)
    
    shift = np.pi / 2
    
    for i in range(n_params):
        # f(θ + π/2·eᵢ)
        theta_plus = theta.clone()
        theta_plus[i] += shift
        f_plus = layer(theta_plus).item()
        
        # f(θ - π/2·eᵢ)
        theta_minus = theta.clone()
        theta_minus[i] -= shift
        f_minus = layer(theta_minus).item()
        
        gradients[i] = (f_plus - f_minus) / 2
    
    return gradients


class TestGradientOracle:
    """Compare against independent parameter-shift oracle."""
    
    @pytest.mark.parametrize("n_qubits,n_layers", [
        (2, 1),
        (3, 1),
        (4, 1),
        (4, 2),
    ])
    def test_gradient_matches_oracle(self, n_qubits, n_layers):
        """Your gradients should exactly match parameter-shift."""
        layer = QuantumLayer(n_qubits=n_qubits, n_layers=n_layers)
        
        torch.manual_seed(42)  # Reproducible
        theta = torch.randn(layer.n_params, dtype=torch.float64, requires_grad=True)
        
        # Your gradient
        output = layer(theta)
        output.backward()
        your_grad = theta.grad.clone()
        
        # Oracle gradient
        oracle_grad = parameter_shift_oracle(layer, theta)
        
        torch.testing.assert_close(
            your_grad, 
            oracle_grad, 
            atol=1e-10, 
            rtol=1e-8,
            msg="Your gradient doesn't match parameter-shift oracle"
        )
    
    def test_gradient_deterministic(self):
        """Same input should produce same gradient every time."""
        layer = QuantumLayer(n_qubits=3, n_layers=1)
        theta = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 
                            dtype=torch.float64, requires_grad=True)
        
        # Run twice
        layer(theta).backward()
        grad1 = theta.grad.clone()
        
        theta.grad.zero_()
        layer(theta).backward()
        grad2 = theta.grad.clone()
        
        torch.testing.assert_close(grad1, grad2, atol=0, rtol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
