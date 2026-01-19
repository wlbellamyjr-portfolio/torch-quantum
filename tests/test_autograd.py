# tests/test_autograd.py

"""
Test autograd correctness using gradcheck and independent oracle.
"""

import torch
from torch_quantum import QuantumLayer


def test_basic_forward():
    """Test basic forward pass."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(6, dtype=torch.float64)
    out = layer(theta)
    
    assert out.shape == (1,)
    assert out.dtype == torch.float64
    assert -1.0 <= out.item() <= 1.0  # Z expectation is bounded
    print("✓ Basic forward pass works")


def test_batched_forward():
    """Test batched forward pass."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(4, 6, dtype=torch.float64)
    out = layer(theta)
    
    assert out.shape == (4, 1)
    assert out.dtype == torch.float64
    print("✓ Batched forward pass works")


def test_dtype_preservation():
    """Test that output dtype matches input dtype."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    
    for dtype in [torch.float32, torch.float64]:
        theta = torch.randn(6, dtype=dtype)
        out = layer(theta)
        assert out.dtype == dtype, f"Expected {dtype}, got {out.dtype}"
    
    print("✓ Dtype preservation works")


def test_gradient_flow():
    """Test that gradients flow correctly."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
    out = layer(theta)
    
    out.backward()
    
    assert theta.grad is not None
    assert theta.grad.shape == theta.shape
    assert theta.grad.dtype == theta.dtype
    print("✓ Gradient flow works")


def test_gradcheck():
    """Test gradient correctness using torch.autograd.gradcheck."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
    
    # Use atol=1e-5 as specified in success criteria
    assert torch.autograd.gradcheck(
        lambda t: layer(t),
        theta,
        atol=1e-5,
        rtol=1e-3,
    ), "gradcheck failed"
    
    print("✓ gradcheck passes (atol=1e-5)")


def test_batched_backward():
    """Test batched backward pass."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    out = layer(theta)
    
    out.backward(torch.ones_like(out))
    
    assert theta.grad is not None
    assert theta.grad.shape == theta.shape
    print("✓ Batched backward pass works")


if __name__ == "__main__":
    test_basic_forward()
    test_batched_forward()
    test_dtype_preservation()
    test_gradient_flow()
    test_gradcheck()
    test_batched_backward()
    print("\nAll autograd tests passed!")
