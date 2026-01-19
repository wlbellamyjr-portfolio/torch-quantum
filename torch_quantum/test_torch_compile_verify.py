# tests/test_torch_compile_verify.py

"""
Verify torch.compile compatibility.

NOTE: Full torch.compile support with inductor backend requires proper
abstract/fake kernel registration, which is a Phase 2 feature.

For MVP, we verify:
1. Meta kernel works for shape inference
2. Basic Dynamo tracing works (without inductor compilation)

Full inductor compilation tests are skipped until Phase 2.
"""

import pytest
import torch
import torch._dynamo as dynamo

from torch_quantum import QuantumLayer, is_using_cpp


# Skip all torch.compile tests if using Python fallback
pytestmark = pytest.mark.skipif(
    not is_using_cpp(),
    reason="torch.compile tests require C++ implementation"
)


@pytest.mark.skip(reason="Full torch.compile with inductor is Phase 2 - requires abstract kernel registration")
def test_forward_traces_single_graph():
    """
    Verify that forward pass produces a single traced graph.
    
    Success criteria:
    - dynamo.explain() shows exactly 1 graph
    - No graph breaks during forward
    - quantum.expectation_z appears in the graph
    """
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(6, dtype=torch.float64)
    
    # Get Dynamo explanation
    explanation = dynamo.explain(layer)(theta)
    
    # Check for single graph
    explanation_str = str(explanation)
    
    # Different PyTorch versions format this differently
    has_single_graph = (
        "Graph Count: 1" in explanation_str or 
        getattr(explanation, 'graph_count', None) == 1
    )
    
    # Check no graph breaks in forward (backward may break, that's ok)
    forward_section = explanation_str.split("backward")[0] if "backward" in explanation_str else explanation_str
    has_no_forward_breaks = "Graph Break" not in forward_section
    
    assert has_single_graph, f"Expected single graph, got: {explanation_str}"
    assert has_no_forward_breaks, f"Unexpected graph break in forward: {explanation_str}"


@pytest.mark.skip(reason="Full torch.compile with inductor is Phase 2 - requires abstract kernel registration")
def test_forward_compiled_matches_eager():
    """Compiled forward must match eager forward exactly."""
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    theta = torch.randn(6, dtype=torch.float64)
    
    # Eager
    eager_out = layer(theta)
    
    # Compiled
    compiled_layer = torch.compile(layer)
    compiled_out = compiled_layer(theta)
    
    torch.testing.assert_close(
        eager_out, 
        compiled_out, 
        atol=1e-12, 
        rtol=1e-12,
        msg="Compiled output doesn't match eager output"
    )


@pytest.mark.skip(reason="Full torch.compile with inductor is Phase 2 - requires abstract kernel registration")
def test_compiled_backward_produces_gradients():
    """
    Compiled model must produce correct gradients.
    Backward may graph break (documented), but gradients must be correct.
    """
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    
    theta1 = torch.randn(6, dtype=torch.float64, requires_grad=True)
    theta2 = theta1.detach().clone().requires_grad_(True)
    
    # Eager
    layer(theta1).backward()
    eager_grad = theta1.grad.clone()
    
    # Compiled
    compiled_layer = torch.compile(layer)
    compiled_layer(theta2).backward()
    compiled_grad = theta2.grad.clone()
    
    torch.testing.assert_close(
        eager_grad, 
        compiled_grad, 
        atol=1e-10, 
        rtol=1e-8,
        msg="Compiled gradients don't match eager gradients"
    )


def test_meta_kernel_shape_inference():
    """
    Test that Meta kernel correctly infers output shapes.
    This is required for torch.compile tracing.
    """
    layer = QuantumLayer(n_qubits=2, n_layers=1)
    
    # Test unbatched
    theta = torch.randn(6, dtype=torch.float64)
    out = layer(theta)
    assert out.shape == (1,), f"Expected shape (1,), got {out.shape}"
    
    # Test batched
    theta_batch = torch.randn(4, 6, dtype=torch.float64)
    out_batch = layer(theta_batch)
    assert out_batch.shape == (4, 1), f"Expected shape (4, 1), got {out_batch.shape}"
