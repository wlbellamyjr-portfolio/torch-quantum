# tests/test_phase2.py
"""
Phase 2 Feature Tests: adjoint differentiation, SIMD, OpenMP, torch.compile

These tests verify the Phase 2 enhancements:
- Adjoint differentiation for O(2) gradient computation
- SIMD vectorization (AVX2 on x86, NEON on ARM)
- OpenMP parallelization
"""

import pytest
import torch
import time
from torch_quantum import QuantumLayer, is_using_cpp


def has_adjoint():
    """Check if adjoint differentiation is available."""
    try:
        from torch_quantum._quantum_C import quantum_forward_v2
        return True
    except ImportError:
        return False


skip_no_cpp = pytest.mark.skipif(not is_using_cpp(), reason="Requires C++ extension")
skip_no_adjoint = pytest.mark.skipif(not has_adjoint(), reason="Requires adjoint (C++ v2)")


@skip_no_adjoint
class TestAdjointDifferentiation:
    """Test adjoint differentiation correctness."""
    
    def test_adjoint_matches_parameter_shift_2q1l(self):
        """Test adjoint gradients match parameter-shift for 2 qubits, 1 layer."""
        from torch_quantum import set_grad_method
        torch.manual_seed(42)
        theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        
        set_grad_method('parameter_shift')
        theta_ps = theta.detach().clone().requires_grad_(True)
        layer(theta_ps).backward()
        grad_ps = theta_ps.grad.clone()
        
        set_grad_method('adjoint')
        theta_adj = theta.detach().clone().requires_grad_(True)
        layer(theta_adj).backward()
        grad_adj = theta_adj.grad.clone()
        
        set_grad_method('auto')
        torch.testing.assert_close(grad_ps, grad_adj, atol=1e-8, rtol=1e-6)
    
    def test_adjoint_matches_parameter_shift_4q2l(self):
        """Test adjoint gradients match parameter-shift for 4 qubits, 2 layers."""
        from torch_quantum import set_grad_method
        torch.manual_seed(123)
        theta = torch.randn(24, dtype=torch.float64, requires_grad=True)
        layer = QuantumLayer(n_qubits=4, n_layers=2)
        
        set_grad_method('parameter_shift')
        theta_ps = theta.detach().clone().requires_grad_(True)
        layer(theta_ps).backward()
        grad_ps = theta_ps.grad.clone()
        
        set_grad_method('adjoint')
        theta_adj = theta.detach().clone().requires_grad_(True)
        layer(theta_adj).backward()
        grad_adj = theta_adj.grad.clone()
        
        set_grad_method('auto')
        torch.testing.assert_close(grad_ps, grad_adj, atol=1e-7, rtol=1e-5)
    
    def test_adjoint_batched(self):
        """Test adjoint gradients work with batched inputs."""
        from torch_quantum import set_grad_method
        set_grad_method('adjoint')
        torch.manual_seed(456)
        theta = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        out = layer(theta)
        assert out.shape == (4, 1)
        out.sum().backward()
        assert theta.grad is not None
        assert not torch.isnan(theta.grad).any()
        set_grad_method('auto')
    
    def test_adjoint_numerical_gradient_check(self):
        """Test adjoint gradients match numerical gradients."""
        from torch_quantum import set_grad_method
        set_grad_method('adjoint')
        torch.manual_seed(789)
        theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        layer(theta).backward()
        analytical_grad = theta.grad.clone()
        
        eps = 1e-6
        numerical_grad = torch.zeros_like(theta)
        for i in range(theta.numel()):
            theta_p, theta_m = theta.detach().clone(), theta.detach().clone()
            theta_p[i] += eps
            theta_m[i] -= eps
            numerical_grad[i] = (layer(theta_p) - layer(theta_m)) / (2 * eps)
        
        set_grad_method('auto')
        torch.testing.assert_close(analytical_grad, numerical_grad, atol=1e-5, rtol=1e-4)


@skip_no_adjoint
class TestAdjointPerformance:
    """Test that adjoint is faster than parameter-shift."""
    
    def test_adjoint_faster_than_parameter_shift(self):
        """Adjoint should be faster than parameter-shift for many parameters."""
        from torch_quantum import set_grad_method
        torch.manual_seed(42)
        theta = torch.randn(24, dtype=torch.float64, requires_grad=True)
        layer = QuantumLayer(n_qubits=4, n_layers=2)
        
        # Warmup
        warmup_theta = theta.detach().clone().requires_grad_(True)
        layer(warmup_theta).backward()
        
        n_runs = 5
        set_grad_method('parameter_shift')
        start = time.perf_counter()
        for _ in range(n_runs):
            t = theta.detach().clone().requires_grad_(True)
            layer(t).backward()
        ps_time = (time.perf_counter() - start) / n_runs
        
        set_grad_method('adjoint')
        start = time.perf_counter()
        for _ in range(n_runs):
            t = theta.detach().clone().requires_grad_(True)
            layer(t).backward()
        adj_time = (time.perf_counter() - start) / n_runs
        
        set_grad_method('auto')
        print(f"\nParameter-shift: {ps_time*1000:.2f}ms, Adjoint: {adj_time*1000:.2f}ms, Speedup: {ps_time/adj_time:.1f}x")
        assert adj_time < ps_time


@skip_no_cpp
class TestV2SimulatorCorrectness:
    """Test V2 simulator produces same results as V1."""
    
    def test_v2_matches_v1_forward(self):
        """V2 forward pass should match V1."""
        try:
            from torch_quantum._quantum_C import quantum_expectation_z_forward, quantum_forward_v2
        except ImportError:
            pytest.skip("Both v1 and v2 required")
        torch.manual_seed(42)
        for n_qubits in [2, 3, 4]:
            for n_layers in [1, 2]:
                theta = torch.randn(n_qubits * n_layers * 3, dtype=torch.float64)
                out_v1 = quantum_expectation_z_forward(theta, n_qubits, n_layers)
                out_v2 = quantum_forward_v2(theta, n_qubits, n_layers)
                torch.testing.assert_close(out_v1, out_v2, atol=1e-12, rtol=1e-12)


class TestPhase2Integration:
    """Integration tests for Phase 2 features."""
    
    @skip_no_adjoint
    def test_training_loop_with_adjoint(self):
        """Test that training works with adjoint gradients."""
        from torch_quantum import set_grad_method
        set_grad_method('adjoint')
        torch.manual_seed(42)
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        theta = torch.nn.Parameter(torch.randn(6, dtype=torch.float64))
        optimizer = torch.optim.Adam([theta], lr=0.1)
        initial_loss = None
        for i in range(10):
            optimizer.zero_grad()
            loss = (layer(theta) - 0.5).pow(2).mean()
            if i == 0: initial_loss = loss.item()
            loss.backward()
            optimizer.step()
        set_grad_method('auto')
        assert loss.item() < initial_loss


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
