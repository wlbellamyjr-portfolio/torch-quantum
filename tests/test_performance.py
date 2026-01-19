# tests/test_performance.py

"""
Performance regression tests.
These ensure optimizations don't regress.

NOTE: These tests are for the C++ implementation.
They are skipped when using Python fallback.
"""

import pytest
import torch
import time

from torch_quantum import QuantumLayer, is_using_cpp


# Skip all performance tests if using Python fallback
pytestmark = pytest.mark.skipif(
    not is_using_cpp(),
    reason="Performance tests require C++ implementation"
)


class TestPerformance:
    """Performance benchmarks with pass/fail thresholds."""
    
    def benchmark(self, fn, n_runs=100, warmup=20):
        """Run benchmark and return median time in microseconds."""
        # Warmup
        for _ in range(warmup):
            fn()
        
        # Benchmark
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        
        times.sort()
        return times[len(times) // 2] * 1e6  # Median in μs
    
    def test_forward_speed_2q(self):
        """2-qubit forward should be under 50μs."""
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        theta = torch.randn(6, dtype=torch.float64)
        
        time_us = self.benchmark(lambda: layer(theta))
        
        assert time_us < 50, f"2q forward too slow: {time_us:.1f}μs > 50μs"
    
    def test_backward_speed_2q(self):
        """2-qubit backward should be under 200μs."""
        layer = QuantumLayer(n_qubits=2, n_layers=1)
        theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
        
        def backward():
            if theta.grad is not None:
                theta.grad.zero_()
            out = layer(theta)
            out.backward()
        
        time_us = self.benchmark(backward)
        
        assert time_us < 200, f"2q backward too slow: {time_us:.1f}μs > 200μs"
    
    def test_forward_speed_6q(self):
        """6-qubit forward should be under 500μs."""
        layer = QuantumLayer(n_qubits=6, n_layers=1)
        theta = torch.randn(18, dtype=torch.float64)
        
        time_us = self.benchmark(lambda: layer(theta))
        
        assert time_us < 500, f"6q forward too slow: {time_us:.1f}μs > 500μs"
    
    def test_backward_speed_6q(self):
        """6-qubit backward should be under 2000μs."""
        layer = QuantumLayer(n_qubits=6, n_layers=1)
        theta = torch.randn(18, dtype=torch.float64, requires_grad=True)
        
        def backward():
            if theta.grad is not None:
                theta.grad.zero_()
            out = layer(theta)
            out.backward()
        
        time_us = self.benchmark(backward)
        
        assert time_us < 2000, f"6q backward too slow: {time_us:.1f}μs > 2000μs"
    
    @pytest.mark.skip(reason="Only for v3.0")
    def test_16q_under_1_second(self):
        """v3.0: 16-qubit full pass should be under 1 second."""
        layer = QuantumLayer(n_qubits=16, n_layers=1)
        theta = torch.randn(48, dtype=torch.float64, requires_grad=True)
        
        def full_pass():
            if theta.grad is not None:
                theta.grad.zero_()
            out = layer(theta)
            out.backward()
        
        time_us = self.benchmark(full_pass, n_runs=10, warmup=2)
        
        assert time_us < 1_000_000, f"16q too slow: {time_us/1000:.1f}ms > 1000ms"
