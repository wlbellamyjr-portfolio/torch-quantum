# tests/test_simd_simulator.py
"""
Test SIMD-optimized quantum simulator (Phase 2 V2 simulator).

Tests the StatevectorSimulatorV2 which includes:
- SIMD vectorization (AVX2/NEON)
- OpenMP parallelization
- Adjoint differentiation
"""

import pytest
import numpy as np

from torch_quantum import is_using_cpp, has_simd, has_openmp, StatevectorSimulatorV2


# Skip all tests if C++ extension not available
pytestmark = pytest.mark.skipif(
    not is_using_cpp(),
    reason="SIMD tests require C++ extension"
)


@pytest.mark.skipif(
    StatevectorSimulatorV2 is None,
    reason="StatevectorSimulatorV2 not available"
)
class TestSimdSimulator:
    """Test StatevectorSimulatorV2 functionality."""
    
    def test_basic_initialization(self):
        """Test that V2 simulator initializes correctly."""
        sim = StatevectorSimulatorV2(2)
        sv = sim.get_statevector()
        
        # Should start in |00⟩ state
        assert len(sv) == 4
        assert abs(sv[0] - 1.0) < 1e-15
        for i in range(1, 4):
            assert abs(sv[i]) < 1e-15
    
    def test_rx_gate(self):
        """Test RX gate on V2 simulator."""
        sim = StatevectorSimulatorV2(1)
        sim.rx(0, np.pi)  # Should flip |0⟩ to |1⟩ (up to phase)
        sv = sim.get_statevector()
        
        # |1⟩ amplitude should be -i
        assert abs(sv[0]) < 1e-10
        assert abs(abs(sv[1]) - 1.0) < 1e-10
    
    def test_ry_gate(self):
        """Test RY gate on V2 simulator."""
        sim = StatevectorSimulatorV2(1)
        sim.ry(0, np.pi)  # Should flip |0⟩ to |1⟩
        sv = sim.get_statevector()
        
        assert abs(sv[0]) < 1e-10
        assert abs(abs(sv[1]) - 1.0) < 1e-10
    
    def test_rz_gate(self):
        """Test RZ gate on V2 simulator."""
        sim = StatevectorSimulatorV2(1)
        # RZ on |0⟩ just adds phase
        sim.rz(0, np.pi)
        sv = sim.get_statevector()
        
        # Should still be in |0⟩ (with phase)
        assert abs(abs(sv[0]) - 1.0) < 1e-10
        assert abs(sv[1]) < 1e-10
    
    def test_cnot_gate(self):
        """Test CNOT gate on V2 simulator."""
        sim = StatevectorSimulatorV2(2)
        sim.rx(0, np.pi)  # Put control in |1⟩
        sim.cnot(0, 1)    # Should flip target
        sv = sim.get_statevector()
        
        # Should be in |11⟩ state (index 3)
        assert abs(sv[0]) < 1e-10
        assert abs(sv[1]) < 1e-10
        assert abs(sv[2]) < 1e-10
        assert abs(abs(sv[3]) - 1.0) < 1e-10
    
    def test_expectation_z_all(self):
        """Test Z expectation value."""
        sim = StatevectorSimulatorV2(1)
        
        # |0⟩ state: ⟨Z⟩ = 1
        assert abs(sim.expectation_z_all() - 1.0) < 1e-12
        
        # |1⟩ state: ⟨Z⟩ = -1
        sim.rx(0, np.pi)
        assert abs(sim.expectation_z_all() - (-1.0)) < 1e-10
    
    def test_v2_matches_v1(self):
        """Test that V2 produces same results as V1."""
        from torch_quantum import StatevectorSimulator
        
        n_qubits = 3
        angles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        
        # V1 simulator
        sim_v1 = StatevectorSimulator(n_qubits)
        idx = 0
        for q in range(n_qubits):
            sim_v1.rx(q, angles[idx]); idx += 1
            sim_v1.ry(q, angles[idx]); idx += 1
            sim_v1.rz(q, angles[idx]); idx += 1
        for q in range(n_qubits - 1):
            sim_v1.cnot(q, q + 1)
        sv_v1 = np.array(sim_v1.get_statevector())
        exp_v1 = sim_v1.expectation_z_all()
        
        # V2 simulator
        sim_v2 = StatevectorSimulatorV2(n_qubits)
        idx = 0
        for q in range(n_qubits):
            sim_v2.rx(q, angles[idx]); idx += 1
            sim_v2.ry(q, angles[idx]); idx += 1
            sim_v2.rz(q, angles[idx]); idx += 1
        for q in range(n_qubits - 1):
            sim_v2.cnot(q, q + 1)
        sv_v2 = np.array(sim_v2.get_statevector())
        exp_v2 = sim_v2.expectation_z_all()
        
        np.testing.assert_allclose(sv_v1, sv_v2, atol=1e-12)
        assert abs(exp_v1 - exp_v2) < 1e-12


@pytest.mark.skipif(
    StatevectorSimulatorV2 is None,
    reason="StatevectorSimulatorV2 not available"
)
class TestAdjointRecording:
    """Test adjoint differentiation recording."""
    
    def test_recording_toggle(self):
        """Test start/stop recording."""
        sim = StatevectorSimulatorV2(2)
        
        assert not sim.is_recording()
        sim.start_recording()
        assert sim.is_recording()
        sim.stop_recording()
        assert not sim.is_recording()
    
    def test_adjoint_differentiate(self):
        """Test adjoint differentiation produces gradients."""
        sim = StatevectorSimulatorV2(2)
        sim.start_recording()
        
        # Apply circuit
        sim.rx(0, 0.5)
        sim.ry(0, 0.3)
        sim.rz(1, 0.7)
        sim.cnot(0, 1)
        
        sim.stop_recording()
        
        # Compute gradients
        grads = sim.adjoint_differentiate(1.0)
        
        # Should have 4 entries (rx, ry, rz, cnot - cnot returns 0)
        assert len(grads) == 4
        assert all(isinstance(g, float) for g in grads)


class TestFeatureDetection:
    """Test feature detection functions."""
    
    def test_has_simd_returns_bool(self):
        """has_simd should return a boolean."""
        result = has_simd()
        assert isinstance(result, bool)
    
    def test_has_openmp_returns_bool(self):
        """has_openmp should return a boolean."""
        result = has_openmp()
        assert isinstance(result, bool)


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
