# tests/test_simulator_gates.py

"""
Test simulator gates without Qiskit dependency.
These tests verify internal consistency and known mathematical properties.
"""

import pytest
import numpy as np

# Import from torch_quantum (handles C++ vs Python fallback)
from torch_quantum import StatevectorSimulator


class TestSimulatorBasics:
    """Basic simulator functionality."""
    
    def test_initialization(self):
        """Simulator should initialize to |0...0⟩ state."""
        for n_qubits in [1, 2, 3, 4, 5, 6]:
            sim = StatevectorSimulator(n_qubits)
            sv = sim.get_statevector()
            
            # First amplitude should be 1, rest should be 0
            assert abs(sv[0] - 1.0) < 1e-15
            for i in range(1, len(sv)):
                assert abs(sv[i]) < 1e-15
    
    def test_reset(self):
        """Reset should return to |0...0⟩ state."""
        sim = StatevectorSimulator(2)
        
        # Apply some gates
        sim.rx(0, 0.5)
        sim.ry(1, 0.7)
        
        # Verify state changed
        sv = sim.get_statevector()
        assert abs(sv[0] - 1.0) > 0.01
        
        # Reset
        sim.reset()
        
        # Verify back to |0...0⟩
        sv = sim.get_statevector()
        assert abs(sv[0] - 1.0) < 1e-15
    
    def test_statevector_normalization(self):
        """Statevector should remain normalized after gates."""
        sim = StatevectorSimulator(3)
        
        # Apply random gates
        np.random.seed(42)
        for q in range(3):
            sim.rx(q, np.random.rand() * np.pi)
            sim.ry(q, np.random.rand() * np.pi)
            sim.rz(q, np.random.rand() * np.pi)
        
        sim.cnot(0, 1)
        sim.cnot(1, 2)
        
        # Check normalization
        sv = np.array(sim.get_statevector())
        norm = np.sum(np.abs(sv) ** 2)
        
        assert abs(norm - 1.0) < 1e-12


class TestGateMathematics:
    """Test mathematical properties of gates."""
    
    def test_rx_identity_at_zero(self):
        """RX(0) should be identity."""
        sim = StatevectorSimulator(1)
        sim.rx(0, 0.0)
        
        sv = sim.get_statevector()
        assert abs(sv[0] - 1.0) < 1e-15
        assert abs(sv[1]) < 1e-15
    
    def test_rx_full_rotation(self):
        """RX(2π) should return to original state (up to global phase)."""
        sim = StatevectorSimulator(1)
        sim.rx(0, 2 * np.pi)
        
        sv = sim.get_statevector()
        # RX(2π) = -I, so we get -|0⟩
        assert abs(abs(sv[0]) - 1.0) < 1e-12
        assert abs(sv[1]) < 1e-12
    
    def test_rx_pi_flips_state(self):
        """RX(π) should flip |0⟩ to |1⟩ (up to global phase)."""
        sim = StatevectorSimulator(1)
        sim.rx(0, np.pi)
        
        sv = sim.get_statevector()
        # RX(π)|0⟩ = -i|1⟩
        assert abs(sv[0]) < 1e-12
        assert abs(abs(sv[1]) - 1.0) < 1e-12
    
    def test_ry_pi_over_2_creates_superposition(self):
        """RY(π/2)|0⟩ should create equal superposition."""
        sim = StatevectorSimulator(1)
        sim.ry(0, np.pi / 2)
        
        sv = sim.get_statevector()
        # RY(π/2)|0⟩ = (|0⟩ + |1⟩)/√2
        expected = 1.0 / np.sqrt(2)
        
        assert abs(abs(sv[0]) - expected) < 1e-12
        assert abs(abs(sv[1]) - expected) < 1e-12
    
    def test_rz_phase_gate(self):
        """RZ should only affect phase, not probabilities from |0⟩."""
        sim = StatevectorSimulator(1)
        sim.rz(0, 1.234)
        
        sv = sim.get_statevector()
        # From |0⟩, RZ only adds a phase to |0⟩ component
        assert abs(abs(sv[0]) - 1.0) < 1e-12
        assert abs(sv[1]) < 1e-12
    
    def test_cnot_entangles(self):
        """CNOT should create entanglement from product state."""
        sim = StatevectorSimulator(2)
        
        # Create |+⟩ on qubit 0
        sim.ry(0, np.pi / 2)  # |0⟩ → (|0⟩ + |1⟩)/√2
        
        # Apply CNOT
        sim.cnot(0, 1)
        
        # Should create Bell state (|00⟩ + |11⟩)/√2
        sv = sim.get_statevector()
        expected = 1.0 / np.sqrt(2)
        
        assert abs(abs(sv[0]) - expected) < 1e-12  # |00⟩
        assert abs(sv[1]) < 1e-12                   # |01⟩
        assert abs(sv[2]) < 1e-12                   # |10⟩
        assert abs(abs(sv[3]) - expected) < 1e-12  # |11⟩
    
    def test_gate_on_different_qubits(self):
        """Gates should only affect their target qubit."""
        sim = StatevectorSimulator(2)
        
        # Apply RX only to qubit 1
        sim.rx(1, np.pi / 2)
        
        sv = sim.get_statevector()
        
        # Qubit 0 should still be in |0⟩
        # Qubit ordering: index i has qubit 0 = (i & 1), qubit 1 = (i >> 1) & 1
        # States where qubit 0 = 0: indices 0 and 2 (binary: 00 and 10)
        prob_q0_is_0 = abs(sv[0])**2 + abs(sv[2])**2
        
        assert abs(prob_q0_is_0 - 1.0) < 1e-12, f"Expected 1.0, got {prob_q0_is_0}"


class TestExpectationValues:
    """Test expectation value calculations."""
    
    def test_z_range(self):
        """Z expectation should always be in [-1, 1]."""
        sim = StatevectorSimulator(3)
        
        np.random.seed(42)
        for _ in range(20):
            sim.reset()
            # Random circuit
            for q in range(3):
                sim.rx(q, np.random.rand() * 2 * np.pi)
                sim.ry(q, np.random.rand() * 2 * np.pi)
            
            exp = sim.expectation_z_all()
            assert -1.0 <= exp <= 1.0, f"Expectation {exp} out of range"
    
    def test_z_known_values(self):
        """Test Z expectation for known states."""
        sim = StatevectorSimulator(1)
        
        # |0⟩ → ⟨Z⟩ = 1
        assert abs(sim.expectation_z_all() - 1.0) < 1e-12
        
        # |1⟩ → ⟨Z⟩ = -1
        sim.reset()
        sim.rx(0, np.pi)  # Flip to |1⟩
        assert abs(sim.expectation_z_all() - (-1.0)) < 1e-10
        
        # |+⟩ → ⟨Z⟩ = 0
        sim.reset()
        sim.ry(0, np.pi / 2)
        assert abs(sim.expectation_z_all()) < 1e-10


class TestMultiQubit:
    """Test multi-qubit scenarios."""
    
    @pytest.mark.parametrize("n_qubits", [2, 3, 4, 5, 6])
    def test_different_qubit_counts(self, n_qubits):
        """Test simulator works for various qubit counts."""
        sim = StatevectorSimulator(n_qubits)
        
        # Apply a simple circuit
        for q in range(n_qubits):
            sim.rx(q, 0.1 * (q + 1))
        
        if n_qubits > 1:
            sim.cnot(0, 1)
        
        # Verify state is valid
        sv = np.array(sim.get_statevector())
        norm = np.sum(np.abs(sv) ** 2)
        assert abs(norm - 1.0) < 1e-12
        
        # Verify dimension
        assert len(sv) == 2 ** n_qubits
    
    def test_cnot_all_pairs(self):
        """Test CNOT between different qubit pairs."""
        sim = StatevectorSimulator(4)
        
        # Test all adjacent pairs
        for control in range(3):
            target = control + 1
            
            sim.reset()
            sim.rx(control, np.pi)  # Set control to |1⟩
            sim.cnot(control, target)
            
            # Verify target was flipped
            sv = sim.get_statevector()
            # State should have both control and target as |1⟩
            expected_idx = (1 << control) | (1 << target)
            
            assert abs(abs(sv[expected_idx]) - 1.0) < 1e-10
