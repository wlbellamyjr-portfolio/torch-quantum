# tests/test_gates_vs_qiskit.py

"""
Verify each gate produces the same statevector as Qiskit.
This is your ground truth—if these fail, nothing else matters.
"""

import pytest
import numpy as np

# Import from torch_quantum (handles C++ vs Python fallback)
from torch_quantum import StatevectorSimulator

# Reference implementation
try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False


@pytest.mark.skipif(not HAS_QISKIT, reason="Qiskit not installed")
class TestGatesVsQiskit:
    """Gate-by-gate comparison with Qiskit."""
    
    @pytest.fixture
    def tolerance(self):
        return 1e-10
    
    def statevector_to_numpy(self, sim):
        """Convert our simulator state to numpy array."""
        sv = sim.get_statevector()
        return np.array(sv)
    
    # === RX Gate ===
    
    @pytest.mark.parametrize("angle", [0, np.pi/4, np.pi/2, np.pi, 3*np.pi/2])
    @pytest.mark.parametrize("n_qubits", [1, 2, 3])
    def test_rx_gate(self, angle, n_qubits, tolerance):
        # Our implementation
        sim = StatevectorSimulator(n_qubits)
        sim.rx(0, angle)
        ours = self.statevector_to_numpy(sim)
        
        # Qiskit reference
        qc = QuantumCircuit(n_qubits)
        qc.rx(angle, 0)
        qiskit_sv = Statevector.from_instruction(qc).data
        
        np.testing.assert_allclose(ours, qiskit_sv, atol=tolerance)
    
    # === RY Gate ===
    
    @pytest.mark.parametrize("angle", [0, np.pi/4, np.pi/2, np.pi, 3*np.pi/2])
    @pytest.mark.parametrize("n_qubits", [1, 2, 3])
    def test_ry_gate(self, angle, n_qubits, tolerance):
        sim = StatevectorSimulator(n_qubits)
        sim.ry(0, angle)
        ours = self.statevector_to_numpy(sim)
        
        qc = QuantumCircuit(n_qubits)
        qc.ry(angle, 0)
        qiskit_sv = Statevector.from_instruction(qc).data
        
        np.testing.assert_allclose(ours, qiskit_sv, atol=tolerance)
    
    # === RZ Gate ===
    
    @pytest.mark.parametrize("angle", [0, np.pi/4, np.pi/2, np.pi, 3*np.pi/2])
    @pytest.mark.parametrize("n_qubits", [1, 2, 3])
    def test_rz_gate(self, angle, n_qubits, tolerance):
        sim = StatevectorSimulator(n_qubits)
        sim.rz(0, angle)
        ours = self.statevector_to_numpy(sim)
        
        qc = QuantumCircuit(n_qubits)
        qc.rz(angle, 0)
        qiskit_sv = Statevector.from_instruction(qc).data
        
        np.testing.assert_allclose(ours, qiskit_sv, atol=tolerance)
    
    # === CNOT Gate ===
    
    @pytest.mark.parametrize("n_qubits", [2, 3, 4])
    def test_cnot_gate(self, n_qubits, tolerance):
        """Test CNOT with control=0, target=1."""
        # Prepare |1⟩ state on control qubit first
        sim = StatevectorSimulator(n_qubits)
        sim.rx(0, np.pi)  # |0⟩ → |1⟩ (up to global phase)
        sim.cnot(0, 1)
        ours = self.statevector_to_numpy(sim)
        
        qc = QuantumCircuit(n_qubits)
        qc.rx(np.pi, 0)
        qc.cx(0, 1)
        qiskit_sv = Statevector.from_instruction(qc).data
        
        # Note: global phase may differ, so compare |amplitudes|
        np.testing.assert_allclose(np.abs(ours), np.abs(qiskit_sv), atol=tolerance)
    
    # === Full Circuit ===
    
    def test_full_variational_circuit(self, tolerance):
        """Test a complete variational layer."""
        n_qubits = 3
        theta = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        
        # Our implementation
        sim = StatevectorSimulator(n_qubits)
        idx = 0
        for q in range(n_qubits):
            sim.rx(q, theta[idx]); idx += 1
            sim.ry(q, theta[idx]); idx += 1
            sim.rz(q, theta[idx]); idx += 1
        for q in range(n_qubits - 1):
            sim.cnot(q, q + 1)
        ours = self.statevector_to_numpy(sim)
        
        # Qiskit reference
        qc = QuantumCircuit(n_qubits)
        idx = 0
        for q in range(n_qubits):
            qc.rx(theta[idx], q); idx += 1
            qc.ry(theta[idx], q); idx += 1
            qc.rz(theta[idx], q); idx += 1
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
        qiskit_sv = Statevector.from_instruction(qc).data
        
        np.testing.assert_allclose(ours, qiskit_sv, atol=tolerance)


class TestExpectationValue:
    """Test expectation value computation (no Qiskit needed)."""
    
    def test_z_expectation_ground_state(self):
        """⟨0|Z|0⟩ = 1 for all qubits in |0⟩."""
        for n_qubits in [1, 2, 3, 4]:
            sim = StatevectorSimulator(n_qubits)
            # All qubits in |0⟩, so Z_all expectation = 1
            exp = sim.expectation_z_all()
            assert abs(exp - 1.0) < 1e-12, f"Expected 1.0, got {exp}"
    
    def test_z_expectation_excited_state(self):
        """Single qubit in |1⟩ should give ⟨Z⟩ = -1."""
        sim = StatevectorSimulator(1)
        sim.rx(0, np.pi)  # |0⟩ → |1⟩
        exp = sim.expectation_z_all()
        assert abs(exp - (-1.0)) < 1e-10, f"Expected -1.0, got {exp}"
    
    def test_z_expectation_superposition(self):
        """Equal superposition should give ⟨Z⟩ ≈ 0."""
        sim = StatevectorSimulator(1)
        sim.ry(0, np.pi / 2)  # |0⟩ → (|0⟩ + |1⟩)/√2
        exp = sim.expectation_z_all()
        assert abs(exp) < 1e-10, f"Expected ~0, got {exp}"
    
    def test_execute_and_measure_z(self):
        """Test the combined execute + measure function."""
        sim = StatevectorSimulator(2)
        theta = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # 2 qubits × 3 params
        
        result = sim.execute_and_measure_z(theta, n_layers=1)
        
        # Just verify it returns a float in valid range
        assert isinstance(result, float)
        assert -1.0 <= result <= 1.0
