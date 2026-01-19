# torch_quantum/_simulator_py.py

"""
Pure Python fallback simulator for testing before C++ is built.

This is SLOW but allows you to:
1. Test the overall architecture
2. Validate the math
3. Run integration tests

Once C++ is built, this is only used as a reference implementation.
"""

import numpy as np
from typing import List, Tuple


class StatevectorSimulatorPython:
    """
    Pure Python statevector simulator.
    
    This matches the C++ API exactly so tests work with either.
    """
    
    def __init__(self, n_qubits: int):
        if n_qubits < 1 or n_qubits > 20:
            raise ValueError(f"n_qubits must be in [1, 20], got {n_qubits}")
        
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits  # 2^n_qubits
        self.statevector = np.zeros(self.dim, dtype=np.complex128)
        self.statevector[0] = 1.0 + 0.0j  # |00...0⟩
    
    def reset(self):
        """Reset to |00...0⟩ state."""
        self.statevector.fill(0.0)
        self.statevector[0] = 1.0 + 0.0j
    
    def _apply_single_qubit_gate(self, qubit: int, gate: np.ndarray):
        """
        Apply 2x2 gate matrix to specified qubit.
        
        gate = [[g00, g01],
                [g10, g11]]
        """
        mask = 1 << qubit
        
        for i in range(self.dim):
            if (i & mask) == 0:
                i0 = i
                i1 = i | mask
                
                a0 = self.statevector[i0]
                a1 = self.statevector[i1]
                
                self.statevector[i0] = gate[0, 0] * a0 + gate[0, 1] * a1
                self.statevector[i1] = gate[1, 0] * a0 + gate[1, 1] * a1
    
    def rx(self, qubit: int, angle: float):
        """
        RX(θ) gate.
        
        Matrix:
            ┌                              ┐
            │  cos(θ/2)    -i·sin(θ/2)    │
            │ -i·sin(θ/2)   cos(θ/2)      │
            └                              ┘
        """
        c = np.cos(angle / 2)
        s = np.sin(angle / 2)
        
        gate = np.array([
            [c, -1j * s],
            [-1j * s, c]
        ], dtype=np.complex128)
        
        self._apply_single_qubit_gate(qubit, gate)
    
    def ry(self, qubit: int, angle: float):
        """
        RY(θ) gate.
        
        Matrix:
            ┌                          ┐
            │ cos(θ/2)    -sin(θ/2)   │
            │ sin(θ/2)     cos(θ/2)   │
            └                          ┘
        """
        c = np.cos(angle / 2)
        s = np.sin(angle / 2)
        
        gate = np.array([
            [c, -s],
            [s, c]
        ], dtype=np.complex128)
        
        self._apply_single_qubit_gate(qubit, gate)
    
    def rz(self, qubit: int, angle: float):
        """
        RZ(θ) gate.
        
        Matrix:
            ┌                      ┐
            │ e^(-iθ/2)    0      │
            │    0      e^(iθ/2)  │
            └                      ┘
        """
        h = angle / 2
        
        gate = np.array([
            [np.exp(-1j * h), 0],
            [0, np.exp(1j * h)]
        ], dtype=np.complex128)
        
        self._apply_single_qubit_gate(qubit, gate)
    
    def cnot(self, control: int, target: int):
        """
        CNOT gate: flip target if control is |1⟩.
        """
        c_mask = 1 << control
        t_mask = 1 << target
        
        for i in range(self.dim):
            # Swap when control=1 and target=0
            if (i & c_mask) != 0 and (i & t_mask) == 0:
                j = i | t_mask
                self.statevector[i], self.statevector[j] = \
                    self.statevector[j], self.statevector[i]
    
    def expectation_z_all(self) -> float:
        """
        Compute ⟨Z⊗Z⊗...⊗Z⟩ (Z on all qubits).
        
        Eigenvalue of |i⟩ is (-1)^popcount(i).
        """
        result = 0.0
        
        for i in range(self.dim):
            prob = np.abs(self.statevector[i]) ** 2
            parity = bin(i).count('1') % 2
            result += prob if parity == 0 else -prob
        
        return result
    
    def execute_and_measure_z(self, theta: List[float], n_layers: int) -> float:
        """
        Execute variational circuit and measure Z expectation.
        
        Circuit structure per layer:
            - RX, RY, RZ on each qubit
            - CNOT cascade for entanglement
        """
        idx = 0
        
        for layer in range(n_layers):
            # Rotation layer
            for q in range(self.n_qubits):
                self.rx(q, theta[idx]); idx += 1
                self.ry(q, theta[idx]); idx += 1
                self.rz(q, theta[idx]); idx += 1
            
            # Entangling layer
            for q in range(self.n_qubits - 1):
                self.cnot(q, q + 1)
        
        return self.expectation_z_all()
    
    def get_statevector(self) -> List[complex]:
        """Return copy of statevector as list (matches C++ API)."""
        return self.statevector.tolist()


def quantum_expectation_z_parameter_shift_python(theta, n_qubits: int, n_layers: int):
    """
    Pure Python parameter-shift gradient computation.
    
    This is the reference implementation for testing.
    """
    import torch
    
    theta_np = theta.detach().cpu().numpy().astype(np.float64)
    n_params = len(theta_np)
    
    shift = np.pi / 2
    grad = np.zeros(n_params, dtype=np.float64)
    
    sim = StatevectorSimulatorPython(n_qubits)
    
    for i in range(n_params):
        # f(θ + π/2)
        theta_plus = theta_np.copy()
        theta_plus[i] += shift
        sim.reset()
        f_plus = sim.execute_and_measure_z(theta_plus.tolist(), n_layers)
        
        # f(θ - π/2)
        theta_minus = theta_np.copy()
        theta_minus[i] -= shift
        sim.reset()
        f_minus = sim.execute_and_measure_z(theta_minus.tolist(), n_layers)
        
        grad[i] = (f_plus - f_minus) / 2
    
    return torch.from_numpy(grad).to(theta.dtype).to(theta.device)


# Alias to match C++ naming
StatevectorSimulator = StatevectorSimulatorPython
quantum_expectation_z_parameter_shift = quantum_expectation_z_parameter_shift_python
