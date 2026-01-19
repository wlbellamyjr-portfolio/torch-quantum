// torch_quantum/csrc/simulator.h

#pragma once

#include <complex>
#include <vector>
#include <cstdint>
#include <cmath>
#include <stdexcept>

namespace tq {

/**
 * Statevector quantum simulator.
 * 
 * Memory: O(2^n) complex doubles = O(2^(n+4)) bytes
 * 
 * Qubit limits (approximate):
 *   - 6 qubits:   1 KB
 *   - 10 qubits:  16 KB
 *   - 20 qubits:  16 MB
 *   - 30 qubits:  16 GB
 */
class StatevectorSimulator {
public:
    explicit StatevectorSimulator(int n_qubits);
    
    // === Gate Operations ===
    
    /**
     * RX(θ) gate on specified qubit.
     * 
     * Matrix:
     *   ┌                              ┐
     *   │  cos(θ/2)    -i·sin(θ/2)    │
     *   │ -i·sin(θ/2)   cos(θ/2)      │
     *   └                              ┘
     * 
     * Element mapping:
     *   g00 = cos(θ/2)           (real)
     *   g01 = -i·sin(θ/2)        (pure imaginary, negative)
     *   g10 = -i·sin(θ/2)        (pure imaginary, negative)
     *   g11 = cos(θ/2)           (real)
     */
    void rx(int qubit, double angle);
    
    /**
     * RY(θ) gate on specified qubit.
     * 
     * Matrix:
     *   ┌                          ┐
     *   │ cos(θ/2)    -sin(θ/2)   │
     *   │ sin(θ/2)     cos(θ/2)   │
     *   └                          ┘
     * 
     * Element mapping:
     *   g00 = cos(θ/2)    (real)
     *   g01 = -sin(θ/2)   (real, negative)
     *   g10 = sin(θ/2)    (real)
     *   g11 = cos(θ/2)    (real)
     */
    void ry(int qubit, double angle);
    
    /**
     * RZ(θ) gate on specified qubit.
     * 
     * Matrix:
     *   ┌                      ┐
     *   │ e^(-iθ/2)    0      │
     *   │    0      e^(iθ/2)  │
     *   └                      ┘
     * 
     * Element mapping:
     *   g00 = e^(-iθ/2) = cos(-θ/2) + i·sin(-θ/2)
     *   g01 = 0
     *   g10 = 0
     *   g11 = e^(iθ/2)  = cos(θ/2) + i·sin(θ/2)
     */
    void rz(int qubit, double angle);
    
    /**
     * CNOT (Controlled-X) gate.
     * 
     * Flips target qubit if control qubit is |1⟩.
     */
    void cnot(int control, int target);
    
    // === Measurement ===
    
    /**
     * Expectation value of Z⊗Z⊗...⊗Z (Z on all qubits).
     * 
     * ⟨Z_all⟩ = Σᵢ |αᵢ|² · (-1)^popcount(i)
     * 
     * where popcount(i) is the number of 1 bits in i.
     */
    double expectation_z_all() const;
    
    // === State Management ===
    
    /**
     * Reset to |0...0⟩ state.
     */
    void reset();
    
    /**
     * Get copy of statevector (for testing/debugging).
     */
    std::vector<std::complex<double>> get_statevector() const;
    
    // === Accessors ===
    
    int n_qubits() const { return n_qubits_; }
    int64_t dim() const { return dim_; }
    
private:
    int n_qubits_;
    int64_t dim_;  // 2^n_qubits
    std::vector<std::complex<double>> statevector_;
    
    /**
     * Apply arbitrary 2x2 gate to specified qubit.
     * 
     * Gate matrix:
     *   ┌           ┐
     *   │ g00  g01  │
     *   │ g10  g11  │
     *   └           ┘
     */
    void apply_single_qubit_gate(
        int qubit,
        std::complex<double> g00,
        std::complex<double> g01,
        std::complex<double> g10,
        std::complex<double> g11
    );
};

}  // namespace tq
