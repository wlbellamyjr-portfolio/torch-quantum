// torch_quantum/csrc/simulator_simd.h

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <memory>
#include "simd/simd_ops.h"

namespace tq {

/**
 * SIMD-optimized statevector simulator with split memory layout.
 * 
 * Memory: O(2^n) doubles for real + O(2^n) for imag = O(2^(n+1)) total
 * 
 * Qubit limits (approximate, 64GB RAM):
 *   - 20 qubits: 16 MB
 *   - 25 qubits: 512 MB
 *   - 30 qubits: 16 GB
 */
class SimdStatevectorSimulator {
public:
    explicit SimdStatevectorSimulator(int n_qubits);
    ~SimdStatevectorSimulator();
    
    // Prevent copies (owns aligned memory)
    SimdStatevectorSimulator(const SimdStatevectorSimulator&) = delete;
    SimdStatevectorSimulator& operator=(const SimdStatevectorSimulator&) = delete;
    
    // Move is allowed
    SimdStatevectorSimulator(SimdStatevectorSimulator&&) noexcept;
    SimdStatevectorSimulator& operator=(SimdStatevectorSimulator&&) noexcept;
    
    // === Gate Operations ===
    
    /**
     * RX(θ) gate.
     * 
     * Matrix:
     *   ┌                              ┐
     *   │  cos(θ/2)    -i·sin(θ/2)    │
     *   │ -i·sin(θ/2)   cos(θ/2)      │
     *   └                              ┘
     */
    void rx(int qubit, double angle);
    
    /**
     * RY(θ) gate.
     * 
     * Matrix:
     *   ┌                          ┐
     *   │ cos(θ/2)    -sin(θ/2)   │
     *   │ sin(θ/2)     cos(θ/2)   │
     *   └                          ┘
     */
    void ry(int qubit, double angle);
    
    /**
     * RZ(θ) gate.
     * 
     * Matrix:
     *   ┌                      ┐
     *   │ e^(-iθ/2)    0      │
     *   │    0      e^(iθ/2)  │
     *   └                      ┘
     */
    void rz(int qubit, double angle);
    
    /**
     * CNOT (Controlled-X) gate.
     */
    void cnot(int control, int target);
    
    // === Measurement ===
    
    /**
     * Expectation value of Z⊗Z⊗...⊗Z.
     * 
     * ⟨Z_all⟩ = Σᵢ |αᵢ|² · (-1)^popcount(i)
     */
    double expectation_z_all() const;
    
    // === State Management ===
    
    void reset();
    
    /**
     * Copy current state (for checkpointing in adjoint).
     */
    std::pair<std::vector<double>, std::vector<double>> copy_state() const;
    
    /**
     * Restore state from checkpoint.
     */
    void restore_state(const std::vector<double>& real, 
                       const std::vector<double>& imag);
    
    // === Accessors ===
    
    int n_qubits() const { return n_qubits_; }
    int64_t dim() const { return dim_; }
    
    const double* real_ptr() const { return real_; }
    const double* imag_ptr() const { return imag_; }
    double* real_ptr() { return real_; }
    double* imag_ptr() { return imag_; }
    
private:
    int n_qubits_;
    int64_t dim_;
    
    // Aligned memory for SIMD
    double* real_;
    double* imag_;
    
    void apply_single_qubit_gate(
        int qubit,
        double g00_r, double g00_i,
        double g01_r, double g01_i,
        double g10_r, double g10_i,
        double g11_r, double g11_i
    );
    
    static double* allocate_aligned(size_t n);
    static void free_aligned(double* ptr);
};

}  // namespace tq
