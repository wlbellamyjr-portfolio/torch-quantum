// torch_quantum/csrc/simulator.cpp

#include "simulator.h"
#include <bit>  // For std::popcount (C++20) or use __builtin_popcountll

namespace tq {

StatevectorSimulator::StatevectorSimulator(int n_qubits)
    : n_qubits_(n_qubits), dim_(1LL << n_qubits) {
    
    if (n_qubits < 1 || n_qubits > 28) {
        throw std::invalid_argument(
            "n_qubits must be in [1, 28], got " + std::to_string(n_qubits)
        );
    }
    
    // Allocate statevector
    statevector_.resize(dim_, {0.0, 0.0});
    
    // Initialize to |0...0⟩
    statevector_[0] = {1.0, 0.0};
}

void StatevectorSimulator::reset() {
    // Zero all amplitudes
    std::fill(statevector_.begin(), statevector_.end(), std::complex<double>{0.0, 0.0});
    
    // Set |0...0⟩ to 1
    statevector_[0] = {1.0, 0.0};
}

void StatevectorSimulator::apply_single_qubit_gate(
    int qubit,
    std::complex<double> g00,
    std::complex<double> g01,
    std::complex<double> g10,
    std::complex<double> g11
) {
    const int64_t mask = 1LL << qubit;
    
    /*
     * For each pair of indices (i0, i1) where:
     *   - i0 has qubit bit = 0
     *   - i1 has qubit bit = 1
     *   - i1 = i0 | mask
     * 
     * Apply the gate:
     *   |ψ'[i0]⟩ = g00·|ψ[i0]⟩ + g01·|ψ[i1]⟩
     *   |ψ'[i1]⟩ = g10·|ψ[i0]⟩ + g11·|ψ[i1]⟩
     */
    
    for (int64_t i = 0; i < dim_; ++i) {
        // Only process indices where the qubit bit is 0
        if ((i & mask) == 0) {
            const int64_t i0 = i;
            const int64_t i1 = i | mask;
            
            const auto a0 = statevector_[i0];
            const auto a1 = statevector_[i1];
            
            statevector_[i0] = g00 * a0 + g01 * a1;
            statevector_[i1] = g10 * a0 + g11 * a1;
        }
    }
}

void StatevectorSimulator::rx(int qubit, double angle) {
    /*
     * RX(θ):
     *   g00 = cos(θ/2)
     *   g01 = -i·sin(θ/2)
     *   g10 = -i·sin(θ/2)
     *   g11 = cos(θ/2)
     */
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(
        qubit,
        {c, 0.0},      // g00 = cos(θ/2)
        {0.0, -s},     // g01 = -i·sin(θ/2)
        {0.0, -s},     // g10 = -i·sin(θ/2)
        {c, 0.0}       // g11 = cos(θ/2)
    );
}

void StatevectorSimulator::ry(int qubit, double angle) {
    /*
     * RY(θ):
     *   g00 = cos(θ/2)
     *   g01 = -sin(θ/2)
     *   g10 = sin(θ/2)
     *   g11 = cos(θ/2)
     */
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(
        qubit,
        {c, 0.0},      // g00 = cos(θ/2)
        {-s, 0.0},     // g01 = -sin(θ/2)
        {s, 0.0},      // g10 = sin(θ/2)
        {c, 0.0}       // g11 = cos(θ/2)
    );
}

void StatevectorSimulator::rz(int qubit, double angle) {
    /*
     * RZ(θ):
     *   g00 = e^(-iθ/2)
     *   g01 = 0
     *   g10 = 0
     *   g11 = e^(iθ/2)
     */
    const double h = angle / 2.0;
    
    apply_single_qubit_gate(
        qubit,
        {std::cos(-h), std::sin(-h)},  // g00 = e^(-iθ/2)
        {0.0, 0.0},                     // g01 = 0
        {0.0, 0.0},                     // g10 = 0
        {std::cos(h), std::sin(h)}      // g11 = e^(iθ/2)
    );
}

void StatevectorSimulator::cnot(int control, int target) {
    const int64_t c_mask = 1LL << control;
    const int64_t t_mask = 1LL << target;
    
    /*
     * CNOT swaps amplitudes where control=1 and target differs.
     * 
     * For each index i where control=1 and target=0:
     *   swap(statevector[i], statevector[i | t_mask])
     */
    
    for (int64_t i = 0; i < dim_; ++i) {
        // Only process where control=1 and target=0
        if ((i & c_mask) != 0 && (i & t_mask) == 0) {
            const int64_t j = i | t_mask;
            std::swap(statevector_[i], statevector_[j]);
        }
    }
}

double StatevectorSimulator::expectation_z_all() const {
    /*
     * ⟨Z_all⟩ = Σᵢ |αᵢ|² · (-1)^popcount(i)
     * 
     * popcount(i) = number of 1 bits in i
     * Eigenvalue is +1 for even parity, -1 for odd parity
     */
    double result = 0.0;
    
    for (int64_t i = 0; i < dim_; ++i) {
        const double prob = std::norm(statevector_[i]);  // |α|²
        
        // Count number of 1 bits (parity)
        // Use compiler builtin for efficiency
        const int parity = __builtin_popcountll(static_cast<unsigned long long>(i)) % 2;
        
        result += (parity == 0) ? prob : -prob;
    }
    
    return result;
}

std::vector<std::complex<double>> StatevectorSimulator::get_statevector() const {
    return statevector_;
}

}  // namespace tq
