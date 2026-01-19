// torch_quantum/csrc/simulator_v2.h
// Phase 2: SIMD vectorization, OpenMP threading, adjoint differentiation

#pragma once

#include <complex>
#include <vector>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <memory>
#include <functional>

// SIMD detection - can be disabled with TQ_NO_SIMD
#if defined(__AVX2__) && !defined(TQ_NO_SIMD)
    #define TQ_USE_AVX2 1
    #include <immintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(TQ_NO_SIMD)
    #define TQ_USE_NEON 1
    #include <arm_neon.h>
#endif

// OpenMP detection - can be disabled with TQ_NO_OPENMP
#if defined(_OPENMP) && !defined(TQ_NO_OPENMP)
    #include <omp.h>
    #define TQ_USE_OPENMP 1
#endif

namespace tq {

// Forward declarations
class GateOperation;

/**
 * Phase 2 Statevector Simulator
 * 
 * Enhancements over Phase 1:
 * - SIMD-vectorized gate application (AVX2/NEON)
 * - OpenMP parallelization for large statevectors
 * - Adjoint differentiation support
 * - Gate operation recording for gradient computation
 */
class StatevectorSimulatorV2 {
public:
    explicit StatevectorSimulatorV2(int n_qubits);
    ~StatevectorSimulatorV2();
    
    // === Gate Operations ===
    void rx(int qubit, double angle);
    void ry(int qubit, double angle);
    void rz(int qubit, double angle);
    void cnot(int control, int target);
    
    // === Measurement ===
    double expectation_z_all() const;
    
    // === State Management ===
    void reset();
    std::vector<std::complex<double>> get_statevector() const;
    void set_statevector(const std::vector<std::complex<double>>& sv);
    
    // === Adjoint Differentiation ===
    
    /**
     * Enable recording of gate operations for adjoint differentiation.
     * Must be called before executing the circuit.
     */
    void start_recording();
    
    /**
     * Stop recording and return the recorded operations.
     */
    void stop_recording();
    
    /**
     * Check if recording is enabled.
     */
    bool is_recording() const { return recording_; }
    
    /**
     * Compute gradients using adjoint differentiation.
     * 
     * This is O(1) in the number of parameters (vs O(N) for parameter-shift).
     * 
     * Algorithm:
     * 1. Forward pass: record all operations, save final state |ψ⟩
     * 2. Initialize adjoint state |λ⟩ = ∂L/∂⟨O⟩ · O|ψ⟩ (for observable O)
     * 3. Backward pass: for each gate G with parameter θ:
     *    - Apply G† to |ψ⟩ (reverse state)
     *    - Compute ∂⟨O⟩/∂θ = 2·Re(⟨λ|∂G/∂θ|ψ⟩)
     *    - Apply G† to |λ⟩ (reverse adjoint)
     * 
     * @param grad_output Gradient from loss (∂L/∂⟨O⟩)
     * @return Vector of gradients for each recorded parameter
     */
    std::vector<double> adjoint_differentiate(double grad_output);
    
    // === Accessors ===
    int n_qubits() const { return n_qubits_; }
    int64_t dim() const { return dim_; }
    
    // === Configuration ===
    static void set_num_threads(int n);
    static int get_num_threads();
    
private:
    int n_qubits_;
    int64_t dim_;  // 2^n_qubits
    
    // Aligned memory for SIMD
    std::vector<std::complex<double>> statevector_;
    
    // Recording for adjoint differentiation
    bool recording_ = false;
    std::vector<std::unique_ptr<GateOperation>> recorded_ops_;
    
    // Parallelization threshold (use OpenMP for dim > this)
    static constexpr int64_t PARALLEL_THRESHOLD = 1024;  // 10 qubits
    
    // === Internal Gate Application ===
    
    // Standard implementation
    void apply_single_qubit_gate_standard(
        int qubit,
        std::complex<double> g00, std::complex<double> g01,
        std::complex<double> g10, std::complex<double> g11
    );
    
    // SIMD-optimized implementation
    void apply_single_qubit_gate_simd(
        int qubit,
        std::complex<double> g00, std::complex<double> g01,
        std::complex<double> g10, std::complex<double> g11
    );
    
    // Dispatcher
    void apply_single_qubit_gate(
        int qubit,
        std::complex<double> g00, std::complex<double> g01,
        std::complex<double> g10, std::complex<double> g11
    );
    
    // CNOT implementations
    void apply_cnot_standard(int control, int target);
    void apply_cnot_simd(int control, int target);
    
    // === Adjoint Helpers ===
    void apply_gate_adjoint(const GateOperation& op);
    double compute_parameter_gradient(const GateOperation& op,
                                      const std::vector<std::complex<double>>& lambda);
};


/**
 * Abstract base class for recorded gate operations.
 */
class GateOperation {
public:
    enum class Type { RX, RY, RZ, CNOT };
    
    Type type;
    int qubit;
    int target_qubit;  // For CNOT
    double angle;
    int param_index;   // Index in parameter array (-1 if not parameterized)
    
    GateOperation(Type t, int q, double a, int idx)
        : type(t), qubit(q), target_qubit(-1), angle(a), param_index(idx) {}
    
    GateOperation(Type t, int control, int target)
        : type(t), qubit(control), target_qubit(target), angle(0), param_index(-1) {}
    
    virtual ~GateOperation() = default;
    
    bool is_parameterized() const { return param_index >= 0; }
};


/**
 * Batch simulator for parallel execution of multiple circuits.
 */
class BatchSimulator {
public:
    /**
     * Execute multiple circuits in parallel.
     * 
     * @param theta Batched parameters [batch_size, n_params]
     * @param n_qubits Number of qubits
     * @param n_layers Number of variational layers
     * @return Results [batch_size]
     */
    static std::vector<double> execute_batch(
        const std::vector<std::vector<double>>& theta,
        int n_qubits,
        int n_layers
    );
    
    /**
     * Compute gradients for a batch using adjoint differentiation.
     * 
     * @param theta Batched parameters [batch_size, n_params]
     * @param grad_outputs Gradient from loss [batch_size]
     * @param n_qubits Number of qubits
     * @param n_layers Number of variational layers
     * @return Gradients [batch_size, n_params]
     */
    static std::vector<std::vector<double>> adjoint_batch(
        const std::vector<std::vector<double>>& theta,
        const std::vector<double>& grad_outputs,
        int n_qubits,
        int n_layers
    );
};

}  // namespace tq
