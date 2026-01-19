// torch_quantum/csrc/simulator_v2.cpp
// Phase 2: SIMD vectorization, OpenMP threading, adjoint differentiation

#include "simulator_v2.h"
#include <algorithm>
#include <numeric>
#include <cstring>

namespace tq {

// === Static Configuration ===

static int g_num_threads = 0;  // 0 = auto-detect

void StatevectorSimulatorV2::set_num_threads(int n) {
    g_num_threads = n;
#ifdef TQ_USE_OPENMP
    if (n > 0) {
        omp_set_num_threads(n);
    }
#endif
}

int StatevectorSimulatorV2::get_num_threads() {
#ifdef TQ_USE_OPENMP
    return g_num_threads > 0 ? g_num_threads : omp_get_max_threads();
#else
    return 1;
#endif
}

// === Constructor/Destructor ===

StatevectorSimulatorV2::StatevectorSimulatorV2(int n_qubits)
    : n_qubits_(n_qubits), dim_(int64_t(1) << n_qubits) {
    if (n_qubits < 1 || n_qubits > 28) {
        throw std::invalid_argument(
            "n_qubits must be in [1, 28], got " + std::to_string(n_qubits)
        );
    }
    statevector_.resize(dim_, {0.0, 0.0});
    statevector_[0] = {1.0, 0.0};  // |0...0⟩
}

StatevectorSimulatorV2::~StatevectorSimulatorV2() = default;

// === State Management ===

void StatevectorSimulatorV2::reset() {
    std::fill(statevector_.begin(), statevector_.end(), std::complex<double>(0.0, 0.0));
    statevector_[0] = {1.0, 0.0};
    recorded_ops_.clear();
}

std::vector<std::complex<double>> StatevectorSimulatorV2::get_statevector() const {
    return statevector_;
}

void StatevectorSimulatorV2::set_statevector(const std::vector<std::complex<double>>& sv) {
    if (static_cast<int64_t>(sv.size()) != dim_) {
        throw std::invalid_argument("Statevector size mismatch");
    }
    statevector_ = sv;
}

// === Recording for Adjoint Differentiation ===

void StatevectorSimulatorV2::start_recording() {
    recording_ = true;
    recorded_ops_.clear();
}

void StatevectorSimulatorV2::stop_recording() {
    recording_ = false;
}

// === Gate Dispatcher ===

void StatevectorSimulatorV2::apply_single_qubit_gate(
    int qubit,
    std::complex<double> g00, std::complex<double> g01,
    std::complex<double> g10, std::complex<double> g11
) {
    // For small qubit indices, SIMD may not help
#if defined(TQ_USE_AVX2)
    if (qubit >= 2 && dim_ >= 8) {
        apply_single_qubit_gate_simd(qubit, g00, g01, g10, g11);
        return;
    }
#elif defined(TQ_USE_NEON)
    if (qubit >= 1 && dim_ >= 4) {
        apply_single_qubit_gate_simd(qubit, g00, g01, g10, g11);
        return;
    }
#endif
    apply_single_qubit_gate_standard(qubit, g00, g01, g10, g11);
}

// === Standard (Scalar) Gate Implementation ===

void StatevectorSimulatorV2::apply_single_qubit_gate_standard(
    int qubit,
    std::complex<double> g00, std::complex<double> g01,
    std::complex<double> g10, std::complex<double> g11
) {
    const int64_t stride = int64_t(1) << qubit;
    
#ifdef TQ_USE_OPENMP
    const bool use_parallel = dim_ >= PARALLEL_THRESHOLD;
    #pragma omp parallel for if(use_parallel) schedule(static)
#endif
    for (int64_t block = 0; block < dim_; block += stride * 2) {
        for (int64_t j = 0; j < stride; ++j) {
            const int64_t idx0 = block + j;
            const int64_t idx1 = idx0 + stride;
            
            const auto a0 = statevector_[idx0];
            const auto a1 = statevector_[idx1];
            
            statevector_[idx0] = g00 * a0 + g01 * a1;
            statevector_[idx1] = g10 * a0 + g11 * a1;
        }
    }
}

// === SIMD Gate Implementations ===

#ifdef TQ_USE_AVX2
void StatevectorSimulatorV2::apply_single_qubit_gate_simd(
    int qubit,
    std::complex<double> g00, std::complex<double> g01,
    std::complex<double> g10, std::complex<double> g11
) {
    const int64_t stride = int64_t(1) << qubit;
    
    // AVX2 processes 4 doubles = 2 complex numbers at once
    const __m256d g00_re = _mm256_set1_pd(g00.real());
    const __m256d g00_im = _mm256_set1_pd(g00.imag());
    const __m256d g01_re = _mm256_set1_pd(g01.real());
    const __m256d g01_im = _mm256_set1_pd(g01.imag());
    const __m256d g10_re = _mm256_set1_pd(g10.real());
    const __m256d g10_im = _mm256_set1_pd(g10.imag());
    const __m256d g11_re = _mm256_set1_pd(g11.real());
    const __m256d g11_im = _mm256_set1_pd(g11.imag());
    
#ifdef TQ_USE_OPENMP
    const bool use_parallel = dim_ >= PARALLEL_THRESHOLD;
    #pragma omp parallel for if(use_parallel) schedule(static)
#endif
    for (int64_t block = 0; block < dim_; block += stride * 2) {
        // Process 2 complex numbers at a time
        int64_t j = 0;
        for (; j + 1 < stride; j += 2) {
            const int64_t idx0 = block + j;
            const int64_t idx1 = idx0 + stride;
            
            double* ptr0 = reinterpret_cast<double*>(&statevector_[idx0]);
            double* ptr1 = reinterpret_cast<double*>(&statevector_[idx1]);
            
            // Load [re0, im0, re1, im1]
            __m256d a0 = _mm256_loadu_pd(ptr0);
            __m256d a1 = _mm256_loadu_pd(ptr1);
            
            // Shuffle for multiplication
            __m256d a0_re = _mm256_shuffle_pd(a0, a0, 0b0000);
            __m256d a0_im = _mm256_shuffle_pd(a0, a0, 0b1111);
            __m256d a1_re = _mm256_shuffle_pd(a1, a1, 0b0000);
            __m256d a1_im = _mm256_shuffle_pd(a1, a1, 0b1111);
            
            // g00 * a0
            __m256d t0_re = _mm256_sub_pd(_mm256_mul_pd(g00_re, a0_re), 
                                         _mm256_mul_pd(g00_im, a0_im));
            __m256d t0_im = _mm256_add_pd(_mm256_mul_pd(g00_re, a0_im),
                                         _mm256_mul_pd(g00_im, a0_re));
            
            // g01 * a1
            __m256d t1_re = _mm256_sub_pd(_mm256_mul_pd(g01_re, a1_re),
                                         _mm256_mul_pd(g01_im, a1_im));
            __m256d t1_im = _mm256_add_pd(_mm256_mul_pd(g01_re, a1_im),
                                         _mm256_mul_pd(g01_im, a1_re));
            
            // new0 = g00*a0 + g01*a1
            __m256d new0_re = _mm256_add_pd(t0_re, t1_re);
            __m256d new0_im = _mm256_add_pd(t0_im, t1_im);
            
            // g10 * a0
            __m256d t2_re = _mm256_sub_pd(_mm256_mul_pd(g10_re, a0_re),
                                         _mm256_mul_pd(g10_im, a0_im));
            __m256d t2_im = _mm256_add_pd(_mm256_mul_pd(g10_re, a0_im),
                                         _mm256_mul_pd(g10_im, a0_re));
            
            // g11 * a1
            __m256d t3_re = _mm256_sub_pd(_mm256_mul_pd(g11_re, a1_re),
                                         _mm256_mul_pd(g11_im, a1_im));
            __m256d t3_im = _mm256_add_pd(_mm256_mul_pd(g11_re, a1_im),
                                         _mm256_mul_pd(g11_im, a1_re));
            
            // new1 = g10*a0 + g11*a1
            __m256d new1_re = _mm256_add_pd(t2_re, t3_re);
            __m256d new1_im = _mm256_add_pd(t2_im, t3_im);
            
            // Interleave back: [re0, im0, re1, im1]
            __m256d result0 = _mm256_unpacklo_pd(new0_re, new0_im);
            __m256d result1 = _mm256_unpacklo_pd(new1_re, new1_im);
            
            __m256d result0_hi = _mm256_unpackhi_pd(new0_re, new0_im);
            __m256d result1_hi = _mm256_unpackhi_pd(new1_re, new1_im);
            
            result0 = _mm256_blend_pd(result0, result0_hi, 0b1100);
            result1 = _mm256_blend_pd(result1, result1_hi, 0b1100);
            
            _mm256_storeu_pd(ptr0, result0);
            _mm256_storeu_pd(ptr1, result1);
        }
        
        // Handle remainder
        for (; j < stride; ++j) {
            const int64_t idx0 = block + j;
            const int64_t idx1 = idx0 + stride;
            const auto a0 = statevector_[idx0];
            const auto a1 = statevector_[idx1];
            statevector_[idx0] = g00 * a0 + g01 * a1;
            statevector_[idx1] = g10 * a0 + g11 * a1;
        }
    }
}

#elif defined(TQ_USE_NEON)

void StatevectorSimulatorV2::apply_single_qubit_gate_simd(
    int qubit,
    std::complex<double> g00, std::complex<double> g01,
    std::complex<double> g10, std::complex<double> g11
) {
    const int64_t stride = int64_t(1) << qubit;
    
    // NEON: 2 doubles at once = 1 complex number
    const float64x2_t g00_v = {g00.real(), g00.imag()};
    const float64x2_t g01_v = {g01.real(), g01.imag()};
    const float64x2_t g10_v = {g10.real(), g10.imag()};
    const float64x2_t g11_v = {g11.real(), g11.imag()};
    
#ifdef TQ_USE_OPENMP
    const bool use_parallel = dim_ >= PARALLEL_THRESHOLD;
    #pragma omp parallel for if(use_parallel) schedule(static)
#endif
    for (int64_t block = 0; block < dim_; block += stride * 2) {
        for (int64_t j = 0; j < stride; ++j) {
            const int64_t idx0 = block + j;
            const int64_t idx1 = idx0 + stride;
            
            double* ptr0 = reinterpret_cast<double*>(&statevector_[idx0]);
            double* ptr1 = reinterpret_cast<double*>(&statevector_[idx1]);
            
            float64x2_t a0 = vld1q_f64(ptr0);
            float64x2_t a1 = vld1q_f64(ptr1);
            
            // Complex multiplication: (ar + ai*i) * (br + bi*i)
            auto cmul = [](float64x2_t a, float64x2_t g) -> float64x2_t {
                double ar = vgetq_lane_f64(a, 0);
                double ai = vgetq_lane_f64(a, 1);
                double gr = vgetq_lane_f64(g, 0);
                double gi = vgetq_lane_f64(g, 1);
                return float64x2_t{ar*gr - ai*gi, ar*gi + ai*gr};
            };
            
            // new0 = g00 * a0 + g01 * a1
            float64x2_t t0 = cmul(a0, g00_v);
            float64x2_t t1 = cmul(a1, g01_v);
            float64x2_t new0 = vaddq_f64(t0, t1);
            
            // new1 = g10 * a0 + g11 * a1
            float64x2_t t2 = cmul(a0, g10_v);
            float64x2_t t3 = cmul(a1, g11_v);
            float64x2_t new1 = vaddq_f64(t2, t3);
            
            vst1q_f64(ptr0, new0);
            vst1q_f64(ptr1, new1);
        }
    }
}

#else

void StatevectorSimulatorV2::apply_single_qubit_gate_simd(
    int qubit,
    std::complex<double> g00, std::complex<double> g01,
    std::complex<double> g10, std::complex<double> g11
) {
    apply_single_qubit_gate_standard(qubit, g00, g01, g10, g11);
}

#endif  // SIMD implementations

// === CNOT Implementation ===

void StatevectorSimulatorV2::apply_cnot_standard(int control, int target) {
    const int64_t c_mask = int64_t(1) << control;
    const int64_t t_mask = int64_t(1) << target;
    
#ifdef TQ_USE_OPENMP
    const bool use_parallel = dim_ >= PARALLEL_THRESHOLD;
    #pragma omp parallel for if(use_parallel) schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        if ((i & c_mask) != 0 && (i & t_mask) == 0) {
            const int64_t j = i | t_mask;
            std::swap(statevector_[i], statevector_[j]);
        }
    }
}

// === Gate Operations ===

void StatevectorSimulatorV2::rx(int qubit, double angle) {
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(qubit,
        {c, 0.0}, {0.0, -s},
        {0.0, -s}, {c, 0.0}
    );
    
    if (recording_) {
        recorded_ops_.push_back(std::make_unique<GateOperation>(
            GateOperation::Type::RX, qubit, angle, static_cast<int>(recorded_ops_.size())
        ));
    }
}

void StatevectorSimulatorV2::ry(int qubit, double angle) {
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(qubit,
        {c, 0.0}, {-s, 0.0},
        {s, 0.0}, {c, 0.0}
    );
    
    if (recording_) {
        recorded_ops_.push_back(std::make_unique<GateOperation>(
            GateOperation::Type::RY, qubit, angle, static_cast<int>(recorded_ops_.size())
        ));
    }
}

void StatevectorSimulatorV2::rz(int qubit, double angle) {
    const double h = angle / 2.0;
    const double c = std::cos(h);
    const double s = std::sin(h);
    
    apply_single_qubit_gate(qubit,
        {c, -s}, {0.0, 0.0},
        {0.0, 0.0}, {c, s}
    );
    
    if (recording_) {
        recorded_ops_.push_back(std::make_unique<GateOperation>(
            GateOperation::Type::RZ, qubit, angle, static_cast<int>(recorded_ops_.size())
        ));
    }
}

void StatevectorSimulatorV2::cnot(int control, int target) {
    apply_cnot_standard(control, target);
    
    if (recording_) {
        recorded_ops_.push_back(std::make_unique<GateOperation>(
            GateOperation::Type::CNOT, control, target
        ));
    }
}

// === Measurement ===

double StatevectorSimulatorV2::expectation_z_all() const {
    double result = 0.0;
    
#ifdef TQ_USE_OPENMP
    const bool use_parallel = dim_ >= PARALLEL_THRESHOLD;
    #pragma omp parallel for reduction(+:result) if(use_parallel) schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        const double prob = std::norm(statevector_[i]);
        const int parity = __builtin_popcountll(static_cast<unsigned long long>(i)) & 1;
        result += (parity == 0) ? prob : -prob;
    }
    
    return result;
}

// === Adjoint Differentiation ===

void StatevectorSimulatorV2::apply_gate_adjoint(const GateOperation& op) {
    switch (op.type) {
        case GateOperation::Type::RX: {
            const double c = std::cos(-op.angle / 2.0);
            const double s = std::sin(-op.angle / 2.0);
            apply_single_qubit_gate(op.qubit, {c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0});
            break;
        }
        case GateOperation::Type::RY: {
            const double c = std::cos(-op.angle / 2.0);
            const double s = std::sin(-op.angle / 2.0);
            apply_single_qubit_gate(op.qubit, {c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0});
            break;
        }
        case GateOperation::Type::RZ: {
            const double h = -op.angle / 2.0;
            apply_single_qubit_gate(op.qubit, {std::cos(h), -std::sin(h)}, {0.0, 0.0},
                                    {0.0, 0.0}, {std::cos(-h), -std::sin(-h)});
            break;
        }
        case GateOperation::Type::CNOT: {
            apply_cnot_standard(op.qubit, op.target_qubit);
            break;
        }
    }
}

double StatevectorSimulatorV2::compute_parameter_gradient(
    const GateOperation& op,
    const std::vector<std::complex<double>>& lambda
) {
    const int64_t stride = int64_t(1) << op.qubit;
    std::complex<double> inner(0.0, 0.0);
    
    switch (op.type) {
        case GateOperation::Type::RX: {
#ifdef TQ_USE_OPENMP
            #pragma omp parallel for reduction(+:inner) if(dim_ >= PARALLEL_THRESHOLD)
#endif
            for (int64_t block = 0; block < dim_; block += stride * 2) {
                for (int64_t j = 0; j < stride; ++j) {
                    const int64_t idx0 = block + j;
                    const int64_t idx1 = idx0 + stride;
                    inner += std::conj(lambda[idx0]) * statevector_[idx1];
                    inner += std::conj(lambda[idx1]) * statevector_[idx0];
                }
            }
            break;
        }
        case GateOperation::Type::RY: {
            // Y = [[0, -i], [i, 0]]
            // (Y|ψ⟩)[idx0] = -i*ψ[idx1], (Y|ψ⟩)[idx1] = i*ψ[idx0]
#ifdef TQ_USE_OPENMP
            #pragma omp parallel for reduction(+:inner) if(dim_ >= PARALLEL_THRESHOLD)
#endif
            for (int64_t block = 0; block < dim_; block += stride * 2) {
                for (int64_t j = 0; j < stride; ++j) {
                    const int64_t idx0 = block + j;
                    const int64_t idx1 = idx0 + stride;
                    inner += std::conj(lambda[idx0]) * std::complex<double>(0.0, -1.0) * statevector_[idx1];
                    inner += std::conj(lambda[idx1]) * std::complex<double>(0.0, 1.0) * statevector_[idx0];
                }
            }
            break;
        }
        case GateOperation::Type::RZ: {
#ifdef TQ_USE_OPENMP
            #pragma omp parallel for reduction(+:inner) if(dim_ >= PARALLEL_THRESHOLD)
#endif
            for (int64_t block = 0; block < dim_; block += stride * 2) {
                for (int64_t j = 0; j < stride; ++j) {
                    const int64_t idx0 = block + j;
                    const int64_t idx1 = idx0 + stride;
                    inner += std::conj(lambda[idx0]) * statevector_[idx0];
                    inner -= std::conj(lambda[idx1]) * statevector_[idx1];
                }
            }
            break;
        }
        default:
            return 0.0;
    }
    
    // Gradient formula: ∂⟨O⟩/∂θ = 2·Re(⟨λ|∂G/∂θ|ψ⟩) = 2·Re(-i/2·⟨λ|P|ψ⟩) = Re(-i·⟨λ|P|ψ⟩) = Im(⟨λ|P|ψ⟩)
    return inner.imag();
}

std::vector<double> StatevectorSimulatorV2::adjoint_differentiate(double grad_output) {
    if (recorded_ops_.empty()) {
        return {};
    }
    
    const int n_ops = static_cast<int>(recorded_ops_.size());
    std::vector<double> gradients(n_ops, 0.0);
    
    std::vector<std::complex<double>> psi = statevector_;
    std::vector<std::complex<double>> lambda(dim_);
    
#ifdef TQ_USE_OPENMP
    #pragma omp parallel for if(dim_ >= PARALLEL_THRESHOLD)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        const int parity = __builtin_popcountll(static_cast<unsigned long long>(i)) & 1;
        lambda[i] = grad_output * (parity == 0 ? 1.0 : -1.0) * psi[i];
    }
    
    for (int op_idx = n_ops - 1; op_idx >= 0; --op_idx) {
        const auto& op = *recorded_ops_[op_idx];
        
        if (op.is_parameterized()) {
            gradients[op.param_index] = compute_parameter_gradient(op, lambda);
        }
        
        apply_gate_adjoint(op);
        
        std::swap(statevector_, lambda);
        apply_gate_adjoint(op);
        std::swap(statevector_, lambda);
    }
    
    return gradients;
}

// === Batch Simulator ===

std::vector<double> BatchSimulator::execute_batch(
    const std::vector<std::vector<double>>& theta,
    int n_qubits,
    int n_layers
) {
    const int batch_size = static_cast<int>(theta.size());
    std::vector<double> results(batch_size);
    
#ifdef TQ_USE_OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int b = 0; b < batch_size; ++b) {
        StatevectorSimulatorV2 sim(n_qubits);
        const auto& params = theta[b];
        
        int idx = 0;
        for (int layer = 0; layer < n_layers; ++layer) {
            for (int q = 0; q < n_qubits; ++q) {
                sim.rx(q, params[idx++]);
                sim.ry(q, params[idx++]);
                sim.rz(q, params[idx++]);
            }
            for (int q = 0; q < n_qubits - 1; ++q) {
                sim.cnot(q, q + 1);
            }
        }
        
        results[b] = sim.expectation_z_all();
    }
    
    return results;
}

std::vector<std::vector<double>> BatchSimulator::adjoint_batch(
    const std::vector<std::vector<double>>& theta,
    const std::vector<double>& grad_outputs,
    int n_qubits,
    int n_layers
) {
    const int batch_size = static_cast<int>(theta.size());
    const int n_params = n_qubits * n_layers * 3;
    std::vector<std::vector<double>> gradients(batch_size, std::vector<double>(n_params, 0.0));
    
#ifdef TQ_USE_OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int b = 0; b < batch_size; ++b) {
        StatevectorSimulatorV2 sim(n_qubits);
        sim.start_recording();
        
        const auto& params = theta[b];
        
        int idx = 0;
        for (int layer = 0; layer < n_layers; ++layer) {
            for (int q = 0; q < n_qubits; ++q) {
                sim.rx(q, params[idx++]);
                sim.ry(q, params[idx++]);
                sim.rz(q, params[idx++]);
            }
            for (int q = 0; q < n_qubits - 1; ++q) {
                sim.cnot(q, q + 1);
            }
        }
        
        sim.stop_recording();
        auto grads = sim.adjoint_differentiate(grad_outputs[b]);
        
        for (size_t i = 0; i < grads.size() && i < static_cast<size_t>(n_params); ++i) {
            gradients[b][i] = grads[i];
        }
    }
    
    return gradients;
}

}  // namespace tq
