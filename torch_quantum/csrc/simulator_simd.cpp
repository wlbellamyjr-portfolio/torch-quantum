// torch_quantum/csrc/simulator_simd.cpp

#include "simulator_simd.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tq {

double* SimdStatevectorSimulator::allocate_aligned(size_t n) {
    void* ptr = nullptr;
    #if defined(_MSC_VER)
        ptr = _aligned_malloc(n * sizeof(double), TQ_SIMD_ALIGN);
    #else
        if (posix_memalign(&ptr, TQ_SIMD_ALIGN, n * sizeof(double)) != 0) {
            ptr = nullptr;
        }
    #endif
    if (!ptr) {
        throw std::bad_alloc();
    }
    return static_cast<double*>(ptr);
}

void SimdStatevectorSimulator::free_aligned(double* ptr) {
    #if defined(_MSC_VER)
        _aligned_free(ptr);
    #else
        free(ptr);
    #endif
}

SimdStatevectorSimulator::SimdStatevectorSimulator(int n_qubits)
    : n_qubits_(n_qubits), dim_(1LL << n_qubits), real_(nullptr), imag_(nullptr) {
    
    if (n_qubits < 1 || n_qubits > 28) {
        throw std::invalid_argument("n_qubits must be in [1, 28]");
    }
    
    // Check memory requirements
    const size_t bytes_needed = dim_ * sizeof(double) * 2;
    const size_t max_bytes = 32ULL * 1024 * 1024 * 1024;  // 32 GB limit
    if (bytes_needed > max_bytes) {
        throw std::invalid_argument("Circuit too large for available memory");
    }
    
    real_ = allocate_aligned(dim_);
    imag_ = allocate_aligned(dim_);
    
    reset();
}

SimdStatevectorSimulator::~SimdStatevectorSimulator() {
    if (real_) free_aligned(real_);
    if (imag_) free_aligned(imag_);
}

SimdStatevectorSimulator::SimdStatevectorSimulator(SimdStatevectorSimulator&& other) noexcept
    : n_qubits_(other.n_qubits_), dim_(other.dim_),
      real_(other.real_), imag_(other.imag_) {
    other.real_ = nullptr;
    other.imag_ = nullptr;
}

SimdStatevectorSimulator& SimdStatevectorSimulator::operator=(SimdStatevectorSimulator&& other) noexcept {
    if (this != &other) {
        if (real_) free_aligned(real_);
        if (imag_) free_aligned(imag_);
        
        n_qubits_ = other.n_qubits_;
        dim_ = other.dim_;
        real_ = other.real_;
        imag_ = other.imag_;
        
        other.real_ = nullptr;
        other.imag_ = nullptr;
    }
    return *this;
}

void SimdStatevectorSimulator::reset() {
    // Parallel zero-fill
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        real_[i] = 0.0;
        imag_[i] = 0.0;
    }
    
    // Initialize to |0...0⟩
    real_[0] = 1.0;
}

void SimdStatevectorSimulator::apply_single_qubit_gate(
    int qubit,
    double g00_r, double g00_i,
    double g01_r, double g01_i,
    double g10_r, double g10_i,
    double g11_r, double g11_i
) {
    simd::apply_gate_simd(
        real_, imag_, dim_, qubit,
        g00_r, g00_i, g01_r, g01_i,
        g10_r, g10_i, g11_r, g11_i
    );
}

void SimdStatevectorSimulator::rx(int qubit, double angle) {
    /*
     * RX(θ):
     *   g00 = cos(θ/2)       = (c, 0)
     *   g01 = -i·sin(θ/2)    = (0, -s)
     *   g10 = -i·sin(θ/2)    = (0, -s)
     *   g11 = cos(θ/2)       = (c, 0)
     */
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(qubit,
        c, 0.0,      // g00
        0.0, -s,     // g01
        0.0, -s,     // g10
        c, 0.0       // g11
    );
}

void SimdStatevectorSimulator::ry(int qubit, double angle) {
    /*
     * RY(θ):
     *   g00 = cos(θ/2)    = (c, 0)
     *   g01 = -sin(θ/2)   = (-s, 0)
     *   g10 = sin(θ/2)    = (s, 0)
     *   g11 = cos(θ/2)    = (c, 0)
     */
    const double c = std::cos(angle / 2.0);
    const double s = std::sin(angle / 2.0);
    
    apply_single_qubit_gate(qubit,
        c, 0.0,      // g00
        -s, 0.0,     // g01
        s, 0.0,      // g10
        c, 0.0       // g11
    );
}

void SimdStatevectorSimulator::rz(int qubit, double angle) {
    /*
     * RZ(θ):
     *   g00 = e^(-iθ/2) = (cos(-θ/2), sin(-θ/2))
     *   g01 = 0
     *   g10 = 0
     *   g11 = e^(iθ/2)  = (cos(θ/2), sin(θ/2))
     */
    const double h = angle / 2.0;
    
    apply_single_qubit_gate(qubit,
        std::cos(-h), std::sin(-h),   // g00
        0.0, 0.0,                      // g01
        0.0, 0.0,                      // g10
        std::cos(h), std::sin(h)       // g11
    );
}

void SimdStatevectorSimulator::cnot(int control, int target) {
    const int64_t c_mask = 1LL << control;
    const int64_t t_mask = 1LL << target;
    
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        // Swap when control=1 and target=0
        if ((i & c_mask) != 0 && (i & t_mask) == 0) {
            const int64_t j = i | t_mask;
            std::swap(real_[i], real_[j]);
            std::swap(imag_[i], imag_[j]);
        }
    }
}

double SimdStatevectorSimulator::expectation_z_all() const {
    /*
     * ⟨Z_all⟩ = Σᵢ |αᵢ|² · (-1)^popcount(i)
     */
    double result = 0.0;
    
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:result) schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        const double prob = real_[i] * real_[i] + imag_[i] * imag_[i];
        const int parity = __builtin_popcountll(i) % 2;
        result += (parity == 0) ? prob : -prob;
    }
    
    return result;
}

std::pair<std::vector<double>, std::vector<double>> 
SimdStatevectorSimulator::copy_state() const {
    std::vector<double> real_copy(real_, real_ + dim_);
    std::vector<double> imag_copy(imag_, imag_ + dim_);
    return {std::move(real_copy), std::move(imag_copy)};
}

void SimdStatevectorSimulator::restore_state(
    const std::vector<double>& real,
    const std::vector<double>& imag
) {
    if (real.size() != static_cast<size_t>(dim_) || 
        imag.size() != static_cast<size_t>(dim_)) {
        throw std::invalid_argument("State size mismatch");
    }
    
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < dim_; ++i) {
        real_[i] = real[i];
        imag_[i] = imag[i];
    }
}

}  // namespace tq
