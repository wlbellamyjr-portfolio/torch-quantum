// torch_quantum/csrc/simd/simd_ops.cpp

#include "simd_ops.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tq::simd {

void apply_gate_simd(
    double* sv_real, double* sv_imag,
    int64_t dim,
    int qubit,
    double g00_r, double g00_i,
    double g01_r, double g01_i,
    double g10_r, double g10_i,
    double g11_r, double g11_i
) {
    const int64_t mask = 1LL << qubit;
    const int64_t low_mask = mask - 1;
    const int64_t high_mask = ~low_mask;
    
    // Number of pairs to process
    const int64_t n_pairs = dim / 2;
    
    /*
     * Gate application:
     *   |ψ'[i0]⟩ = g00·|ψ[i0]⟩ + g01·|ψ[i1]⟩
     *   |ψ'[i1]⟩ = g10·|ψ[i0]⟩ + g11·|ψ[i1]⟩
     * 
     * Where i0 has qubit=0, i1 has qubit=1.
     */
    
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t p = 0; p < n_pairs; ++p) {
        // Compute indices for this pair
        // i0: bit pattern with qubit=0
        // i1: same pattern with qubit=1
        const int64_t i0 = ((p & high_mask) << 1) | (p & low_mask);
        const int64_t i1 = i0 | mask;
        
        // Load amplitudes
        const double a0_r = sv_real[i0];
        const double a0_i = sv_imag[i0];
        const double a1_r = sv_real[i1];
        const double a1_i = sv_imag[i1];
        
        // Compute g00 * a0
        const double g00a0_r = g00_r * a0_r - g00_i * a0_i;
        const double g00a0_i = g00_r * a0_i + g00_i * a0_r;
        
        // Compute g01 * a1
        const double g01a1_r = g01_r * a1_r - g01_i * a1_i;
        const double g01a1_i = g01_r * a1_i + g01_i * a1_r;
        
        // Compute g10 * a0
        const double g10a0_r = g10_r * a0_r - g10_i * a0_i;
        const double g10a0_i = g10_r * a0_i + g10_i * a0_r;
        
        // Compute g11 * a1
        const double g11a1_r = g11_r * a1_r - g11_i * a1_i;
        const double g11a1_i = g11_r * a1_i + g11_i * a1_r;
        
        // Store results
        sv_real[i0] = g00a0_r + g01a1_r;
        sv_imag[i0] = g00a0_i + g01a1_i;
        sv_real[i1] = g10a0_r + g11a1_r;
        sv_imag[i1] = g10a0_i + g11a1_i;
    }
}

}  // namespace tq::simd
