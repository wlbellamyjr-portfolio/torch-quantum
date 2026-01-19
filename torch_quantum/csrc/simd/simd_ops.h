// torch_quantum/csrc/simd/simd_ops.h

#pragma once

#include <cstdint>

// Detect best available SIMD
#if defined(__AVX512F__)
    #include <immintrin.h>
    #define TQ_SIMD_WIDTH 8
    #define TQ_SIMD_ALIGN 64
    using simd_double = __m512d;
    #define simd_load _mm512_load_pd
    #define simd_store _mm512_store_pd
    #define simd_add _mm512_add_pd
    #define simd_sub _mm512_sub_pd
    #define simd_mul _mm512_mul_pd
    #define simd_set1 _mm512_set1_pd
#elif defined(__AVX2__) || defined(__AVX__)
    #include <immintrin.h>
    #define TQ_SIMD_WIDTH 4
    #define TQ_SIMD_ALIGN 32
    using simd_double = __m256d;
    #define simd_load _mm256_load_pd
    #define simd_store _mm256_store_pd
    #define simd_add _mm256_add_pd
    #define simd_sub _mm256_sub_pd
    #define simd_mul _mm256_mul_pd
    #define simd_set1 _mm256_set1_pd
#else
    #define TQ_SIMD_WIDTH 1
    #define TQ_SIMD_ALIGN 8
    // Scalar fallback - no SIMD intrinsics needed
#endif

namespace tq::simd {

/**
 * Complex multiplication using split real/imag arrays.
 * 
 * (a + bi)(c + di) = (ac - bd) + (ad + bc)i
 * 
 * With SIMD, we process TQ_SIMD_WIDTH elements at once.
 */
inline void complex_mul(
    const double* a_real, const double* a_imag,  // Input a
    double b_real, double b_imag,                 // Scalar b
    double* out_real, double* out_imag,           // Output
    size_t n                                      // Count (must be multiple of SIMD_WIDTH)
) {
#if TQ_SIMD_WIDTH > 1
    simd_double br = simd_set1(b_real);
    simd_double bi = simd_set1(b_imag);
    
    for (size_t i = 0; i < n; i += TQ_SIMD_WIDTH) {
        simd_double ar = simd_load(a_real + i);
        simd_double ai = simd_load(a_imag + i);
        
        // Real: ac - bd
        simd_double out_r = simd_sub(simd_mul(ar, br), simd_mul(ai, bi));
        // Imag: ad + bc
        simd_double out_i = simd_add(simd_mul(ar, bi), simd_mul(ai, br));
        
        simd_store(out_real + i, out_r);
        simd_store(out_imag + i, out_i);
    }
#else
    // Scalar fallback
    for (size_t i = 0; i < n; ++i) {
        out_real[i] = a_real[i] * b_real - a_imag[i] * b_imag;
        out_imag[i] = a_real[i] * b_imag + a_imag[i] * b_real;
    }
#endif
}

/**
 * Apply 2x2 gate to qubit using SIMD.
 * 
 * For qubit q, we process pairs of amplitudes where bit q differs.
 * With split layout, we can vectorize across multiple pairs.
 */
void apply_gate_simd(
    double* sv_real, double* sv_imag,
    int64_t dim,
    int qubit,
    double g00_r, double g00_i,
    double g01_r, double g01_i,
    double g10_r, double g10_i,
    double g11_r, double g11_i
);

}  // namespace tq::simd
