// torch_quantum/csrc/autograd.cpp
// NOTE: No PYBIND11_MODULE here - that's in bindings.cpp only

#include <torch/extension.h>
#include "simulator.h"
#include <vector>
#include <cmath>
#include <cstdint>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

torch::Tensor quantum_expectation_z_parameter_shift(
    const torch::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
) {
    TORCH_CHECK(theta.dim() == 1, "Parameter-shift expects 1D theta");
    
    const int64_t n_params = theta.numel();
    
    // Convert to float64 for precision (intentional allocation)
    auto theta_f64 = theta.to(torch::kFloat64).contiguous();
    auto theta_ptr = theta_f64.data_ptr<double>();
    
    // Gradient in float64
    torch::Tensor grad = torch::zeros({n_params}, torch::kFloat64);
    auto grad_ptr = grad.data_ptr<double>();
    
    // Parameter-shift: ∂f/∂θᵢ = [f(θᵢ + π/2) - f(θᵢ - π/2)] / 2
    constexpr double shift = M_PI / 2.0;
    
    // Preallocate buffer (no allocation in hot loop)
    std::vector<double> theta_shifted(theta_ptr, theta_ptr + n_params);
    
    // Single simulator instance (reused via reset)
    StatevectorSimulator sim(n_qubits);
    
    for (int64_t i = 0; i < n_params; ++i) {
        const double original = theta_shifted[i];
        
        // f(θ + π/2·eᵢ)
        theta_shifted[i] = original + shift;
        sim.reset();
        double f_plus = sim.execute_and_measure_z(
            theta_shifted.data(), n_params, n_layers
        );
        
        // f(θ - π/2·eᵢ)
        theta_shifted[i] = original - shift;
        sim.reset();
        double f_minus = sim.execute_and_measure_z(
            theta_shifted.data(), n_params, n_layers
        );
        
        // Restore for next iteration
        theta_shifted[i] = original;
        
        // Gradient via parameter-shift rule
        grad_ptr[i] = (f_plus - f_minus) / 2.0;
    }
    
    // Return in ORIGINAL dtype
    return grad.to(theta.options());
}
