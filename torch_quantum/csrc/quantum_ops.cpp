// torch_quantum/csrc/quantum_ops.cpp

#include <torch/torch.h>
#include "simulator.h"

/**
 * Execute variational quantum circuit and return Z expectation.
 */
torch::Tensor quantum_expectation_z_forward(
    const torch::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
) {
    TORCH_CHECK(!theta.is_cuda(), "quantum.expectation_z: CPU only. CUDA support in v0.2.");
    TORCH_CHECK(theta.dim() == 1 || theta.dim() == 2, "theta must be 1D or 2D");
    
    const int64_t n_params = n_qubits * n_layers * 3;
    TORCH_CHECK(
        theta.size(-1) == n_params,
        "Expected ", n_params, " parameters for ", n_qubits, " qubits x ", n_layers, " layers, got ", theta.size(-1)
    );
    
    auto theta_f64 = theta.to(torch::kFloat64).contiguous();
    
    if (theta.dim() == 1) {
        tq::StatevectorSimulator sim(static_cast<int>(n_qubits));
        const double* theta_ptr = theta_f64.data_ptr<double>();
        
        int idx = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            for (int q = 0; q < n_qubits; ++q) {
                sim.rx(q, theta_ptr[idx++]);
                sim.ry(q, theta_ptr[idx++]);
                sim.rz(q, theta_ptr[idx++]);
            }
            for (int q = 0; q < n_qubits - 1; ++q) {
                sim.cnot(q, q + 1);
            }
        }
        
        double result = sim.expectation_z_all();
        return torch::tensor({result}, theta.options());
    } else {
        const int64_t batch_size = theta.size(0);
        std::vector<double> results(batch_size);
        
        for (int64_t b = 0; b < batch_size; ++b) {
            tq::StatevectorSimulator sim(static_cast<int>(n_qubits));
            const double* theta_ptr = theta_f64[b].data_ptr<double>();
            
            int idx = 0;
            for (int64_t layer = 0; layer < n_layers; ++layer) {
                for (int q = 0; q < n_qubits; ++q) {
                    sim.rx(q, theta_ptr[idx++]);
                    sim.ry(q, theta_ptr[idx++]);
                    sim.rz(q, theta_ptr[idx++]);
                }
                for (int q = 0; q < n_qubits - 1; ++q) {
                    sim.cnot(q, q + 1);
                }
            }
            
            results[b] = sim.expectation_z_all();
        }
        
        auto result_tensor = torch::from_blob(
            results.data(),
            {batch_size, 1},
            torch::kFloat64
        ).clone();
        
        return result_tensor.to(theta.options());
    }
}

/**
 * Compute gradients using parameter-shift rule.
 */
torch::Tensor quantum_expectation_z_parameter_shift(
    const torch::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
) {
    TORCH_CHECK(theta.dim() == 1, "Parameter-shift expects 1D theta");
    
    const int64_t n_params = theta.size(0);
    const double shift = M_PI / 2.0;
    
    auto theta_f64 = theta.to(torch::kFloat64).contiguous();
    std::vector<double> theta_vec(theta_f64.data_ptr<double>(), 
                                   theta_f64.data_ptr<double>() + n_params);
    
    std::vector<double> grad(n_params);
    
    for (int64_t i = 0; i < n_params; ++i) {
        theta_vec[i] += shift;
        auto theta_plus = torch::from_blob(theta_vec.data(), {n_params}, torch::kFloat64).clone();
        double f_plus = quantum_expectation_z_forward(theta_plus, n_qubits, n_layers).item<double>();
        
        theta_vec[i] -= 2.0 * shift;
        auto theta_minus = torch::from_blob(theta_vec.data(), {n_params}, torch::kFloat64).clone();
        double f_minus = quantum_expectation_z_forward(theta_minus, n_qubits, n_layers).item<double>();
        
        theta_vec[i] += shift;
        
        grad[i] = (f_plus - f_minus) / 2.0;
    }
    
    auto grad_tensor = torch::from_blob(grad.data(), {n_params}, torch::kFloat64).clone();
    return grad_tensor.to(theta.options());
}

// NOTE: No TORCH_LIBRARY here - Python handles all dispatch registration
