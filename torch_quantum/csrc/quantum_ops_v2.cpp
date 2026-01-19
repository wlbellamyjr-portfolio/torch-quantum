// torch_quantum/csrc/quantum_ops_v2.cpp
// Phase 2: Enhanced quantum operations with adjoint differentiation

#include <torch/torch.h>
#include "simulator_v2.h"
#include <vector>
#include <stdexcept>

namespace tq {

/**
 * Forward pass: execute quantum circuit and return expectation value.
 * 
 * @param theta Parameters tensor [n_params] or [batch, n_params]
 * @param n_qubits Number of qubits
 * @param n_layers Number of variational layers
 * @return Expectation value tensor [1] or [batch, 1]
 */
at::Tensor quantum_forward_v2(
    const at::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
) {
    TORCH_CHECK(theta.dtype() == at::kDouble, "theta must be float64");
    TORCH_CHECK(theta.is_contiguous(), "theta must be contiguous");
    
    const int n_params = n_qubits * n_layers * 3;
    
    if (theta.dim() == 1) {
        // Unbatched
        TORCH_CHECK(theta.size(0) == n_params, 
                   "Expected ", n_params, " params, got ", theta.size(0));
        
        StatevectorSimulatorV2 sim(n_qubits);
        const double* params = theta.data_ptr<double>();
        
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
        
        double result = sim.expectation_z_all();
        return torch::tensor({result}, torch::dtype(torch::kFloat64));
        
    } else if (theta.dim() == 2) {
        // Batched
        const int batch_size = theta.size(0);
        TORCH_CHECK(theta.size(1) == n_params,
                   "Expected ", n_params, " params, got ", theta.size(1));
        
        // Convert to vector of vectors for batch API
        std::vector<std::vector<double>> theta_batch(batch_size);
        const double* data = theta.data_ptr<double>();
        
        for (int b = 0; b < batch_size; ++b) {
            theta_batch[b].assign(data + b * n_params, data + (b + 1) * n_params);
        }
        
        auto results = BatchSimulator::execute_batch(theta_batch, n_qubits, n_layers);
        
        return torch::tensor(results, torch::dtype(torch::kFloat64)).unsqueeze(1);
        
    } else {
        TORCH_CHECK(false, "theta must be 1D or 2D, got ", theta.dim(), "D");
    }
}

/**
 * Forward + backward with adjoint differentiation.
 * 
 * Returns (output, gradients) tuple.
 * 
 * @param theta Parameters tensor [n_params] or [batch, n_params]
 * @param grad_output Gradient from loss (scalar or [batch])
 * @param n_qubits Number of qubits
 * @param n_layers Number of variational layers
 * @return Tuple of (expectation tensor, gradient tensor)
 */
std::tuple<at::Tensor, at::Tensor> quantum_forward_backward_v2(
    const at::Tensor& theta,
    const at::Tensor& grad_output,
    int64_t n_qubits,
    int64_t n_layers
) {
    TORCH_CHECK(theta.dtype() == at::kDouble, "theta must be float64");
    TORCH_CHECK(theta.is_contiguous(), "theta must be contiguous");
    
    const int n_params = n_qubits * n_layers * 3;
    
    if (theta.dim() == 1) {
        // Unbatched
        TORCH_CHECK(theta.size(0) == n_params,
                   "Expected ", n_params, " params, got ", theta.size(0));
        
        StatevectorSimulatorV2 sim(n_qubits);
        sim.start_recording();
        
        const double* params = theta.data_ptr<double>();
        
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
        
        double output = sim.expectation_z_all();
        double grad_out_scalar = grad_output.item<double>();
        
        auto grads = sim.adjoint_differentiate(grad_out_scalar);
        
        // Map gradients back to parameter order (skipping CNOT gradients)
        std::vector<double> param_grads(n_params, 0.0);
        int grad_idx = 0;
        for (int layer = 0; layer < n_layers; ++layer) {
            for (int q = 0; q < n_qubits; ++q) {
                // RX, RY, RZ gradients
                if (grad_idx < static_cast<int>(grads.size())) param_grads[layer * n_qubits * 3 + q * 3 + 0] = grads[grad_idx++];
                if (grad_idx < static_cast<int>(grads.size())) param_grads[layer * n_qubits * 3 + q * 3 + 1] = grads[grad_idx++];
                if (grad_idx < static_cast<int>(grads.size())) param_grads[layer * n_qubits * 3 + q * 3 + 2] = grads[grad_idx++];
            }
            // Skip CNOT gradients (not parameterized)
            grad_idx += (n_qubits - 1);
        }
        
        return std::make_tuple(
            torch::tensor({output}, torch::dtype(torch::kFloat64)),
            torch::tensor(param_grads, torch::dtype(torch::kFloat64))
        );
        
    } else if (theta.dim() == 2) {
        // Batched
        const int batch_size = theta.size(0);
        TORCH_CHECK(theta.size(1) == n_params,
                   "Expected ", n_params, " params, got ", theta.size(1));
        TORCH_CHECK(grad_output.numel() == batch_size,
                   "grad_output size mismatch");
        
        std::vector<std::vector<double>> theta_batch(batch_size);
        std::vector<double> grad_outputs(batch_size);
        
        const double* theta_data = theta.data_ptr<double>();
        const double* grad_data = grad_output.data_ptr<double>();
        
        for (int b = 0; b < batch_size; ++b) {
            theta_batch[b].assign(theta_data + b * n_params, theta_data + (b + 1) * n_params);
            grad_outputs[b] = grad_data[b];
        }
        
        // Forward pass
        auto outputs = BatchSimulator::execute_batch(theta_batch, n_qubits, n_layers);
        
        // Backward pass with adjoint
        auto grads_batch = BatchSimulator::adjoint_batch(theta_batch, grad_outputs, n_qubits, n_layers);
        
        // Convert to tensors
        auto output_tensor = torch::tensor(outputs, torch::dtype(torch::kFloat64)).unsqueeze(1);
        
        auto grad_tensor = torch::zeros({batch_size, n_params}, torch::dtype(torch::kFloat64));
        double* grad_tensor_data = grad_tensor.data_ptr<double>();
        
        for (int b = 0; b < batch_size; ++b) {
            std::copy(grads_batch[b].begin(), grads_batch[b].end(), 
                     grad_tensor_data + b * n_params);
        }
        
        return std::make_tuple(output_tensor, grad_tensor);
        
    } else {
        TORCH_CHECK(false, "theta must be 1D or 2D, got ", theta.dim(), "D");
    }
}

/**
 * Backward pass only (for use in autograd).
 * 
 * @param theta Parameters tensor
 * @param grad_output Gradient from loss
 * @param n_qubits Number of qubits
 * @param n_layers Number of variational layers
 * @return Gradient tensor same shape as theta
 */
at::Tensor quantum_backward_v2(
    const at::Tensor& theta,
    const at::Tensor& grad_output,
    int64_t n_qubits,
    int64_t n_layers
) {
    auto [_, grads] = quantum_forward_backward_v2(theta, grad_output, n_qubits, n_layers);
    return grads;
}

/**
 * Check feature availability.
 */
bool has_simd() {
#if defined(TQ_USE_AVX2) || defined(TQ_USE_NEON)
    return true;
#else
    return false;
#endif
}

bool has_openmp() {
#ifdef TQ_USE_OPENMP
    return true;
#else
    return false;
#endif
}

int get_num_threads() {
    return StatevectorSimulatorV2::get_num_threads();
}

void set_num_threads(int n) {
    StatevectorSimulatorV2::set_num_threads(n);
}

}  // namespace tq
