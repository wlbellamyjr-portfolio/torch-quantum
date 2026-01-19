# torch_quantum/ops.py

"""
Operator schema definition and ALL dispatch registrations.

ALL registrations are done here to ensure the Library objects persist.
The Library object must stay alive for registrations to work.

Target: PyTorch 2.4/2.5
"""

import torch

# === Schema Definition ===
# Keep this at module level so it persists
QUANTUM_LIB_DEF = torch.library.Library("quantum", "DEF")
QUANTUM_LIB_DEF.define(
    "expectation_z(Tensor theta, int n_qubits, int n_layers) -> Tensor"
)

# Keep IMPL library at module level so registrations persist
QUANTUM_LIB_IMPL = torch.library.Library("quantum", "IMPL")


# === Forward Implementation ===
def run_quantum_forward_impl(theta, n_qubits, n_layers):
    """
    Execute quantum circuit forward pass.
    
    Uses C++ when available (lazy detection), Python fallback otherwise.
    """
    # Lazy detection of C++ extension
    try:
        from ._quantum_C import quantum_expectation_z_forward
        return quantum_expectation_z_forward(theta, n_qubits, n_layers)
    except ImportError:
        pass
    
    # Python fallback
    from ._simulator_py import StatevectorSimulatorPython
    
    theta_np = theta.detach().cpu().numpy().astype('float64')
    
    if theta.dim() == 1:
        sim = StatevectorSimulatorPython(n_qubits)
        result = sim.execute_and_measure_z(theta_np.tolist(), n_layers)
        return torch.tensor([result], dtype=theta.dtype, device=theta.device)
    else:
        batch_size = theta.size(0)
        results = []
        sim = StatevectorSimulatorPython(n_qubits)
        
        for b in range(batch_size):
            sim.reset()
            result = sim.execute_and_measure_z(theta_np[b].tolist(), n_layers)
            results.append(result)
        
        return torch.tensor(results, dtype=theta.dtype, device=theta.device).unsqueeze(1)


# === Gradient Implementation ===
def _get_gradient_function():
    """Get gradient function (C++ or Python)."""
    try:
        from ._quantum_C import quantum_expectation_z_parameter_shift
        return quantum_expectation_z_parameter_shift
    except ImportError:
        from ._simulator_py import quantum_expectation_z_parameter_shift
        return quantum_expectation_z_parameter_shift


class _QuantumExpectationZ(torch.autograd.Function):
    """Custom autograd function for quantum expectation value."""
    
    @staticmethod
    def forward(ctx, theta, n_qubits, n_layers):
        ctx.save_for_backward(theta)
        ctx.n_qubits = n_qubits
        ctx.n_layers = n_layers
        # Call implementation directly (bypass dispatch to avoid recursion)
        return run_quantum_forward_impl(theta, n_qubits, n_layers)
    
    @staticmethod
    def backward(ctx, grad_output):
        theta, = ctx.saved_tensors
        grad_fn = _get_gradient_function()
        
        if theta.dim() == 2:
            batch_size = theta.size(0)
            grads = []
            for b in range(batch_size):
                grad_b = grad_fn(theta[b], ctx.n_qubits, ctx.n_layers)
                grads.append(grad_b * grad_output[b, 0])
            return torch.stack(grads), None, None
        else:
            grad_theta = grad_fn(theta, ctx.n_qubits, ctx.n_layers)
            return grad_theta * grad_output[0], None, None


def _expectation_z_autograd(theta, n_qubits, n_layers):
    """Autograd wrapper."""
    return _QuantumExpectationZ.apply(theta, n_qubits, n_layers)


def _expectation_z_meta(theta, n_qubits, n_layers):
    """Meta implementation for torch.compile shape inference."""
    if theta.dim() == 1:
        return theta.new_empty((1,))
    else:
        return theta.new_empty((theta.size(0), 1))


# === Register ALL dispatch keys ===
QUANTUM_LIB_IMPL.impl("expectation_z", run_quantum_forward_impl, "CPU")
QUANTUM_LIB_IMPL.impl("expectation_z", _expectation_z_autograd, "Autograd")
QUANTUM_LIB_IMPL.impl("expectation_z", _expectation_z_meta, "Meta")
