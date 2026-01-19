# torch_quantum/ops_v2.py
"""Phase 2 Operator Implementation with torch.compile support and adjoint differentiation."""

import torch
import functools

QUANTUM_LIB_DEF = torch.library.Library("quantum", "DEF")
QUANTUM_LIB_IMPL = torch.library.Library("quantum", "IMPL")
QUANTUM_LIB_DEF.define("expectation_z(Tensor theta, int n_qubits, int n_layers) -> Tensor")

_CONFIG = {'grad_method': 'auto', 'use_v2_simulator': True}

def set_grad_method(method: str):
    if method not in ('adjoint', 'parameter_shift', 'auto'):
        raise ValueError(f"Unknown grad_method: {method}")
    _CONFIG['grad_method'] = method

def get_grad_method() -> str:
    return _CONFIG['grad_method']

def set_use_v2_simulator(use_v2: bool):
    _CONFIG['use_v2_simulator'] = use_v2

@functools.lru_cache(maxsize=1)
def _has_cpp_v2() -> bool:
    try:
        from ._quantum_C import quantum_forward_v2
        return True
    except ImportError:
        return False

@functools.lru_cache(maxsize=1)
def _has_cpp_v1() -> bool:
    try:
        from ._quantum_C import quantum_expectation_z_forward
        return True
    except ImportError:
        return False

def has_simd() -> bool:
    try:
        from ._quantum_C import has_simd as _hs
        return _hs()
    except ImportError:
        return False

def has_openmp() -> bool:
    try:
        from ._quantum_C import has_openmp as _ho
        return _ho()
    except ImportError:
        return False

def get_num_threads() -> int:
    try:
        from ._quantum_C import get_num_threads as _gnt
        return _gnt()
    except ImportError:
        return 1

def set_num_threads(n: int):
    try:
        from ._quantum_C import set_num_threads as _snt
        _snt(n)
    except ImportError:
        pass

def _is_fake_tensor(tensor) -> bool:
    if 'FakeTensor' in type(tensor).__name__:
        return True
    if hasattr(tensor, '_fake_mode'):
        return True
    try:
        if tensor.numel() > 0:
            _ = tensor.data_ptr()
    except RuntimeError:
        return True
    return False

def run_quantum_forward_impl(theta, n_qubits, n_layers):
    if _is_fake_tensor(theta):
        return theta.new_empty((1,) if theta.dim() == 1 else (theta.size(0), 1))
    if _CONFIG['use_v2_simulator'] and _has_cpp_v2():
        try:
            from ._quantum_C import quantum_forward_v2
            return quantum_forward_v2(theta, n_qubits, n_layers)
        except Exception:
            pass
    if _has_cpp_v1():
        try:
            from ._quantum_C import quantum_expectation_z_forward
            return quantum_expectation_z_forward(theta, n_qubits, n_layers)
        except Exception:
            pass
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
            results.append(sim.execute_and_measure_z(theta_np[b].tolist(), n_layers))
        return torch.tensor(results, dtype=theta.dtype, device=theta.device).unsqueeze(1)

def _get_adjoint_gradient(theta, grad_output, n_qubits, n_layers):
    if _has_cpp_v2():
        from ._quantum_C import quantum_backward_v2
        return quantum_backward_v2(theta, grad_output, n_qubits, n_layers)
    return _get_parameter_shift_gradient(theta, grad_output, n_qubits, n_layers)

def _get_parameter_shift_gradient(theta, grad_output, n_qubits, n_layers):
    if _has_cpp_v1():
        from ._quantum_C import quantum_expectation_z_parameter_shift
        grad = quantum_expectation_z_parameter_shift(theta, n_qubits, n_layers)
        return grad * grad_output.squeeze() if theta.dim() == 1 else grad
    from ._simulator_py import quantum_expectation_z_parameter_shift
    if theta.dim() == 1:
        return quantum_expectation_z_parameter_shift(theta, n_qubits, n_layers) * grad_output.squeeze()
    grads = []
    for b in range(theta.size(0)):
        grads.append(quantum_expectation_z_parameter_shift(theta[b], n_qubits, n_layers) * grad_output[b, 0])
    return torch.stack(grads)

def _compute_gradient(theta, grad_output, n_qubits, n_layers):
    method = _CONFIG['grad_method']
    if method == 'adjoint':
        return _get_adjoint_gradient(theta, grad_output, n_qubits, n_layers)
    elif method == 'parameter_shift':
        return _get_parameter_shift_gradient(theta, grad_output, n_qubits, n_layers)
    else:
        if _has_cpp_v2():
            return _get_adjoint_gradient(theta, grad_output, n_qubits, n_layers)
        return _get_parameter_shift_gradient(theta, grad_output, n_qubits, n_layers)

class _QuantumExpectationZ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, n_qubits, n_layers):
        ctx.save_for_backward(theta)
        ctx.n_qubits = n_qubits
        ctx.n_layers = n_layers
        return run_quantum_forward_impl(theta, n_qubits, n_layers)
    
    @staticmethod
    def backward(ctx, grad_output):
        theta, = ctx.saved_tensors
        return _compute_gradient(theta, grad_output, ctx.n_qubits, ctx.n_layers), None, None

def _expectation_z_autograd(theta, n_qubits, n_layers):
    return _QuantumExpectationZ.apply(theta, n_qubits, n_layers)

def _expectation_z_meta(theta, n_qubits, n_layers):
    return theta.new_empty((1,) if theta.dim() == 1 else (theta.size(0), 1))

QUANTUM_LIB_IMPL.impl("expectation_z", run_quantum_forward_impl, "CPU")
QUANTUM_LIB_IMPL.impl("expectation_z", _expectation_z_autograd, "Autograd")
QUANTUM_LIB_IMPL.impl("expectation_z", _expectation_z_meta, "Meta")

try:
    @torch.library.register_fake("quantum::expectation_z")
    def _expectation_z_fake(theta, n_qubits, n_layers):
        return theta.new_empty((1,) if theta.dim() == 1 else (theta.size(0), 1))
except (AttributeError, RuntimeError):
    pass

__all__ = ['set_grad_method', 'get_grad_method', 'set_use_v2_simulator',
           'has_simd', 'has_openmp', 'get_num_threads', 'set_num_threads']
