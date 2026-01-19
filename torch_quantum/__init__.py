# torch_quantum/__init__.py
# Phase 2: SIMD, OpenMP, adjoint differentiation
"""
torch-quantum: PyTorch-native quantum circuit simulator

Phase 2 Features:
- SIMD vectorization (AVX2 on x86, NEON on ARM)
- OpenMP parallelization
- Adjoint differentiation (O(2) vs O(2N) parameter-shift)
- torch.compile compatibility
"""

try:
    from . import ops_v2 as ops
    _using_v2_ops = True
except ImportError:
    from . import ops
    _using_v2_ops = False

try:
    from . import _quantum_C
    _cpp_available = True
except ImportError:
    _cpp_available = False

from .layer import QuantumLayer

# Export StatevectorSimulator (C++ if available, else Python fallback)
def _get_statevector_simulator():
    """Get the StatevectorSimulator class (C++ or Python)."""
    if _cpp_available:
        return _quantum_C.StatevectorSimulator
    else:
        from ._simulator_py import StatevectorSimulatorPython
        return StatevectorSimulatorPython

StatevectorSimulator = _get_statevector_simulator()

# Export V2 simulator if available
StatevectorSimulatorV2 = None
if _cpp_available:
    try:
        StatevectorSimulatorV2 = _quantum_C.StatevectorSimulatorV2
    except AttributeError:
        pass

def is_using_cpp() -> bool:
    return _cpp_available

def has_simd() -> bool:
    return ops.has_simd() if _using_v2_ops else False

def has_openmp() -> bool:
    return ops.has_openmp() if _using_v2_ops else False

def has_adjoint() -> bool:
    if _cpp_available:
        try:
            from ._quantum_C import quantum_forward_v2
            return True
        except ImportError:
            pass
    return False

def set_grad_method(method: str):
    if _using_v2_ops:
        ops.set_grad_method(method)
    elif method == 'adjoint':
        raise RuntimeError("Adjoint differentiation requires ops_v2")

def get_grad_method() -> str:
    return ops.get_grad_method() if _using_v2_ops else 'parameter_shift'

def get_num_threads() -> int:
    return ops.get_num_threads() if _using_v2_ops else 1

def set_num_threads(n: int):
    if _using_v2_ops:
        ops.set_num_threads(n)

def get_backend_info() -> dict:
    return {
        'cpp': is_using_cpp(),
        'simd': has_simd(),
        'openmp': has_openmp(),
        'adjoint': has_adjoint(),
        'num_threads': get_num_threads(),
        'grad_method': get_grad_method(),
    }

__all__ = ['QuantumLayer', 'StatevectorSimulator', 'StatevectorSimulatorV2',
           'is_using_cpp', 'has_simd', 'has_openmp', 'has_adjoint',
           'get_backend_info', 'set_grad_method', 'get_grad_method', 
           'get_num_threads', 'set_num_threads']
__version__ = '2.0.0'
