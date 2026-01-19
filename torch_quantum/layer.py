# torch_quantum/layer.py

"""
Quantum circuit layer as an nn.Module.
"""

import torch
import torch.nn as nn

# v2.4.2 qubit limit (v3.0 increases to 20)
MAX_QUBITS = 6


class QuantumLayer(nn.Module):
    """
    Quantum circuit layer with native PyTorch autograd.
    
    Device Support: CPU only in v0.1. CUDA raises RuntimeError.
    Dtype: Input dtype preserved. Internal computation uses float64.
    Observable: Z-basis only. X/Y in Phase 2.
    
    Args:
        n_qubits: Number of qubits [1, 6] for v2.4.2
        n_layers: Variational layers (default: 1)
    
    Example:
        >>> layer = QuantumLayer(n_qubits=2, n_layers=1)
        >>> theta = torch.randn(6, requires_grad=True)
        >>> output = layer(theta)
        >>> output.backward()
        >>> print(theta.grad)
    """
    
    def __init__(self, n_qubits: int, n_layers: int = 1):
        super().__init__()
        
        if not 1 <= n_qubits <= MAX_QUBITS:
            raise ValueError(
                f"n_qubits must be in [1, {MAX_QUBITS}], got {n_qubits}. "
                f"v3.0 will support up to 20 qubits."
            )
        
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_params = n_qubits * n_layers * 3  # RX, RY, RZ per qubit per layer
    
    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Apply quantum circuit and return Z expectation value.
        
        Args:
            theta: Circuit parameters
                - Shape (n_params,) for single input
                - Shape (batch, n_params) for batched input
        
        Returns:
            Expectation value of Z⊗Z⊗...⊗Z observable
                - Shape (1,) for single input
                - Shape (batch, 1) for batched input
        """
        # Device check
        if theta.is_cuda:
            raise RuntimeError(
                "QuantumLayer v0.1 supports CPU only. "
                "Use theta.cpu() or wait for v0.2 with CUDA support."
            )
        
        # Shape check
        if theta.dim() not in (1, 2):
            raise ValueError(f"theta must be 1D or 2D, got {theta.dim()}D")
        
        if theta.shape[-1] != self.n_params:
            raise ValueError(
                f"Expected {self.n_params} parameters for "
                f"{self.n_qubits} qubits × {self.n_layers} layers, "
                f"got {theta.shape[-1]}"
            )
        
        # Call the registered operator
        return torch.ops.quantum.expectation_z(theta, self.n_qubits, self.n_layers)
    
    def extra_repr(self) -> str:
        """Extra info for print(layer)."""
        return f"n_qubits={self.n_qubits}, n_layers={self.n_layers}, n_params={self.n_params}, observable=Z"
