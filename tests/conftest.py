# tests/conftest.py
"""
Pytest configuration and fixtures for torch-quantum tests.
"""

import pytest
import torch
import numpy as np


@pytest.fixture(autouse=True)
def reset_grad_method():
    """Reset gradient method to 'auto' after each test."""
    yield
    try:
        from torch_quantum import set_grad_method
        set_grad_method('auto')
    except (ImportError, RuntimeError):
        pass


@pytest.fixture
def tolerance():
    """Default numerical tolerance."""
    return 1e-10


@pytest.fixture
def seed():
    """Set random seeds for reproducibility."""
    torch.manual_seed(42)
    np.random.seed(42)
    return 42


def pytest_configure(config):
    """Add custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "requires_qiskit: marks tests that need qiskit installed"
    )
    config.addinivalue_line(
        "markers", "requires_cpp: marks tests that need C++ extension"
    )
