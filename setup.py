#!/usr/bin/env python
# setup.py

"""
Build script for torch-quantum C++ extension.

Phase 2 Features:
- SIMD vectorization (AVX2 on x86, NEON on ARM)
- OpenMP threading for parallel execution
- Adjoint differentiation support

Usage:
    pip install -e .           # Development install
    pip install -e ".[dev]"    # With dev dependencies
    python setup.py build_ext --inplace  # Build only
"""

import os
import sys
import platform
from pathlib import Path
from setuptools import setup, find_packages

# Check for PyTorch before importing torch.utils.cpp_extension
try:
    import torch
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not found. C++ extension will not be built.")


def detect_simd_flags():
    """Detect and return appropriate SIMD compiler flags."""
    machine = platform.machine().lower()
    system = platform.system()
    flags = []
    
    if machine in ('x86_64', 'amd64', 'x86'):
        # x86 - try AVX2
        if system == 'Windows':
            flags.append('/arch:AVX2')
        else:
            flags.append('-mavx2')
            flags.append('-mfma')  # Fused multiply-add
    elif machine in ('arm64', 'aarch64'):
        # ARM - NEON is enabled by default on 64-bit ARM
        pass
    
    return flags


def detect_openmp_flags():
    """Detect and return OpenMP compiler/linker flags."""
    system = platform.system()
    compile_flags = []
    link_flags = []
    
    if system == 'Darwin':  # macOS
        # Check for Homebrew libomp
        homebrew_paths = ['/opt/homebrew/opt/libomp', '/usr/local/opt/libomp']
        omp_path = None
        for path in homebrew_paths:
            if os.path.exists(path):
                omp_path = path
                break
        
        if omp_path:
            compile_flags.extend([
                '-Xpreprocessor', '-fopenmp',
                f'-I{omp_path}/include'
            ])
            link_flags.extend([
                f'-L{omp_path}/lib',
                '-lomp'
            ])
        else:
            print("NOTE: OpenMP not found on macOS. Install with: brew install libomp")
            compile_flags.append('-DTQ_NO_OPENMP')
            
    elif system == 'Linux':
        compile_flags.append('-fopenmp')
        link_flags.append('-fopenmp')
        
    elif system == 'Windows':
        compile_flags.append('/openmp')
    
    return compile_flags, link_flags


def get_extensions():
    """Build C++ extension if PyTorch is available."""
    if not HAS_TORCH:
        return []
    
    # Source files - v1 + v2
    sources = [
        "torch_quantum/csrc/simulator.cpp",
        "torch_quantum/csrc/simulator_v2.cpp",
        "torch_quantum/csrc/quantum_ops.cpp",
        "torch_quantum/csrc/quantum_ops_v2.cpp",
        "torch_quantum/csrc/bindings.cpp",
    ]
    
    # Filter to existing files
    existing_sources = []
    for src in sources:
        if os.path.exists(src):
            existing_sources.append(src)
        else:
            print(f"NOTE: Source file not found (skipping): {src}")
    
    if not existing_sources:
        print("WARNING: No source files found. C++ extension will not be built.")
        return []
    
    # Base compiler flags
    system = platform.system()
    if system == 'Windows':
        compile_args = ['/std:c++17', '/O2', '/W3']
    else:
        compile_args = [
            '-std=c++17',
            '-O3',
            '-Wall',
            '-Wextra',
            '-Wno-unused-parameter',
            '-fvisibility=hidden',
        ]
    
    link_args = []
    
    # Add platform-specific flags
    if system == 'Darwin':
        compile_args.extend(['-stdlib=libc++', '-mmacosx-version-min=10.14'])
    
    # Add SIMD flags
    simd_flags = detect_simd_flags()
    compile_args.extend(simd_flags)
    if simd_flags:
        print(f"SIMD enabled: {simd_flags}")
    
    # Add OpenMP flags
    omp_compile, omp_link = detect_openmp_flags()
    compile_args.extend(omp_compile)
    link_args.extend(omp_link)
    if omp_compile and '-DTQ_NO_OPENMP' not in omp_compile:
        print(f"OpenMP enabled")
    
    return [
        CppExtension(
            name="torch_quantum._quantum_C",
            sources=existing_sources,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
            include_dirs=["torch_quantum/csrc"],
        )
    ]


def get_cmdclass():
    """Get command class for building extensions."""
    if HAS_TORCH:
        return {"build_ext": BuildExtension}
    return {}


def get_version():
    """Read version from __init__.py"""
    init_path = Path("torch_quantum/__init__.py")
    if init_path.exists():
        with open(init_path) as f:
            for line in f:
                if line.startswith("__version__"):
                    return line.split("=")[1].strip().strip('"').strip("'")
    return "2.0.0"


def get_long_description():
    """Read README for long description."""
    readme_path = Path("README.md")
    if readme_path.exists():
        with open(readme_path, encoding="utf-8") as f:
            return f.read()
    return ""


setup(
    name="torch-quantum",
    version=get_version(),
    author="Lee Bellamy",
    description="PyTorch-native quantum circuit simulator with SIMD/OpenMP/adjoint differentiation",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests", "tests.*", "benchmarks", "benchmarks.*"]),
    ext_modules=get_extensions(),
    cmdclass=get_cmdclass(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "qiskit>=1.0.0",
            "qiskit-aer>=0.13.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: C++",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="quantum computing, pytorch, autograd, machine learning, SIMD, OpenMP",
)
