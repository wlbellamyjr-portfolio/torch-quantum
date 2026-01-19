// torch_quantum/csrc/bindings.cpp
// Combined v1 + v2 bindings for Phase 2

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <torch/extension.h>
#include "simulator.h"
#include "simulator_v2.h"

namespace py = pybind11;

// Forward declarations from quantum_ops.cpp (v1)
torch::Tensor quantum_expectation_z_forward(
    const torch::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
);

torch::Tensor quantum_expectation_z_parameter_shift(
    const torch::Tensor& theta,
    int64_t n_qubits,
    int64_t n_layers
);

// Forward declarations from quantum_ops_v2.cpp
namespace tq {
    at::Tensor quantum_forward_v2(const at::Tensor& theta, int64_t n_qubits, int64_t n_layers);
    std::tuple<at::Tensor, at::Tensor> quantum_forward_backward_v2(
        const at::Tensor& theta, const at::Tensor& grad_output,
        int64_t n_qubits, int64_t n_layers);
    at::Tensor quantum_backward_v2(
        const at::Tensor& theta, const at::Tensor& grad_output,
        int64_t n_qubits, int64_t n_layers);
}

// Feature detection
static bool _has_simd() {
#if defined(TQ_USE_AVX2) || defined(TQ_USE_NEON)
    return true;
#else
    return false;
#endif
}

static bool _has_openmp() {
#ifdef TQ_USE_OPENMP
    return true;
#else
    return false;
#endif
}

/**
 * Combined PYBIND11_MODULE for v1 + v2 functionality.
 */
PYBIND11_MODULE(_quantum_C, m) {
    m.doc() = "torch-quantum C++ extension with SIMD/OpenMP/adjoint support";
    
    // === V1 StatevectorSimulator ===
    py::class_<tq::StatevectorSimulator>(m, "StatevectorSimulator")
        .def(py::init<int>(), py::arg("n_qubits"))
        .def("rx", &tq::StatevectorSimulator::rx,
             py::arg("qubit"), py::arg("angle"))
        .def("ry", &tq::StatevectorSimulator::ry,
             py::arg("qubit"), py::arg("angle"))
        .def("rz", &tq::StatevectorSimulator::rz,
             py::arg("qubit"), py::arg("angle"))
        .def("cnot", &tq::StatevectorSimulator::cnot,
             py::arg("control"), py::arg("target"))
        .def("expectation_z_all", &tq::StatevectorSimulator::expectation_z_all)
        .def("reset", &tq::StatevectorSimulator::reset)
        .def("get_statevector", &tq::StatevectorSimulator::get_statevector)
        .def_property_readonly("n_qubits", &tq::StatevectorSimulator::n_qubits)
        .def_property_readonly("dim", &tq::StatevectorSimulator::dim)
        .def("execute_and_measure_z", 
             [](tq::StatevectorSimulator& self, 
                const std::vector<double>& theta, 
                int n_layers) -> double {
                 int n_qubits = self.n_qubits();
                 int idx = 0;
                 
                 for (int layer = 0; layer < n_layers; ++layer) {
                     for (int q = 0; q < n_qubits; ++q) {
                         self.rx(q, theta[idx++]);
                         self.ry(q, theta[idx++]);
                         self.rz(q, theta[idx++]);
                     }
                     for (int q = 0; q < n_qubits - 1; ++q) {
                         self.cnot(q, q + 1);
                     }
                 }
                 
                 return self.expectation_z_all();
             },
             py::arg("theta"), py::arg("n_layers"));
    
    // === V2 StatevectorSimulator (SIMD/OpenMP/Adjoint) ===
    py::class_<tq::StatevectorSimulatorV2>(m, "StatevectorSimulatorV2")
        .def(py::init<int>(), py::arg("n_qubits"))
        .def("rx", &tq::StatevectorSimulatorV2::rx,
             py::arg("qubit"), py::arg("angle"))
        .def("ry", &tq::StatevectorSimulatorV2::ry,
             py::arg("qubit"), py::arg("angle"))
        .def("rz", &tq::StatevectorSimulatorV2::rz,
             py::arg("qubit"), py::arg("angle"))
        .def("cnot", &tq::StatevectorSimulatorV2::cnot,
             py::arg("control"), py::arg("target"))
        .def("expectation_z_all", &tq::StatevectorSimulatorV2::expectation_z_all)
        .def("reset", &tq::StatevectorSimulatorV2::reset)
        .def("get_statevector", &tq::StatevectorSimulatorV2::get_statevector)
        .def("set_statevector", &tq::StatevectorSimulatorV2::set_statevector)
        .def("start_recording", &tq::StatevectorSimulatorV2::start_recording)
        .def("stop_recording", &tq::StatevectorSimulatorV2::stop_recording)
        .def("is_recording", &tq::StatevectorSimulatorV2::is_recording)
        .def("adjoint_differentiate", &tq::StatevectorSimulatorV2::adjoint_differentiate,
             py::arg("grad_output"))
        .def_property_readonly("n_qubits", &tq::StatevectorSimulatorV2::n_qubits)
        .def_property_readonly("dim", &tq::StatevectorSimulatorV2::dim)
        .def_static("set_num_threads", &tq::StatevectorSimulatorV2::set_num_threads)
        .def_static("get_num_threads", &tq::StatevectorSimulatorV2::get_num_threads);
    
    // === Batch Simulator ===
    py::class_<tq::BatchSimulator>(m, "BatchSimulator")
        .def_static("execute_batch", &tq::BatchSimulator::execute_batch,
                   py::arg("theta"), py::arg("n_qubits"), py::arg("n_layers"))
        .def_static("adjoint_batch", &tq::BatchSimulator::adjoint_batch,
                   py::arg("theta"), py::arg("grad_outputs"), 
                   py::arg("n_qubits"), py::arg("n_layers"));
    
    // === V1 Operations (parameter-shift) ===
    m.def("quantum_expectation_z_forward", 
          &quantum_expectation_z_forward,
          py::arg("theta"), py::arg("n_qubits"), py::arg("n_layers"),
          "Execute quantum circuit forward pass (v1)");
    
    m.def("quantum_expectation_z_parameter_shift",
          &quantum_expectation_z_parameter_shift,
          py::arg("theta"), py::arg("n_qubits"), py::arg("n_layers"),
          "Compute gradients using parameter-shift rule");
    
    // === V2 Operations (adjoint differentiation) ===
    m.def("quantum_forward_v2", &tq::quantum_forward_v2,
          py::arg("theta"), py::arg("n_qubits"), py::arg("n_layers"),
          "Execute quantum circuit (v2 with SIMD/OpenMP)");
    
    m.def("quantum_forward_backward_v2", &tq::quantum_forward_backward_v2,
          py::arg("theta"), py::arg("grad_output"), 
          py::arg("n_qubits"), py::arg("n_layers"),
          "Forward + backward with adjoint differentiation");
    
    m.def("quantum_backward_v2", &tq::quantum_backward_v2,
          py::arg("theta"), py::arg("grad_output"),
          py::arg("n_qubits"), py::arg("n_layers"),
          "Backward pass with adjoint differentiation");
    
    // === Feature Detection ===
    m.def("has_simd", &_has_simd, "Check if SIMD (AVX2/NEON) is available");
    m.def("has_openmp", &_has_openmp, "Check if OpenMP is available");
    m.def("get_num_threads", &tq::StatevectorSimulatorV2::get_num_threads,
          "Get number of OpenMP threads");
    m.def("set_num_threads", &tq::StatevectorSimulatorV2::set_num_threads,
          py::arg("n"), "Set number of OpenMP threads");
}
