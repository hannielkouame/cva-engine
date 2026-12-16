// Python module `cvaengine`: exposes the C++ exposure engine.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "engine.hpp"

namespace py = pybind11;
using namespace cva;
using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::array_t<double> to_np(const std::vector<double>& v) {
    return py::array_t<double>(v.size(), v.data());
}

static Engine make_engine(double a, double sigma, std::vector<double> nss, std::vector<double> times,
                          std::vector<py::dict> trades) {
    if (nss.size() != 6) throw std::invalid_argument("nss must have 6 parameters");
    HullWhite hw{a, sigma, NSS{nss[0], nss[1], nss[2], nss[3], nss[4], nss[5]}};
    std::vector<Trade> tv;
    for (auto& d : trades) {
        Trade t;
        t.notional = d["notional"].cast<double>();
        t.fixed_rate = d["fixed_rate"].cast<double>();
        t.maturity = d["maturity"].cast<double>();
        t.start = d.contains("start") ? d["start"].cast<double>() : 0.0;
        t.payer = d.contains("payer") ? d["payer"].cast<bool>() : true;
        t.fixed_freq = d.contains("fixed_freq") ? d["fixed_freq"].cast<int>() : 2;
        t.float_freq = d.contains("float_freq") ? d["float_freq"].cast<int>() : 4;
        tv.push_back(t);
    }
    return Engine(hw, times, tv);
}

PYBIND11_MODULE(cvaengine, m) {
    m.doc() = "Hull-White counterparty exposure engine (C++)";
    py::class_<Engine>(m, "Engine")
        .def(py::init(&make_engine), py::arg("a"), py::arg("sigma"), py::arg("nss"), py::arg("times"),
             py::arg("trades"))
        .def("simulate_from_normals",
             [](const Engine& e, arr Z1, arr Z2) {
                 int n = (int)Z1.shape(0), nT = e.n_times();
                 if (Z1.shape(1) != nT - 1 || Z2.shape(1) != nT - 1)
                     throw std::invalid_argument("normals must be (n_paths, n_times-1)");
                 py::array_t<double> X({n, nT}), D({n, nT});
                 auto x = X.mutable_data(), d = D.mutable_data();
                 for (int p = 0; p < n; ++p)
                     e.path_from_normals(Z1.data() + (size_t)p * (nT - 1), Z2.data() + (size_t)p * (nT - 1),
                                         x + (size_t)p * nT, d + (size_t)p * nT);
                 return py::make_tuple(X, D);
             })
        .def("value_paths",
             [](const Engine& e, arr X) {
                 int n = (int)X.shape(0), nT = e.n_times();
                 if (X.shape(1) != nT) throw std::invalid_argument("x must be (n_paths, n_times)");
                 auto v = e.value_paths(X.data(), n);
                 py::array_t<double> out({n, nT});
                 std::copy(v.begin(), v.end(), out.mutable_data());
                 return out;
             })
        .def("run",
             [](const Engine& e, int n_paths, uint64_t seed, double pfe_q, bool keep_V) {
                 ExposureResult r;
                 {
                     py::gil_scoped_release release;
                     r = e.run(n_paths, seed, pfe_q, keep_V);
                 }
                 py::dict d;
                 d["EE"] = to_np(r.EE); d["ENE"] = to_np(r.ENE); d["PFE"] = to_np(r.PFE);
                 d["dEE"] = to_np(r.dEE); d["dENE"] = to_np(r.dENE);
                 d["EE_gross"] = to_np(r.EE_gross); d["dEE_gross"] = to_np(r.dEE_gross);
                 d["mean_V"] = to_np(r.mean_V);
                 if (keep_V) {
                     int n = (int)(r.V.size() / e.n_times());
                     py::array_t<double> V({n, e.n_times()});
                     std::copy(r.V.begin(), r.V.end(), V.mutable_data());
                     d["V"] = V;
                 }
                 return d;
             },
             py::arg("n_paths"), py::arg("seed") = 42, py::arg("pfe_q") = 0.95, py::arg("keep_V") = false);
}
