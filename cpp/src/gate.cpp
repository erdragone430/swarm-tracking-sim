// Batched gating kernel: squared Mahalanobis distances of every measurement to every
// track, plus ln|2 pi S| per track. Reference: swarmtrack.association.gating.gate
// (Python loop) and kernels.gate_all_numpy; see docs/notes/cpp_acceleration.md.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;

using In2 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using In3 = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using InB = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

namespace {

constexpr double kPi = 3.14159265358979323846;

// Same as swarmtrack.core.angles.wrap_angle: ((a + pi) mod 2 pi) - pi, with the
// result of the modulo in [0, 2 pi) like numpy's floor-mod.
double wrap_angle(double a) {
    const double two_pi = 2.0 * kPi;
    double r = std::fmod(a + kPi, two_pi);
    if (r < 0.0) r += two_pi;
    return r - kPi;
}

// In-place Cholesky S = L L^T of a small dense matrix (row-major, n x n).
void cholesky(std::vector<double>& L, int n) {
    for (int j = 0; j < n; ++j) {
        double d = L[j * n + j];
        for (int k = 0; k < j; ++k) d -= L[j * n + k] * L[j * n + k];
        if (d <= 0.0) throw std::runtime_error("innovation covariance is not positive definite");
        d = std::sqrt(d);
        L[j * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double s = L[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = s / d;
        }
        for (int k = j + 1; k < n; ++k) L[j * n + k] = 0.0;
    }
}

}  // namespace

// Z: (M, n) measurements; z_pred: (T, n); S: (T, n, n); angle: (n,) which components
// are angles. Returns (d2 (T, M), log_det (T,)) with log_det = ln|2 pi S|.
nb::tuple gate_all(In2 Z, In2 z_pred, In3 S, InB angle) {
    const size_t M = Z.shape(0), T = z_pred.shape(0), n = Z.shape(1);
    if (z_pred.shape(1) != n || S.shape(0) != T || S.shape(1) != n || S.shape(2) != n ||
        angle.shape(0) != n)
        throw std::invalid_argument("gate_all: inconsistent shapes");

    double* d2 = new double[T * M];
    double* log_det = new double[T];
    const double *z = Z.data(), *zp = z_pred.data(), *s = S.data();
    const bool* ang = angle.data();
    {
        nb::gil_scoped_release release;
        std::vector<double> L(n * n), y(n);
        const double log_2pi = std::log(2.0 * kPi);
        for (size_t t = 0; t < T; ++t) {
            for (size_t k = 0; k < n * n; ++k) L[k] = s[t * n * n + k];
            cholesky(L, static_cast<int>(n));
            double ld = static_cast<double>(n) * log_2pi;
            for (size_t i = 0; i < n; ++i) ld += 2.0 * std::log(L[i * n + i]);
            log_det[t] = ld;
            for (size_t m = 0; m < M; ++m) {
                double acc = 0.0;
                for (size_t i = 0; i < n; ++i) {  // forward substitution L w = y
                    double r = z[m * n + i] - zp[t * n + i];
                    if (ang[i]) r = wrap_angle(r);
                    for (size_t k = 0; k < i; ++k) r -= L[i * n + k] * y[k];
                    y[i] = r / L[i * n + i];
                    acc += y[i] * y[i];
                }
                d2[t * M + m] = acc;
            }
        }
    }
    nb::capsule own_d2(d2, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    nb::capsule own_ld(log_det, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::make_tuple(nb::ndarray<nb::numpy, double, nb::ndim<2>>(d2, {T, M}, own_d2),
                          nb::ndarray<nb::numpy, double, nb::ndim<1>>(log_det, {T}, own_ld));
}

NB_MODULE(_gate, m) {
    m.doc() = "Batched gating kernel for swarmtrack";
    m.def("gate_all", &gate_all, nb::arg("Z"), nb::arg("z_pred"), nb::arg("S"),
          nb::arg("angle"),
          "Squared Mahalanobis distances (T, M) and ln|2 pi S| (T,) for all tracks at once.");
}
