// Host-side PhenomD templates and the exact calibrated refit used at the three stage boundaries.
#include "likelihood/exact.h"

extern "C" void gwsl_cuda_templates(const double* f, int nf, const double* p, int n, double f_ref, double df,
                                    const float* rd, const float* damp, int nq, double* amplitude, double* phase) {
    const gwsl::QNMTables qnm{rd, damp, nq};
#pragma omp parallel for if (n > 1)
    for (int i = 0; i < n; ++i) {
        const double* x = p + 4 * i;
        const auto h = gwsl::phenomd_setup<gwsl::BOTH_PARTS, double>(x[0], x[1], x[2], x[3], f_ref, df, qnm);
        for (int k = 0; k < nf; ++k) {
            const size_t index = (size_t)i * nf + k;
            gwsl::phenomd_amplitude_phase(h, f[k], amplitude + index, phase + index);
        }
    }
}

extern "C" void gwsl_cuda_refit_network(const double* f, int nf, const double* data, const double* weight,
                                        const double* basis, const double* geometry, const double* sigma2, double f_ref,
                                        double df, double t_trigger, double gmst, const float* rd, const float* damp,
                                        int nq, const double* p, int n, double* out, double* arrivals, int nd) {
    if (nd < 1 || nd > 3) return;
    gwsl::ExactTables t = {};
    t.n_frequencies = nf;
    t.n_detectors = nd;
    t.n_nodes = gwsl::EXACT_NODES;
    t.f = f;
    t.data = data;
    t.weight = weight;
    t.basis = basis;
    t.detectors = geometry;
    t.f_ref = f_ref;
    t.df = df;
    t.t_trigger = t_trigger;
    t.gmst = gmst;
    t.calibration_shift_max = 3.;
    t.qnm = gwsl::QNMTables{rd, damp, nq};
    gwsl::finish_exact_tables(t, sigma2);
    gwsl::exact_log_likelihoods(t, n, 10, p, out);
    for (int i = 0; i < n; ++i) {
        const double* x = p + 10 * i;
        for (int d = 0; d < t.n_detectors; ++d) {
            const double* tensor = geometry + 12 * d;
            const auto response = gwsl::detector_response(tensor, tensor + 9, x[6], x[7], x[8], gmst);
            arrivals[t.n_detectors * i + d] = t_trigger + x[9] + response.delay;
        }
    }
}
