// C ABI for synchronous SEOBNR CUDA calls. The sampler's initial live set is supplied by the
// caller. All proposals, density evaluations and stopping decisions run on the device.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "gpu/cuda_stage.h"
#include "gpu/seobnr_common.cuh"
#include "likelihood/seobnr_capture_edges.cuh"

namespace gwsl::cuda_stage {

struct Input {
    const double* doubles;
    const float* floats;
    int nd, nf, n_bins, first_bin, rows;
    const float* relative;
    int length, count;
    const float* edge_table;
    int edge_size;
    // bins in time (likelihood/seobnr_time_bins.cuh, gwsl.kernels.seobnr_time_bins): the header, the bins in radius,
    // the times, and what the tables of the sums are made from (seobnr_bin_tables.cuh)
    const double* bins;
    long long bins_size;
};

// The tables of the sums of the bins in time are made on the device and kept from one call to the next: they are
// several GB and take seconds. One set: that of the bins and of the event of the last call.
static float* kept_bin_tables = nullptr;
static size_t kept_bin_floats = 0;
static uint64_t kept_bin_key = 0;
// A key of doubles, word by word.
static uint64_t words_key(uint64_t key, const double* values, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t word;
        std::memcpy(&word, values + i, sizeof(word));
        key = (key ^ word) * 1099511628211ull;
    }
    return key;
}

void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Call {
    cudaStream_t s = cudaStreamPerThread;
    SeobnrTables table;
    int rows;
    std::vector<void*> blocks;

    ~Call() {
        for (auto p : blocks) cudaFreeAsync(p, s);
        cudaStreamSynchronize(s);
    }
    template <typename T>
    T* reserve(size_t n, const T* src = nullptr) {
        void* p;
        check_cuda(cudaMallocAsync(&p, std::max<size_t>(1, n) * sizeof(T), s));
        blocks.push_back(p);
        if (src && n) check_cuda(cudaMemcpyAsync(p, src, n * sizeof(T), cudaMemcpyHostToDevice, s));
        return static_cast<T*>(p);
    }
    template <typename T>
    void copy(T* dst, const T* src, size_t n) {
        check_cuda(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    void setup_relative(const Input& in) {
        constexpr int D = seobnr::kDetN;
        const int B = in.count, E = B + 1;
        const int length = (1 + 174 * D) * B + 10 * D + 360 + 4950 + 12 * D * E;
        if (!in.relative || !in.edge_table || B < 4 || B > 428 || E % 16 == 0 || in.length != length)
            throw std::invalid_argument("invalid SEOBNR relative bin table");
        // Host layout of seobnr_moments.py. Only the sparse coefficients and edge factors
        // are uploaded. No point-by-point complex matches or full-grid spectra are retained.
        auto& rb = table.rb;
        auto& t = rb.tables;
        t.n_detectors = D;
        t.n_nodes = 10;
        t.n_edges = E;
        t.n_bins = B;
        const auto widths = in.relative, a0 = widths + B, a1 = a0 + 10 * D * B, b0 = a1 + 10 * D * B,
                   b1 = b0 + 50 * D * B, b2 = b1 + 50 * D * B, phi = b2 + 50 * D * B, ranges = phi + 4 * D * B,
                   k1 = ranges + 10 * D, kk = k1 + 360, factors = kk + 4950;
        t.range = reserve<float>(10 * D, ranges);
        std::vector<float> constants;
        std::vector<int> order, k1_n, kq_n;
        std::vector<int2> k1_list, kq_list;
        int longest = 0;
        const double err = acct_constants(t, widths, a0, a1, b0, b1, b2, phi, ranges, constants, order, &longest);
        if (!(err < 1e-6)) throw std::invalid_argument("unsupported calibration basis");
        acct_lists(t, k1, kk, k1_list, k1_n, kq_list, kq_n);
        rb.constants = {reinterpret_cast<float4*>(reserve<float>(constants.size(), constants.data())),
                        reserve<int>(order.size(), order.data()),
                        longest,
                        reserve<int2>(k1_list.size(), k1_list.data()),
                        reserve<int>(k1_n.size(), k1_n.data()),
                        reserve<int2>(kq_list.size(), kq_list.data()),
                        reserve<int>(kq_n.size(), kq_n.data())};
        auto& bins = table.edges;
        bins.count = E;
        bins.inverse = reinterpret_cast<float2*>(reserve<float>(12 * D * E, factors));
        bins.summary = bins.inverse + 5 * D * E;
        rb.active = reserve<int>(1);
        rb.ratios = reserve<float>((size_t)rows * 10 * D * E);
        rb.moments = reserve<float>((size_t)rows * 9 * D * N_MOMENTS);
        rb.sums = reserve<float>((size_t)rows * D * sums_stride(t));
        check_cuda(cudaStreamSynchronize(s));  // release the temporary host vectors
    }
    // The tables of the bins in time, as gwsl.kernels.seobnr_time_bins packs them, and the memory of the rows.
    void setup_bins(const Input& in) {
        using namespace seobnr;
        constexpr int kHead = 26;
        const double* h = in.bins;
        if (in.bins_size < kHead || in.length || in.edge_size) throw std::invalid_argument("invalid time bins");
        TimeBins& bins = table.bins;
        RadialBins& orbit = bins.orbit;
        orbit.count = (int)h[0];
        orbit.points = (int)h[1];
        orbit.omega_ten = h[2];
        orbit.inside = h[3];
        orbit.pace = h[4];
        orbit.beyond = h[5];
        orbit.settled = h[6];
        bins.edges = (int)h[7];
        bins.left = (int)h[8];
        bins.members = (int)h[9];
        bins.stretch_first = h[10];
        bins.stretch_step = log(h[11]);  // the header has the ratio of two members
        bins.total_mass = h[12];
        bins.arrivals = (int)h[13];
        for (int d = 0; d < kDetN; ++d) bins.first_arrival[d] = (int)h[14 + d];
        bins.mode_times = (int)h[17];
        bins.spin_up = (int)h[18];
        bins.spin_down = (int)h[19];
        bins.offsets = (int)h[20];
        bins.options = (int)h[21];
        bins.grid_first = (int)h[22];
        bins.grid_count = (int)h[23];
        bins.member_power = h[24];
        bins.nu = h[25];
        orbit.panel = bins.options & kBinPanel90 ? kPanelRatio : bins.options & kBinPanel85 ? 0.85 : 0.8;
        bins.padded = (2 * bins.edges + 15) / 16 * 16;
        const size_t k = bins.padded, members = bins.members, groups = members * (size_t)bins.offsets;
        const bool sizes = orbit.count >= 4 && orbit.count <= 256 && orbit.points >= 2 && bins.edges >= 8
                           && bins.left >= 4 && bins.left < bins.edges && bins.members >= 1 && bins.members <= 256
                           && bins.arrivals >= 1 && bins.mode_times >= 4 && bins.mode_times <= kModeTimesMost
                           && bins.spin_up >= 4 && bins.spin_up <= kSpinUp && bins.spin_down >= 4
                           && bins.spin_down <= kSpinDown && bins.stretch_first > 0.0 && h[11] > 1.0 && orbit.pace > 0.0
                           && bins.offsets >= 1 && bins.offsets <= 64 && bins.member_power >= 0.0
                           && bins.member_power <= 1.0 && bins.nu > 0.0 && bins.nu <= 0.25;
        const int nb = in.n_bins;
        const size_t packed =
            kHead + (size_t)orbit.count * kEdgeWords + (size_t)orbit.points * kListWords + bins.mode_times + bins.edges;
        // what the tables of the sums are made from, after the edges
        const size_t node_words = (size_t)kCalInt * kDataMoments * kCalN,
                     pair_words = (size_t)kSplitMoments * kNodePairs;
        const size_t reference = groups * kDetN * kGroups * bins.edges;  // pairs of doubles
        const size_t doubles = packed + nb + node_words + pair_words + 2 * kGroups
                               + (size_t)kGroups * carrier_points(bins.grid_count) + 2 * reference;
        const size_t carriers = (2 * members * kGroups * bins.edges + 3) / 4 * 4;
        const size_t pairs = members * kDetN * 2 * kHarmonicPairs * k * k;
        const size_t splits = groups * kDetN * kHarmonicPairs * k * kSplitWidth;
        const size_t phases = 2 * members * kDetN * bins.arrivals * k;
        const size_t data = members * kDetN * bins.arrivals * kGroups * k * kNodeData;
        // (the grid of the bin functions: from before the start of the segment to after the arrival sample)
        if (!sizes || 2 * bins.edges > 256 || bins.edges - bins.left < 4 || bins.grid_first > -table.event.samples
            || bins.grid_count < 2 - bins.grid_first || bins.grid_count > 2 * table.event.samples
            || (size_t)in.bins_size != doubles)
            throw std::invalid_argument("the time bins have the wrong size");
        const double* d = reserve<double>(doubles, in.bins);
        orbit.edges = d + kHead;
        orbit.list = orbit.edges + (size_t)orbit.count * kEdgeWords;
        bins.mode_at = orbit.list + (size_t)orbit.points * kListWords;
        bins.edge_at = bins.mode_at + bins.mode_times;
        // The tables of the sums: those kept, or made now (bins has what their kernels read of it).
        const size_t floats = carriers + pairs + splits + phases + data;
        uint64_t key = words_key(words_key(14695981039346656037ull, in.bins, 21), in.bins + 22, doubles - 22);
        key = words_key(key, in.doubles, in.nd);  // (word 21 has the options, which the tables do not read)
        if (!kept_bin_tables || kept_bin_key != key || kept_bin_floats != floats) {
            if (kept_bin_tables) check_cuda(cudaFree(kept_bin_tables));
            kept_bin_tables = nullptr;
            void* memory;
            check_cuda(cudaMalloc(&memory, floats * sizeof(float)));
            kept_bin_tables = static_cast<float*>(memory);
            kept_bin_floats = floats;
            kept_bin_key = 0;  // until they are made
            check_cuda(cudaMemsetAsync(kept_bin_tables, 0, floats * sizeof(float), s));
            BinTableInputs from;
            from.response = d + packed;
            from.to_nodes = from.response + nb;
            from.to_pairs = from.to_nodes + node_words;
            from.rate = from.to_pairs + pair_words;
            from.theta = from.rate + 2 * kGroups;
            // (pairs of doubles are read at multiples of 16 bytes: a block of their own)
            from.reference =
                reserve<double2>(reference, reinterpret_cast<const double2*>(in.bins + (doubles - 2 * reference)));
            const size_t K = bins.edges, inner = pair_inner(nb), spectra = (size_t)kGroups * 2 * K * nb;
            std::vector<float> to_nodes(in.bins + packed + nb, in.bins + packed + nb + node_words);
            BinTableScratch w;
            w.first = reserve<int>(bins.grid_count);
            w.weight = reserve<double>((size_t)bins.grid_count * 4);
            w.support = reserve<int>(2 * K);
            w.root = reserve<float2>(table.event.samples);
            w.turn = reserve<double2>(table.event.samples / 2);
            w.fold = reserve<double2>(K * table.event.samples);
            w.to_nodes = reserve<float>(node_words, to_nodes.data());
            w.carrier = reserve<double2>((size_t)kGroups * bins.grid_count);
            w.at_edges = reserve<double2>(kGroups * K);
            w.spectra = reserve<double2>(spectra);
            w.single = reserve<float2>(spectra);
            w.left = reserve<float>(kGroups * k * inner);
            w.right = reserve<float>(inner * kGroups * 2 * k);
            w.product = reserve<float>(kGroups * k * kGroups * 2 * k);
            w.partner = reserve<double2>((size_t)bins.offsets * kDetN * kGroups * nb);
            w.moments = reserve<double2>((size_t)(bins.offsets + 1) * kDetN * kHarmonicPairs * 2 * K * kSplitMoments);
            check_cuda(cudaMemsetAsync(w.left, 0, kGroups * k * inner * sizeof(float), s));
            check_cuda(cudaMemsetAsync(w.right, 0, inner * kGroups * 2 * k * sizeof(float), s));
            const auto start = std::chrono::steady_clock::now();
            seobnr_bin_tables(s, bins, table.event, table.dt, table.data, table.data32, from, w, kept_bin_tables);
            check_cuda(cudaGetLastError());
            check_cuda(cudaStreamSynchronize(s));  // (and to_nodes may go)
            kept_bin_key = key;
            fprintf(stderr, "SEOBNR time bins: the tables of %d members, %.0f MB, made in %.2f s\n", bins.members,
                    floats * sizeof(float) / 1e6,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        const float* f = kept_bin_tables;
        bins.carrier = reinterpret_cast<const float2*>(f);
        bins.pair = f + carriers;
        bins.split = bins.pair + pairs;
        bins.phase = reinterpret_cast<const float2*>(bins.split + splits);
        bins.data = bins.split + splits + phases;
        // the rows of a group are together and fill whole blocks of the products
        const size_t n = rows, slots = (n + kSplitRows * groups + kSplitRows - 1) / kSplitRows * kSplitRows;
        const size_t pair_slots = (n + kProductRows * members + kProductRows - 1) / kProductRows * kProductRows;
        bins.slots = (int)slots;
        bins.pair_slots = (int)pair_slots;
        bins.count = reserve<int>(2);
        bins.place = reserve<int>(n);
        bins.source = reserve<PhysRow>(n);
        bins.sky = reserve<LnlRow>(n);
        bins.ext = reserve<ExtRow>(n);
        bins.ln_l = reserve<double>(n);
        bins.aux = reserve<double>(n * kMargAux);
        bins.reason = reserve<int>(n);
        bins.spins = reserve<float>(n * kSpinKnots * kSpinWords);
        orbit.spins = bins.spins;
        orbit.hand = reserve<OrbitHand>(n);
        orbit.track = {reserve<double>(n * kOrbitPoints), reserve<double>(n * kOrbitPoints),
                       reserve<float>(n * kOrbitPoints), reserve<float>(n * kOrbitPoints),
                       reserve<float>(n * kOrbitPoints)};
        orbit.whole = reserve<unsigned long long>(kBinAgain + 1);
        check_cuda(cudaMemsetAsync(orbit.whole, 0, (kBinAgain + 1) * sizeof(unsigned long long), s));
        bins.failure = reserve<int>(n);
        bins.member = reserve<int>(n);
        bins.slot = reserve<int>(n * kDetN);
        bins.pair_slot = reserve<int>(n);
        bins.split_slot = reserve<int>(kDetN * pair_slots);
        bins.tally = reserve<int>(kDetN * 3 * groups);
        bins.member_tally = reserve<int>(4 * members);
        bins.block_group = reserve<int>(kDetN * slots / kSplitRows);
        bins.block_member = reserve<int>(pair_slots / kProductRows);
        bins.arrival = reserve<int>(n * kDetN);
        bins.rest = reserve<float>(n * kDetN);
        bins.edge_rows = reserve<EdgeRow>(n);
        bins.envelopes = reserve<float>(n * bins.mode_times * kNodeSym);
        bins.mode_place = reserve<float>(n * bins.mode_times);
        // (with antisymmetric modes: the instants of their fits after the modes of a row, the parts of its nodes,
        // and what the fits read)
        const bool antisymmetric = !table.symmetric_only;
        bins.states = reserve<float>(n * (bins.mode_times + (antisymmetric ? kAsymSamples : 0)) * kOrbitValues);
        bins.parts = antisymmetric ? reserve<float>(n * bins.mode_times * kNodeParts) : nullptr;
        bins.asym = antisymmetric ? reserve<AsymRow>(n) : nullptr;
        bins.values = reserve<float>(kDetN * kGroups * pair_slots * k);
        bins.terms = reserve<float>(kDetN * kHarmonicPairs * 2 * k * slots);
        bins.power = reserve<float>(kDetN * kGroups * slots * kSplitWidth);
        bins.saved = reserve<double>(n);
        bins.counts = reserve<unsigned long long>(2 + kBinCodes);
        check_cuda(cudaMemsetAsync(bins.counts, 0, (2 + kBinCodes) * sizeof(unsigned long long), s));
        check_cuda(cudaMemsetAsync(bins.failure, 0, n * sizeof(int), s));
        check_cuda(cudaMemsetAsync(bins.reason, 0, n * sizeof(int), s));
        // (the values past the last edge of a row are never written: they meet zeros of the tables)
        check_cuda(cudaMemsetAsync(bins.values, 0, kDetN * kGroups * pair_slots * k * sizeof(float), s));
    }
    void setup(const Input& in) {
        rows = in.rows;
        if (in.nd <= 0 || in.nf <= 0 || rows < 1) throw std::invalid_argument("bad table or row size");
        const auto d = reserve<double>(in.nd, in.doubles);
        const auto f = reserve<float>(in.nf, in.floats);
        if (const char* error = seobnr_unpack(s, d, in.nd, f, in.nf, in.n_bins, in.first_bin, &table))
            throw std::invalid_argument(error);
        if (in.bins_size) setup_bins(in);
        if (in.length || in.edge_size || in.count) {
            using namespace seobnr;
            setup_relative(in);
            auto& u = table.edges;
            u.pitch = ((u.count + 15) / 16) * 16;
            if (in.edge_size >= 64 && in.edge_table[17] == 1.f) {
                if (!table.symmetric_only) throw std::invalid_argument("expected symmetric SEOBNR modes");
                u.table = reserve<float>(in.edge_size, in.edge_table);
                int pos = 64;
                for (int j = 0; j < 5; j++) {
                    const float size = in.edge_table[38 + j];
                    if (!(size >= 16 && size <= 4096) || size != int(size) || int(size) % 16)
                        throw std::invalid_argument("invalid symmetric term count");
                    int count = u.terms[j] = (int)size;
                    if (pos + count * (1 + 4 * u.pitch) > in.edge_size)
                        throw std::invalid_argument("truncated symmetric fit");
                    for (int i = 0; i < count; i++) {
                        unsigned code;
                        std::memcpy(&code, in.edge_table + pos + i, sizeof(code));
                        if (!code) continue;
                        int ell = (code >> 24) & 7, n = ((code >> 27) & 15) - 4;
                        if (j ? (ell < 2 || ell > 4 || abs(n) > ell)
                              : ((code & 15) > 10 || ((code >> 4) & 15) > 10 || ((code >> 8) & 15) > 10))
                            throw std::invalid_argument("invalid symmetric edge term");
                    }
                    u.codes[j] = u.table + pos;
                    pos += count * (1 + 4 * u.pitch);
                    u.input[j] = reserve<float>((size_t)rows * count * (j ? 4 : 1));
                }
                if (pos != in.edge_size) throw std::invalid_argument("unexpected symmetric fit length");
                u.coeff = reserve<float>((size_t)rows * 20 * u.pitch);
                return;
            }
            if (in.edge_size != 32 + kEdgeTerms * 36 * u.pitch)
                throw std::invalid_argument("unexpected spectral edge coefficient count");
            u.table = reserve<float>(in.edge_size, in.edge_table);
            u.x = reserve<float>(rows * kEdgeTerms);
            u.coeff = reserve<float>((size_t)rows * 20 * u.pitch);
            u.delta = reserve<float>((size_t)rows * 16 * u.pitch);
        }
    }
    SeobnrRows workspace(int n, bool post = false) {
        SeobnrRows r;
        auto take = [&](size_t size) -> void* { return reserve<char>(size); };
        const int chunk = seobnr_chunk_rows(post ? std::min(rows, 1024) : rows, n);
        if (!seobnr_rows(s, table, chunk, post, take, &r) || !seobnr_shared_memory(&r))
            throw std::runtime_error("SEOBNR workspace or shared-memory limit");
        return r;
    }
    void finish() {
        check_cuda(cudaGetLastError());
        check_cuda(cudaStreamSynchronize(s));
    }
    // How many rows of this call were binned, and why the others were not (the codes of BinFailure and
    // TimeBinFailure), to stderr.
    void report_bins() {
        using namespace seobnr;
        if (!table.bins.counts) return;
        unsigned long long counts[2 + kBinCodes], whole[kBinAgain + 1];
        copy(counts, table.bins.counts, 2 + kBinCodes);
        copy(whole, table.bins.orbit.whole, kBinAgain + 1);
        finish();
        fprintf(stderr, "SEOBNR time bins: %llu of %llu rows binned;", counts[0], counts[0] + counts[1]);
        for (int code = 0; code < kBinCodes; ++code)
            if (counts[2 + code]) fprintf(stderr, " reason %d: %llu", code, counts[2 + code]);
        // (a row whose edges did not hold has the model's own orbit, and is binned from there on)
        for (int code = 0; code <= kBinAgain; ++code)
            if (whole[code]) fprintf(stderr, " whole orbit after %d: %llu", code, whole[code]);
        fprintf(stderr, "\n");
    }
};

template <class Function>
const char* run(const Input* input, Function f) {
    static thread_local std::string error;
    try {
        Call c;
        c.setup(*input);
        f(c);
        c.finish();
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}

static Chart chart(const float* values) {
    Chart c = chart_from(values);
    if (!c.precessing || c.n_dimensions != 14) throw std::invalid_argument("expected a precessing chart");
    return c;
}

extern "C" const char* gwsl_cuda_eob_attachment(const Input* in, int n, const double* points, double* out) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || n > in->rows || c.table.edges.table) throw std::invalid_argument("invalid attachment capture");
        const size_t len = (size_t)n * kAttachmentFields;
        auto output = c.reserve<double>(len);
        check_cuda(cudaMemsetAsync(output, 0, len * sizeof(double), c.s));
        auto x = c.reserve<double>((size_t)n * 14, points);
        auto r = c.workspace(n);
        const auto& t = c.table;
        seobnr_front_physical<<<(n + 127) / 128, 128, 0, c.s>>>(r, x, n, t.f_min, t.f_ref, t.dt, t.symmetric_only,
                                                                t.t_trigger);
        seobnr_dynamics(c.s, r, n);
        capture_attachment<<<(n + 127) / 128, 128, 0, c.s>>>(n, r.dynamics, r.merger, output);
        c.copy(out, output, len);
    });
}

extern "C" const char* gwsl_cuda_eob_likelihood(const Input* in, int n, const double* p, double* out, float* capture) {
    return run(in, [&](Call& c) {
        if (capture && c.table.edges.table) throw std::invalid_argument("capture requires full likelihood");
        const size_t size = 2 * seobnr::kDetN * (1 + seobnr::kGroups) * in->n_bins;
        auto h = capture ? c.reserve<float>(size) : nullptr;
        if (h) check_cuda(cudaMemsetAsync(h, 0, size * sizeof(float), c.s));
        auto values = c.reserve<double>(n);
        auto rows = c.workspace(n);
        seobnr_physical_likelihood(c.s, c.table, rows, c.reserve<double>((size_t)n * 14, p), n, values, h);
        c.copy(out, values, n);
        if (h) c.copy(capture, h, size);
    });
}

// The likelihood of n points (at most the rows of the workspace) `repeats` times with the tables on the device, for
// its time: the mean of a pass [ms]. failures [n], or null: why each point was not binned (0: it was, or there are
// no bins).
extern "C" const char* gwsl_cuda_eob_likelihood_timed(const Input* in, int n, const double* p, int repeats, double* out,
                                                      double* milliseconds, int* failures) {
    return run(in, [&](Call& c) {
        if (n < 1 || n > in->rows || repeats < 1) throw std::invalid_argument("invalid timed likelihood");
        auto values = c.reserve<double>(n);
        auto points = c.reserve<double>((size_t)n * 14, p);
        auto rows = c.workspace(n);
        seobnr_physical_likelihood(c.s, c.table, rows, points, n, values);
        c.finish();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) seobnr_physical_likelihood(c.s, c.table, rows, points, n, values);
        c.finish();
        *milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / repeats;
        c.copy(out, values, n);
        if (failures) {
            if (c.table.bins.reason) c.copy(failures, c.table.bins.reason, n);
            else std::fill(failures, failures + n, 0);
        }
        c.report_bins();
    });
}

// The likelihood of n points from the bins in time, with what the kernels left of them on the way, to check a stage
// against the tables on the host. ints: for each point its place in the chunk, then for each place why it was not
// binned, its member, its pair slot, and for each detector its slot of the split and its table of the data
// (n (4 + 2 detectors)). rest (n, detectors): of each place. values, terms, power: the whole arrays of the products
// (TimeBins).
extern "C" const char* gwsl_cuda_eob_bins_state(const Input* in, int n, const double* p, double* out, int* ints,
                                                float* rest, float* values, float* terms, float* power) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        const TimeBins& bins = c.table.bins;
        if (n < 1 || n > in->rows || !bins.orbit.edges) throw std::invalid_argument("invalid request for the bins");
        auto ln_l = c.reserve<double>(n);
        auto points = c.reserve<double>((size_t)n * 14, p);
        auto rows = c.workspace(n);
        seobnr_physical_likelihood(c.s, c.table, rows, points, n, ln_l);
        const size_t slots = bins.slots, k = bins.padded;
        c.copy(out, ln_l, n);
        c.copy(ints, bins.place, n);
        c.copy(ints + n, bins.failure, n);
        c.copy(ints + 2 * n, bins.member, n);
        c.copy(ints + 3 * n, bins.pair_slot, n);
        c.copy(ints + 4 * n, bins.slot, (size_t)n * kDetN);
        c.copy(ints + (4 + kDetN) * n, bins.arrival, (size_t)n * kDetN);
        c.copy(rest, bins.rest, (size_t)n * kDetN);
        c.copy(values, bins.values, kDetN * kGroups * (size_t)bins.pair_slots * k);
        c.copy(terms, bins.terms, kDetN * kHarmonicPairs * 2 * k * slots);
        c.copy(power, bins.power, kDetN * kGroups * slots * kSplitWidth);
    });
}

// What the tables of the bins in time are made from (fiducial_kernel): the orbit, the equations or the waveform of
// one point, whose waveform starts at f_min [Hz].
extern "C" const char* gwsl_cuda_eob_fiducial(const Input* in, const double* point, double f_min, int kind, int n,
                                              const double* input, double* output) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (kind < 0 || kind > 3 || n < 1 || c.table.bins.orbit.edges || c.table.edges.table)
            throw std::invalid_argument("invalid request for the fiducial");
        const int items = kind == 3 ? 1 : n, width = kind == 3 ? 16 : kFiducialWidth[kind];
        auto x = c.reserve<double>(14, point);
        auto from = c.reserve<double>((size_t)items * (kind == 1 ? 5 : 1), kind == 3 ? nullptr : input);
        auto to = c.reserve<double>((size_t)items * width);
        auto r = c.workspace(1);
        const auto& t = c.table;
        seobnr_front_physical<<<1, 128, 0, c.s>>>(r, x, 1, f_min, t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
        seobnr_dynamics(c.s, r, 1);
        fiducial_kernel<<<(items + 63) / 64, 64, 0, c.s>>>(kind, items, r.dynamics, r.merger, r.source, from, to);
        c.copy(output, to, (size_t)items * width);
    });
}

// During the final full rescore we already have the complete calibrated phase
// likelihood. Draw from it now, before recycling the grid for the next chunk.
// The draw is keyed by the row in the rescore, independent of the chunk size.
extern "C" const char* gwsl_cuda_eob_score_and_draw(const Input* in, int n, const double* points, uint64_t seed,
                                                    double* scores, double* phases) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || in->length || !points || !scores || !phases)
            throw std::invalid_argument("phase sampling requires full SEOBNR rows");
        auto r = c.workspace(n);
        const auto& t = c.table;
        auto x = c.reserve<double>((size_t)n * N_SEOBNR_PARAMETERS, points);
        auto values = c.reserve<double>(n), draws = c.reserve<double>(n);
        const size_t size = (size_t)r.max_rows * 2 * kPhaseGrid;
        auto grid = c.reserve<double>(size);
        // An invalid waveform has no phase grid and receives zero corrected weight.
        check_cuda(cudaMemsetAsync(grid, 0, size * sizeof(double), c.s));
        check_cuda(cudaMemsetAsync(draws, 0, n * sizeof(double), c.s));
        for (int first = 0; first < n; first += r.max_rows) {
            const int m = std::min(r.max_rows, n - first), blocks = (m + 127) / 128;
            r.phase = draws + first;
            seobnr_front_physical<<<blocks, 128, 0, c.s>>>(r, x + (size_t)first * N_SEOBNR_PARAMETERS, m, t.f_min,
                                                           t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
            seobnr_marginal_likelihood(c.s, t, r, m, grid);
            seobnr_finish_physical<<<blocks, 128, 0, c.s>>>(r, m, values + first);
            seobnr_draw_phase<<<blocks, 128, 0, c.s>>>(r, m, seed, first, grid);
        }
        c.copy(scores, values, n);
        c.copy(phases, draws, n);
    });
}

// Only the phase-rotated waveform remains for rows with appreciable mass.
extern "C" const char* gwsl_cuda_eob_peak_at_phase(const Input* in, int n, const double* points, const double* draws,
                                                   float* phase, float* shift) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || in->length || !points || !draws || !phase || !shift)
            throw std::invalid_argument("peak recovery requires full SEOBNR rows and phase draws");
        auto r = c.workspace(n, true);
        const auto& t = c.table;
        auto x = c.reserve<double>((size_t)n * N_SEOBNR_PARAMETERS, points);
        auto angles = c.reserve<double>(n, draws);
        auto p = c.reserve<float>(n), dt = c.reserve<float>(n);
        for (int first = 0; first < n; first += r.max_rows) {
            const int m = std::min(r.max_rows, n - first), blocks = (m + 127) / 128;
            r.phase = angles + first;
            seobnr_front_physical<<<blocks, 128, 0, c.s>>>(r, x + (size_t)first * N_SEOBNR_PARAMETERS, m, t.f_min,
                                                           t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
            seobnr_turn_to_phase<<<blocks, 128, 0, c.s>>>(r, m);
            seobnr_dynamics(c.s, r, m);
            node_plan_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes);
            node_eval_kernel<<<dim3(1, m), 128, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes, false);
            node_spline_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.merger, r.nodes);
            wave_kernel<<<dim3(16, m), 256, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes);
            peak_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.merger);
            seobnr_peak_shift<<<blocks, 128, 0, c.s>>>(r, m, p + first, dt + first);
        }
        c.copy(phase, p, n);
        c.copy(shift, dt, n);
    });
}

// Convert the exact cube rows used by the sampler, using the same map and prior as seobnr_front.
__global__ void project(Chart c, PrecessingTables t, int n, const float* u, double* rows, double* lp, double* params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* point = u + 14 * i;
    auto x = precessing_chart_point(c, t, point);
    bool valid = x.inside && precessing_time_inside(c, x, 0.);
    for (int j = 0; j < 14; j++) valid = valid && point[j] > 0 && point[j] < 1;
    lp[i] = valid ? x.log_prior + c.log_volume : -INFINITY;
    PrecessingPoint p;
    precessing_point_from(x, t.f_ref, x.d_L, x.ra, x.dec, x.psi, x.t_c, &p);
    const double binary[14] = {p.m_1,      p.m_2, p.chi_1[0], p.chi_1[1], p.chi_1[2], p.chi_2[0], p.chi_2[1],
                               p.chi_2[2], p.d_L, p.iota,     p.ra,       p.dec,      p.psi,      p.t_c};
    const double physical[14] = {x.M_c,    x.q,        x.a[0], x.a[1], x.tilt[0], x.tilt[1], x.phi_12,
                                 x.phi_jl, x.theta_jn, x.d_L,  x.ra,   x.dec,     x.psi,     x.t_c};
    for (int k = 0; k < 14; k++) {
        rows[14 * i + k] = binary[k];
        params[14 * i + k] = physical[k];
    }
}

extern "C" const char* gwsl_cuda_eob_project(const Input* in, int n, const float* ch, const float* u, double* binary,
                                             double* lp, double* params) {
    return run(in, [&](Call& c) {
        auto points = c.reserve<float>(14 * n, u);
        auto p = c.reserve<double>(14 * n), x = c.reserve<double>(14 * n), l = c.reserve<double>(n);
        project<<<(n + 127) / 128, 128, 0, c.s>>>(chart(ch), seobnr_chart_tables(c.table), n, points, p, l, x);
        c.copy(binary, p, 14 * n);
        c.copy(lp, l, n);
        c.copy(params, x, 14 * n);
    });
}

extern "C" const char* gwsl_cuda_eob_density(const Input* in, int n, const float* ch, const float* u, float* out) {
    return run(in, [&](Call& c) {
        auto points = c.reserve<float>(14 * n, u);
        auto values = c.reserve<float>(n);
        auto places = c.reserve<int>(n + 1);
        auto r = c.workspace(n);
        seobnr_all_rows<<<(n + 127) / 128, 128, 0, c.s>>>(n, places, places + 1);
        seobnr_batch_density(c.s, chart(ch), c.table, r, points, places, places + 1, n, 14, values);
        c.copy(out, values, n);
        report_seobnr_rows(c.s, r.tally);
        c.report_bins();
    });
}

extern "C" const char* gwsl_cuda_eob_posterior(const Input* in, int n, const float* ch, const float* u, uint64_t seed,
                                               float* phase, float* shift) {
    return run(in, [&](Call& c) {
        if (c.table.edges.table) throw std::invalid_argument("phase recovery requires full likelihood");
        auto points = c.reserve<float>(14 * n, u);
        auto r = c.workspace(n, true);
        const int batch = r.max_rows;
        auto places = c.reserve<int>(batch + 1);
        auto grid = c.reserve<double>((size_t)batch * 2 * seobnr::kPhaseGrid);
        auto densities = c.reserve<float>(batch), p = c.reserve<float>(n), t = c.reserve<float>(n);
        const Chart coordinates = chart(ch);
        for (int first = 0; first < n; first += batch) {
            const int m = std::min(batch, n - first);
            seobnr_all_rows<<<(m + 127) / 128, 128, 0, c.s>>>(m, places, places + 1);
            seobnr_posterior(c.s, coordinates, c.table, r, points + first * 14, places, places + 1, m, 14, seed, first,
                             grid, densities, p + first, t + first);
        }
        c.copy(phase, p, n);
        c.copy(shift, t, n);
    });
}

// The tables of the sums of the bins of this model, as the device has them (floats of them, as time_bins counts
// them), to check them.
extern "C" const char* gwsl_cuda_eob_bin_tables(const Input* in, long long floats, float* out) {
    return run(in, [&](Call& c) {
        if (!in->bins_size || !kept_bin_tables || (size_t)floats != kept_bin_floats)
            throw std::invalid_argument("no tables of time bins of that size");
        check_cuda(cudaMemcpyAsync(out, kept_bin_tables, floats * sizeof(float), cudaMemcpyDeviceToHost, c.s));
    });
}

extern "C" const char* gwsl_cuda_eob_stage(const Input* in, int N, const float* ch, const float* u0, const float* l0,
                                           float log_x0, uint64_t seed, int K, int S, const char* head,
                                           const char* block, int n_blocks, float width, float dlogz, int max_iter,
                                           int n_mirrors, const double* mirrors, int* iterations, float* u, float* l,
                                           float* elapsed_ms) {
    return run(in, [&](Call& c) {
        if (K < 1 || K > 4096 || N - K < 2 || N > 12288 || S < 1 || S > 16 || max_iter < 1 || max_iter > 100000)
            throw std::invalid_argument("bad CUDA stage dimensions");
        const Chart coordinates = chart(ch);
        auto live_u = c.reserve<float>(N * 14), live_l = c.reserve<float>(N);
        auto dead_u = c.reserve<float>((size_t)max_iter * K * 14), dead_l = c.reserve<float>((size_t)max_iter * K);
        auto planes = c.reserve<double>(4 * n_mirrors, mirrors);
        auto take = [&](size_t bytes) -> void* { return c.reserve<char>(bytes); };
        SeobnrRows r{};
        auto density = seobnr_density_of(c.s, coordinates, c.table, 14, K * S, in->rows, take, &r);
        if (!density) throw std::runtime_error("SEOBNR density workspace");
        auto it = c.reserve<int>(1);
        auto initial = c.reserve<float>(N * 14, u0), scores = c.reserve<float>(N, l0), x = c.reserve<float>(1, &log_x0);
        launch_latent(c.s, coordinates, take, density, N, K, S, max_iter, n_blocks, n_mirrors, planes, head, block,
                      width, dlogz, seed, initial, scores, x, it, live_u, live_l, dead_u, dead_l, elapsed_ms);
        c.copy(iterations, it, 1);
        c.finish();
        int k = *iterations;
        if (k < 1 || k >= max_iter) throw std::runtime_error("latent stage iteration limit");
        size_t count = (size_t)k * K;
        c.copy(u, dead_u, count * 14);
        c.copy(l, dead_l, count);
        c.copy(u + count * 14, live_u, N * 14);
        c.copy(l + count, live_l, N);
        report_seobnr_rows(c.s, r.tally);
        c.report_bins();
    });
}

// Pack [X,Y] and the conjugate transpose of X as real matrices for the
// same tile product as the sampler. The right operand has interleaved
// real/imaginary columns, including the padded tail.
__global__ void gram_inputs(int n, int k, int width, int inner, int cols, const float2* x, const float2* y, float* left,
                            float* right) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (2 * j >= cols || 2 * r >= inner) return;
    float2 a = make_float2(0, 0);
    if (r < n && j < k + width) a = j < k ? x[r * k + j] : y[r * width + j - k];
    int ix = 2 * r * cols + 2 * j;
    right[ix] = a.x;
    right[ix + 1] = a.y;
    right[ix + cols] = a.y;
    right[ix + cols + 1] = -a.x;
    if (j < k) {
        left[j * inner + 2 * r] = a.x;
        left[j * inner + 2 * r + 1] = a.y;
    }
}
extern "C" const char* gwsl_cuda_eob_edge_gram(const Input* in, int n, int k, int width, const float2* x,
                                               const float2* y, float2* out) {
    return run(in, [&](Call& c) {
        if (n < 1 || n > 131072 || k < 1 || k > 2048 || width < 1 || width > 429)
            throw std::invalid_argument("invalid edge regression shape");
        int inner = (2 * n + 15) / 16 * 16, cols = (2 * (k + width) + 15) / 16 * 16;
        auto xx = c.reserve<float2>((size_t)n * k, x);
        auto yy = c.reserve<float2>((size_t)n * width, y);
        auto a = c.reserve<float>((size_t)inner * k);
        auto b = c.reserve<float>((size_t)inner * cols);
        auto g = c.reserve<float>((size_t)k * cols);
        gram_inputs<<<dim3((cols + 63) / 64, (inner + 15) / 16), dim3(32, 8), 0, c.s>>>(n, k, width, inner, cols, xx,
                                                                                        yy, a, b);
        seobnr::edge_product(c.s, k, nullptr, inner, cols, a, b, g);
        auto pitch = (k + width) * sizeof(float2);
        check_cuda(cudaMemcpy2DAsync(out, pitch, g, cols * sizeof(float), pitch, k, cudaMemcpyDeviceToHost, c.s));
    });
}

extern "C" const char* gwsl_cuda_eob_spectral_edges(const Input* in, int n, const double* points, const double* phases,
                                                    int stride, float2* out, const int* offsets, int edges) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        const auto& t = c.table;
        if (n < 1 || !points || (!phases && !t.symmetric_only) || !out || stride < 1 || (in->n_bins - 1) % stride
            || t.edges.table)
            throw std::invalid_argument("invalid full SEOBNR spectral edge request");
        auto r = c.workspace(n);
        const int chunk = r.max_rows;
        const int size = 1 + (in->n_bins - 1) / stride;
        if (edges && (!offsets || edges < 2 || edges > size || offsets[0] || offsets[edges - 1] != in->n_bins - 1))
            throw std::invalid_argument("invalid edge offsets");
        for (int k = 1; k < edges; ++k)
            if (offsets[k] <= offsets[k - 1] || offsets[k] % stride) throw std::invalid_argument("invalid edge order");
        auto index = edges ? c.reserve<int>(edges, offsets) : nullptr;
        const size_t width = 2 * kGroups * (edges ? edges : size);
        const size_t shared = likelihood_shared(r.series_places);
        check_cuda(
            cudaFuncSetAttribute(capture_spectral_edges, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
        auto x = c.reserve<double>((size_t)chunk * N_SEOBNR_PARAMETERS);
        auto result = c.reserve<float2>((size_t)chunk * width);
        const int merger_rows = r.merger_rows;
        for (int first = 0; first < n; first += chunk) {
            const int count = std::min(chunk, n - first);
            check_cuda(cudaMemcpyAsync(x, points + (size_t)first * N_SEOBNR_PARAMETERS,
                                       (size_t)count * N_SEOBNR_PARAMETERS * sizeof(double), cudaMemcpyHostToDevice,
                                       c.s));
            if (phases)
                check_cuda(
                    cudaMemcpyAsync(r.phase, phases + first, count * sizeof(double), cudaMemcpyHostToDevice, c.s));
            seobnr_front_physical<<<(count + 127) / 128, 128, 0, c.s>>>(r, x, count, t.f_min, t.f_ref, t.dt,
                                                                        t.symmetric_only, t.t_trigger);
            seobnr_dynamics(c.s, r, count);
            if (!phases) attachment_origin<<<(count + 127) / 128, 128, 0, c.s>>>(count, r.dynamics, r.merger, r.phase);
            node_plan_kernel<<<(count + 3) / 4, 128, 0, c.s>>>(count, r.dynamics, r.merger, r.nodes);
            node_eval_kernel<<<dim3(1, count), 128, 0, c.s>>>(count, r.dynamics, r.merger, r.nodes, true);
            merger_kernel<<<(count + merger_rows - 1) / merger_rows, 32 * merger_rows, merger_rows * kMergerRowSmem,
                            c.s>>>(count, r.dynamics, r.merger, r.source, r.phase);
            capture_spectral_edges<<<count, kCombBlock, shared, c.s>>>(r.dynamics, r.merger, r.nodes, r.source,
                                                                       t.filter, t.event, r.long_rows, r.series_places,
                                                                       r.phase, stride, result, index, edges);
            c.copy(out + (size_t)first * width, result, count * width);
        }
    });
}

}  // namespace gwsl::cuda_stage
