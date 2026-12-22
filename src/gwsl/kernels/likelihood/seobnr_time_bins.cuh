// The likelihood of SEOBNRv5PHM from bins in time, relative to one stored waveform of the event (the fiducial).
//
// A row has its orbit from bins in radius (waveforms/seobnr/radial_bins.cuh) and the model's own attachment on it.
// Its waveform is then made at a few tens of edges only, fixed in time from the sample of each detector at or
// before the arrival of its attachment:
//   - before the attachment the modes are evaluated at a few times; their envelopes (the modes with the orbital
//     phase taken out) are splines in the logarithm of the time to the attachment, and an edge has the phase of
//     the binned orbit put back;
//   - after it an edge has the model's ringdown.
// Each harmonic of a detector is its values at the edges over a carrier (the fiducial's phase, stretched in time by
// the total mass of the row over the fiducial's, in steps: the members), a cubic between edges. The sums of the
// likelihood are then products with tables made once for the event:
//   - with the data: a table for each arrival sample, exact for every node of the calibration;
//   - of two harmonics: a table that gives, for each edge, the sum over its partners; how that sum splits over the
//     pairs of nodes of the calibration is taken from the fiducial's own exact split of the same edge, with the
//     fiducial as far off the arrival sample as the row is (in steps: the offsets).
// The rows of a detector with one member and offset are a group: they share the tables of the products.
// The marginal over the phase and the calibration is that of the full likelihood (marginal_from_sums) from the sums
// at the nodes, in single precision: the sums are single precision themselves.
//
// The rows of a chunk are taken in an order of their own, those that the tables hold first, so that the lanes of
// a warp are rows with the same work.
#pragma once

#include "likelihood/seobnr_marginal_gpu.cuh"
#include "waveforms/seobnr/radial_bins.cuh"

namespace gwsl::seobnr {

constexpr int kModeTimesMost = 64;    // times before the attachment where the modes are made, at most
// What a node keeps for an event with antisymmetric modes (node_eval's split): D_m' without them, then their terms
// before the factors of their fits, which are made two times. (To a multiple of four floats: a thread stores four
// at a time, at an address that is a multiple of 16 bytes.)
constexpr int kNodeParts = (kNodeSym + kNodeAsym + 3) / 4 * 4;
constexpr int kNodeData = 2 * kCalN;  // of an edge value: its product with the data at the nodes (re, im)
constexpr int kNodePairs = kCalN * (kCalN + 1) / 2;  // the pairs of nodes that the power of a detector is split over
constexpr int kSplitWidth = 112;                     // 2 kNodePairs (re, im), to a multiple of 16
constexpr int kProductRows = 128, kProductColumns = 128;  // of a block of pair_product_kernel
constexpr int kSplitRows = 64, kSplitShares = kSplitWidth / 2;  // of a block of split_product_kernel
constexpr int kHarmonicPairs = kGroups * (kGroups + 1) / 2;
static_assert(2 * kNodePairs <= kSplitWidth && kSplitWidth == 112
                  && kProductRows == 128 && kProductColumns == 128 && kSplitRows == 64,
              "sizes of the time bins (the kernels of the products have them in their threads)");
// kBinNoWaveform: the model has no waveform for the row (it is longer than the segment), so the row has minus
// infinity and does not take the full likelihood. The others do.
enum TimeBinFailure { kBinMerger = 16, kBinMember, kBinModes, kBinLong, kBinArrival, kBinNoWaveform };
// A waveform this many samples over the segment by the orbit of the bins is over it by the model's own orbit too
// (the two differ by less than a sample for a row that settled). A row within the margin takes the full
// likelihood, which is slow for a waveform that long: 255 such rows of 2.6 million were 2 ms of every call with a
// margin of 64.
constexpr int kLongMargin = 16;
constexpr int kBinCodes = 32;  // more than any code of BinFailure and TimeBinFailure
// Bits of TimeBins::options, to compare: the merger and node kernels of the full likelihood in place of those made
// for the bins (the merger kernel with its own fits of the antisymmetric modes), the model's whole orbit for every
// row, and other panels for a row that goes on from its edges. Such a row has panels with a ratio of radii of 0.8:
// against the model's 0.9 that kept 99.911% where 0.9 kept 99.919% (GW231223_032836, 8192 rows), with half the
// panels.
enum TimeBinOption { kBinWarpMerger = 1, kBinBlockNodes = 2, kBinWholeOrbit = 8, kBinPanel85 = 16, kBinPanel90 = 32 };

// Pair (k, l) of nodes, in either order: k <= l in rows.
SEOB_HD int node_pair(int k, int l) {
    const int a = min(k, l), c = max(k, l);
    return a * kCalN - a * (a - 1) / 2 + c - a;
}

struct TimeBins {
    RadialBins orbit;
    int edges, left;  // edges of a detector, and those at or before the attachment
    int padded;       // of the values of a harmonic: the real parts of the edges from 0, the imaginary parts from
                      // padded / 2 (twice the edges, up to a multiple of 16; the rest are zeros)
    int members, arrivals, mode_times, spin_up, spin_down;
    int offsets;  // parts of a sample that the split is made for; a group is member * offsets + offset
    int options;  // TimeBinOption
    // the samples around the arrival sample where a bin function can be: the first, and how many (as far back as
    // the segment has samples)
    int grid_first, grid_count;
    // member m has the carrier stretched by first * ratio^m: stretch_step is the logarithm of the ratio (so the
    // members are as close to one another, for their mass, far from the fiducial as near it)
    double stretch_first, stretch_step;
    double total_mass;         // of the fiducial [solar masses]
    // A row is on the member nearest its total mass over the fiducial's, times the ratio of their symmetric mass
    // ratios to member_power (row_domain). nu: the fiducial's.
    double member_power, nu;
    int first_arrival[kDetN];  // the arrival sample of the first table of each detector
    const double* mode_at;     // [mode_times] samples from the attachment: 0, then earlier
    const double* edge_at;     // [edges] samples from the arrival sample
    const float2* carrier;     // [members][kGroups][edges]: the conjugate of the carrier
    const float* pair;         // [members][kDetN]: for each partner harmonic, [padded][(j + 1) 2 padded];
                               // a harmonic's columns: the edges from 0, their conjugates from padded
    const float* split;        // [groups][kDetN]: for each lag, [(4 - lag) padded][kSplitShares] shares (re, im):
                               // of each term of a harmonic (the edges from 0, their conjugates from padded / 2)
    const float2* phase;       // [members][kDetN][arrivals][padded]: of the second harmonic, the whole band
    const float* data;         // [members][kDetN][arrivals][kGroups][padded][kNodeData]
    // of a chunk of rows, in the order of the bins (place): the rows that the tables hold, member by member, then
    // the others
    int* count;         // [2]: the rows of the call that take the full likelihood, the rows that the tables do not hold
    int* place;         // [rows]: of each row of the caller
    PhysRow* source;    // [rows]
    LnlRow* sky;        // [rows]
    ExtRow* ext;        // [rows]
    double* ln_l;       // [rows]
    double* aux;        // [rows][kMargAux]
    int* reason;        // [rows], in the order of the caller: why a row was not binned (0: it was)
    float* spins;       // [rows][kSpinKnots][kSpinWords]: the spins in single precision (orbit.spins)
    int slots;          // rows of the split of a detector: those of a group are together, in blocks of kSplitRows
    int pair_slots;     // rows of the pair products: those of a member are together, in blocks of kProductRows
    int* failure;       // [rows]: why a row is not binned (0: it is)
    int* member;        // [rows]
    int* slot;          // [rows][kDetN]: of the split
    int* pair_slot;     // [rows]: of the values and the pair products
    int* split_slot;    // [kDetN][pair_slots]: the slot of the split of the row of a pair slot (-1: no row)
    int* tally;         // [kDetN][3][groups]: rows of a group, its first slot, slots given out
    int* member_tally;  // [4][members]: rows of a member, its first place, its first pair slot, rows placed
    int* block_group;   // [kDetN][slots / kSplitRows]: the group of a block of slots (-1: none)
    int* block_member;  // [pair_slots / kProductRows]: the member of a block of pair slots (-1: none)
    int* arrival;       // [rows][kDetN]: the table of the data of each detector
    float* rest;        // [rows][kDetN]: the part of a sample by which the arrival is after its sample
    struct EdgeRow* edge_rows;   // [rows]: what a row gives the lanes of its edge values
    // of a row at the times of its modes: the envelopes [rows][mode_times][kNodeSym] (a group has the conjugate),
    // and the times as the logarithm of their samples to the attachment [rows][mode_times]
    float* envelopes;
    float* mode_place;
    // [rows][mode_times (+ kAsymSamples)][kOrbitValues]: the orbit of a row at the times of its modes, then at the
    // instants of the fits of its antisymmetric modes
    float* states;
    // of an event with antisymmetric modes (null without):
    float* parts;                // [rows][mode_times][kNodeParts]: the nodes of a row
    AsymRow* asym;               // [rows]: what the fits of the antisymmetric modes of a row read
    float* values;               // [kDetN][kGroups][pair_slots][padded]: the edge values of a harmonic
    float* terms;                // [kDetN]: for each lag, [slots][(4 - lag) 2 padded]
    float* power;                // [kDetN][kGroups][slots][kSplitWidth]
    double* saved;               // [rows]: ln L of the binned rows, while the others take the full likelihood
    unsigned long long* counts;  // rows binned, rows not, then the rows of each reason [kBinCodes]
};

// The eight envelopes of a node as the series read them (stage_nodes), in double precision: D [2 m' - 2] for
// m' = 1..4, then D [8 + 2 m' - 2] for -m'.
SEOB_DEV void node_envelopes(const double* ys, const double* ya, const MergerRow& g, cplx* out) {
    cplx D[9];
    for (int m = 1; m <= 4; ++m) {
        D[4 + m] = cplx(ys[2 * (m - 1)], ys[2 * (m - 1) + 1]);
        D[4 - m] = cplx(ys[8 + 2 * (m - 1)], ys[8 + 2 * (m - 1) + 1]);
    }
    for (int k = 0; k < 3; ++k) {
        const int l = k + 2;
        cplx f(1.0, 0.0);
        if (k == 0 && g.asym_flag[0]) f = f * (1.0 + g.b6 * ya[16]);
        if (g.asym_flag[k]) f = f * expi(g.asym_b1[k] * ya[17]);
        D[4 + (l - 1)] += cplx(ya[4 * k], ya[4 * k + 1]) * f;
        D[4 - (l - 1)] += cplx(ya[4 * k + 2], ya[4 * k + 3]) * conj(f);
        if (k == 0) {
            D[4 + 3] += cplx(ya[12], ya[13]) * f;
            D[4 - 3] += cplx(ya[14], ya[15]) * conj(f);
        }
    }
    for (int m = 1; m <= 4; ++m) {
        out[m - 1] = D[4 + m];
        out[4 + m - 1] = D[4 - m];
    }
}

// The model after the attachment at tau [M] (ringdown_samples), with the parts that turn as +m' and as -m' kept
// apart: out [m' - 1] and out [4 + m' - 1], without the scale of the strain.
SEOB_DEV void ringdown_groups(const MergerRow& g, double nu, double tau, double base_phase, cplx* out) {
    cplx h[kSym], ha[3];
    for (int i = 0; i < kSym; ++i) h[i] = mr_eval(g.mr[i], tau, nu);
    h[3] = g.mix_zero[0] ? cplx(0.0, 0.0) : h[0] * g.mix_c[0][0] + mr_eval(g.mix[0], tau, nu) * g.mix_c[0][1];
    h[5] = g.mix_zero[1] ? cplx(0.0, 0.0) : h[2] * g.mix_c[1][0] + mr_eval(g.mix[1], tau, nu) * g.mix_c[1][1];
    for (int i = 0; i < 3; ++i) ha[i] = mr_eval(g.amr[i], tau, nu);
    const quat frame = quat_from_euler(g.euler_att[0] + tau * g.prec_rate, g.euler_att[1],
                                       g.euler_att[2] - cos(g.euler_att[1]) * tau * g.prec_rate);
    double alpha, beta, gamma;
    euler_from_quat(qmul(qconj(frame), g.q_obs2), &alpha, &beta, &gamma);
    cplx Y[12], z[8];
    swsh12(beta, alpha, Y);
    for (int i = 0; i < 8; ++i) z[i] = cplx(0.0, 0.0);
    for (int i = 0; i < kSym; ++i) {
        const int l = kSymL[i], m = kSymM[i];
        const double sign = (l & 1) ? -1.0 : 1.0;
        const cplx turned = h[i] * expi(-m * base_phase);
        z[m - 1] += Y[i] * turned;
        z[4 + m - 1] += Y[6 + i] * conj(turned) * sign;
        if (l == m) {
            z[l - 2] += Y[i] * ha[l - 2];
            z[4 + l - 2] += -(Y[6 + i] * conj(ha[l - 2]) * sign);
        }
    }
    const cplx twist = expi(2.0 * gamma);
    for (int i = 0; i < 8; ++i) out[i] = conj(z[i] * twist);
}

// The strain of a unit of the modes, times kStrainScale (negative: LAL's sign).
SEOB_DEV double strain_scale(const PhysRow& p, const ExtRow& x) {
    return -(p.m1 + p.m2) * kMrsunSI / (x.distance * 1e6 * kPcSI) * kStrainScale;
}

// Whether the tables hold a row: its member, and for each detector the arrival of the attachment in samples as a
// whole sample (the table of the data) and the rest (by which the edges are earlier in the row's own time), and
// its group.
struct RowDomain {
    int failure, member, table[kDetN], group[kDetN];
    float rest[kDetN];
};
SEOB_DEV RowDomain row_domain(const PhysRow& source, const LnlRow& x, const EventConst& E, const TimeBins& bins) {
    RowDomain o;
    // The stretch of the row's carrier. With the power 0 it is the ratio of the total masses: the carrier has the
    // row's time scale at the merger. With 0.6 it is the ratio of the chirp masses: the carrier has the row's
    // frequency through the inspiral, which is what a long signal needs.
    const double total = source.m1 + source.m2;
    const double scale = bins.member_power == 0.0
                             ? total
                             : total * pow(source.m1 * source.m2 / (total * total * bins.nu), bins.member_power);
    const double at = log(scale / (bins.total_mass * bins.stretch_first)) / bins.stretch_step;
    o.member = (int)floor(at + 0.5);
    o.failure = 0;
    if (!(source.m1 > 0.0)) o.failure = kBinNoSetup;
    else if (!(at > -0.5) || o.member >= bins.members) o.failure = kBinMember;
    for (int d = 0; d < kDetN; ++d) {
        o.table[d] = o.group[d] = 0;
        o.rest[d] = 0.f;
        if (o.failure) continue;
        double fp, fx, delay;
        response(E, d, x.ra, x.dec, x.psi, E.gmst0 + E.gmst_rate * (x.t_geo - E.t_gmst), &fp, &fx, &delay);
        const double arrival = (x.t_geo - E.t_start + delay) / source.dt, whole = floor(arrival);
        o.table[d] = (int)whole - bins.first_arrival[d];
        if (!(o.table[d] >= 0 && o.table[d] < bins.arrivals)) o.failure = kBinArrival;
        o.rest[d] = (float)(arrival - whole);
        o.group[d] = o.member * bins.offsets + min((int)((arrival - whole) * bins.offsets), bins.offsets - 1);
    }
    return o;
}

// A thread a row of the caller, before anything is made for it: the rows of each member and of each group.
__global__ void bin_count_kernel(int n, const PhysRow* phys, const LnlRow* sky, EventConst E, TimeBins bins) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const RowDomain o = row_domain(phys[row], sky[row], E, bins);
    if (o.failure) return;
    atomicAdd(&bins.member_tally[o.member], 1);
    for (int d = 0; d < kDetN; ++d) atomicAdd(&bins.tally[d * 3 * (bins.members * bins.offsets) + o.group[d]], 1);
}

// One thread: where the rows of each member and of each group go. A member: its first place in the chunk and its
// first pair slot (the pair products of a member have whole blocks). A group of a detector: its first slot of the
// split. And what each block of slots holds (-1: nothing).
__global__ void group_slots_kernel(TimeBins bins) {
    const int groups = bins.members * bins.offsets, blocks = bins.slots / kSplitRows;
    for (int d = 0; d < kDetN; ++d) {
        int* tally = bins.tally + d * 3 * groups;
        int* block_group = bins.block_group + d * blocks;
        int first = 0;
        for (int g = 0; g < groups; ++g) {
            tally[groups + g] = first;
            const int takes = (tally[g] + kSplitRows - 1) / kSplitRows;
            for (int k = 0; k < takes; ++k) block_group[first + k] = g;
            first += takes;
            tally[groups + g] *= kSplitRows;
        }
        for (int k = first; k < blocks; ++k) block_group[k] = -1;
    }
    int* rows = bins.member_tally;
    int place = 0, block = 0;
    for (int m = 0; m < bins.members; ++m) {
        rows[bins.members + m] = place;
        rows[2 * bins.members + m] = block * kProductRows;
        place += rows[m];
        for (int k = (rows[m] + kProductRows - 1) / kProductRows; k > 0; --k) bins.block_member[block++] = m;
    }
    while (block < bins.pair_slots / kProductRows) bins.block_member[block++] = -1;
}

// A thread a row of the caller: its place among the rows of the chunk (the rows that the tables hold first, those
// of a member together: they have about the same work, and the lanes of a warp are rows), its slots in the
// products, and at its place its source and what row_domain gives.
__global__ void bin_place_kernel(int n, const PhysRow* phys, const LnlRow* sky, const ExtRow* ext, EventConst E,
                                 TimeBins bins) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const int members = bins.members, groups = members * bins.offsets;
    const RowDomain o = row_domain(phys[row], sky[row], E, bins);
    int place, pair = 0;
    if (o.failure) {
        place = n - 1 - atomicAdd(&bins.count[1], 1);
    } else {
        const int among = atomicAdd(&bins.member_tally[3 * members + o.member], 1);
        place = bins.member_tally[members + o.member] + among;
        pair = bins.member_tally[2 * members + o.member] + among;
    }
    bins.place[row] = place;
    bins.source[place] = phys[row];
    bins.sky[place] = sky[row];
    bins.ext[place] = ext[row];
    bins.failure[place] = o.failure;
    bins.member[place] = o.failure ? -1 : o.member;
    bins.pair_slot[place] = pair;
    for (int d = 0; d < kDetN; ++d) {
        bins.arrival[place * kDetN + d] = o.table[d];
        bins.rest[place * kDetN + d] = o.rest[d];
        if (o.failure) continue;
        int* tally = bins.tally + d * 3 * groups;
        const int slot = tally[groups + o.group[d]] + atomicAdd(&tally[2 * groups + o.group[d]], 1);
        bins.slot[place * kDetN + d] = slot;
        bins.split_slot[d * bins.pair_slots + pair] = slot;
    }
}

// ---------------------------------------------------------------------------------------------- the edge values
// The values at the edges are single precision: they go into single-precision sums. Only the orbital phase of an
// edge before the attachment is made in double precision (it is hundreds of radians, wanted to 1e-5), and it is
// reduced to a turn before it is rounded.
struct cfloat {
    float re, im;
};
SEOB_HD cfloat operator+(cfloat a, cfloat b) { return {a.re + b.re, a.im + b.im}; }
SEOB_HD cfloat operator*(cfloat a, cfloat b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
SEOB_HD cfloat operator*(cfloat a, float b) { return {a.re * b, a.im * b}; }
SEOB_HD cfloat conj(cfloat a) { return {a.re, -a.im}; }
SEOB_DEV cfloat unit_float(float phase) {
    float s, c;
    sincosf(phase, &s, &c);
    return {c, s};
}
// An angle less its whole turns, rounded to single precision.
SEOB_DEV float turn_reduced(double phase) { return (float)(phase - 2.0 * kPi * rint(phase * (0.5 / kPi))); }

// One merger-ringdown mode in single precision (ModeMR, mr_eval). Its phase at the attachment is reduced to a turn.
struct RingMode {
    float A1, A2, c1f, c2f, d1c, d1f, d2f, phi0, wr, wi;
};
SEOB_DEV RingMode ring_mode(const ModeMR& p) {
    return {(float)p.A1,  (float)p.A2,  (float)p.c1f,         (float)p.c2f, (float)p.d1c,
            (float)p.d1f, (float)p.d2f, turn_reduced(p.phi0), (float)p.wr,  (float)p.wi};
}
// pySEOBNR eob/waveform/compute_MR.py: compute_MR_mode_free
SEOB_DEV cfloat ring_value(const RingMode& p, float tau, float nu) {
    const float A = p.A1 * tanhf(p.c1f * tau + p.c2f) + p.A2;
    const float ph = p.phi0 - p.d1c * logf((1.f + p.d2f * expf(-p.d1f * tau)) / (1.f + p.d2f));
    return unit_float(ph - p.wr * tau) * (nu * A * expf(-p.wi * tau));
}
// The frame of the modes to the observer, a quaternion (w, x, y, z): the twelve harmonics of the modes there
// (swsh12 at the first two angles of euler_from_quat) and twist = exp(2 i gamma) of the third, in single precision.
SEOB_DEV void frame_harmonics(float w, float x, float y, float z, cfloat* Y, cfloat* twist) {
    // numpy-quaternion as_euler_angles (euler_from_quat)
    const float t1 = atan2f(z, w), t2 = atan2f(-x, y);
    const float beta = 2.f * acosf(fminf(1.f, sqrtf((w * w + z * z) / (w * w + x * x + y * y + z * z))));
    // pySEOBNR eob/utils/utils_precession_opt.py: custom_swsh (swsh12)
    float sb, cb;
    sincosf(0.5f * beta, &sb, &cb);
    const float c2 = cb * cb, s2 = sb * sb, c3 = c2 * cb, s3 = s2 * sb, c4 = c3 * cb, s4 = s3 * sb, c5 = c4 * cb,
                s5 = s4 * sb, c6 = c5 * cb, s6 = s5 * sb;
    const cfloat e1 = unit_float(t1 + t2), e2 = e1 * e1, e3 = e2 * e1, e4 = e3 * e1;
    const float s5p = 1.2615662610100801f, s7 = 1.4927053303604616f, s105 = 1.8281831978578629f,
                s35 = 1.0555023057499412f;  // sqrt(5 / pi), sqrt(7 / pi), sqrt(10.5 / pi), sqrt(3.5 / pi)
    Y[0] = e2 * (0.5f * s5p * c4);
    Y[1] = e1 * (s5p * c3 * sb);
    Y[2] = e3 * (-s105 * c5 * sb);
    Y[3] = e2 * (0.25f * s7 * c4 * (6.f * (c2 - s2) - 4.f));
    Y[4] = e4 * (3.f * s7 * c6 * s2);
    Y[5] = e3 * (-0.75f * s35 * c5 * sb * (8.f * (c2 - s2) - 4.f));
    Y[6] = conj(e2) * (0.5f * s5p * s4);
    Y[7] = conj(e1) * (s5p * s3 * cb);
    Y[8] = conj(e3) * (s105 * s5 * cb);
    Y[9] = conj(e2) * (0.25f * s7 * s4 * (6.f * (c2 - s2) + 4.f));
    Y[10] = conj(e4) * (3.f * s7 * s6 * c2);
    Y[11] = conj(e3) * (0.75f * s35 * s5 * cb * (8.f * (c2 - s2) + 4.f));
    *twist = unit_float(2.f * (t1 - t2));
}
// What the ringdown of a row reads at every edge, in single precision.
struct RingRow {
    RingMode mr[kSym], mix[2], amr[3];
    cfloat mix_c[2][2], turned[4];  // turned [m - 1]: exp(-i m base phase)
    int mix_zero[2];
    float alpha, gamma, rate, cos_tilt, cos_half, sin_half, q[4], nu;
};
SEOB_DEV void ring_row(const MergerRow& g, double nu, double base_phase, RingRow& r) {
    for (int i = 0; i < kSym; ++i) r.mr[i] = ring_mode(g.mr[i]);
    for (int i = 0; i < 2; ++i) {
        r.mix[i] = ring_mode(g.mix[i]);
        r.mix_zero[i] = g.mix_zero[i];
        for (int j = 0; j < 2; ++j) r.mix_c[i][j] = {(float)g.mix_c[i][j].re, (float)g.mix_c[i][j].im};
    }
    for (int i = 0; i < 3; ++i) r.amr[i] = ring_mode(g.amr[i]);
    const float base = turn_reduced(base_phase);
    for (int m = 1; m <= 4; ++m) r.turned[m - 1] = unit_float(-m * base);
    r.alpha = (float)g.euler_att[0];
    r.gamma = (float)g.euler_att[2];
    r.rate = (float)g.prec_rate;
    r.cos_tilt = (float)cos(g.euler_att[1]);
    r.cos_half = (float)cos(0.5 * g.euler_att[1]);
    r.sin_half = (float)sin(0.5 * g.euler_att[1]);
    r.q[0] = (float)g.q_obs2.w;
    r.q[1] = (float)g.q_obs2.x;
    r.q[2] = (float)g.q_obs2.y;
    r.q[3] = (float)g.q_obs2.z;
    r.nu = (float)nu;
}
// The model after the attachment at tau [M] (ringdown_groups), in single precision.
SEOB_DEV void ring_groups(const RingRow& r, float tau, cfloat* out) {
    cfloat h[kSym], ha[3];
    for (int i = 0; i < kSym; ++i) h[i] = ring_value(r.mr[i], tau, r.nu);
    h[3] = r.mix_zero[0] ? cfloat{0.f, 0.f} : h[0] * r.mix_c[0][0] + ring_value(r.mix[0], tau, r.nu) * r.mix_c[0][1];
    h[5] = r.mix_zero[1] ? cfloat{0.f, 0.f} : h[2] * r.mix_c[1][0] + ring_value(r.mix[1], tau, r.nu) * r.mix_c[1][1];
    for (int i = 0; i < 3; ++i) ha[i] = ring_value(r.amr[i], tau, r.nu);
    // the frame of the modes goes on turning at the rate of the ringdown (quat_from_euler), then to the observer
    const float a = r.alpha + tau * r.rate, c = r.gamma - r.cos_tilt * tau * r.rate;
    float sp, cp, sm, cm;
    sincosf(0.5f * (a + c), &sp, &cp);
    sincosf(0.5f * (a - c), &sm, &cm);
    const float fw = r.cos_half * cp, fx = r.sin_half * sm, fy = -r.sin_half * cm, fz = -r.cos_half * sp;  // conjugate
    const float w = fw * r.q[0] - fx * r.q[1] - fy * r.q[2] - fz * r.q[3];
    const float x = fw * r.q[1] + fx * r.q[0] + fy * r.q[3] - fz * r.q[2];
    const float y = fw * r.q[2] - fx * r.q[3] + fy * r.q[0] + fz * r.q[1];
    const float z = fw * r.q[3] + fx * r.q[2] - fy * r.q[1] + fz * r.q[0];
    cfloat Y[12], twist;
    frame_harmonics(w, x, y, z, Y, &twist);
    cfloat sum[8];
    for (int i = 0; i < 8; ++i) sum[i] = {0.f, 0.f};
    for (int i = 0; i < kSym; ++i) {
        const int l = kSymL[i], m = kSymM[i];
        const float sign = (l & 1) ? -1.f : 1.f;
        const cfloat turned = h[i] * r.turned[m - 1];
        sum[m - 1] = sum[m - 1] + Y[i] * turned;
        sum[4 + m - 1] = sum[4 + m - 1] + Y[6 + i] * conj(turned) * sign;
        if (l == m) {
            sum[l - 2] = sum[l - 2] + Y[i] * ha[l - 2];
            sum[4 + l - 2] = sum[4 + l - 2] + Y[6 + i] * conj(ha[l - 2]) * -sign;
        }
    }
    for (int i = 0; i < 8; ++i) out[i] = conj(sum[i] * twist);
}

// What a row gives the lanes of edge_values_kernel. A thread makes it for its row (edge_rows_kernel): the work of a
// row that is one chain (its envelopes, its walk along the knots of its orbit, what its ringdown reads) is then
// shared by the 32 rows of a warp, and the kernel with a row's edges on lanes reads single precision only.
constexpr int kEdgesCap = 128;  // edges of a detector at most (the set-up of the bins checks it)
struct alignas(16) EdgeRow {
    float F[kDetN][2];             // of a detector: its antenna functions times the scale of the strain (F+, -Fx)
    // the taper [samples], the start of the waveform [samples from the attachment], a sample [M], the end of the
    // ringdown [M]
    float taper, start, dt, t_ring;
    int count;  // times of the modes
    int knots;  // of the orbit of the row
    // for the orbital phase at an edge (edge_turn): the attachment and a sample [M], and the phase that is added
    // (the phase the values are made at, less the shift of the reference)
    double t_attach, sample, phase0;
    RingRow ring;
};
// The orbital phase of a row at an edge before its attachment (samples: from the attachment), less its whole turns,
// from the spline of the points of its orbit. Only the phase at the start of the knot is taken in double precision
// (it is hundreds of radians, wanted to 1e-5): the rest of the knot is a few radians.
SEOB_DEV float* row_envelopes(const TimeBins& bins, int row, int q) {  // of time q of the modes of a row
    return bins.envelopes + ((size_t)row * bins.mode_times + q) * kNodeSym;
}
// points: the times and the phases of the points of the row, side by side.
SEOB_DEV float edge_turn(const KnotTrack& points, const EdgeRow& e, double samples) {
    const double t = fmax(e.t_attach + samples * e.sample, 0.0);
    const int knot = knot_of(points.t, e.knots, t);
    const float h = points.h[knot], th = (float)(t - points.t[knot]) / h, a = 1.f - th, sixth = h * h / 6.f;
    const float within = th * points.dphi[knot]
                         + ((a * a * a - a) * points.bend[knot] + (th * th * th - th) * points.bend[knot + 1]) * sixth;
    return turn_reduced(points.phi[knot] + (double)within + e.phase0);
}
SEOB_DEV float warp_total(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// The nine values of the orbit at a time of a knot, in single precision, to state. The phase is not wanted to more
// by any reader of a state: what comes back is how far the phase is from that of the start of the knot.
SEOB_DEV float knot_state(const OrbitPoint& from, const OrbitPoint& to, double t, float* state) {
    const float h = (float)(to.t - from.t), th = (float)(t - from.t) / h, a = 1.f - th, sixth = h * h / 6.f;
    const float left = (a * a * a - a) * sixth, right = (th * th * th - th) * sixth;
    float within = 0.f;
#pragma unroll
    for (int value = 0; value < kOrbitValues; ++value) {
        const float moved = th * (float)(to.y[value] - from.y[value]) + (left * from.M[value] + right * to.M[value]);
        state[value] = (float)from.y[value] + moved;
        if (value == kAtPhi) within = moved;
    }
    return within;
}

// A thread a row: the times of its modes (the nodes that are then made; the times inside the taper of the start are
// left out), and the orbit at those times, from one walk of its points (each node searched the points itself and
// read those of its knot, some fifteen lines of the cache a node).
// states [n][per_row][kOrbitValues]: the orbit at the times of the modes of each row, but for its phase, in
// single precision: the modes that read it are made in single precision (envelope_rows_kernel).
// asym [n], or null: the rows have antisymmetric modes, and after the modes of a row (from place bins.mode_times)
// the states have the instants of their fits (AsymRow), with the orbital phase of an instant, less the shift of the
// reference, as a turn in the place of the phase.
__global__ void mode_times_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb, const PhysRow* phys,
                                  TimeBins bins, float* states, int per_row, AsymRow* asym) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    nb.count[row] = 0;
    if (bins.failure[row]) return;
    const MergerRow& g = mb.rows[row];
    int failure = 0, count = 0;
    double* times = nb.t + (size_t)row * nb.cap;
    if (g.status == 2 && g.n_total > phys[row].samples + kLongMargin) failure = kBinNoWaveform;
    else if (g.status) failure = kBinMerger;
    else if (!(g.t_attach + (bins.edge_at[0] - 1.0) * g.dt < 0.0)) failure = kBinLong;
    else {
        const double taper = b.cond[row].textra1 / phys[row].dt;
        for (int q = 0; q < bins.mode_times; ++q) {
            const double t = g.t_attach + bins.mode_at[q] * g.dt;
            if (t / g.dt > taper) times[count++] = t;
        }
        if (count < 4) failure = kBinModes;
    }
    bins.failure[row] = failure;
    if (failure) return;
    nb.count[row] = count;
    // The times go back from the attachment, so the last of them is the first on the way. A time is in the knot
    // that starts at or before it; the last knot has every later time, as the first has every earlier one.
    // (the walk reads the times of the points side by side, and the points themselves of the knots with a time)
    const OrbitPoint* points = orbit_points(b, row);
    const KnotTrack track = row_track(bins.orbit.track, row);
    const int last_knot = b.ode_count[row] - 1;
    int next = count - 1;
    for (int knot = 0; knot <= last_knot && next >= 0; ++knot) {
        const double end = track.t[knot + 1];
        if (knot < last_knot && times[next] >= end) continue;
        const OrbitPoint& from = points[knot];
        const OrbitPoint& to = points[knot + 1];
        const float h = (float)(end - from.t), sixth = h * h / 6.f;
        float base[kOrbitValues], change[kOrbitValues];
#pragma unroll
        for (int value = 0; value < kOrbitValues; ++value) {
            base[value] = (float)from.y[value];
            change[value] = (float)(to.y[value] - from.y[value]);
        }
        while (next >= 0 && (knot == last_knot || times[next] < end)) {
            const float th = (float)(times[next] - from.t) / h, a = 1.f - th;
            const float left = (a * a * a - a) * sixth, right = (th * th * th - th) * sixth;
            float* state = states + ((size_t)row * per_row + next) * kOrbitValues;
#pragma unroll
            for (int value = 0; value < kOrbitValues; ++value)
                state[value] = base[value] + th * change[value] + (left * from.M[value] + right * to.M[value]);
            --next;
        }
    }
    if (!asym) return;
    // The instants of the fits: all in the last knots of the orbit. Only the phase at the start of a knot is taken
    // in double precision (edge_turn). A time of the grid also has its place from the attachment and its phase
    // less that of the time before, which the fits take the orbital frequency from.
    AsymRow& fits = asym[row];
    int knot = last_knot;
    double before = 0.0;
    for (int i = 0; i < kAsymSamples; ++i) {
        const int j = i - kAsymFine;  // of the grid
        if (j < 0 ? i >= fits.fine : j >= fits.grid) continue;
        const double t = j < 0 ? g.t_attach + (i - kAsymAttach) * 0.1 : g.asym_t[j];
        knot = knot_of(track.t, b.ode_count[row], t, knot);
        float* state = states + ((size_t)row * per_row + bins.mode_times + i) * kOrbitValues;
        const double phase = points[knot].y[kAtPhi] + (double)knot_state(points[knot], points[knot + 1], t, state)
                             - g.phi_shift;
        state[kAtPhi] = turn_reduced(phase);
        if (j >= 0) {
            fits.at[i].t = (float)(t - g.t_attach);
            fits.at[i].step = j ? (float)(phase - before) : 0.f;
            before = phase;
        }
    }
}

// A quaternion (w, x, y, z) in single precision, and the product of two (qmul).
struct quatf {
    float w, x, y, z;
};
SEOB_DEV quatf qmulf(const quatf& a, const quatf& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
// A thread a node of a row (item = row * per_row + node): the envelopes of the node to the EdgeRow of the row,
// in single precision. They are what node_eval makes for a row without antisymmetric modes (the modes with the
// orbital phase left out, turned to the observer), and they are floats in the end: in double precision they were
// 1.3 thousand instructions a row of the slow pipe. Here the orbit at the time of the node is what the walk left
// (states), the spins are read from their table in single precision, and the modes are summed from the amplitudes
// of the row in the real type of the flux. A row with equal masses has its modes from its table (node_eval).
// parts [n][mode_times][kNodeParts], or null: the event has antisymmetric modes. A node then goes there in place of
// the EdgeRow: D_m' without those modes, then their terms before the factors of their fits (node_eval's split),
// from the projections of the spins at the node (asym_parts).
// asym [n], or null: after the nodes of a row (from place bins.mode_times) a thread is an instant of the fits of
// its antisymmetric modes, and leaves there the modes at that instant.
__global__ void __launch_bounds__(128, kNodeMinBlocks)
    envelope_rows_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb, TimeBins bins, const float* states,
                         int per_row, float* parts, AsymRow* asym) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x, row = item / per_row, q = item % per_row;
    if (row >= n || bins.failure[row]) return;
    const int instant = q - bins.mode_times;  // of the fits (negative: a node)
    if (instant < 0 ? q >= nb.count[row]
                    : instant < kAsymFine ? instant >= asym[row].fine : instant - kAsymFine >= asym[row].grid)
        return;
    const MergerRow& g = mb.rows[row];
    if (g.status) return;
    const DynRow& d = b.rows[row];
    const double dm = d.pn.m1 - d.pn.m2;
    // (of a node)
    float* out = instant >= 0 ? nullptr
                 : parts ? parts + ((size_t)row * bins.mode_times + q) * kNodeParts : row_envelopes(bins, row, q);
    if (instant < 0 && dm * dm == 0.0) {
        double whole[kNodeFun], both[kNodeSym + kNodeAsym], phase[2];
        node_eval(b, mb, row, g, nb.t[(size_t)row * nb.cap + q], whole, both, b.flux[row], nullptr, phase);
        if (parts) {
            for (int j = 0; j < kNodeSym + kNodeAsym; ++j) out[j] = (float)both[j];
            return;
        }
        cplx D[8];
        node_envelopes(both, both + kNodeSym, g, D);
        for (int j = 0; j < 8; ++j) {
            out[2 * j] = (float)D[j].re;
            out[2 * j + 1] = (float)-D[j].im;
        }
        return;
    }
    const float* s = states + (size_t)item * kOrbitValues;
    const float nu = (float)d.pn.nu, v = cbrtf(s[kAtOmega]);
    cplxs E[kSym];
    if (instant < 0) {
        ModeStateSingle ms;
        mode_state_single(s[kAtPphi], s[kAtH], s[kAtOmega], s[kAtCirc], nu, s[kAtChi1], s[kAtChi2], ms);
        const FluxReal* coeff = b.amplitudes_flux + (size_t)row * kPaAmplitudes;
        const FluxTable& ft = b.flux[row];
        E[0] = eob_mode_single<0>(coeff, ft, ms);
        E[1] = eob_mode_single<1>(coeff, ft, ms);
        E[2] = eob_mode_single<2>(coeff, ft, ms);
        E[3] = eob_mode_single<3>(coeff, ft, ms);
        E[4] = eob_mode_single<4>(coeff, ft, ms);
        E[5] = eob_mode_single<5>(coeff, ft, ms);
#pragma unroll
        for (int i = 0; i < kSym; ++i) E[i] = E[i] * nqc_factor_single(g.nqc[i], s[kAtR], s[kAtPrst], s[kAtOmega]);
    }
    // The axis of the orbit and the twist of the frame at the frequency of the node, from the tables of the row
    // (pn_hg_at), then the frame to the observer (j2p_at with orbital_frame and j2p_quat, as node_eval). With
    // antisymmetric modes the two spins too (times their masses squared, as the table has them).
    const SpinPlaceOf<float> p = spin_place<float>(b.spins.grid[row], (double)v);
    const float* knot = bins.spins + ((size_t)row * kSpinKnots + p.knot) * kSpinWords;
    const double* twist_knot = mb.hg + ((size_t)row * kSpinKnots + p.knot) * 2;
    float spin[kSpinState], hg = 0.f;
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) {
        float sum = 0.f;
        if (j < 3 || parts) {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                sum = fmaf(p.w[k], knot[k * kSpinWords + j], fmaf(p.u[k], knot[k * kSpinWords + kSpinState + j], sum));
        }
        spin[j] = sum;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        hg = fmaf(p.w[k], (float)twist_knot[2 * k], fmaf(p.u[k], (float)twist_knot[2 * k + 1], hg));
    const float per = rsqrtf(spin[0] * spin[0] + spin[1] * spin[1] + spin[2] * spin[2]);
    const bool north = g.e3J.z >= 0.0;
    const float side = north ? 1.f : -1.f;  // (the other hemisphere: the axis turned by pi about y, and back)
    const float bx = side * per * (spin[0] * (float)g.e1J.x + spin[1] * (float)g.e1J.y + spin[2] * (float)g.e1J.z);
    const float by = per * (spin[0] * (float)g.e2J.x + spin[1] * (float)g.e2J.y + spin[2] * (float)g.e2J.z);
    const float bz = side * per * (spin[0] * (float)g.e3J.x + spin[1] * (float)g.e3J.y + spin[2] * (float)g.e3J.z);
    const float lean = rsqrtf(2.f * (1.f + bz));
    float sin_twist, cos_twist;
    sincosf(hg, &sin_twist, &cos_twist);
    quatf frame = qmulf(quatf{(1.f + bz) * lean, -by * lean, bx * lean, 0.f}, quatf{cos_twist, 0.f, 0.f, sin_twist});
    if (!north) frame = qmulf(quatf{0.f, 0.f, 1.f, 0.f}, frame);
    frame = qmulf(frame, quatf{(float)g.q_shift.w, (float)g.q_shift.x, (float)g.q_shift.y, (float)g.q_shift.z});
    cfloat Y[12], twist;
    if (instant < 0) {
        const quatf to_observer =
            qmulf(quatf{frame.w, -frame.x, -frame.y, -frame.z},
                  quatf{(float)g.q_obs2.w, (float)g.q_obs2.x, (float)g.q_obs2.y, (float)g.q_obs2.z});
        frame_harmonics(to_observer.w, to_observer.x, to_observer.y, to_observer.z, Y, &twist);
        cfloat D[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) D[j] = {0.f, 0.f};
#pragma unroll
        for (int i = 0; i < kSym; ++i) {
            const int l = kSymL[i], m = kSymM[i];
            const cfloat mode{E[i].re.v, E[i].im.v};
            D[m - 1] = D[m - 1] + Y[i] * twist * mode;
            D[4 + m - 1] = D[4 + m - 1] + Y[6 + i] * twist * conj(mode) * ((l & 1) ? -1.f : 1.f);
        }
        // (in the EdgeRow a group has the conjugate of its envelope; the parts are node_eval's)
        const float sign = parts ? 1.f : -1.f;
#pragma unroll
        for (int j = 0; j < 8; j += 2)
            *reinterpret_cast<float4*>(out + 2 * j) =
                make_float4(D[j].re, sign * D[j].im, D[j + 1].re, sign * D[j + 1].im);
        if (!parts) return;
    }
    // The antisymmetric modes (asym_proj at the orbital phase 0, then asym_parts): the spins along the first axis
    // of the frame of the orbit and along the one across it.
    const quatf turned =
        qmulf(quatf{(float)g.q_i2j.w, (float)g.q_i2j.x, (float)g.q_i2j.y, (float)g.q_i2j.z}, frame);
    const float along[3] = {turned.w * turned.w + turned.x * turned.x - turned.y * turned.y - turned.z * turned.z,
                            2.f * (turned.x * turned.y + turned.w * turned.z),
                            2.f * (turned.x * turned.z - turned.w * turned.y)};
    const float axis[3] = {spin[0] * per, spin[1] * per, spin[2] * per};
    const float across[3] = {axis[1] * along[2] - axis[2] * along[1], axis[2] * along[0] - axis[0] * along[2],
                             axis[0] * along[1] - axis[1] * along[0]};
    const float per_m1 = 1.f / (float)d.pn.m1, per_m2 = 1.f / (float)d.pn.m2;
    float proj[4] = {0.f, 0.f, 0.f, 0.f};  // Sigma_n, Sigma_l, S_n, S_l
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float sigma = spin[6 + j] * per_m2 - spin[3 + j] * per_m1, total = spin[3 + j] + spin[6 + j];
        proj[0] += sigma * along[j];
        proj[1] += sigma * across[j];
        proj[2] += total * along[j];
        proj[3] += total * across[j];
    }
    float part[5][2];
    asym_parts<float>(nu, (float)dm, proj[0], proj[1], proj[2], proj[3], part);
    const cfloat c[5] = {{part[0][0], part[0][1]}, {part[1][0], part[1][1]}, {part[2][0], part[2][1]},
                         {part[3][0], part[3][1]}, {part[4][0], part[4][1]}};
    const float p1 = s[kAtPrst] / (s[kAtR] * s[kAtOmega]);
    if (instant >= 0) {
        // an instant of the fits: the parts with the carrier of its orbital phase (which the walk left as a turn)
        AsymSample& o = asym[row].at[instant];
        const cfloat e1 = unit_float(-s[kAtPhi]), e2 = e1 * e1, e3 = e2 * e1;
        const cfloat carried[5] = {c[0] * e1, c[1] * e1, c[2] * e3, c[3] * e2, c[4] * e3};
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            o.c[i][0] = carried[i].re;
            o.c[i][1] = carried[i].im;
        }
        o.v = v;
        o.p1 = p1;
        if (instant == kAsymAttach) {  // the projections at the orbital phase of the attachment: they turn with it
            const cfloat at = conj(e1);
            float* to = asym[row].proj;
            to[0] = at.re * proj[0] + at.im * proj[1];
            to[1] = at.re * proj[1] - at.im * proj[0];
            to[2] = at.re * proj[2] + at.im * proj[3];
            to[3] = at.re * proj[3] - at.im * proj[2];
        }
        return;
    }
    // a node: the terms of D_m' of the three modes at the phase 0 (node_eval's split)
    const float v2 = v * v, v4 = v2 * v2, v5 = v4 * v, v6 = v4 * v2;
    const cfloat lowest[3] = {c[0] * v4 + c[1] * v6, c[3] * v5, c[4] * v6}, other = c[2] * v6;
    float* sa = out + kNodeSym;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = 2 * k;  // ((l, l) is mode 0, 2, 4)
        const float flip = ((k + 2) & 1) ? 1.f : -1.f;
        const cfloat up = Y[i] * twist * lowest[k], down = Y[6 + i] * twist * conj(lowest[k]) * flip;
        *reinterpret_cast<float4*>(sa + 4 * k) = make_float4(up.re, up.im, down.re, down.im);
    }
    const cfloat up = Y[0] * twist * other, down = Y[6] * twist * conj(other) * -1.f;
    *reinterpret_cast<float4*>(sa + 12) = make_float4(up.re, up.im, down.re, down.im);
    sa[16] = v6;
    sa[17] = p1;
}

// The value and the slope at a place of the not-a-knot spline through n points (asym_spline, which the model's fits
// of the antisymmetric modes are made with), in single precision: past an end, the cubic of that end.
static_assert(kAsymGrid <= kSplineMost + 1, "spline_moments holds the points of a grid");
SEOB_DEV void spline_fit(const float* x, const float* y, int n, float at, float* value, float* slope) {
    float M[kAsymGrid];
    spline_moments(n, x, y, M);
    int i = 0;
    while (i < n - 2 && x[i + 1] < at) ++i;
    const float h = x[i + 1] - x[i], b = (at - x[i]) / h, a = 1.f - b;
    *value = a * y[i] + b * y[i + 1] + ((a * a * a - a) * M[i] + (b * b * b - b) * M[i + 1]) * h * h / 6.f;
    *slope = (y[i + 1] - y[i]) / h + ((1.f - 3.f * a * a) * M[i] + (3.f * b * b - 1.f) * M[i + 1]) * h / 6.f;
}
// Phases along n instants without their jumps of a turn, from the instant `from` outwards: the phases near it,
// where the fits are made, then stay within a few radians of its own.
SEOB_DEV void settle_turns(float* phase, int n, int from) {
    constexpr float turn = (float)(2.0 * kPi);
    for (int j = from + 1; j < n; ++j) phase[j] = phase[j - 1] + remainderf(phase[j] - phase[j - 1], turn);
    for (int j = from - 1; j >= 0; --j) phase[j] = phase[j + 1] + remainderf(phase[j] - phase[j + 1], turn);
}
// The merger-ringdown of a mode from its values at the attachment (mr_setup) in single precision, with the
// frequencies of its ringdown given. leading: the mode is (2,2).
SEOB_DEV void ring_from_fit(bool leading, float amp, float damp, float omega, float phase, float wr, float wi,
                            float c1f, float c2f, float d1f, float d2f, float nu, ModeMR& o) {
    const float sigR = -wi, sigI = -wr;
    if (leading && sigR > 2.f * c1f * tanhf(c2f)) c1f = sigR / (2.f * tanhf(c2f));
    const float ch = coshf(c2f), sh = sinhf(c2f), slope = (damp - sigR * amp) / (c1f * nu);
    o.A1 = slope * ch * ch;
    o.A2 = amp / nu - slope * ch * sh;
    o.c1f = c1f;
    o.c2f = c2f;
    o.d1c = (omega - sigI) * (1.f + d2f) / (d1f * d2f);
    o.d1f = d1f;
    o.d2f = d2f;
    o.phi0 = phase;
    o.wr = wr;
    o.wi = wi;
}

// A thread a row: the fits of its antisymmetric modes at the reference phase base [row] (null: the phase 0), to
// the row of the merger: which of the modes have their corrections, the corrections (b6 of the amplitude of (2,2),
// b1 of the three phases) and the three ringdowns.
// pySEOBNR eob/waveform/compute_antisymmetric.py: get_params_for_fit, fits_iv_mrd_antisymmetric and
// apply_antisym_factorized_correction; apply_nqc_phase_antisymmetric on the grid of compute_time_for_asym.
// It is the model's step as merger_kernel has it, on what the row keeps of the instants (AsymRow) in place of the
// orbit: a mode at another reference phase is the kept parts turned, so no instant is made again. All of it is
// single precision: the fits have an error of their own of a hundredth, the modes are a few hundredths of the
// waveform, and what double precision was for (the orbital phase of an instant, hundreds of radians) is in the
// parts already.
// skip [n]: a row with a value other than zero there is left as it is.
__global__ void __launch_bounds__(128)
    asym_fits_kernel(int n, MergerBuffers mb, const AsymRow* rows, const double* base, const int* skip) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || skip[row]) return;
    MergerRow& g = mb.rows[row];
    if (g.status) return;
    const AsymRow& r = rows[row];
    const float nu = r.nu;
    float sin_base, cos_base;
    sincosf(base ? (float)base[row] : 0.f, &sin_base, &cos_base);
    const cfloat e1{cos_base, -sin_base}, e2 = e1 * e1, e3 = e2 * e1;
    // the three modes of an instant at this phase, with its v
    auto modes = [&](const AsymSample& at, float v, cfloat* h) {
        const float v2 = v * v, v4 = v2 * v2, v5 = v4 * v, v6 = v4 * v2;
        const cfloat c0{at.c[0][0], at.c[0][1]}, c1{at.c[1][0], at.c[1][1]}, c2{at.c[2][0], at.c[2][1]},
            c3{at.c[3][0], at.c[3][1]}, c4{at.c[4][0], at.c[4][1]};
        h[0] = (c0 * v4 + c1 * v6 + c2 * e2 * v6) * e1;
        h[1] = c3 * e2 * v5;
        h[2] = c4 * e3 * v6;
    };
    auto size = [](cfloat z) { return sqrtf(z.re * z.re + z.im * z.im); };
    auto sixth = [](float v) {
        const float v3 = v * v * v;
        return v3 * v3;
    };
    // the fits at the attachment, from the projections of the spins there (they turn with the phase)
    const float Sigma_n = cos_base * r.proj[0] + sin_base * r.proj[1];
    const float Sigma_l = cos_base * r.proj[1] - sin_base * r.proj[0];
    const float S_n = cos_base * r.proj[2] + sin_base * r.proj[3], S_l = cos_base * r.proj[3] - sin_base * r.proj[2];
    const float Sigma_in = sqrtf(Sigma_n * Sigma_n + Sigma_l * Sigma_l), S_in = sqrtf(S_n * S_n + S_l * S_l);
    float sin_s, cos_s, sin_sigma, cos_sigma;
    sincosf(2.f * atan2f(S_l, S_n), &sin_s, &cos_s);
    sincosf(2.f * atan2f(Sigma_l, Sigma_n), &sin_sigma, &cos_sigma);
    const float X1[7] = {nu, S_in, Sigma_in, r.chi_eff, r.chi_a, cos_sigma, sin_sigma};
    const float X2[7] = {nu, S_n, S_l, r.chi_eff, Sigma_n, Sigma_l, r.chi_a};
    const float X4[5] = {nu, r.chi_eff, r.chi_a, cos_s, sin_s};
    // pySEOBNR eob/waveform/compute_antisymmetric.py: amp22_bounds and the five bounds after it
    const float habs = fminf(fabsf(SEOB_PREDICT(asym22_habs, X1)) * Sigma_in, 0.6f);
    const float peak = fabsf(SEOB_PREDICT(asym22_omega_peak, X2));
    const float w22 = fmaxf(fminf(SEOB_PREDICT(asym22_omegalm, X1) + peak, 0.5f), 0.05f);
    const float c1_free = SEOB_PREDICT(asym22_c1f, X4);
    const float X5[6] = {nu, c1_free, r.chi_eff, r.chi_a, cos_s, sin_s};
    const float c1 = fmaxf(fminf(c1_free, 0.15f), 0.05f);
    const float c2 = fmaxf(fminf(SEOB_PREDICT(asym22_c2f, X5), -0.4f), -1.4f);
    const float w33 = fmaxf(fminf(SEOB_PREDICT(asym33_omegalm, X1), 0.8f), 0.03f);
    const float w44 = fmaxf(fminf(SEOB_PREDICT(asym44_omegalm, X1), 1.42f), 0.03f);
    const float wanted[3] = {fabsf(w22), fabsf(w33), fabsf(w44)};
    // which modes have their corrections (the threshold 1e-8 of apply_antisym_factorized_correction), and b6
    const AsymSample& attach = r.at[kAsymAttach];
    cfloat h[3];
    modes(attach, attach.v, h);
    const int flag[3] = {size(h[0]) >= 1e-8f, size(h[1]) >= 1e-8f, size(h[2]) >= 1e-8f};
    float b6 = flag[0] ? (nu * habs - size(h[0])) / (size(h[0]) * sixth(attach.v)) : 0.f;
    // The fits on the grid of the march: the amplitude, its rate, the phase and its rate at the attachment.
    float value[3], rate[3], phase[3], omega[3], b1[3] = {0.f, 0.f, 0.f}, unused;
    bool have_grid = false;
    const int count = r.grid, nearest = r.nearest;
    if ((flag[0] || flag[1] || flag[2]) && count >= 4) {
        const AsymSample* at = r.at + kAsymFine;
        float T[kAsymGrid], turn[kAsymGrid], M[kAsymGrid], v[kAsymGrid], p1[kAsymGrid], amp[3][kAsymGrid],
            arg[3][kAsymGrid];
        float total = 0.f;
        for (int j = 0; j < count; ++j) {
            T[j] = at[j].t;
            turn[j] = total += at[j].step;
            p1[j] = at[j].p1;
        }
        // the orbital frequency of a time of the grid is the slope there of the spline of the phases of the grid
        spline_moments(count, T, turn, M);
        bool rising = true;
        for (int j = 0; j < count; ++j) {
            v[j] = cbrtf(spline_slope(count, T, turn, M, j));
            rising = rising && isfinite(v[j]) && v[j] > 0.f;
            modes(at[j], v[j], h);
            for (int k = 0; k < 3; ++k) {
                amp[k][j] = size(h[k]);
                arg[k][j] = atan2f(h[k].im, h[k].re);
            }
        }
        // The frequency and b6 use the time of the attachment clipped to the grid. The ringdown uses the attachment.
        const float clipped = fminf(0.f, T[count - 1]);
        const int kl = max(0, nearest - 10), lo = max(0, nearest - 5), window = min(count, nearest + 5) - lo;
        if (count - kl >= 4 && window >= 4 && rising) {
            have_grid = true;
            if (flag[0]) {
                float known, va;
                spline_fit(T + kl, amp[0] + kl, count - kl, clipped, &known, &unused);
                spline_fit(T + kl, v + kl, count - kl, clipped, &va, &unused);
                if (known > 0.f && va > 0.f) b6 = (nu * habs - known) / (known * sixth(va));
                for (int j = 0; j < count; ++j) {
                    const float factor = 1.f + b6 * sixth(v[j]);
                    amp[0][j] *= fabsf(factor);
                    if (factor < 0.f) arg[0][j] += (float)kPi;
                }
            }
            float raw[3], p1_rate;
            for (int k = 0; k < 3; ++k) {
                settle_turns(arg[k], count, nearest);
                spline_fit(T + lo, arg[k] + lo, window, clipped, &unused, &raw[k]);
                spline_fit(T + lo, amp[k] + lo, window, 0.f, &value[k], &rate[k]);
            }
            spline_fit(T + lo, p1 + lo, window, clipped, &unused, &p1_rate);
            for (int k = 0; k < 3; ++k) {
                b1[k] = flag[k] && p1_rate != 0.f ? (wanted[k] - fabsf(raw[k])) / (-p1_rate) : 0.f;
                for (int j = 0; j < count; ++j) arg[k][j] += b1[k] * p1[j];
                settle_turns(arg[k], count, nearest);
                spline_fit(T + lo, arg[k] + lo, window, 0.f, &phase[k], &omega[k]);
            }
        }
    }
    if (!have_grid) {
        // a row too short for the grid: the ten times around the attachment (compute_IMR_modes), 0.1 M apart
        float T[kAsymFine], amp[3][kAsymFine], arg[3][kAsymFine];
        for (int j = 0; j < r.fine; ++j) {
            T[j] = 0.1f * (j - kAsymAttach);
            modes(r.at[j], r.at[j].v, h);
            if (flag[0]) h[0] = h[0] * (1.f + b6 * sixth(r.at[j].v));
            for (int k = 0; k < 3; ++k) {
                amp[k][j] = size(h[k]);
                arg[k][j] = atan2f(h[k].im, h[k].re);
            }
        }
        for (int k = 0; k < 3; ++k) {
            settle_turns(arg[k], r.fine, kAsymAttach);
            spline_fit(T, amp[k], r.fine, 0.f, &value[k], &rate[k]);
            spline_fit(T, arg[k], r.fine, 0.f, &phase[k], &omega[k]);
            if (flag[k]) {
                b1[k] = (wanted[k] - fabsf(omega[k])) / (-r.p1_rate);
                phase[k] += b1[k] * r.p1;
                omega[k] += b1[k] * r.p1_rate;
            }
        }
    }
    omega[1] = r.omega33;  // odd m: the symmetric (3,3) input-value fit
    for (int k = 0; k < 3; ++k) {
        g.asym_flag[k] = flag[k];
        g.asym_b1[k] = b1[k];
        ring_from_fit(k == 0, value[k], rate[k], omega[k], phase[k], r.wr[k], r.wi[k], k ? r.fixed[0][k] : c1,
                      k ? r.fixed[1][k] : c2, r.fixed[2][k], r.fixed[3][k], nu, g.amr[k]);
    }
    g.b6 = b6;
}

// A thread a row: what the row gives its edges (EdgeRow). base: the reference phase of each row, at which the
// values are made (null: the phase 0). enveloped: the envelopes of the row are in place (envelope_rows_kernel).
// parts, or null: the nodes of a row with antisymmetric modes, as that kernel left them: an envelope is then made
// here from the two, with the factors of the fits that the row has now (node_envelopes in single precision).
__global__ void edge_rows_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb, const PhysRow* phys,
                                 const LnlRow* sky, EventConst E, TimeBins bins, const double* base, bool enveloped,
                                 const float* parts) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || bins.failure[row]) return;
    const MergerRow& g = mb.rows[row];
    const LnlRow x = sky[row];
    EdgeRow& o = bins.edge_rows[row];
    const double base_phase = base ? base[row] : 0.0;
    const float scale = (float)strain_scale(phys[row], mb.ext[row]);
    const float start = (float)(-g.t_attach / g.dt);
    o.taper = (float)(b.cond[row].textra1 / phys[row].dt);
    o.start = start;
    o.dt = (float)g.dt;
    o.t_ring = (float)((g.idx_match + g.n_ring) * g.dt - g.t_attach);
    // the envelopes at the times of the modes, in the logarithm of the time to the attachment
    const int count = nb.count[row];
    o.count = count;
    o.knots = b.ode_count[row];
    o.t_attach = g.t_attach;
    o.sample = g.dt;
    o.phase0 = base_phase - g.phi_shift;
    const float b6 = (float)g.b6, b1[3] = {(float)g.asym_b1[0], (float)g.asym_b1[1], (float)g.asym_b1[2]};
    for (int q = 0; q < count; ++q) {
        const size_t at = (size_t)row * nb.cap + q;
        bins.mode_place[(size_t)row * bins.mode_times + q] = logf(0.5f + (float)((g.t_attach - nb.t[at]) / g.dt));
        if (parts) {
            const float* in = parts + ((size_t)row * bins.mode_times + q) * kNodeParts;
            const float* ya = in + kNodeSym;
            cfloat D[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) D[j] = {in[2 * j], in[2 * j + 1]};
#pragma unroll
            for (int k = 0; k < 3; ++k) {  // mode (k + 2, k + 2) turns as k + 1, and (2,2) as 3 too
                cfloat f{1.f, 0.f};
                if (k == 0 && g.asym_flag[0]) f = f * (1.f + b6 * ya[16]);
                if (g.asym_flag[k]) f = f * unit_float(b1[k] * ya[17]);
                D[k] = D[k] + cfloat{ya[4 * k], ya[4 * k + 1]} * f;
                D[4 + k] = D[4 + k] + cfloat{ya[4 * k + 2], ya[4 * k + 3]} * conj(f);
                if (k == 0) {
                    D[2] = D[2] + cfloat{ya[12], ya[13]} * f;
                    D[6] = D[6] + cfloat{ya[14], ya[15]} * conj(f);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; j += 2)  // (a group has the conjugate of its envelope)
                *reinterpret_cast<float4*>(row_envelopes(bins, row, q) + 2 * j) =
                    make_float4(D[j].re, -D[j].im, D[j + 1].re, -D[j + 1].im);
            continue;
        }
        if (enveloped) continue;
        cplx D[8];
        node_envelopes(nb.ys + at * kNodeSym, nb.ya + at * kNodeAsym, g, D);
#pragma unroll
        for (int j = 0; j < 8; j += 2)  // (a group has the conjugate of its envelope)
            *reinterpret_cast<float4*>(row_envelopes(bins, row, q) + 2 * j) =
                make_float4((float)D[j].re, (float)-D[j].im, (float)D[j + 1].re, (float)-D[j + 1].im);
    }
    ring_row(g, b.rows[row].pn.nu, base_phase, o.ring);
    for (int d = 0; d < kDetN; ++d) {
        double fp, fx, delay;
        response(E, d, x.ra, x.dec, x.psi, E.gmst0 + E.gmst_rate * (x.t_geo - E.t_gmst), &fp, &fx, &delay);
        o.F[d][0] = (float)fp * scale;
        o.F[d][1] = (float)-fx * scale;
    }
}

// A warp a row, a lane an edge: for each detector the values of its four harmonics at the edges, over the carrier
// of its member. The values of 32 edges are side by side in memory, so a store of the warp is one line (with a thread
// a row every value was a line of its own, and the kernel waited for memory).
// found, or null: found [row] gets the phase that makes the second harmonic's product with the data largest (in
// [0, pi)), for values that were made at the phase 0.
// turn: the values are then turned to that phase (without the antisymmetric modes harmonic j at another phase is
// the same values times exp(i j phase)); the sums take a harmonic at another phase as such a turn, which holds for
// the part of a real series that turns with the carrier and so near the phase the values are made at.
// orbits [n][kOrbitPoints]: the points of the orbit of each row (a lane reads those of the knot of its edge).
SEOB_HD size_t edge_values_memory(const TimeBins& bins) {  // the shared memory of a block of edge_values_kernel
    return (size_t)(2 * kNodeSym + 1) * bins.mode_times * sizeof(float);
}
__global__ void __launch_bounds__(32)
    edge_values_kernel(int n, TimeBins bins, double* found, bool turn) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= n || bins.failure[row]) return;
    const EdgeRow& e = bins.edge_rows[row];
    const KnotTrack points = row_track(bins.orbit.track, row);
    // the splines of the envelopes through the times of the modes: a lane a time, then a lane a spline
    // (the shared memory of the launch: edge_values_memory)
    extern __shared__ float spline_memory[];
    const int count = e.count, stride = bins.mode_times;
    float* const place = spline_memory;
    float* const value = place + stride;                // [kNodeSym][stride]
    float* const moment = value + kNodeSym * stride;    // [kNodeSym][stride]
    for (int q = lane; q < count; q += 32) {
        place[q] = bins.mode_place[(size_t)row * stride + q];
#pragma unroll
        for (int c = 0; c < kNodeSym; c += 4) {
            const float4 v = *reinterpret_cast<const float4*>(row_envelopes(bins, row, q) + c);
            value[c * stride + q] = v.x;
            value[(c + 1) * stride + q] = v.y;
            value[(c + 2) * stride + q] = v.z;
            value[(c + 3) * stride + q] = v.w;
        }
    }
    __syncwarp();
    if (lane < kNodeSym)
        spline_moments<float, kModeTimesMost>(count, place, value + lane * stride, moment + lane * stride);
    __syncwarp();

    const int member = bins.member[row], K = bins.edges, half = bins.padded / 2;
    const float2* carrier = bins.carrier + (size_t)member * kGroups * K;
    const size_t harmonic = (size_t)bins.pair_slots * bins.padded;
    const float taper = e.taper, start = e.start, dt = e.dt, t_ring = e.t_ring;
    float best_re = 0.f, best_im = 0.f;  // the second harmonic's product with the data
    for (int d = 0; d < kDetN; ++d) {
        const float rest = bins.rest[row * kDetN + d];
        const cfloat F{e.F[d][0], e.F[d][1]};
        float* out = bins.values + (((size_t)d * kGroups) * bins.pair_slots + bins.pair_slot[row]) * bins.padded;
        const float2* with_data =
            bins.phase + (((size_t)member * kDetN + d) * bins.arrivals + bins.arrival[row * kDetN + d]) * bins.padded;
        auto write = [&](int k, const cfloat* group) {
            for (int j = 0; j < kGroups; ++j) {
                const cfloat strain = F * group[j] + conj(F * group[4 + j]);
                const float2 c = carrier[j * K + k];
                const float re = strain.re * c.x - strain.im * c.y, im = strain.re * c.y + strain.im * c.x;
                out[j * harmonic + k] = re;
                out[j * harmonic + half + k] = im;
                if (j == 1) {
                    const float2 a = with_data[k], c2 = with_data[half + k];
                    best_re += re * a.x + im * c2.x;
                    best_im += re * a.y + im * c2.y;
                }
            }
        };
        // before the attachment
        for (int k = lane; k < bins.left; k += 32) {
            const float samples = (float)bins.edge_at[k] - rest;  // from the attachment
            cfloat group[8];
            for (int j = 0; j < 8; ++j) group[j] = {0.f, 0.f};
            if (samples >= start) {
                const float sample = samples - start;  // from the start of the waveform
                const float window = sample < taper ? 0.5f - 0.5f * cospif(sample / taper) : 1.f;
                const float at = logf(0.5f - samples);
                int interval = count - 2;
                while (interval > 0 && place[interval] > at) --interval;
                float w[4];
                spline_weights(place, interval, at, w);
                const cfloat turned = unit_float(edge_turn(points, e, bins.edge_at[k] - (double)rest));
                cfloat power = turned;
                for (int m = 0; m < 4; ++m) {
                    const float* v = value + 2 * m * stride;
                    const float* bend = moment + 2 * m * stride;
                    const cfloat up{spline_value(v, bend, interval, w),
                                    spline_value(v + stride, bend + stride, interval, w)};
                    const cfloat down{spline_value(v + 8 * stride, bend + 8 * stride, interval, w),
                                      spline_value(v + 9 * stride, bend + 9 * stride, interval, w)};
                    group[m] = up * power * window;
                    group[4 + m] = down * conj(power) * window;
                    power = power * turned;
                }
            }
            write(k, group);
        }
        // after it: the model's ringdown
        for (int k = bins.left + lane; k < K; k += 32) {
            const float tau = ((float)bins.edge_at[k] - rest) * dt;
            cfloat group[8];
            for (int j = 0; j < 8; ++j) group[j] = {0.f, 0.f};
            if (tau <= t_ring) ring_groups(e.ring, tau, group);
            write(k, group);
        }
    }
    if (!found) return;
    best_re = warp_total(best_re);
    best_im = warp_total(best_im);
    const float phase = 0.5f * atan2f(best_im, best_re), best = phase < 0.f ? phase + (float)kPi : phase;
    if (lane == 0) found[row] = best;
    if (!turn) return;
    for (int j = 0; j < kGroups; ++j) {
        const cfloat by = unit_float((j + 1) * best);
        for (int d = 0; d < kDetN; ++d) {
            float* xi = bins.values + (((size_t)d * kGroups + j) * bins.pair_slots + bins.pair_slot[row]) * bins.padded;
            for (int k = lane; k < K; k += 32) {
                const float re = xi[k], im = xi[half + k];
                xi[k] = re * by.re - im * by.im;
                xi[half + k] = re * by.im + im * by.re;
            }
        }
    }
}

// The places of the terms in their buffer: for a lag, (4 - lag) blocks of 2 padded floats a slot.
SEOB_HD size_t lag_offset(const TimeBins& bins, int d, int lag) {
    return (size_t)bins.slots * 2 * bins.padded * (d * kHarmonicPairs + lag * (9 - lag) / 2);
}

// The terms of the power of the pairs of harmonics of a detector: for harmonic `partner` and each harmonic up to it,
//   sum [slot][w] = sum over k of x [slot][k] table [k][w]
// with x the edge values of the partner (k of them) and the table of the pairs of the member of the slot (w =
// (partner + 1) 2 padded columns): a column pair is the sum over the partner's values for one edge value of a
// harmonic `own`, and what is stored is that value times the sum, the edge's term of the power of the two harmonics,
// to bins.terms at the row's slot of the split (which then spreads the term over the pairs of nodes).
//
// The slots are pair slots, in blocks of kProductRows that share a table (block_table, -1: nothing). A block of 256
// threads makes kProductRows rows of kProductColumns columns, sixteen lines of the table at a time from its shared
// memory. A thread has four rows and 16 columns in registers: five loads for 64 products of a line. A warp has 16
// rows of the block, so the warps past the last row of a block that is not full do no products. A line of the
// table passes once for 128 rows (it is most of what the kernel moves: with 64 rows a block and two rows a thread
// the kernel waited for the table and for its own shared memory half the time). k: a multiple of 16.
//
// One launch has every detector and partner (blockIdx.z = detector * kGroups + partner; the columns of the widest
// partner, the blocks past a partner's own leave). A call of a sampler has a few blocks of rows, and eight launches
// one after the other each took as long as one block.
// GWSL_PAIR_BLOCKS: the blocks that an SM should hold at a time (the registers of a thread follow from it).
#ifndef GWSL_PAIR_BLOCKS
#define GWSL_PAIR_BLOCKS 2
#endif
__global__ void __launch_bounds__(256, GWSL_PAIR_BLOCKS)
    pair_product_kernel(const int* block_table, int k, TimeBins bins) {
    const int d = blockIdx.z / kGroups, partner = blockIdx.z % kGroups, w = (partner + 1) * 2 * k;
    if (blockIdx.x * kProductColumns >= w || block_table[blockIdx.y] < 0) return;
    const size_t square = (size_t)k * k;
    const float* __restrict__ x = bins.values + ((size_t)d * kGroups + partner) * bins.pair_slots * k;
    const float* __restrict__ table = bins.pair + ((size_t)d * 2 * kHarmonicPairs + partner * (partner + 1)) * square
                                      + (size_t)block_table[blockIdx.y] * kDetN * 2 * kHarmonicPairs * square;
    const int t = threadIdx.x, r0 = blockIdx.y * kProductRows, c0 = blockIdx.x * kProductColumns;
    const int column_group = t & 7, rows = 4 * (t >> 3), c = 16 * column_group;  // of the products
    const int* row_slot = bins.split_slot + (size_t)d * bins.pair_slots + r0;    // (-1: the slot has no row)
    __shared__ __align__(16) float xs[16][kProductRows];
    __shared__ __align__(16) float4 ts[16][kProductColumns / 4];  // of a line: [quarter of a group * 8 + group]
    // What a thread brings in: eight values of a row of x, and four columns of two lines of the table.
    const int row = t & (kProductRows - 1), half_of_lines = t >> 7;
    const int line = t >> 5, four = t & 31, column = c0 + 4 * four;
    const bool has_row = row_slot[row] >= 0;
    // (the rows of a block are packed from its start: a warp with its first row empty has none)
    const bool works = row_slot[16 * (t >> 5)] >= 0;
    float4 next_x[2], next_table[2];
    auto fetch = [&](int first) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            next_x[i] = has_row ? *reinterpret_cast<const float4*>(x + (size_t)(r0 + row) * k + first
                                                                   + 8 * half_of_lines + 4 * i)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            next_table[i] = column < w ? *reinterpret_cast<const float4*>(table + (size_t)(first + line + 8 * i) * w
                                                                          + column)
                                       : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    float sum[4][16];
#pragma unroll
    for (int i = 0; i < 16; ++i) sum[0][i] = sum[1][i] = sum[2][i] = sum[3][i] = 0.f;
    fetch(0);
    for (int first = 0; first < k; first += 16) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            xs[8 * half_of_lines + 4 * i][row] = next_x[i].x;
            xs[8 * half_of_lines + 4 * i + 1][row] = next_x[i].y;
            xs[8 * half_of_lines + 4 * i + 2][row] = next_x[i].z;
            xs[8 * half_of_lines + 4 * i + 3][row] = next_x[i].w;
            ts[line + 8 * i][(four & 3) * 8 + (four >> 2)] = next_table[i];
        }
        __syncthreads();
        if (first + 16 < k) fetch(first + 16);
        if (works) {
#pragma unroll
            for (int l = 0; l < 16; ++l) {
                const float4 v = *reinterpret_cast<const float4*>(&xs[l][rows]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 a = ts[l][q * 8 + column_group];
                    sum[0][4 * q] = fmaf(v.x, a.x, sum[0][4 * q]);
                    sum[0][4 * q + 1] = fmaf(v.x, a.y, sum[0][4 * q + 1]);
                    sum[0][4 * q + 2] = fmaf(v.x, a.z, sum[0][4 * q + 2]);
                    sum[0][4 * q + 3] = fmaf(v.x, a.w, sum[0][4 * q + 3]);
                    sum[1][4 * q] = fmaf(v.y, a.x, sum[1][4 * q]);
                    sum[1][4 * q + 1] = fmaf(v.y, a.y, sum[1][4 * q + 1]);
                    sum[1][4 * q + 2] = fmaf(v.y, a.z, sum[1][4 * q + 2]);
                    sum[1][4 * q + 3] = fmaf(v.y, a.w, sum[1][4 * q + 3]);
                    sum[2][4 * q] = fmaf(v.z, a.x, sum[2][4 * q]);
                    sum[2][4 * q + 1] = fmaf(v.z, a.y, sum[2][4 * q + 1]);
                    sum[2][4 * q + 2] = fmaf(v.z, a.z, sum[2][4 * q + 2]);
                    sum[2][4 * q + 3] = fmaf(v.z, a.w, sum[2][4 * q + 3]);
                    sum[3][4 * q] = fmaf(v.w, a.x, sum[3][4 * q]);
                    sum[3][4 * q + 1] = fmaf(v.w, a.y, sum[3][4 * q + 1]);
                    sum[3][4 * q + 2] = fmaf(v.w, a.z, sum[3][4 * q + 2]);
                    sum[3][4 * q + 3] = fmaf(v.w, a.w, sum[3][4 * q + 3]);
                }
            }
        }
        __syncthreads();
    }
    if (!works || c0 + c >= w) return;
    // Eight edge values of harmonic `own`, in one half of its columns: the edges themselves, or (from `half` on)
    // their conjugates. The real parts of the values are at the edge, the imaginary parts `half` on.
    const int wide = 2 * bins.padded, half = bins.padded / 2;
    const int own = (c0 + c) / wide, a = (c0 + c) % wide / 2, edge = a % half;
    const float sign = a < half ? 1.f : -1.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t slot = r0 + rows + i;
        const int to = row_slot[rows + i];
        if (to < 0) continue;
        const float* xi = bins.values + (((size_t)d * kGroups + own) * bins.pair_slots + slot) * bins.padded + edge;
        float* out = bins.terms + lag_offset(bins, d, partner - own) + (size_t)to * (kGroups - (partner - own)) * wide
                     + (size_t)own * wide + 2 * a;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float4 re = *reinterpret_cast<const float4*>(xi + 4 * q);
            float4 im = *reinterpret_cast<const float4*>(xi + half + 4 * q);
            im = make_float4(sign * im.x, sign * im.y, sign * im.z, sign * im.w);
            const float* v = sum[i] + 8 * q;  // four sums (re, im)
            *reinterpret_cast<float4*>(out + 8 * q) = make_float4(re.x * v[0] - im.x * v[1], re.x * v[1] + im.x * v[0],
                                                                  re.y * v[2] - im.y * v[3], re.y * v[3] + im.y * v[2]);
            *reinterpret_cast<float4*>(out + 8 * q + 4) =
                make_float4(re.z * v[4] - im.z * v[5], re.z * v[5] + im.z * v[4], re.w * v[6] - im.w * v[7],
                            re.w * v[7] + im.w * v[6]);
        }
    }
}

// The power of a detector at the pairs of nodes, for one lag: of each row the sum over its terms of the term times
// its share at each pair of nodes, both complex,
//   y [slot][pair] = sum over the terms of x [slot][term] table [term][pair]
// with x the terms of the row (re, im), `terms` of them, and the table of the shares of the group of the slot
// (kSplitShares pairs a term; the last is padding). The slots are those of the split, in blocks of kSplitRows that
// share a table (block_table, -1: nothing). only_real: the imaginary parts of the sums are not made (lag 0, whose
// power is real).
//
// A block of 128 threads makes kSplitRows rows, sixteen terms at a time from its shared memory; a thread has two
// rows and 14 pairs of nodes in registers. A warp has 16 rows of the block: the warps past the last row of a block
// that is not full do no products (a call with few rows has a few rows in each group).
// One launch has every detector and lag (blockIdx.y = detector * kGroups + lag), as pair_product_kernel has.
// row_blocks: the blocks of slots of a detector; groups: bins.members * bins.offsets; k: bins.padded.
__global__ void __launch_bounds__(128)
    split_product_kernel(int row_blocks, int groups, int k, TimeBins bins) {
    const int d = blockIdx.y / kGroups, lag = blockIdx.y % kGroups;
    const int group = bins.block_group[d * row_blocks + blockIdx.x];
    if (group < 0) return;
    const int* tally = bins.tally + d * 3 * groups;  // [3][groups]: the rows of each group and its first slot
    const int terms = (kGroups - lag) * k;           // (a multiple of 16)
    const bool only_real = lag == 0;
    const size_t shares = (size_t)k * kSplitWidth;   // floats of the split table of one harmonic
    const float* __restrict__ x = bins.terms + lag_offset(bins, d, lag);
    const float* __restrict__ table = bins.split + ((size_t)d * kHarmonicPairs + lag * (9 - lag) / 2) * shares
                                      + (size_t)group * kDetN * kHarmonicPairs * shares;
    float* __restrict__ y = bins.power + ((size_t)d * kGroups + lag) * bins.slots * kSplitWidth;
    const int t = threadIdx.x, r0 = blockIdx.x * kSplitRows;
    const int present = min(max(tally[group] - (r0 - tally[groups + group]), 0), kSplitRows);  // rows of the block
    const int column_group = t & 3, two = 2 * (t >> 2);  // of the products: 14 pairs of nodes, two rows
    const bool works = 16 * (t >> 5) < present;
    __shared__ __align__(16) float2 xs[16][kSplitRows];
    __shared__ __align__(16) float4 ts[16][kSplitWidth / 4];
    // What a thread brings in: eight terms of a row, and sixteen shares of a term (a line has 112: the eighth
    // thread of a line has nothing).
    const int row = t & (kSplitRows - 1), half_of_terms = t >> 6, line = t >> 3, part = t & 7;
    const bool has_row = row < present;
    float4 next_x[4], next_table[4];
    auto fetch = [&](int first) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            next_x[i] = has_row ? *reinterpret_cast<const float4*>(x + ((size_t)(r0 + row) * terms + first
                                                                         + 8 * half_of_terms + 2 * i) * 2)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            if (part < 7)
                next_table[i] =
                    *reinterpret_cast<const float4*>(table + (size_t)(first + line) * kSplitWidth + 16 * part + 4 * i);
        }
    };
    float re[2][14], im[2][14];
#pragma unroll
    for (int i = 0; i < 14; ++i) re[0][i] = re[1][i] = im[0][i] = im[1][i] = 0.f;
    fetch(0);
    for (int first = 0; first < terms; first += 16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xs[8 * half_of_terms + 2 * i][row] = make_float2(next_x[i].x, next_x[i].y);
            xs[8 * half_of_terms + 2 * i + 1][row] = make_float2(next_x[i].z, next_x[i].w);
            if (part < 7) ts[line][4 * part + i] = next_table[i];
        }
        __syncthreads();
        if (first + 16 < terms) fetch(first + 16);
        if (works) {
#pragma unroll
            for (int l = 0; l < 16; ++l) {
                const float4 v = *reinterpret_cast<const float4*>(&xs[l][two]);  // (re, im) of the two rows
#pragma unroll
                for (int q = 0; q < 7; ++q) {
                    const float4 a = ts[l][7 * column_group + q];  // two shares (re, im)
                    re[0][2 * q] = fmaf(-v.y, a.y, fmaf(v.x, a.x, re[0][2 * q]));
                    re[0][2 * q + 1] = fmaf(-v.y, a.w, fmaf(v.x, a.z, re[0][2 * q + 1]));
                    re[1][2 * q] = fmaf(-v.w, a.y, fmaf(v.z, a.x, re[1][2 * q]));
                    re[1][2 * q + 1] = fmaf(-v.w, a.w, fmaf(v.z, a.z, re[1][2 * q + 1]));
                    if (only_real) continue;
                    im[0][2 * q] = fmaf(v.y, a.x, fmaf(v.x, a.y, im[0][2 * q]));
                    im[0][2 * q + 1] = fmaf(v.y, a.z, fmaf(v.x, a.w, im[0][2 * q + 1]));
                    im[1][2 * q] = fmaf(v.w, a.x, fmaf(v.z, a.y, im[1][2 * q]));
                    im[1][2 * q + 1] = fmaf(v.w, a.z, fmaf(v.z, a.w, im[1][2 * q + 1]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (two + i >= present) continue;
        float* out = y + (size_t)(r0 + two + i) * kSplitWidth + 28 * column_group;
#pragma unroll
        for (int q = 0; q < 7; ++q)
            *reinterpret_cast<float4*>(out + 4 * q) =
                make_float4(re[i][2 * q], im[i][2 * q], re[i][2 * q + 1], im[i][2 * q + 1]);
    }
}

// ---------------------------------------------------------------------------------------------- the marginal
// What a row keeps in the shared memory of its warp. The kernel waits for what it reads, one warp after the other,
// so an SM gets through as many rows at a time as it holds blocks, and this memory sets how many: with every array
// in a place of its own a row had 19.8 kB and an SM four rows. What the first half of the kernel reads last and
// what the second half writes first share their place, and an SM holds eight.
constexpr int kLowWords = kCalN * (kCalN + 1) / 2;  // of a Cholesky factor: its lower triangle
struct BinnedSums {
    float sigma[kDetN][2][kCalN];  // the variances of the calibration: amplitude, phase
    union {
        float zk[kDetN][kCalN][kGroups][2];  // Z_j at the nodes (until the parts of g are made)
        float calr[kSystems][kCalN];         // the largest shift of any phase
    };
    union {
        float Gk[kDetN][kCalN][kPower];  // G_d at the nodes (until the parts of g are made)
        float calq[2][kSeriesPairs];     // the quadratic form of each peak
    };
    union {
        float pairs[kDetN][kNodePairs][kPower];  // G_d at the pairs of nodes (until the matrices F are made)
        float caly[kSystems][kSeries][kCalN];    // L^-1 of the parts of g
    };
    union {
        float part[kNodeData][32];     // of the products with the data: each lane's part of a column
        float low[kSystems][kLowWords];  // Cholesky factors (low_at), with one over the diagonal on it
    };
    union {
        float Gn[2][kDetN][kCalN][kCalN];      // the matrix F at each peak (until it is factored)
        float calx[kSystems][kSeries][kCalN];  // shifts in sigma
    };
    float series[kSeries];                // ln L0 as a series in the phase: 1, cos x, sin x, cos 2 x, ..
    float res[kSystems][2];               // ln det, finite
    float cal[kDetN][2][kSeries][kCalN];  // the parts of g
};
// Entry (i, j) of a factor, j <= i.
SEOB_HD int low_at(int i, int j) { return i * (i + 1) / 2 + j; }
static_assert(kDetN > 2 || 8 * (sizeof(BinnedSums) + 1024) <= 102400,
              "an SM holds eight blocks of binned_marginal_kernel");

// 1, then cos and sin of m x for m = 1..4, at phase n of the grid.
SEOB_DEV void phase_terms(int n, float* T) {
    float sn, cs;
    sincospif(n * (2.f / kPhaseGrid), &sn, &cs);
    T[0] = 1.f;
    T[1] = cs;
    T[2] = sn;
    for (int m = 2; m <= kGroups; ++m) {
        T[2 * m - 1] = T[2 * m - 3] * cs - T[2 * m - 2] * sn;
        T[2 * m] = T[2 * m - 3] * sn + T[2 * m - 2] * cs;
    }
}
// The largest value over the lanes with its place (the smaller place of two equal values), on every lane.
SEOB_DEV void warp_best(float& value, int& at) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, o);
        const int other_at = __shfl_xor_sync(0xffffffffu, at, o);
        if (other > value || (other == value && other_at < at)) {
            value = other;
            at = other_at;
        }
    }
}

// A warp a row: the sums of its bins at the nodes of the calibration, and its marginal over the phase and the
// calibration (marginal_from_sums, from sums at the nodes and in single precision: the sums are single precision,
// ln L0 is a few hundred, and the calibration term a few units). base: the phase the values were made at.
__global__ void __launch_bounds__(32) binned_marginal_kernel(const PhysRow* phys, EventConst E, TimeBins bins,
                                                             const double* base, double* out, double* aux) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (!(phys[row].m1 > 0.0) || bins.failure[row]) {
        if (lane == 0) {
            out[row] = -INFINITY;
            for (int i = 0; i < kMargAux; ++i) aux[(size_t)row * kMargAux + i] = 0.0;
        }
        return;
    }
    __shared__ BinnedSums m;
    for (int item = lane; item < kDetN * 2 * kCalN; item += 32) {
        const int k = item % kCalN, phase = item / kCalN % 2, d = item / (2 * kCalN);
        m.sigma[d][phase][k] = (float)(phase ? E.sigP2[d][k] : E.sigA2[d][k]);
    }
    // The products with the data. A lane has every 32nd value of a harmonic (the real parts of the edges, then the
    // imaginary parts) with its line of the table, the columns of a node's real and imaginary part: the twenty
    // loads of a round do not wait for one another, and a line is read once. (With a lane a column every product
    // waited for a load of its own, 1520 in a row.) Then a lane a column: the sum of the lanes' parts.
    const int half = bins.padded / 2, slot = bins.pair_slot[row];
    for (int d = 0; d < kDetN; ++d) {
        const float* table = bins.data
                             + (((size_t)bins.member[row] * kDetN + d) * bins.arrivals + bins.arrival[row * kDetN + d])
                                   * kGroups * bins.padded * kNodeData;
        for (int j = 0; j < kGroups; ++j) {
            const float* xi = bins.values + (((size_t)d * kGroups + j) * bins.pair_slots + slot) * bins.padded;
            const float* lines = table + (size_t)j * bins.padded * kNodeData;
            float sum[kNodeData];
#pragma unroll
            for (int c = 0; c < kNodeData; ++c) sum[c] = 0.f;
            for (int k = lane; k < bins.padded; k += 32) {
                if (k % half >= bins.edges) continue;  // (padding)
                const float x = xi[k];
                float line[kNodeData];
#pragma unroll
                for (int c = 0; c < kNodeData; ++c) line[c] = lines[(size_t)k * kNodeData + c];
#pragma unroll
                for (int c = 0; c < kNodeData; ++c) sum[c] = fmaf(x, line[c], sum[c]);
            }
#pragma unroll
            for (int c = 0; c < kNodeData; ++c) m.part[c][lane] = sum[c];
            __syncwarp();
            if (lane < kNodeData) {
                float total = 0.f;
#pragma unroll
                for (int l = 0; l < 32; ++l) total += m.part[lane][l];
                m.zk[d][lane >> 1][j][lane & 1] = total;
            }
            __syncwarp();
        }
    }
    // The power at the pairs of nodes: the real part of lag 0, and both parts of the other lags.
    for (int item = lane; item < kDetN * kGroups * kSplitWidth; item += 32) {
        const int w = item % kSplitWidth, lag = item / kSplitWidth % kGroups, d = item / (kSplitWidth * kGroups);
        if (w >= 2 * kNodePairs || (lag == 0 && (w & 1))) continue;
        m.pairs[d][w >> 1][lag == 0 ? 0 : 2 * lag - 1 + (w & 1)] =
            bins.power[(((size_t)d * kGroups + lag) * bins.slots + bins.slot[row * kDetN + d]) * kSplitWidth + w];
    }
    __syncwarp();
    // At a node: the sum over the pairs that hold it (the functions of the nodes add up to one at every frequency,
    // so the sum over all nodes is the whole band).
    for (int item = lane; item < kDetN * kCalN * kPower; item += 32) {
        const int s = item % kPower, k = item / kPower % kCalN, d = item / (kPower * kCalN);
        float v = 0.f;
        for (int l = 0; l < kCalN; ++l) v += m.pairs[d][node_pair(k, l)][s];
        m.Gk[d][k][s] = v;
    }
    __syncwarp();
    // ln L0(x) = Re sum_j exp(-i j x) Z_j - G_0 / 2 - sum_d Re(exp(-i d x) G_d), as a series in the phase
    if (lane < kSeries) {
        const int harmonic = (lane + 1) / 2, sine = lane && !(lane & 1);
        float v = 0.f;
        for (int d = 0; d < kDetN; ++d)
            for (int k = 0; k < kCalN; ++k) {
                if (lane == 0) v -= 0.5f * m.Gk[d][k][0];
                else
                    v += m.zk[d][k][harmonic - 1][sine]
                         - (harmonic < kGroups ? m.Gk[d][k][2 * harmonic - 1 + sine] : 0.f);
            }
        m.series[lane] = v;
    }
    __syncwarp();
    // on the grid of the phase (a lane has every 32nd phase, and keeps ln L of its phases to itself: without and
    // then with the calibration term), and the best phase
    float mine[(kPhaseGrid + 31) / 32];
    float best = -INFINITY;
    int nbest = 0;
    for (int n = lane; n < kPhaseGrid; n += 32) {
        float T[kSeries], v = 0.f;
        phase_terms(n, T);
        for (int a = 0; a < kSeries; ++a) v = fmaf(m.series[a], T[a], v);
        mine[n >> 5] = v;
        if (v > best) {
            best = v;
            nbest = n;
        }
    }
    warp_best(best, nbest);
    __syncwarp();
    // The second peak: the best phase in the half of the circle opposite to the best one.
    auto far = [&](int n) {
        const int dn = abs(n - nbest);
        return min(dn, kPhaseGrid - dn) > kPhaseGrid / 4;
    };
    float second = -INFINITY;
    int nfar = (nbest + kPhaseGrid / 2) % kPhaseGrid;
    for (int n = lane; n < kPhaseGrid; n += 32)
        if (far(n) && mine[n >> 5] > second) {
            second = mine[n >> 5];
            nfar = n;
        }
    warp_best(second, nfar);
    // The matrix F of the calibration at each peak: the power there at each pair of nodes.
    for (int item = lane; item < 2 * kDetN * kNodePairs; item += 32) {
        const int pair = item % kNodePairs, d = item / kNodePairs % kDetN, peak = item / (kNodePairs * kDetN);
        int k = 0, l = pair;
        while (l >= kCalN - k) l -= kCalN - k++;
        l += k;
        float T[kSeries];
        phase_terms(peak ? nfar : nbest, T);
        const float* G = m.pairs[d][pair];
        float v = G[0];
        for (int lag = 1; lag < kGroups; ++lag) v += 2.f * (T[2 * lag - 1] * G[2 * lag - 1] + T[2 * lag] * G[2 * lag]);
        m.Gn[peak][d][k][l] = m.Gn[peak][d][l][k] = v;
    }
    __syncwarp();
    // The Cholesky factor of F + Sigma^-1 for each peak, each detector, and the amplitude and the phase of the
    // calibration: a lane a row, its row in registers, a column to the others by shuffles.
    for (int sys = 0; sys < kSystems; ++sys) {
        const int peak = sys / (2 * kDetN), d = (sys / 2) % kDetN;
        const float variance = lane < kCalN ? m.sigma[d][sys % 2][lane] : 1.f;
        float a[kCalN];
#pragma unroll
        for (int j = 0; j < kCalN; ++j) {
            a[j] = lane < kCalN && lane >= j ? m.Gn[peak][d][lane][j] : 0.f;
            if (lane == j) a[j] += 1.f / variance;
        }
        float diagonal = 1.f;
#pragma unroll
        for (int col = 0; col < kCalN; ++col) {
            const float pivot = __shfl_sync(0xffffffffu, a[col], col);
            const float inverse = rsqrtf(pivot), value = a[col] * inverse;
            if (lane == col) diagonal = pivot;
            if (lane >= col && lane < kCalN) m.low[sys][low_at(lane, col)] = lane == col ? inverse : value;
#pragma unroll
            for (int j = col + 1; j < kCalN; ++j) a[j] -= value * __shfl_sync(0xffffffffu, value, j);
        }
        const float log_det = warp_total(logf(diagonal * variance));
        if (lane == 0) {
            m.res[sys][0] = log_det;
            m.res[sys][1] = isfinite(log_det) ? 1.f : 0.f;
        }
    }
    // The right-hand sides g of the calibration term are series in the phase,
    //   g = c_0 + sum_{m = 1..4} (c_{2m-1} cos m x + c_{2m} sin m x),
    // and the solves are linear in g. So they are made for the nine parts of each system, not for each phase.
    for (int item = lane; item < kDetN * 2 * kSeries * kCalN; item += 32) {
        const int k = item % kCalN, a = (item / kCalN) % kSeries, phase = (item / (kCalN * kSeries)) % 2,
                  d = item / (kCalN * kSeries * 2);
        const float* G = m.Gk[d][k];
        float v;
        if (a == 0) {
            v = phase ? 0.f : -G[0];
        } else {
            const int harmonic = (a + 1) / 2, sine = (a & 1) == 0;
            const float zr = m.zk[d][k][harmonic - 1][0], zi = m.zk[d][k][harmonic - 1][1];
            if (phase) v = sine ? -zr : zi;
            else v = (sine ? zi : zr) - 2.f * (harmonic < kGroups ? G[2 * harmonic - 1 + sine] : 0.f);
        }
        m.cal[d][phase][a][k] = v;
    }
    __syncwarp();
    for (int item = lane; item < kSystems * kSeries; item += 32) {
        const int a = item % kSeries, sys = item / kSeries, d = (sys / 2) % kDetN;
        const float* c = m.cal[d][sys % 2][a];
        float y[kCalN];
        for (int i = 0; i < kCalN; ++i) {
            float v = c[i];
            for (int j = 0; j < i; ++j) v -= m.low[sys][low_at(i, j)] * y[j];
            y[i] = v * m.low[sys][low_at(i, i)];
            m.caly[sys][a][i] = y[i];
        }
        for (int i = kCalN - 1; i >= 0; --i) {
            float v = y[i];
            for (int j = i + 1; j < kCalN; ++j) v -= m.low[sys][low_at(j, i)] * y[j];
            y[i] = v * m.low[sys][low_at(i, i)];
            m.calx[sys][a][i] = y[i] * rsqrtf(m.sigma[d][sys % 2][i]);
        }
    }
    __syncwarp();
    // With T = (1, cos x, sin x, cos 2 x, ..), the quadratic term of a phase is sum_{a <= b} Q_ab T_a T_b.
    // A shift is at most |x_0| + sum_m |(x_{2m-1}, x_{2m})| at any phase.
    for (int item = lane; item < 2 * kSeriesPairs + kSystems * kCalN; item += 32) {
        if (item < 2 * kSeriesPairs) {
            const int peak = item / kSeriesPairs;
            int a = 0, rest = item % kSeriesPairs;
            while (rest >= kSeries - a) rest -= kSeries - a++;
            const int other = a + rest;
            float v = 0.f;
            for (int sys = peak * 2 * kDetN; sys < (peak + 1) * 2 * kDetN; ++sys)
                for (int i = 0; i < kCalN; ++i) v += m.caly[sys][a][i] * m.caly[sys][other][i];
            m.calq[peak][item % kSeriesPairs] = a == other ? v : 2.f * v;
        } else {
            const int u = item - 2 * kSeriesPairs, sys = u / kCalN, i = u % kCalN;
            float bound = fabsf(m.calx[sys][0][i]);
            for (int harmonic = 1; harmonic <= kGroups; ++harmonic) {
                const float c = m.calx[sys][2 * harmonic - 1][i], sn = m.calx[sys][2 * harmonic][i];
                bound += sqrtf(c * c + sn * sn);
            }
            m.calr[sys][i] = bound;
        }
    }
    __syncwarp();
    // whether a shift of a peak can reach 3 sigma at some phase (or is not a number)
    bool reach[2];
    for (int peak = 0; peak < 2; ++peak) {
        bool can = false;
        for (int u = lane; u < 2 * kDetN * kCalN; u += 32)
            can = can || !(m.calr[peak * 2 * kDetN + u / kCalN][u % kCalN] < 3.f);
        reach[peak] = __any_sync(0xffffffffu, can);
    }
    // The calibration term of each phase near the best one, then the mean of L over the grid. A phase has the
    // matrix F of its peak, and g at the phase itself.
    float top = -INFINITY, kept = 0.f;
    for (int n = lane; n < kPhaseGrid; n += 32) {
        float v = mine[n >> 5];
        const int peak = far(n) ? 1 : 0;
        const float (*rs)[2] = m.res + peak * 2 * kDetN;
        bool valid = v >= best - (float)kPhasePrune;
        float log_det = 0.f;
#pragma unroll
        for (int i = 0; i < 2 * kDetN; ++i) {
            valid = valid && rs[i][1] != 0.f;
            log_det += rs[i][0];
        }
        if (valid) {
            float T[kSeries];
            phase_terms(n, T);
            const float* Q = m.calq[peak];
            float quad = 0.f;
            for (int a = 0, q = 0; a < kSeries; ++a) {
                float inner = 0.f;
                for (int other = a; other < kSeries; ++other) inner += Q[q++] * T[other];
                quad += T[a] * inner;
            }
            float shift = 0.f;
            if (reach[peak])
                for (int u = 0; u < 2 * kDetN * kCalN; ++u) {
                    const float (*xs)[kCalN] = m.calx[peak * 2 * kDetN + u / kCalN];
                    float value = 0.f;
                    for (int a = 0; a < kSeries; ++a) value += T[a] * xs[a][u % kCalN];
                    shift = fmaxf(shift, fabsf(value));
                }
            const float with = v + 0.5f * quad - 0.5f * log_det;
            if (shift < 3.f && isfinite(with)) v = with;
            kept += 1.f;
        }
        mine[n >> 5] = v;
        top = fmaxf(top, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    kept = warp_total(kept);
    float sum = 0.f;
    for (int n = lane; n < kPhaseGrid; n += 32) sum += expf(mine[n >> 5] - top);
    sum = warp_total(sum);
    if (lane != 0) return;
    const double value = (double)top + log((double)sum / kPhaseGrid);
    out[row] = isfinite(value) ? value : -INFINITY;
    aux[(size_t)row * kMargAux] = 0.0;
    aux[(size_t)row * kMargAux + 1] = (base ? base[row] : 0.0) + 2.0 * kPi * nbest / kPhaseGrid;
    aux[(size_t)row * kMargAux + 2] = best;
    aux[(size_t)row * kMargAux + 3] = kept;
}

// A thread a row of the chunk. before: a binned row keeps its ln L aside and has no source, so that the full
// likelihood leaves it; the rows are counted by what became of them. After the full likelihood of the others: a
// binned row has its source and its ln L again.
__global__ void park_binned_kernel(int n, PhysRow* phys, TimeBins bins, double* log_likelihood, bool before) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    if (before) {
        if (!(phys[row].m1 > 0.0)) return;  // a row without a source from the start
        // (the sums of its bins gave no number: the full likelihood takes it)
        if (!bins.failure[row] && !isfinite(log_likelihood[row])) bins.failure[row] = kBinNotFinite;
        const int code = bins.failure[row];
        atomicAdd(&bins.counts[code ? 1 : 0], 1ull);
        if (code) atomicAdd(&bins.counts[2 + min(code, kBinCodes - 1)], 1ull);
        if (code && code != kBinNoWaveform) {  // the full likelihood takes it
            atomicAdd(&bins.count[0], 1);
            return;
        }
        // (a row for which the model has no waveform has what the full likelihood would give it)
        bins.saved[row] = code ? -INFINITY : log_likelihood[row];
        phys[row].m1 = -phys[row].m1;
    } else if ((!bins.failure[row] || bins.failure[row] == kBinNoWaveform) && phys[row].m1 < 0.0) {
        phys[row].m1 = -phys[row].m1;
        log_likelihood[row] = bins.saved[row];
    }
}

// A thread a row of the caller: what its place in the chunk has, in the caller's order.
__global__ void binned_results_kernel(int n, TimeBins bins, double* log_likelihood, double* aux) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const int place = bins.place[row];
    log_likelihood[row] = bins.ln_l[place];
    for (int i = 0; i < kMargAux; ++i) aux[(size_t)row * kMargAux + i] = bins.aux[(size_t)place * kMargAux + i];
    bins.reason[row] = bins.failure[place];
}

// ---------------------------------------------------------------------------------------------- the fiducial
// What the tables of the bins are made from, all of row 0 (the fiducial). A thread an item.
//   kind 0: in [n] times [M] from the start of the orbit; out [n][10]: t, r, phi, prst, pphi, H, omega, omega_circ
//           and the two spins along the axis of the orbit
//   kind 1: in [n][5]: r, prst, pphi, the frequency where the spins are read, 1 to read them again; out [n][11]:
//           the equations there (equations_at), the last stable orbit for those spins, the model's time from
//           it to the attachment
//   kind 2: in [n] samples from the attachment; out [n][16]: the eight groups (re, im) of the strain at the phase
//           0, times kStrainScale
//   kind 3: out [16]: the attachment and the end of the orbit [M], a sample [M], the sample of the attachment, the
//           samples of the ringdown, those of the taper, the total mass, the phase of the reference, the last
//           stable orbit and its time, the model's shift, the starting frequency, the status, the knots, the rule
//           that ended the orbit
constexpr int kFiducialWidth[4] = {10, 11, 16, 1};
__global__ void fiducial_kernel(int kind, int n, DynBuffers b, MergerBuffers mb, const PhysRow* phys, const double* in,
                                double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // (for the equations: every thread has the row of the fiducial, so the lanes of two warps hold the same)
    __shared__ FluxReal amplitudes[kLaneAmplitudes];
    const MergerRow& g = mb.rows[0];
    const double taper = b.cond[0].textra1 / phys[0].dt;
    if (kind == 3) {
        const double head[16] = {g.t_attach,
                                 g.t_end,
                                 g.dt,
                                 (double)g.idx_match,
                                 (double)g.n_ring,
                                 taper,
                                 g.M,
                                 g.phi_shift,
                                 g.r_isco,
                                 g.t_isco,
                                 g.nr_deltat,
                                 b.rows[0].omega_start,
                                 (double)g.status,
                                 (double)b.ode_count[0],
                                 b.ode_info[1],
                                 0.0};
        for (int k = 0; k < 16; ++k) out[k] = head[k];
        return;
    }
    const int width = kind == 0 ? 10 : kind == 1 ? 11 : 16;  // kFiducialWidth
    double* to = out + (size_t)i * width;
    // (the orbit and the equations need no waveform: they are there for one that is longer than the segment holds)
    if (g.status && !(g.status == 2 && kind < 2)) {
        for (int k = 0; k < width; ++k) to[k] = nan("");
        return;
    }
    if (kind == 0) {
        double y[4], omega, H, circular, chi1, chi2;
        base_at(b, mb, 0, g, in[i], y, &omega, &H, &circular, &chi1, &chi2);
        const double point[10] = {in[i], y[0], y[1], y[2], y[3], H, omega, circular, chi1, chi2};
        for (int k = 0; k < 10; ++k) to[k] = point[k];
    } else if (kind == 1) {
        const double* p = in + (size_t)i * 5;
        RowConstants constants;
        row_constants(b, 0, nullptr, constants);
        const RowEquationsOf<LaneAmplitudes> model = lane_equations(b, 0, constants, amplitudes + (threadIdx.x & 31));
        StepSpins sp;
        const double rs = ham_rsqrt(p[0]), lg = log(p[0]);
        equations_at(b, 0, model, radial_potentials(constants.hrow, b.rows[0].R[29], p[0], rs, lg), p[0], rs, lg, p[1],
                     p[2], p[3], p[4] != 0.0, to, sp);
        const double m1 = b.rows[0].pn.m1, m2 = b.rows[0].pn.m2;
        to[9] = kerr_isco_radius(sp.st.chi1_LN, sp.st.chi2_LN, m1, m2);
        to[10] = nr_delta_t(b.rows[0].R[0], sp.st.chi1_LN * m1 + sp.st.chi2_LN * m2,
                            sp.st.chi1_LN * m1 - sp.st.chi2_LN * m2);
    } else {
        const double t = g.t_attach + in[i] * g.dt, scale = strain_scale(phys[0], mb.ext[0]);
        cplx group[8];
        for (int j = 0; j < 8; ++j) group[j] = cplx(0.0, 0.0);
        if (t >= 0.0 && t <= g.t_attach) {
            const double dm = b.rows[0].pn.m1 - b.rows[0].pn.m2, sample = t / g.dt;
            double whole[kNodeFun], parts[kNodeSym + kNodeAsym], phase[2];
            node_eval(b, mb, 0, g, t, whole, parts, b.flux[0], dm * dm != 0.0 ? b.amplitudes : nullptr, phase);
            cplx D[8];
            node_envelopes(parts, parts + kNodeSym, g, D);
            const double window = sample < taper ? 0.5 - 0.5 * cos(kPi * sample / taper) : 1.0;
            for (int j = 0; j < 8; ++j) group[j] = conj(D[j]) * expi((j < 4 ? j + 1 : 3 - j) * phase[0]) * window;
        } else if (t > g.t_attach && t <= (g.idx_match + g.n_ring) * g.dt) {
            ringdown_groups(g, b.rows[0].pn.nu, t - g.t_attach, 0.0, group);
        }
        for (int j = 0; j < 8; ++j) {
            to[2 * j] = group[j].re * scale;
            to[2 * j + 1] = group[j].im * scale;
        }
    }
}

}  // namespace gwsl::seobnr
