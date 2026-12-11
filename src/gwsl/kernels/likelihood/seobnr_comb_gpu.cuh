// The spectra of the strain series of a row, sixteen bins apart at a time, in the shared memory of its block.
//
// The likelihood needs the four series at the same bin together (the products of two series). Four whole spectra
// of 8192 bins do not fit in the shared memory of a block, so the block never holds them. Instead it takes the bins
// in sixteen "combs": comb r is the bins r, r + 16, r + 32, .. A comb of one series is a transform of only 512 points:
//
//   X[r + 16 m] = sum_{n < 512} y[n] exp(-2 pi i m n / 512),   y[n] = sum_{q < 16} x[n + 512 q] w^(r (n + 512 q)),
//
// with w = exp(-2 pi i / 8192). So a pass makes eight such transforms (two combs of four series, or eight combs of
// one series), and the block reads all it needs of those bins before the next pass overwrites them.
//
// A transform has 64 threads with 8 values each in registers. Its nine radix-2 stages run in three rounds of
// three, with the values of a thread chosen so that a round needs no other thread; between rounds the values go
// through shared memory. The result is in bit-reversed order: bin m of the comb is at place bit_reverse(m).
#pragma once

#include "likelihood/seobnr_series_gpu.cuh"

namespace gwsl::seobnr {

constexpr int kCombs = 16;                    // a comb is the bins with one remainder modulo 16
constexpr int kCombBins = kSegment / kCombs;  // 512 bins in a comb
constexpr int kCombSlots = 8;                 // transforms of a pass
constexpr int kCombThreads = kCombBins / 8;   // threads of a transform
constexpr int kCombBlock = kCombSlots * kCombThreads;
static_assert(kCombBins == 512 && kCombBlock == 512 && kCombs == 16,
              "the fold and the rounds below are written for 512 bins, 512 threads and sixteen combs");

// What the eight transforms of a pass are: slot a is comb comb[a] of series series[a] (comb -1: nothing).
struct CombPass {
    signed char comb[kCombSlots], series[kCombSlots];
};

// The place of bin m of a comb in its slot.
SEOB_DEV int comb_place(int m) { return (int)(__brev((unsigned)m) >> 23); }

// The bin that holds the conjugate frequency of bin m of comb r: its comb and its index there.
SEOB_DEV void comb_mirror(int r, int m, int* comb, int* index) {
    *comb = (kCombs - r) & (kCombs - 1);
    *index = (kCombBins - m - (r ? 1 : 0)) & (kCombBins - 1);
}

// exp(-2 pi i k / 16)
SEOB_CONST float kSixteenth[16][2] = {{1.f, -0.f},
                                      {0.9238795325112867f, -0.3826834323650898f},
                                      {0.7071067811865476f, -0.7071067811865476f},
                                      {0.3826834323650898f, -0.9238795325112867f},
                                      {0.f, -1.f},
                                      {-0.3826834323650898f, -0.9238795325112867f},
                                      {-0.7071067811865476f, -0.7071067811865476f},
                                      {-0.9238795325112867f, -0.3826834323650898f},
                                      {-1.f, 0.f},
                                      {-0.9238795325112867f, 0.3826834323650898f},
                                      {-0.7071067811865476f, 0.7071067811865476f},
                                      {-0.3826834323650898f, 0.9238795325112867f},
                                      {0.f, 1.f},
                                      {0.3826834323650898f, 0.9238795325112867f},
                                      {0.7071067811865476f, 0.7071067811865476f},
                                      {0.9238795325112867f, 0.3826834323650898f}};

SEOB_DEV float2 comb_times(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
// exp(-2 pi i turns)
SEOB_DEV float2 comb_root(float turns) {
    float sn, cs;
    sincospif(-2.f * turns, &sn, &cs);
    return make_float2(cs, sn);
}
SEOB_DEV float2 comb_sixteenth(int k) { return make_float2(kSixteenth[k & 15][0], kSixteenth[k & 15][1]); }

// One radix-2 step on two values of a thread: the sum, and the difference (times a root).
SEOB_DEV void comb_step(float2& low, float2& high) {
    const float2 difference = make_float2(low.x - high.x, low.y - high.y);
    low = make_float2(low.x + high.x, low.y + high.y);
    high = difference;
}
SEOB_DEV void comb_step(float2& low, float2& high, float2 root) {
    comb_step(low, high);
    high = comb_times(high, root);
}
// a times exp(-2 pi i k / 8), k = 1, 2, 3: the fixed turns of a round, without a general product for the quarter
constexpr float kHalfRoot = 0.7071067811865476f;
SEOB_DEV float2 comb_eighth(float2 a) { return make_float2(kHalfRoot * (a.x + a.y), kHalfRoot * (a.y - a.x)); }
SEOB_DEV float2 comb_quarter(float2 a) { return make_float2(a.y, -a.x); }
SEOB_DEV float2 comb_three_eighths(float2 a) { return make_float2(kHalfRoot * (a.y - a.x), -kHalfRoot * (a.x + a.y)); }

// Three stages on the eight values of a thread. The values are 4, 2 and 1 apart in the thread in turn. A stage
// multiplies by one root of the thread (by[0..2]) times a fixed eighth or quarter turn that depends on the value.
SEOB_DEV void comb_round(float2 v[8], const float2 by[3]) {
    comb_step(v[0], v[4], by[0]);
    comb_step(v[1], v[5], comb_eighth(by[0]));
    comb_step(v[2], v[6], comb_quarter(by[0]));
    comb_step(v[3], v[7], comb_three_eighths(by[0]));
    const float2 turned = comb_quarter(by[1]);
    comb_step(v[0], v[2], by[1]);
    comb_step(v[1], v[3], turned);
    comb_step(v[4], v[6], by[1]);
    comb_step(v[5], v[7], turned);
#pragma unroll
    for (int i = 0; i < 8; i += 2) comb_step(v[i], v[i + 1], by[2]);
}
// The last round: the roots of the thread are one, so only the fixed turns are left.
SEOB_DEV void comb_last_round(float2 v[8]) {
    comb_step(v[0], v[4]);
    comb_step(v[1], v[5]);
    v[5] = comb_eighth(v[5]);
    comb_step(v[2], v[6]);
    v[6] = comb_quarter(v[6]);
    comb_step(v[3], v[7]);
    v[7] = comb_three_eighths(v[7]);
    comb_step(v[0], v[2]);
    comb_step(v[1], v[3]);
    v[3] = comb_quarter(v[3]);
    comb_step(v[4], v[6]);
    comb_step(v[5], v[7]);
    v[7] = comb_quarter(v[7]);
#pragma unroll
    for (int i = 0; i < 8; i += 2) comb_step(v[i], v[i + 1]);
}

// The eight transforms of a pass, from the series of the row (series [kGroups][capacity], layout s) to work
// [kCombSlots][kCombBins]. Every thread of the block calls it; the block has kCombBlock threads.
SEOB_DEV void comb_transforms(const CombPass& pass, const SeriesLayout& s, const float2* series, int capacity,
                              float2* work) {
    const int slot = threadIdx.x / kCombThreads, u = threadIdx.x % kCombThreads;
    const int r = pass.comb[slot];
    float2* mine = work + (size_t)slot * kCombBins;
    float2 v[8];
    if (r >= 0) {
        // Round 1, values u + 64 i. First the fold: y[n] of the header. The samples that fold onto n are 512 places
        // apart in the series, and the turn of sample n + 512 q is that of n times a sixteenth of a turn to the
        // power r q. So the fold is a polynomial in that sixteenth with the samples as coefficients: from the last
        // sample back, one product and one sum a sample, with no table and no trigonometry.
        const float2* x = series + (size_t)pass.series[slot] * capacity;
        const float2 step = comb_root((float)r / 128.f);  // from value i to value i + 1
        const float2 sixteenth = comb_sixteenth(r);
        float2 turn = comb_root((float)(r * u) / (float)kSegment);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = u + 64 * i, first = (n - s.first) & (kCombBins - 1);
            float sr = 0.f, si = 0.f;
            if (first < s.length) {
                for (int place = first + ((s.length - 1 - first) & ~(kCombBins - 1)); place >= first;
                     place -= kCombBins) {
                    const float2 sample = x[place];
                    const float nr = fmaf(sr, sixteenth.x, fmaf(-si, sixteenth.y, sample.x));
                    si = fmaf(sr, sixteenth.y, fmaf(si, sixteenth.x, sample.y));
                    sr = nr;
                }
            }
            // the power of the first sample: its block of the segment (and more: only the last bits count)
            const float2 folded = comb_times(make_float2(sr, si), comb_sixteenth(r * ((s.first + first) >> 9)));
            v[i] = comb_times(folded, turn);
            turn = comb_times(turn, step);
        }
        float2 by[3];
        by[0] = comb_root((float)u / 512.f);
        by[1] = comb_times(by[0], by[0]);
        by[2] = comb_times(by[1], by[1]);
        comb_round(v, by);
#pragma unroll
        for (int i = 0; i < 8; ++i) mine[u + 64 * i] = v[i];
    }
    __syncthreads();
    if (r >= 0) {
        // Round 2, values 64 a + 8 i + b
        const int a = u >> 3, b = u & 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = mine[64 * a + 8 * i + b];
        float2 by[3];
        by[0] = comb_root((float)b / 64.f);
        by[1] = comb_times(by[0], by[0]);
        by[2] = comb_times(by[1], by[1]);
        comb_round(v, by);
#pragma unroll
        for (int i = 0; i < 8; ++i) mine[64 * a + 8 * i + b] = v[i];
    }
    __syncthreads();
    if (r >= 0) {
        // Round 3, values 8 u + i
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = mine[8 * u + i];
        comb_last_round(v);
#pragma unroll
        for (int i = 0; i < 8; ++i) mine[8 * u + i] = v[i];
    }
    __syncthreads();
}

// The two polarisations at bin k of the segment from the transform of h+ + i hx: with Z the bin and Zc the bin of
// the conjugate frequency, H+ = (Z + conj Zc) dt / 2 and Hx = (Z - conj Zc) dt / (2 i).
SEOB_DEV void comb_polarisations(float2 z, float2 zc, float dt, float2* plus, float2* cross) {
    *plus = make_float2((0.5f * (z.x + zc.x)) * dt, (0.5f * (z.y - zc.y)) * dt);
    *cross = make_float2((0.5f * (z.y + zc.y)) * dt, (-0.5f * (z.x - zc.x)) * dt);
}

}  // namespace gwsl::seobnr
