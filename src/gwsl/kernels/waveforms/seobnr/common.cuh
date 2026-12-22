// Common types of the SEOBNRv5PHM kernels: jets (dual numbers), complex numbers, 3-vectors,
// physical constants and warp helpers.
//
// A jet Jet<T, N> holds a value and N first derivatives. Jet<double, 1> evaluated on one lane
// gives one directional derivative; Jet<Jet<double, 2>, 2> gives first and second derivatives
// in two directions. The potentials of the Hamiltonian are one function template on the number
// type, so every derivative the model needs comes from the same formula code.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cstddef>
using std::size_t;

#define SEOB_HD __host__ __device__ inline
#define SEOB_HD_FLAT __host__ __device__ __forceinline__
#define SEOB_BIG __noinline__
#define SEOB_DEV __device__ __forceinline__
#define SEOB_CONST __constant__ const
#define SEOB_GLOBAL_TABLE __device__ const

namespace gwsl::seobnr {

// Constants (LAL values).
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kEulerGamma = 0.577215664901532860606512090082402431;
constexpr double kMtsunSI = 4.925490947641266978197229498498379006e-6;
constexpr double kMrsunSI = 1.476625038050124729627979840144936351e3;
constexpr double kPcSI = 3.085677581491367278913937957796471611e16;
constexpr double kMsunSI = 1.988409870698050731911960804878414216e30;
#define M_PI_ (::gwsl::seobnr::kPi)
#define EULER_GAMMA (::gwsl::seobnr::kEulerGamma)

// ---------------------------------------------------------------- integer powers
template <int N, class T>
SEOB_HD T ipow(const T& x) {
    if constexpr (N == 1) {
        return x;
    } else if constexpr (N % 2 == 0) {
        const T h = ipow<N / 2>(x);
        return h * h;
    } else {
        return x * ipow<N - 1>(x);
    }
}

// ---------------------------------------------------------------- jets
template <class T, int N>
struct Jet {
    T v;
    T d[N];
    SEOB_HD Jet() : v(0) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
    SEOB_HD Jet(const T& x) : v(x) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
    template <class U = T, typename std::enable_if<!std::is_same<U, double>::value, int>::type = 0>
    SEOB_HD Jet(double x) : v(T(x)) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
    SEOB_HD Jet(const T& x, int seed) : v(x) {
        for (int i = 0; i < N; ++i) d[i] = T(i == seed ? 1.0 : 0.0);
    }
};

template <class T>
struct is_jet {
    static constexpr bool value = false;
};
template <class T, int N>
struct is_jet<Jet<T, N>> {
    static constexpr bool value = true;
};

#define SEOB_JET_BINOP(OP, VAL, DER)                                                                                   \
    template <class T, int N>                                                                                          \
    SEOB_HD Jet<T, N> operator OP(const Jet<T, N>& a, const Jet<T, N>& b) {                                            \
        Jet<T, N> c;                                                                                                   \
        c.v = VAL;                                                                                                     \
        for (int i = 0; i < N; ++i) c.d[i] = DER;                                                                      \
        return c;                                                                                                      \
    }
SEOB_JET_BINOP(+, a.v + b.v, a.d[i] + b.d[i])
SEOB_JET_BINOP(-, a.v - b.v, a.d[i] - b.d[i])
SEOB_JET_BINOP(*, a.v* b.v, a.d[i] * b.v + a.v * b.d[i])
#undef SEOB_JET_BINOP
template <class T, int N>
SEOB_HD Jet<T, N> operator/(const Jet<T, N>& a, const Jet<T, N>& b) {
    Jet<T, N> c;
    const T inv = T(1.0) / b.v;
    c.v = a.v * inv;
    for (int i = 0; i < N; ++i) c.d[i] = (a.d[i] - c.v * b.d[i]) * inv;
    return c;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator-(const Jet<T, N>& a) {
    Jet<T, N> c;
    c.v = -a.v;
    for (int i = 0; i < N; ++i) c.d[i] = -a.d[i];
    return c;
}
// Mixed jet / scalar arithmetic.
template <class T, int N>
SEOB_HD Jet<T, N> operator+(const Jet<T, N>& a, double b) {
    Jet<T, N> c = a;
    c.v = a.v + b;
    return c;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator+(double b, const Jet<T, N>& a) {
    return a + b;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator-(const Jet<T, N>& a, double b) {
    Jet<T, N> c = a;
    c.v = a.v - b;
    return c;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator-(double b, const Jet<T, N>& a) {
    Jet<T, N> c;
    c.v = b - a.v;
    for (int i = 0; i < N; ++i) c.d[i] = -a.d[i];
    return c;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator*(const Jet<T, N>& a, double b) {
    Jet<T, N> c;
    c.v = a.v * b;
    for (int i = 0; i < N; ++i) c.d[i] = a.d[i] * b;
    return c;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator*(double b, const Jet<T, N>& a) {
    return a * b;
}
template <class T, int N>
SEOB_HD Jet<T, N> operator/(const Jet<T, N>& a, double b) {
    return a * (1.0 / b);
}
template <class T, int N>
SEOB_HD Jet<T, N> operator/(double b, const Jet<T, N>& a) {
    Jet<T, N> c;
    const T inv = T(1.0) / a.v;
    c.v = b * inv;
    for (int i = 0; i < N; ++i) c.d[i] = -c.v * a.d[i] * inv;
    return c;
}
template <class T, int N, class U>
SEOB_HD Jet<T, N>& operator+=(Jet<T, N>& a, const U& b) {
    return a = a + b;
}
template <class T, int N, class U>
SEOB_HD Jet<T, N>& operator-=(Jet<T, N>& a, const U& b) {
    return a = a - b;
}
template <class T, int N, class U>
SEOB_HD Jet<T, N>& operator*=(Jet<T, N>& a, const U& b) {
    return a = a * b;
}
template <class T, int N, class U>
SEOB_HD Jet<T, N>& operator/=(Jet<T, N>& a, const U& b) {
    return a = a / b;
}

// Elementary functions: f(a) with f'(a) applied to the derivatives.
template <class T, int N, class F, class DF>
SEOB_HD Jet<T, N> jet_apply(const Jet<T, N>& a, const F& f, const DF& df) {
    Jet<T, N> c;
    c.v = f(a.v);
    const T s = df(a.v, c.v);
    for (int i = 0; i < N; ++i) c.d[i] = s * a.d[i];
    return c;
}
using std::cbrt;
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
template <class T, int N>
SEOB_HD Jet<T, N> log(const Jet<T, N>& a) {
    return jet_apply(a, [](const T& x) { return log(x); }, [](const T& x, const T&) { return T(1.0) / x; });
}
template <class T, int N>
SEOB_HD Jet<T, N> exp(const Jet<T, N>& a) {
    return jet_apply(a, [](const T& x) { return exp(x); }, [](const T&, const T& y) { return y; });
}
template <class T, int N>
SEOB_HD Jet<T, N> sqrt(const Jet<T, N>& a) {
    return jet_apply(a, [](const T& x) { return sqrt(x); }, [](const T&, const T& y) { return T(0.5) / y; });
}
template <class T, int N>
SEOB_HD Jet<T, N> cbrt(const Jet<T, N>& a) {
    return jet_apply(
        a, [](const T& x) { return cbrt(x); }, [](const T&, const T& y) { return T(1.0) / (3.0 * y * y); });
}
template <class T, int N>
SEOB_HD Jet<T, N> pow(const Jet<T, N>& a, double p) {
    return jet_apply(a, [p](const T& x) { return pow(x, p); }, [p](const T& x, const T& y) { return p * y / x; });
}
template <class T, int N>
SEOB_HD Jet<T, N> sin(const Jet<T, N>& a) {
    return jet_apply(a, [](const T& x) { return sin(x); }, [](const T& x, const T&) { return cos(x); });
}
template <class T, int N>
SEOB_HD Jet<T, N> cos(const Jet<T, N>& a) {
    return jet_apply(a, [](const T& x) { return cos(x); }, [](const T& x, const T&) { return -sin(x); });
}
SEOB_HD double value(double x) { return x; }
template <class T, int N>
SEOB_HD double value(const Jet<T, N>& a) {
    return value(a.v);
}

// ---------------------------------------------------------------- complex numbers
struct cplx {
    double re, im;
    SEOB_HD cplx() : re(0), im(0) {}
    SEOB_HD cplx(double r) : re(r), im(0) {}
    SEOB_HD cplx(double r, double i) : re(r), im(i) {}
};
SEOB_HD cplx operator+(cplx a, cplx b) { return {a.re + b.re, a.im + b.im}; }
SEOB_HD cplx operator-(cplx a, cplx b) { return {a.re - b.re, a.im - b.im}; }
SEOB_HD cplx operator-(cplx a) { return {-a.re, -a.im}; }
SEOB_HD cplx operator*(cplx a, cplx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
SEOB_HD cplx operator*(cplx a, double b) { return {a.re * b, a.im * b}; }
SEOB_HD cplx operator*(double b, cplx a) { return {a.re * b, a.im * b}; }
SEOB_HD cplx operator/(cplx a, double b) { return {a.re / b, a.im / b}; }
SEOB_HD cplx operator/(cplx a, cplx b) {
    const double d = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
}
SEOB_HD cplx& operator+=(cplx& a, cplx b) { return a = a + b; }
SEOB_HD cplx& operator-=(cplx& a, cplx b) { return a = a - b; }
SEOB_HD cplx& operator*=(cplx& a, cplx b) { return a = a * b; }
SEOB_HD cplx conj(cplx a) { return {a.re, -a.im}; }
SEOB_HD double norm2(cplx a) { return a.re * a.re + a.im * a.im; }
SEOB_HD double cabs_(cplx a) { return sqrt(norm2(a)); }
SEOB_HD double carg_(cplx a) { return atan2(a.im, a.re); }
SEOB_HD cplx cexp_(cplx a) {
    const double e = exp(a.re);
    double s, c;
#if defined(__CUDA_ARCH__)
    sincos(a.im, &s, &c);
#else
    s = sin(a.im);
    c = cos(a.im);
#endif
    return {e * c, e * s};
}
SEOB_HD cplx expi(double phase) { return cexp_(cplx(0.0, phase)); }
SEOB_HD cplx clog_(cplx a) { return {0.5 * log(norm2(a)), carg_(a)}; }
template <int N>
SEOB_HD cplx ipow(const cplx& x) {
    if constexpr (N == 1) {
        return x;
    } else if constexpr (N % 2 == 0) {
        const cplx h = ipow<N / 2>(x);
        return h * h;
    } else {
        return x * ipow<N - 1>(x);
    }
}

// ---------------------------------------------------------------- 3-vectors
struct vec3 {
    double x, y, z;
    SEOB_HD double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
SEOB_HD vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
SEOB_HD vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
SEOB_HD vec3 operator-(vec3 a) { return {-a.x, -a.y, -a.z}; }
SEOB_HD vec3 operator*(vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
SEOB_HD vec3 operator*(double s, vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
SEOB_HD vec3 operator/(vec3 a, double s) { return a * (1.0 / s); }
SEOB_HD vec3& operator+=(vec3& a, vec3 b) { return a = a + b; }
SEOB_HD vec3& operator/=(vec3& a, double s) { return a = a / s; }
SEOB_HD double dot3(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SEOB_HD vec3 cross3(vec3 a, vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
SEOB_HD double norm3(vec3 a) { return sqrt(dot3(a, a)); }

SEOB_HD double sign_(double x) { return (x > 0) - (x < 0); }

// ---------------------------------------------------------------- single precision in generated code
// A float whose arithmetic with the literals of the generated code stays in single precision: a float times 2.0 is
// a double product, the slow kind on a consumer GPU. The templates of that code take it as their number.
struct Single {
    float v;
    Single() = default;
    constexpr Single(float x) : v(x) {}
    constexpr Single(double x) : v((float)x) {}
    constexpr Single(int x) : v((float)x) {}
};
SEOB_HD Single operator+(Single a, Single b) { return a.v + b.v; }
SEOB_HD Single operator-(Single a, Single b) { return a.v - b.v; }
SEOB_HD Single operator*(Single a, Single b) { return a.v * b.v; }
SEOB_HD Single operator/(Single a, Single b) { return a.v / b.v; }
SEOB_HD Single operator-(Single a) { return -a.v; }
SEOB_HD Single& operator+=(Single& a, Single b) { return a = a.v + b.v; }
SEOB_HD Single& operator*=(Single& a, Single b) { return a = a.v * b.v; }
SEOB_HD Single log(Single a) { return logf(a.v); }
SEOB_HD Single sqrt(Single a) { return sqrtf(a.v); }
SEOB_HD Single cbrt(Single a) { return cbrtf(a.v); }
SEOB_HD Single exp(Single a) { return expf(a.v); }
// A complex number of them.
struct cplxs {
    Single re, im;
    cplxs() = default;
    constexpr cplxs(Single r, Single i) : re(r), im(i) {}
};
SEOB_HD cplxs operator+(cplxs a, cplxs b) { return {a.re + b.re, a.im + b.im}; }
SEOB_HD cplxs operator*(cplxs a, cplxs b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
SEOB_HD cplxs operator*(cplxs a, Single b) { return {a.re * b, a.im * b}; }
SEOB_HD cplxs conj(cplxs a) { return {a.re, -a.im}; }
SEOB_HD cplxs unit_single(Single phase) {  // exp(i phase)
    float s, c;
    sincosf(phase.v, &s, &c);
    return {c, s};
}
struct vec3s {
    Single x, y, z;
};
SEOB_HD vec3s operator+(vec3s a, vec3s b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
SEOB_HD vec3s operator*(vec3s a, Single s) { return {a.x * s, a.y * s, a.z * s}; }
SEOB_HD vec3s operator*(Single s, vec3s a) { return {a.x * s, a.y * s, a.z * s}; }
SEOB_HD vec3s operator/(vec3s a, Single s) { return a * (Single(1) / s); }
SEOB_HD Single dot3(vec3s a, vec3s b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// ---------------------------------------------------------------- warp helpers
SEOB_DEV double warp_sum(double x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
SEOB_DEV double warp_max(double x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmax(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

}  // namespace gwsl::seobnr
