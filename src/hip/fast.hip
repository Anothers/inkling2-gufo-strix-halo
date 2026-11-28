// Fast kernels for Inkling 2 Mini (milestone M2). See fast.hpp.
// MIT. Ported from ext/lab (kern.h, kern2.h, attn/attn_kernels.h of this repository).
#include "src/hip/fast.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace gufo::models::inkling2::fast {
namespace {

constexpr int WS = 32;
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v4u_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t v4u_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t v2u_a4 __attribute__((ext_vector_type(2), aligned(4)));

constexpr int FMT_Q8 = 0, FMT_NVFP4 = 1;
template <int F> struct Fm;
template <> struct Fm<FMT_Q8> { static constexpr int BYTES = 34, UEL = 32; };
template <> struct Fm<FMT_NVFP4> { static constexpr int BYTES = 36, UEL = 64; };

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
__device__ __forceinline__ uint32_t dec4(uint32_t n) {
  uint32_t sel = n & 0x07070707u;
  uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
  uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
  uint32_t m = ((n >> 3) & 0x01010101u) * 255u;
  return (neg & m) | (pos & ~m);
}
__device__ __forceinline__ float ue4m3(uint32_t x) {
  uint32_t e = (x >> 3) & 15u, m = x & 7u;
  float nrm = __uint_as_float(((e + 119u) << 23) | (m << 20));
  float sub = (float)m * (1.0f / 1024.0f);
  float r = e ? nrm : sub;
  return (x == 0x7Fu) ? 0.f : r;
}
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
  return ((uint32_t)(uint8_t)(int8_t)(int)rintf(a)) | ((uint32_t)(uint8_t)(int8_t)(int)rintf(b) << 8) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(c) << 16) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(d) << 24);
}

// Quantize activation vectors (contiguous, K floats each) to int8 with a per-16 f32 scale in LDS,
// plus a second int8 plane holding the quantisation residual (about 14 bit of activation
// precision in total). Plane 1 lives at aq + NV*CPU*NU and asc + NV*K/16.
template <int K, int NV, int UEL, int NPER = NV>
__device__ __forceinline__ void quant_act(const float* __restrict__ x, v4u* aq, float* asc, int res,
                                          int ldt = 0) {
  constexpr int NG = K / 16, NU = K / UEL, CPU = UEL / 16, PLQ = NV * CPU * NU, PLS = NV * NG;
  for (int it = threadIdx.x; it < NV * NG; it += blockDim.x) {
    int v = it / NG, g = it % NG;
    const float4* xp = (const float4*)(x + (size_t)(v / NPER) * ldt + (size_t)(v % NPER) * K + g * 16);
    float f[16];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 t = xp[i];
      f[4 * i] = t.x; f[4 * i + 1] = t.y; f[4 * i + 2] = t.z; f[4 * i + 3] = t.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const float sc = amax / 127.f, id = amax > 0.f ? 127.f / amax : 0.f;
    float r[16];
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float q0 = rintf(f[4 * i] * id), q1 = rintf(f[4 * i + 1] * id), q2 = rintf(f[4 * i + 2] * id),
            q3 = rintf(f[4 * i + 3] * id);
      q[i] = pack4(q0, q1, q2, q3);
      r[4 * i] = f[4 * i] - q0 * sc; r[4 * i + 1] = f[4 * i + 1] - q1 * sc;
      r[4 * i + 2] = f[4 * i + 2] - q2 * sc; r[4 * i + 3] = f[4 * i + 3] - q3 * sc;
    }
    asc[v * NG + g] = sc;
    const int idx = (v * CPU + g % CPU) * NU + g / CPU;
    aq[idx] = v4u{q[0], q[1], q[2], q[3]};
    if (res) {
      // residual: |r| <= sc/2; scale sc/254 maps it onto +-127
      const float sc2 = sc * (1.0f / 254.0f), id2 = sc > 0.f ? 254.0f / sc : 0.f;
      uint32_t q2p[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        q2p[i] = pack4(r[4 * i] * id2, r[4 * i + 1] * id2, r[4 * i + 2] * id2, r[4 * i + 3] * id2);
      asc[PLS + v * NG + g] = sc2;
      aq[PLQ + idx] = v4u{q2p[0], q2p[1], q2p[2], q2p[3]};
    }
  }
  __syncthreads();
}

template <int B, int K, int VS = 1>
__device__ __forceinline__ void q8_unit(const uint8_t* p, const v4u* aq, const float* asc, int u,
                                        int vb, float (&acc)[B]) {
  constexpr int NU = K / 32;
  v4u w0 = *(const v4u_a2*)(p + 2);
  v4u w1 = *(const v4u_a2*)(p + 18);
  float d = __half2float(*(const __half*)p);
#pragma unroll
  for (int b = 0; b < B; b++) {
    v4u a0 = aq[((vb + b * VS) * 2 + 0) * NU + u], a1 = aq[((vb + b * VS) * 2 + 1) * NU + u];
    int s0 = dot4(w0.x, a0.x, 0);
    s0 = dot4(w0.y, a0.y, s0);
    s0 = dot4(w0.z, a0.z, s0);
    s0 = dot4(w0.w, a0.w, s0);
    int s1 = dot4(w1.x, a1.x, 0);
    s1 = dot4(w1.y, a1.y, s1);
    s1 = dot4(w1.z, a1.z, s1);
    s1 = dot4(w1.w, a1.w, s1);
    const float* sc = asc + (vb + b * VS) * (K / 16) + 2 * u;
    acc[b] += d * (sc[0] * (float)s0 + sc[1] * (float)s1);
  }
}

template <int B, int K, int VS = 1>
__device__ __forceinline__ void nv_unit(const uint8_t* p, const v4u* aq, const float* asc, int u,
                                        int vb, float (&acc)[B]) {
  constexpr int NU = K / 64, NB16 = K / 16;
  uint32_t sw = *(const uint32_t*)p;
  v4u q0 = *(const v4u_a4*)(p + 4);
  v4u q1 = *(const v4u_a4*)(p + 20);
  uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    uint32_t w0 = w[2 * s], w1 = w[2 * s + 1];
    uint32_t l0 = dec4(w0 & 0x0F0F0F0Fu), l1 = dec4(w1 & 0x0F0F0F0Fu);
    uint32_t h0 = dec4((w0 >> 4) & 0x0F0F0F0Fu), h1 = dec4((w1 >> 4) & 0x0F0F0F0Fu);
    float ds = ue4m3((sw >> (8 * s)) & 0xFFu);
#pragma unroll
    for (int b = 0; b < B; b++) {
      v4u a = aq[((vb + b * VS) * 4 + s) * NU + u];
      int t = dot4(l0, a.x, 0);
      t = dot4(l1, a.y, t);
      t = dot4(h0, a.z, t);
      t = dot4(h1, a.w, t);
      acc[b] += ds * asc[(vb + b * VS) * NB16 + u * 4 + s] * (float)t;
    }
  }
}

template <int FMT, int K, int B, int VS>
__device__ __forceinline__ void row_dot_step(const uint8_t* row, const v4u* aq, const float* asc, int plq,
                                             int pls, int res, int vb, int u, float (&acc)[B]) {
  constexpr int BY = Fm<FMT>::BYTES;
  if constexpr (FMT == FMT_Q8) {
    q8_unit<B, K, VS>(row + (size_t)u * BY, aq, asc, u, vb, acc);
    if (res) q8_unit<B, K, VS>(row + (size_t)u * BY, aq + plq, asc + pls, u, vb, acc);
  } else {
    nv_unit<B, K, VS>(row + (size_t)u * BY, aq, asc, u, vb, acc);
    if (res) nv_unit<B, K, VS>(row + (size_t)u * BY, aq + plq, asc + pls, u, vb, acc);
  }
}

template <int FMT, int K, int LPR, int B, int VS = 1, bool UNROLL = true>
__device__ __forceinline__ void row_dot(const uint8_t* row, const v4u* aq, const float* asc, int plq,
                                        int pls, int res, int vb, int lir, float (&acc)[B]) {
  constexpr int NU = K / Fm<FMT>::UEL;
#pragma unroll
  for (int b = 0; b < B; b++) acc[b] = 0.f;
  if constexpr (UNROLL) {
#pragma unroll
    for (int u0 = 0; u0 < NU; u0 += LPR) {
      const int u = u0 + lir;
      if ((NU % LPR == 0) || u < NU) row_dot_step<FMT, K, B, VS>(row, aq, asc, plq, pls, res, vb, u, acc);
    }
  } else {
#pragma clang loop unroll(disable)
    for (int u0 = 0; u0 < NU; u0 += LPR) {
      const int u = u0 + lir;
      if ((NU % LPR == 0) || u < NU) row_dot_step<FMT, K, B, VS>(row, aq, asc, plq, pls, res, vb, u, acc);
    }
  }
#pragma unroll
  for (int b = 0; b < B; b++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) acc[b] += __shfl_xor(acc[b], off, WS);
}

// ---------------- dense GEMV (B = 1) with optional softcap ----------------
template <int FMT, int K, int LPR, int NIT, int BW, int NB = 1>
__global__ void __launch_bounds__(BW * WS)
    k_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int M,
           float softcap, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * NB * CPU * NU];
  __shared__ float asc[2 * NB * (K / 16)];
  quant_act<K, NB, Fm<FMT>::UEL>(x, aq, asc, res);
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  int base = (blockIdx.x * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < M ? row : M - 1;
    float acc[NB];
    row_dot<FMT, K, LPR, NB, 1, (NB == 1)>(W + rb * rr, aq, asc, NB * CPU * NU, NB * (K / 16), res, 0, lir, acc);
    if (row < M && lir == 0)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        y[(size_t)b * M + row] = softcap > 0.f ? softcap * tanhf(acc[b] / softcap) : acc[b];
  }
}

// ---------------- fused multi-matrix Q8_0 GEMV (K = 2304) ----------------
struct MultiP {
  const uint8_t* W[5];
  int M[5];
  int in[5];
  int yoff[5];
  int cum[6];
  int n;
  int res;
  int ldx;  // token stride of x (floats)
  int ldy;  // token stride of y
  // tiny F32 / F16 / BF16 matrices handled by the first `ntb` blocks
  int tn, ntb;
  const void* tw[3];
  int ttype[3], trows[3], tin[3], tys[3];
  float* ty[3];
};

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}
// One wave = one row of a tiny matrix (K = 2304, F32 / F16 / BF16) against NB un-quantised input vectors.
template <int NB>
__device__ __forceinline__ void tiny_row(MultiP P, const float* __restrict__ x, int row, int lane) {
  int m = 0;
  while (m < P.tn - 1 && row >= P.trows[m]) {
    row -= P.trows[m];
    ++m;
  }
  if (row >= P.trows[m]) return;
  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) acc[b] = 0.f;
  const int ty = P.ttype[m];
  const float* xv = x + (size_t)P.tin[m] * 2304;
  if (ty == 0) {
    const float4* wp = (const float4*)((const float*)P.tw[m] + (size_t)row * 2304);
    for (int i = 0; i < 18; ++i) {
      const float4 w = wp[lane + 32 * i];
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const float4* xp = (const float4*)(xv + (size_t)b * P.ldx);
        const float4 a = xp[lane + 32 * i];
        acc[b] += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
      }
    }
  } else {
    // F16 / BF16: 2304 halves = 288 x 16 B; 9 chunks of 8 per lane
    const uint4* wp = (const uint4*)((const uint16_t*)P.tw[m] + (size_t)row * 2304);
    for (int i = 0; i < 9; ++i) {
      const uint4 wv = wp[lane + 32 * i];
      const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const float4* xp = (const float4*)(xv + (size_t)b * P.ldx);
        const float4 a0 = xp[2 * (lane + 32 * i)], a1 = xp[2 * (lane + 32 * i) + 1];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float lo, hi;
          if (ty == 1) {
            lo = __half2float(__ushort_as_half((unsigned short)(u[h] & 0xFFFFu)));
            hi = __half2float(__ushort_as_half((unsigned short)(u[h] >> 16)));
          } else {
            lo = __uint_as_float(u[h] << 16);
            hi = __uint_as_float(u[h] & 0xFFFF0000u);
          }
          acc[b] += lo * a[2 * h] + hi * a[2 * h + 1];
        }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float v = wsum(acc[b]);
    if (lane == 0) P.ty[m][(size_t)b * P.tys[m] + row] = v;
  }
}

template <int K, int LPR, int NIT, int BW, int NI, int NB = 1>
__global__ void __launch_bounds__(BW * WS)
    k_gemv_multi(MultiP P, const float* __restrict__ x, float* __restrict__ y, int Mtot) {
  if (blockIdx.x < P.ntb) {  // the tiny matrices first, so they never queue behind the long GEMV
    tiny_row<NB>(P, x, blockIdx.x * BW + threadIdx.x / WS, threadIdx.x % WS);
    return;
  }
  const int bx = blockIdx.x - P.ntb;
  constexpr int NU = K / 32, RPW = WS / LPR;
  __shared__ v4u aq[2 * NB * NI * 2 * NU];
  __shared__ float asc[2 * NB * NI * (K / 16)];
  quant_act<K, NB * NI, 32, NI>(x, aq, asc, P.res, P.ldx);
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  size_t rb = (size_t)NU * 34;
  int base = (bx * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < Mtot ? row : Mtot - 1;
    int m = 0;
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i < P.n && rr >= P.cum[i]) m = i;
    const uint8_t* Wm = P.W[0];
    int inm = P.in[0], yo = P.yoff[0], c0 = P.cum[0];
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i == m) {
        Wm = P.W[i];
        inm = P.in[i];
        yo = P.yoff[i];
        c0 = P.cum[i];
      }
    int lr = rr - c0;
    float acc[NB];
    row_dot<FMT_Q8, K, LPR, NB, NI, (NB == 1)>(Wm + rb * lr, aq, asc, NB * NI * 2 * NU, NB * NI * (K / 16), P.res, inm, lir, acc);
    if (row < Mtot && lir == 0)
#pragma unroll
      for (int b = 0; b < NB; ++b) y[(size_t)b * P.ldy + yo + lr] = acc[b];
  }
}

// ---------------- router: F32 [128][2304] GEMV + sigmoid + biased top-8 ----------------
template <int K, bool H>
__global__ void __launch_bounds__(256)
    k_router(const void* __restrict__ Wv, const float* __restrict__ bias, const float* __restrict__ x0,
             float* __restrict__ logit0, unsigned* __restrict__ counter0, int* __restrict__ ids0,
             float* __restrict__ wts0, float rscale) {
  const int tk = blockIdx.y;  // token of the batch
  const float* x = x0 + (size_t)tk * K;
  float* logit = logit0 + tk * 128;
  unsigned* counter = counter0 + tk;
  int* ids = ids0 + tk * 8;
  float* wts = wts0 + tk * 8;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = blockIdx.x * 8 + wave;
  const float4* xp = (const float4*)x;
  float s = 0.f;
  if (H) {
    const uint2* wp = (const uint2*)((const uint16_t*)Wv + (size_t)row * K);
    uint2 wv[K / 128];
#pragma unroll
    for (int i = 0; i < K / 128; i++) wv[i] = wp[lane + 32 * i];
#pragma unroll
    for (int i = 0; i < K / 128; i++) {
      const float4 b = xp[lane + 32 * i];
      s += __half2float(__ushort_as_half((unsigned short)(wv[i].x & 0xFFFFu))) * b.x +
           __half2float(__ushort_as_half((unsigned short)(wv[i].x >> 16))) * b.y +
           __half2float(__ushort_as_half((unsigned short)(wv[i].y & 0xFFFFu))) * b.z +
           __half2float(__ushort_as_half((unsigned short)(wv[i].y >> 16))) * b.w;
    }
  } else {
    const float4* wp = (const float4*)((const float*)Wv + (size_t)row * K);
#pragma unroll
    for (int i = 0; i < K / 128; i++) {
      float4 a = wp[lane + 32 * i], b = xp[lane + 32 * i];
      s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
  if (lane == 0) logit[row] = s;
  __threadfence();
  __syncthreads();
  __shared__ unsigned last;
  if (threadIdx.x == 0) {
    unsigned t = atomicAdd(&counter[0], 1u);
    last = (t == gridDim.x - 1);
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (wave != 0) return;
  float sc[4], sel[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int i = lane + 32 * k;
    float l = __builtin_nontemporal_load(&logit[i]);
    sc[k] = 1.f / (1.f + expf(-l));
    sel[k] = sc[k] + bias[i];
  }
  float ssum = 0.f;
  float myw[8];
  int myi[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    float bv = -1e30f;
    int bi = 0;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (sel[k] > bv) {
        bv = sel[k];
        bi = lane + 32 * k;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(bv, o, 32);
      int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    float scv = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (lane + 32 * k == bi) {
        scv = sc[k];
        sel[k] = -1e30f;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) scv += __shfl_xor(scv, o, 32);
    myw[r] = scv;
    myi[r] = bi;
    ssum += scv;
  }
  if (lane < 8) {
    float w = 0.f;
    int id = 0;
#pragma unroll
    for (int r = 0; r < 8; r++)
      if (r == lane) {
        w = myw[r];
        id = myi[r];
      }
    ids[lane] = id;
    wts[lane] = w / (ssum + 1e-20f) * rscale;
  }
  if (lane == 0) counter[0] = 0;
}

// ---------------- MoE gate/up + SITU ----------------
__device__ __forceinline__ float situ(float g, float u, float beta, float lb) {
  return beta * tanhf(g / beta) * (1.f / (1.f + expf(-g))) * (lb * tanhf(u / lb));
}
template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu(const uint8_t* __restrict__ W, const float* __restrict__ escale,
             const float* __restrict__ x, const int* __restrict__ ids, float* __restrict__ a, int FF,
             float beta, float lb, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  // Grid x is the (token, expert) assignment and y the row block, so the blocks of different tokens that chose the
  // same expert read its rows at about the same time (cache hits instead of a second DRAM read).
  const int p = blockIdx.x, rbk = blockIdx.y;
  quant_act<K, 1, Fm<FMT>::UEL>(x + (size_t)(p >> 3) * K, aq, asc, res);
  int e = ids[p];
  float sc = escale ? escale[e] : 1.f;
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR,
      isup = g & 1, pg = g >> 1;
  int base = (rbk * BW + wave) * RPP * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int j = base + it * RPP + pg;
    int jj = j < FF ? j : FF - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(We + rb * (isup ? FF + jj : jj), aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    float other = __shfl_xor(acc[0], LPR, WS);
    if (!isup && lir == 0 && j < FF) a[(size_t)p * FF + j] = situ(acc[0] * sc, other * sc, beta, lb);
  }
}

// ---------------- MoE down + weighted sum ----------------
template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down(const uint8_t* __restrict__ W, const float* __restrict__ escale,
               const float* __restrict__ a, const int* __restrict__ ids,
               const float* __restrict__ wts, float* __restrict__ y, int D, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * 8 * CPU * NU];
  __shared__ float asc[2 * 8 * (K / 16)];
  const int tk = blockIdx.y;  // token of the batch
  a += (size_t)tk * 8 * K;
  ids += tk * 8;
  wts += tk * 8;
  y += (size_t)tk * D;
  quant_act<K, 8, Fm<FMT>::UEL>(a, aq, asc, res);
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  int base = (blockIdx.x * BW + wave) * RPW * NIT;
  int eid[8];
  float ew[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    eid[s] = ids[s];
    ew[s] = wts[s] * (escale ? escale[eid[s]] : 1.f);
  }
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < D ? row : D - 1;
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      float acc[1];
      row_dot<FMT, K, LPR, 1>(W + ((size_t)eid[s] * D + rr) * rb, aq, asc, 8 * CPU * NU, 8 * (K / 16), res, s, lir, acc);
      sum += ew[s] * acc[0];
    }
    if (row < D && lir == 0) y[row] = sum;
  }
}

// ---------------- MoE down, one expert per block row (weighted partial outputs) ----------------
template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e(const uint8_t* __restrict__ W, const float* __restrict__ escale, const float* __restrict__ a,
                 const int* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ yp, int D, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int p = blockIdx.x, rbk = blockIdx.y;  // assignment (token * 8 + slot) first, as in k_moe_gu
  quant_act<K, 1, Fm<FMT>::UEL>(a + (size_t)p * K, aq, asc, res);
  const int e = ids[p];
  const float ew = wts[p] * (escale ? escale[e] : 1.f);
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  int base = (rbk * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < D ? row : D - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(W + ((size_t)e * D + rr) * rb, aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    if (row < D && lir == 0) yp[(size_t)p * D + row] = ew * acc[0];
  }
}


template <int K, int UEL>
__global__ void __launch_bounds__(8 * WS)
    k_quant_rows(const float* __restrict__ x, v4u* __restrict__ out_aq, float* __restrict__ out_asc, int res) {
  constexpr int NU = K / UEL, CPU = UEL / 16;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int r = blockIdx.x;
  quant_act<K, 1, UEL>(x + (size_t)r * K, aq, asc, res);
  v4u* dst_q = out_aq + (size_t)r * (2 * CPU * NU);
  float* dst_s = out_asc + (size_t)r * (2 * (K / 16));
  for (int i = threadIdx.x; i < CPU * NU; i += 8 * WS) dst_q[i] = aq[i];
  if (res) {
    for (int i = threadIdx.x; i < CPU * NU; i += 8 * WS) dst_q[CPU * NU + i] = aq[CPU * NU + i];
  }
  for (int i = threadIdx.x; i < (K / 16); i += 8 * WS) dst_s[i] = asc[i];
  if (res) {
    for (int i = threadIdx.x; i < (K / 16); i += 8 * WS) dst_s[(K / 16) + i] = asc[(K / 16) + i];
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu_preq(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                  const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                  const int* __restrict__ ids, float* __restrict__ a, int FF,
                  float beta, float lb, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int p = blockIdx.x, rbk = blockIdx.y;
  const int row = p >> 3;
  const v4u* src_q = in_aq + (size_t)row * (2 * CPU * NU);
  const float* src_s = in_asc + (size_t)row * (2 * (K / 16));
  for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) aq[i] = src_q[i];
  if (res) {
    for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) aq[CPU * NU + i] = src_q[CPU * NU + i];
  }
  for (int i = threadIdx.x; i < (K / 16); i += BW * WS) asc[i] = src_s[i];
  if (res) {
    for (int i = threadIdx.x; i < (K / 16); i += BW * WS) asc[(K / 16) + i] = src_s[(K / 16) + i];
  }
  __syncthreads();
  int e = ids[p];
  float sc = escale ? escale[e] : 1.f;
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR,
      isup = g & 1, pg = g >> 1;
  int base = (rbk * BW + wave) * RPP * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int j = base + it * RPP + pg;
    int jj = j < FF ? j : FF - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(We + rb * (isup ? FF + jj : jj), aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    float other = __shfl_xor(acc[0], LPR, WS);
    if (!isup && lir == 0 && j < FF) a[(size_t)p * FF + j] = situ(acc[0] * sc, other * sc, beta, lb);
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e_preq(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                      const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                      const int* __restrict__ ids, const float* __restrict__ wts,
                      float* __restrict__ yp, int D, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int p = blockIdx.x, rbk = blockIdx.y;
  const v4u* src_q = in_aq + (size_t)p * (2 * CPU * NU);
  const float* src_s = in_asc + (size_t)p * (2 * (K / 16));
  for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) aq[i] = src_q[i];
  if (res) {
    for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) aq[CPU * NU + i] = src_q[CPU * NU + i];
  }
  for (int i = threadIdx.x; i < (K / 16); i += BW * WS) asc[i] = src_s[i];
  if (res) {
    for (int i = threadIdx.x; i < (K / 16); i += BW * WS) asc[(K / 16) + i] = src_s[(K / 16) + i];
  }
  __syncthreads();
  const int e = ids[p];
  const float ew = wts[p] * (escale ? escale[e] : 1.f);
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  int base = (rbk * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < D ? row : D - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(W + ((size_t)e * D + rr) * rb, aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    if (row < D && lir == 0) yp[(size_t)p * D + row] = ew * acc[0];
  }
}

template <int N> using CoalI = std::integral_constant<int, N>;

__global__ void __launch_bounds__(128)
    k_build_moe_split(const int* __restrict__ ids, const float* __restrict__ wts, int n,
                      int* __restrict__ solo, DupGroup* __restrict__ dup) {
  __shared__ int se[128];
  __shared__ float sw[128];
  __shared__ int s_solo[128];
  __shared__ int s_dup_cnt[128];
  __shared__ int s_gid[128];
  const int t = threadIdx.x;
  if (t < n) {
    se[t] = ids[t];
    sw[t] = wts[t];
  }
  __syncthreads();

  int rank = 0, tot = 0, off = 0, head_j = t;
  int is_solo = 0, dup_cnt = 0;
  if (t < n) {
    const int e = se[t];
    for (int j = 0; j < n; ++j) {
      if (se[j] == e) {
        if (j < t) ++rank;
        ++tot;
      }
    }
    if (tot == 1) {
      is_solo = 1;
    } else {
      const int sub = rank >> 2;
      off = rank & 3;
      const int rem = tot - sub * 4;
      if (rem == 1) {
        is_solo = 1;
      } else {
        if (off == 0) {
          dup_cnt = rem < 4 ? rem : 4;
          head_j = t;
        } else {
          const int target_rank = rank - off;
          int seen = 0;
          for (int j = 0; j <= t; ++j) {
            if (se[j] == e) {
              if (seen == target_rank) { head_j = j; break; }
              ++seen;
            }
          }
        }
      }
    }
    s_solo[t] = is_solo;
    s_dup_cnt[t] = dup_cnt;
  }
  __syncthreads();

  if (t == 0) {
    int ns = 0, nd = 0;
    for (int i = 0; i < n; ++i) {
      if (s_solo[i]) solo[ns++] = i;
      if (s_dup_cnt[i] > 0) {
        s_gid[i] = nd;
        dup[nd].e = se[i];
        dup[nd].cnt = s_dup_cnt[i];
        ++nd;
      }
    }
    for (int i = ns; i < n; ++i) solo[i] = -1;
    const int max_dup = n >> 1;
    for (int i = nd; i < max_dup; ++i) {
      dup[i].cnt = 0;
      dup[i].e = 0;
    }
  }
  __syncthreads();

  if (t < n && !is_solo) {
    const int g = s_gid[head_j];
    if (off == 0)      { dup[g].p0 = t; dup[g].w0 = sw[t]; }
    else if (off == 1) { dup[g].p1 = t; dup[g].w1 = sw[t]; }
    else if (off == 2) { dup[g].p2 = t; dup[g].w2 = sw[t]; }
    else               { dup[g].p3 = t; dup[g].w3 = sw[t]; }
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu_solo(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                  const float* __restrict__ x, const int* __restrict__ ids,
                  const int* __restrict__ solo, float* __restrict__ a, int FF,
                  float beta, float lb, int res) {
  const int p = solo[blockIdx.x];
  if (p < 0) return;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int rbk = blockIdx.y;
  quant_act<K, 1, Fm<FMT>::UEL>(x + (size_t)(p >> 3) * K, aq, asc, res);
  const int e = ids[p];
  const float sc = escale ? escale[e] : 1.f;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR,
            isup = g & 1, pg = g >> 1;
  const int base = (rbk * BW + wave) * RPP * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int j = base + it * RPP + pg;
    int jj = j < FF ? j : FF - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(We + rb * (isup ? FF + jj : jj), aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    float other = __shfl_xor(acc[0], LPR, WS);
    if (!isup && lir == 0 && j < FF) a[(size_t)p * FF + j] = situ(acc[0] * sc, other * sc, beta, lb);
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu_dup(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                 const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                 const DupGroup* __restrict__ dup, float* __restrict__ a, int FF,
                 float beta, float lb, int res) {
  const DupGroup* gp = dup + blockIdx.x;
  const int cnt = gp->cnt;
  if (cnt < 2) return;
  const int e = gp->e;
  const int p0 = gp->p0, p1 = gp->p1, p2 = gp->p2, p3 = gp->p3;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  __shared__ v4u aq[2 * 4 * CPU * NU];
  __shared__ float asc[2 * 4 * (K / 16)];
  auto load_row = [&](int m, int row) {
    const v4u* sq = in_aq + (size_t)row * (2 * CPU * NU);
    const float* ss = in_asc + (size_t)row * (2 * (K / 16));
    for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) {
      aq[m * CPU * NU + i] = sq[i];
      if (res) aq[(cnt + m) * CPU * NU + i] = sq[CPU * NU + i];
    }
    for (int i = threadIdx.x; i < (K / 16); i += BW * WS) {
      asc[m * (K / 16) + i] = ss[i];
      if (res) asc[(cnt + m) * (K / 16) + i] = ss[(K / 16) + i];
    }
  };
  load_row(0, p0 >> 3);
  load_row(1, p1 >> 3);
  if (cnt >= 3) load_row(2, p2 >> 3);
  if (cnt == 4) load_row(3, p3 >> 3);
  __syncthreads();

  const int rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR,
            isup = g_id & 1, pg = g_id >> 1;
  const int base = (rbk * BW + wave) * RPP * NIT;

  auto run_mc = [&](auto m_tag) {
    constexpr int MC = decltype(m_tag)::value;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      int j = base + it * RPP + pg;
      int jj = j < FF ? j : FF - 1;
      float acc[MC];
      row_dot<FMT, K, LPR, MC, 1, false>(We + rb * (isup ? FF + jj : jj), aq, asc,
                                         MC * CPU * NU, MC * (K / 16), res, 0, lir, acc);
      float o0 = __shfl_xor(acc[0], LPR, WS);
      if (!isup && lir == 0 && j < FF) a[(size_t)p0 * FF + j] = situ(acc[0] * sc, o0 * sc, beta, lb);
      float o1 = __shfl_xor(acc[1], LPR, WS);
      if (!isup && lir == 0 && j < FF) a[(size_t)p1 * FF + j] = situ(acc[1] * sc, o1 * sc, beta, lb);
      if constexpr (MC >= 3) {
        float o2 = __shfl_xor(acc[2], LPR, WS);
        if (!isup && lir == 0 && j < FF) a[(size_t)p2 * FF + j] = situ(acc[2] * sc, o2 * sc, beta, lb);
      }
      if constexpr (MC >= 4) {
        float o3 = __shfl_xor(acc[3], LPR, WS);
        if (!isup && lir == 0 && j < FF) a[(size_t)p3 * FF + j] = situ(acc[3] * sc, o3 * sc, beta, lb);
      }
    }
  };
  if (cnt == 2) run_mc(CoalI<2>{});
  else if (cnt == 3) run_mc(CoalI<3>{});
  else run_mc(CoalI<4>{});
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e_solo(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                      const float* __restrict__ a, const int* __restrict__ ids,
                      const float* __restrict__ wts, const int* __restrict__ solo,
                      float* __restrict__ yp, int D, int res) {
  const int p = solo[blockIdx.x];
  if (p < 0) return;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * CPU * NU];
  __shared__ float asc[2 * (K / 16)];
  const int rbk = blockIdx.y;
  quant_act<K, 1, Fm<FMT>::UEL>(a + (size_t)p * K, aq, asc, res);
  const int e = ids[p];
  const float ew = wts[p] * (escale ? escale[e] : 1.f);
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  const int base = (rbk * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < D ? row : D - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(W + ((size_t)e * D + rr) * rb, aq, asc, CPU * NU, K / 16, res, 0, lir, acc);
    if (row < D && lir == 0) yp[(size_t)p * D + row] = ew * acc[0];
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e_dup(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                     const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                     const DupGroup* __restrict__ dup, float* __restrict__ yp, int D, int res) {
  const DupGroup* gp = dup + blockIdx.x;
  const int cnt = gp->cnt;
  if (cnt < 2) return;
  const int e = gp->e;
  const int p0 = gp->p0, p1 = gp->p1, p2 = gp->p2, p3 = gp->p3;
  const float w0 = gp->w0, w1 = gp->w1, w2 = gp->w2, w3 = gp->w3;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * 4 * CPU * NU];
  __shared__ float asc[2 * 4 * (K / 16)];
  auto load_row = [&](int m, int row) {
    const v4u* sq = in_aq + (size_t)row * (2 * CPU * NU);
    const float* ss = in_asc + (size_t)row * (2 * (K / 16));
    for (int i = threadIdx.x; i < CPU * NU; i += BW * WS) {
      aq[m * CPU * NU + i] = sq[i];
      if (res) aq[(cnt + m) * CPU * NU + i] = sq[CPU * NU + i];
    }
    for (int i = threadIdx.x; i < (K / 16); i += BW * WS) {
      asc[m * (K / 16) + i] = ss[i];
      if (res) asc[(cnt + m) * (K / 16) + i] = ss[(K / 16) + i];
    }
  };
  load_row(0, p0);
  load_row(1, p1);
  if (cnt >= 3) load_row(2, p2);
  if (cnt == 4) load_row(3, p3);
  __syncthreads();

  const int rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const float ew0 = w0 * sc, ew1 = w1 * sc, ew2 = w2 * sc, ew3 = w3 * sc;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR;
  const int base = (rbk * BW + wave) * RPW * NIT;

  auto run_mc = [&](auto m_tag) {
    constexpr int MC = decltype(m_tag)::value;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      int row = base + it * RPW + g_id;
      int rr = row < D ? row : D - 1;
      float acc[MC];
      row_dot<FMT, K, LPR, MC, 1, false>(W + ((size_t)e * D + rr) * rb, aq, asc,
                                         MC * CPU * NU, MC * (K / 16), res, 0, lir, acc);
      if (row < D && lir == 0) {
        yp[(size_t)p0 * D + row] = ew0 * acc[0];
        yp[(size_t)p1 * D + row] = ew1 * acc[1];
        if constexpr (MC >= 3) yp[(size_t)p2 * D + row] = ew2 * acc[2];
        if constexpr (MC >= 4) yp[(size_t)p3 * D + row] = ew3 * acc[3];
      }
    }
  };
  if (cnt == 2) run_mc(CoalI<2>{});
  else if (cnt == 3) run_mc(CoalI<3>{});
  else run_mc(CoalI<4>{});
}


__global__ void __launch_bounds__(128)
    k_build_moe_coal(const int* __restrict__ ids, const float* __restrict__ wts, int n,
                     CoalGroup* __restrict__ out) {
  __shared__ int se[96];
  __shared__ int scnt[96];
  __shared__ int sgid_head[96];
  const int t = threadIdx.x;
  if (t < n) se[t] = ids[t];
  __syncthreads();
  int rank = 0, head_j = t, off = 0;
  if (t < n) {
    const int e = se[t];
    for (int j = 0; j < t; ++j) {
      if (se[j] == e) {
        if ((rank & 3) == 0) head_j = j;
        rank++;
      }
    }
    off = rank & 3;
    if (off == 0) {
      head_j = t;
      int c = 1;
      for (int j = t + 1; j < n && c < 4; ++j) {
        if (se[j] == e) c++;
      }
      scnt[t] = c;
    } else {
      scnt[t] = 0;
    }
  }
  __syncthreads();
  if (t == 0) {
    int ng = 0;
    for (int i = 0; i < n; ++i) {
      if (scnt[i] > 0) {
        sgid_head[i] = ng;
        out[ng].e = se[i];
        out[ng].cnt = scnt[i];
        ng++;
      }
    }
    for (int i = ng; i < n; ++i) {
      out[i].cnt = 0;
      out[i].e = 0;
    }
  }
  __syncthreads();
  if (t < n) {
    const int g = sgid_head[head_j];
    out[g].p_idx[off] = t;
    out[g].w[off] = wts[t];
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu_coal(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                  const float* __restrict__ x, const CoalGroup* __restrict__ coal,
                  float* __restrict__ a, int FF, float beta, float lb, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  const CoalGroup g = coal[blockIdx.x];
  if (g.cnt <= 0) return;
  const int M = g.cnt;
  __shared__ v4u aq[2 * 4 * CPU * NU];
  __shared__ float asc[2 * 4 * (K / 16)];
  __shared__ v4u aq_tmp[2 * CPU * NU];
  __shared__ float asc_tmp[2 * (K / 16)];
  for (int m = 0; m < M; ++m) {
    quant_act<K, 1, Fm<FMT>::UEL>(x + (size_t)(g.p_idx[m] >> 3) * K, aq_tmp, asc_tmp, res);
    for (int t = threadIdx.x; t < CPU * NU; t += BW * WS) {
      aq[m * CPU * NU + t] = aq_tmp[t];
      if (res) aq[(M + m) * CPU * NU + t] = aq_tmp[CPU * NU + t];
    }
    for (int t = threadIdx.x; t < (K / 16); t += BW * WS) {
      asc[m * (K / 16) + t] = asc_tmp[t];
      if (res) asc[(M + m) * (K / 16) + t] = asc_tmp[(K / 16) + t];
    }
    __syncthreads();
  }
  const int e = g.e, rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR,
            isup = g_id & 1, pg = g_id >> 1;
  const int base = (rbk * BW + wave) * RPP * NIT;
  auto run_m = [&](auto m_tag) {
    constexpr int MC = decltype(m_tag)::value;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      int j = base + it * RPP + pg;
      int jj = j < FF ? j : FF - 1;
      float acc[MC];
      row_dot<FMT, K, LPR, MC, 1, (MC == 1)>(We + rb * (isup ? FF + jj : jj), aq, asc,
                                             MC * CPU * NU, MC * (K / 16), res, 0, lir, acc);
#pragma unroll
      for (int m = 0; m < MC; ++m) {
        float other = __shfl_xor(acc[m], LPR, WS);
        if (!isup && lir == 0 && j < FF)
          a[(size_t)g.p_idx[m] * FF + j] = situ(acc[m] * sc, other * sc, beta, lb);
      }
    }
  };
  switch (M) {
    case 1: run_m(CoalI<1>{}); break;
    case 2: run_m(CoalI<2>{}); break;
    case 3: run_m(CoalI<3>{}); break;
    default: run_m(CoalI<4>{}); break;
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e_coal(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                      const float* __restrict__ a, const CoalGroup* __restrict__ coal,
                      float* __restrict__ yp, int D, int res) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  const CoalGroup g = coal[blockIdx.x];
  if (g.cnt <= 0) return;
  const int M = g.cnt;
  __shared__ v4u aq[2 * 4 * CPU * NU];
  __shared__ float asc[2 * 4 * (K / 16)];
  __shared__ v4u aq_tmp[2 * CPU * NU];
  __shared__ float asc_tmp[2 * (K / 16)];
  for (int m = 0; m < M; ++m) {
    quant_act<K, 1, Fm<FMT>::UEL>(a + (size_t)g.p_idx[m] * K, aq_tmp, asc_tmp, res);
    for (int t = threadIdx.x; t < CPU * NU; t += BW * WS) {
      aq[m * CPU * NU + t] = aq_tmp[t];
      if (res) aq[(M + m) * CPU * NU + t] = aq_tmp[CPU * NU + t];
    }
    for (int t = threadIdx.x; t < (K / 16); t += BW * WS) {
      asc[m * (K / 16) + t] = asc_tmp[t];
      if (res) asc[(M + m) * (K / 16) + t] = asc_tmp[(K / 16) + t];
    }
    __syncthreads();
  }
  const int e = g.e, rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR;
  const int base = (rbk * BW + wave) * RPW * NIT;
  auto run_m = [&](auto m_tag) {
    constexpr int MC = decltype(m_tag)::value;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      int row = base + it * RPW + g_id;
      int rr = row < D ? row : D - 1;
      float acc[MC];
      row_dot<FMT, K, LPR, MC, 1, (MC == 1)>(W + ((size_t)e * D + rr) * rb, aq, asc,
                                             MC * CPU * NU, MC * (K / 16), res, 0, lir, acc);
#pragma unroll
      for (int m = 0; m < MC; ++m) {
        if (row < D && lir == 0)
          yp[(size_t)g.p_idx[m] * D + row] = (g.w[m] * sc) * acc[m];
      }
    }
  };
  switch (M) {
    case 1: run_m(CoalI<1>{}); break;
    case 2: run_m(CoalI<2>{}); break;
    case 3: run_m(CoalI<3>{}); break;
    default: run_m(CoalI<4>{}); break;
  }
}

// ---------------- Zero-LDS PreQuant Coalesced MoE v2 (0 B LDS, 0 Spill, 0-ULP Bit-Exact) ----------------
template <int FMT, int K>
__device__ __forceinline__ void coal_v2_step(const uint8_t* row_ptr, int u, int cnt, int res,
                                             const v4u* q0, const float* s0,
                                             const v4u* q1, const float* s1,
                                             const v4u* q2, const float* s2,
                                             const v4u* q3, const float* s3,
                                             float& acc0, float& acc1, float& acc2, float& acc3) {
  constexpr int BY = Fm<FMT>::BYTES;
  constexpr int NU = K / Fm<FMT>::UEL;
  constexpr int CPU = Fm<FMT>::UEL / 16;
  constexpr int PLQ = CPU * NU;
  constexpr int PLS = K / 16;
  const uint8_t* p = row_ptr + static_cast<size_t>(u) * BY;

  if constexpr (FMT == FMT_Q8) {
    const v4u w0 = *(const v4u_a2*)(p + 2);
    const v4u w1 = *(const v4u_a2*)(p + 18);
    const float d = __half2float(*(const __half*)p);
    auto eval_one = [&](const v4u* aq, const float* asc, float& acc) {
      const v4u a0 = aq[0 * NU + u], a1 = aq[1 * NU + u];
      int t0 = dot4(w0.x, a0.x, 0); t0 = dot4(w0.y, a0.y, t0); t0 = dot4(w0.z, a0.z, t0); t0 = dot4(w0.w, a0.w, t0);
      int t1 = dot4(w1.x, a1.x, 0); t1 = dot4(w1.y, a1.y, t1); t1 = dot4(w1.z, a1.z, t1); t1 = dot4(w1.w, a1.w, t1);
      acc += d * (asc[2 * u + 0] * (float)t0 + asc[2 * u + 1] * (float)t1);
      if (res) {
        const v4u b0 = aq[PLQ + 0 * NU + u], b1 = aq[PLQ + 1 * NU + u];
        int r0 = dot4(w0.x, b0.x, 0); r0 = dot4(w0.y, b0.y, r0); r0 = dot4(w0.z, b0.z, r0); r0 = dot4(w0.w, b0.w, r0);
        int r1 = dot4(w1.x, b1.x, 0); r1 = dot4(w1.y, b1.y, r1); r1 = dot4(w1.z, b1.z, r1); r1 = dot4(w1.w, b1.w, r1);
        acc += d * (asc[PLS + 2 * u + 0] * (float)r0 + asc[PLS + 2 * u + 1] * (float)r1);
      }
    };
    eval_one(q0, s0, acc0);
    if (cnt >= 2) eval_one(q1, s1, acc1);
    if (cnt >= 3) eval_one(q2, s2, acc2);
    if (cnt >= 4) eval_one(q3, s3, acc3);
  } else {
    const uint32_t sw = *(const uint32_t*)p;
    const v4u wq0 = *(const v4u_a4*)(p + 4);
    const v4u wq1 = *(const v4u_a4*)(p + 20);
    const uint32_t w[8] = {wq0.x, wq0.y, wq0.z, wq0.w, wq1.x, wq1.y, wq1.z, wq1.w};
    uint32_t l0_arr[4], l1_arr[4], h0_arr[4], h1_arr[4];
    float ds_arr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t wu0 = w[2 * s], wu1 = w[2 * s + 1];
      l0_arr[s] = dec4(wu0 & 0x0F0F0F0Fu);
      l1_arr[s] = dec4(wu1 & 0x0F0F0F0Fu);
      h0_arr[s] = dec4((wu0 >> 4) & 0x0F0F0F0Fu);
      h1_arr[s] = dec4((wu1 >> 4) & 0x0F0F0F0Fu);
      ds_arr[s] = ue4m3((sw >> (8 * s)) & 0xFFu);
    }
    auto eval_nv = [&](const v4u* aq, const float* asc, float& acc) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const v4u a = aq[s * NU + u];
        int t = dot4(l0_arr[s], a.x, 0);
        t = dot4(l1_arr[s], a.y, t);
        t = dot4(h0_arr[s], a.z, t);
        t = dot4(h1_arr[s], a.w, t);
        acc += ds_arr[s] * asc[u * 4 + s] * (float)t;
      }
      if (res) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const v4u b = aq[PLQ + s * NU + u];
          int t = dot4(l0_arr[s], b.x, 0);
          t = dot4(l1_arr[s], b.y, t);
          t = dot4(h0_arr[s], b.z, t);
          t = dot4(h1_arr[s], b.w, t);
          acc += ds_arr[s] * asc[PLS + u * 4 + s] * (float)t;
        }
      }
    };
    eval_nv(q0, s0, acc0);
    if (cnt >= 2) eval_nv(q1, s1, acc1);
    if (cnt >= 3) eval_nv(q2, s2, acc2);
    if (cnt >= 4) eval_nv(q3, s3, acc3);
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_gu_coal_v2(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                     const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                     const CoalGroup* __restrict__ coal, float* __restrict__ a,
                     int FF, float beta, float lb, int res) {
  const CoalGroup g = coal[blockIdx.x];
  const int cnt = g.cnt;
  if (cnt <= 0) return;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPP = WS / LPR / 2;
  constexpr size_t Q_STRIDE = 2 * CPU * NU;
  constexpr size_t S_STRIDE = 2 * (K / 16);

  const int p0 = g.p_idx[0];
  const int p1 = (cnt >= 2) ? g.p_idx[1] : p0;
  const int p2 = (cnt >= 3) ? g.p_idx[2] : p0;
  const int p3 = (cnt >= 4) ? g.p_idx[3] : p0;

  const v4u* q0 = in_aq + (size_t)(p0 >> 3) * Q_STRIDE;
  const v4u* q1 = in_aq + (size_t)(p1 >> 3) * Q_STRIDE;
  const v4u* q2 = in_aq + (size_t)(p2 >> 3) * Q_STRIDE;
  const v4u* q3 = in_aq + (size_t)(p3 >> 3) * Q_STRIDE;
  const float* s0 = in_asc + (size_t)(p0 >> 3) * S_STRIDE;
  const float* s1 = in_asc + (size_t)(p1 >> 3) * S_STRIDE;
  const float* s2 = in_asc + (size_t)(p2 >> 3) * S_STRIDE;
  const float* s3 = in_asc + (size_t)(p3 >> 3) * S_STRIDE;

  const int e = g.e, rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR,
            isup = g_id & 1, pg = g_id >> 1;
  const int base = (rbk * BW + wave) * RPP * NIT;

#pragma unroll
  for (int it = 0; it < NIT; ++it) {
    const int j = base + it * RPP + pg;
    const int jj = j < FF ? j : FF - 1;
    const uint8_t* row_ptr = We + rb * (isup ? FF + jj : jj);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int u0 = 0; u0 < NU; u0 += LPR) {
      const int u = u0 + lir;
      if ((NU % LPR == 0) || u < NU) {
        coal_v2_step<FMT, K>(row_ptr, u, cnt, res, q0, s0, q1, s1, q2, s2, q3, s3,
                             acc0, acc1, acc2, acc3);
      }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
      acc0 += __shfl_xor(acc0, off, WS);
      if (cnt >= 2) acc1 += __shfl_xor(acc1, off, WS);
      if (cnt >= 3) acc2 += __shfl_xor(acc2, off, WS);
      if (cnt >= 4) acc3 += __shfl_xor(acc3, off, WS);
    }
    const float ot0 = __shfl_xor(acc0, LPR, WS);
    if (!isup && lir == 0 && j < FF) a[(size_t)p0 * FF + j] = situ(acc0 * sc, ot0 * sc, beta, lb);
    if (cnt >= 2) {
      const float ot1 = __shfl_xor(acc1, LPR, WS);
      if (!isup && lir == 0 && j < FF) a[(size_t)p1 * FF + j] = situ(acc1 * sc, ot1 * sc, beta, lb);
    }
    if (cnt >= 3) {
      const float ot2 = __shfl_xor(acc2, LPR, WS);
      if (!isup && lir == 0 && j < FF) a[(size_t)p2 * FF + j] = situ(acc2 * sc, ot2 * sc, beta, lb);
    }
    if (cnt >= 4) {
      const float ot3 = __shfl_xor(acc3, LPR, WS);
      if (!isup && lir == 0 && j < FF) a[(size_t)p3 * FF + j] = situ(acc3 * sc, ot3 * sc, beta, lb);
    }
  }
}

template <int FMT, int K, int LPR, int NIT, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_moe_down_e_coal_v2(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                         const v4u* __restrict__ in_aq, const float* __restrict__ in_asc,
                         const CoalGroup* __restrict__ coal, float* __restrict__ yp, int D, int res) {
  const CoalGroup g = coal[blockIdx.x];
  const int cnt = g.cnt;
  if (cnt <= 0) return;
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  constexpr size_t Q_STRIDE = 2 * CPU * NU;
  constexpr size_t S_STRIDE = 2 * (K / 16);

  const int p0 = g.p_idx[0];
  const int p1 = (cnt >= 2) ? g.p_idx[1] : p0;
  const int p2 = (cnt >= 3) ? g.p_idx[2] : p0;
  const int p3 = (cnt >= 4) ? g.p_idx[3] : p0;

  const v4u* q0 = in_aq + (size_t)p0 * Q_STRIDE;
  const v4u* q1 = in_aq + (size_t)p1 * Q_STRIDE;
  const v4u* q2 = in_aq + (size_t)p2 * Q_STRIDE;
  const v4u* q3 = in_aq + (size_t)p3 * Q_STRIDE;
  const float* s0 = in_asc + (size_t)p0 * S_STRIDE;
  const float* s1 = in_asc + (size_t)p1 * S_STRIDE;
  const float* s2 = in_asc + (size_t)p2 * S_STRIDE;
  const float* s3 = in_asc + (size_t)p3 * S_STRIDE;

  const int e = g.e, rbk = blockIdx.y;
  const float sc = escale ? escale[e] : 1.f;
  const float ew0 = g.w[0] * sc;
  const float ew1 = (cnt >= 2) ? (g.w[1] * sc) : 0.f;
  const float ew2 = (cnt >= 3) ? (g.w[2] * sc) : 0.f;
  const float ew3 = (cnt >= 4) ? (g.w[3] * sc) : 0.f;

  const size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g_id = lane / LPR, lir = lane % LPR;
  const int base = (rbk * BW + wave) * RPW * NIT;

#pragma unroll
  for (int it = 0; it < NIT; ++it) {
    const int row = base + it * RPW + g_id;
    const int rr = row < D ? row : D - 1;
    const uint8_t* row_ptr = W + ((size_t)e * D + rr) * rb;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int u0 = 0; u0 < NU; u0 += LPR) {
      const int u = u0 + lir;
      if ((NU % LPR == 0) || u < NU) {
        coal_v2_step<FMT, K>(row_ptr, u, cnt, res, q0, s0, q1, s1, q2, s2, q3, s3,
                             acc0, acc1, acc2, acc3);
      }
    }
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
      acc0 += __shfl_xor(acc0, off, WS);
      if (cnt >= 2) acc1 += __shfl_xor(acc1, off, WS);
      if (cnt >= 3) acc2 += __shfl_xor(acc2, off, WS);
      if (cnt >= 4) acc3 += __shfl_xor(acc3, off, WS);
    }
    if (row < D && lir == 0) {
      yp[(size_t)p0 * D + row] = ew0 * acc0;
      if (cnt >= 2) yp[(size_t)p1 * D + row] = ew1 * acc1;
      if (cnt >= 3) yp[(size_t)p2 * D + row] = ew2 * acc2;
      if (cnt >= 4) yp[(size_t)p3 * D + row] = ew3 * acc3;
    }
  }
}

// ---------------- Three-stage IEEE-754 Exact Compact Top-256 & ExpSum Sampler ----------------
__device__ __forceinline__ bool better_cand(float av, int ai, float bv, int bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__global__ void __launch_bounds__(256)
    k_compact_part_top4(const float* __restrict__ logits, int n_rows, int V,
                        float* __restrict__ part_top_v, int* __restrict__ part_top_i,
                        float* __restrict__ part_unseen) {
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ int picked[4];
  const int part = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= n_rows) return;
  const float* rp = logits + (size_t)row * V;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int stride = gridDim.x * blockDim.x;
  const int start = part * blockDim.x + tid;

  for (int r = 0; r < 4; ++r) {
    float bv = -INFINITY;
    int bi = V;
    for (int idx = start; idx < V; idx += stride) {
      if ((r >= 1 && idx == picked[0]) || (r >= 2 && idx == picked[1]) ||
          (r >= 3 && idx == picked[2])) {
        continue;
      }
      const float v = rp[idx];
      if (isfinite(v) && better_cand(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int oi = __shfl_xor(bi, off, 32);
      if (better_cand(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      sv[wave] = bv;
      si[wave] = bi;
    }
    __syncthreads();
    if (wave == 0) {
      float wv = (lane < 8) ? sv[lane] : -INFINITY;
      int wi = (lane < 8) ? si[lane] : V;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor(wv, off, 32);
        const int oi = __shfl_xor(wi, off, 32);
        if (better_cand(ov, oi, wv, wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        const int out_off = (row * CompactSampleScratch::kParts + part) * 4 + r;
        part_top_v[out_off] = wv;
        part_top_i[out_off] = wi;
        picked[r] = wi;
      }
    }
    __syncthreads();
  }

  // Round 5: strict upper bound of all remaining elements in this partition
  float uv = -INFINITY;
  for (int idx = start; idx < V; idx += stride) {
    if (idx == picked[0] || idx == picked[1] || idx == picked[2] || idx == picked[3]) continue;
    const float v = rp[idx];
    if (isfinite(v) && v > uv) uv = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) uv = fmaxf(uv, __shfl_xor(uv, off, 32));
  if (lane == 0) sv[wave] = uv;
  __syncthreads();
  if (wave == 0) {
    float wv = (lane < 8) ? sv[lane] : -INFINITY;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) wv = fmaxf(wv, __shfl_xor(wv, off, 32));
    if (lane == 0) part_unseen[row * CompactSampleScratch::kParts + part] = wv;
  }
}

__global__ void __launch_bounds__(256)
    k_compact_merge_top256(const float* __restrict__ part_top_v, const int* __restrict__ part_top_i,
                           const float* __restrict__ part_unseen, int n_rows, int V,
                           CompactSampleSummary* __restrict__ out_rows) {
  __shared__ float sh_v[512];
  __shared__ int sh_i[512];
  __shared__ float sh_u[8];
  const int row = blockIdx.y;
  if (row >= n_rows) return;
  const int tid = threadIdx.x;
  const int base = row * CompactSampleScratch::kParts * 4;
  sh_v[tid] = part_top_v[base + tid];
  sh_i[tid] = part_top_i[base + tid];
  sh_v[tid + 256] = part_top_v[base + tid + 256];
  sh_i[tid + 256] = part_top_i[base + tid + 256];
  __syncthreads();

  // In-place 512-element Bitonic Sort in LDS (256 threads, zero stack arrays!)
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ix = (tid / j) * (2 * j) + (tid & (j - 1));
      const int iy = ix ^ j;
      const bool desc = ((ix & k) == 0);
      const float av = sh_v[ix], bv = sh_v[iy];
      const int ai = sh_i[ix], bi = sh_i[iy];
      const bool a_before_b = better_cand(av, ai, bv, bi);
      if (desc != a_before_b) {
        sh_v[ix] = bv; sh_i[ix] = bi;
        sh_v[iy] = av; sh_i[iy] = ai;
      }
      __syncthreads();
    }
  }

  // Reduce max of 128 part_unseen values
  float u_loc = (tid < CompactSampleScratch::kParts)
                    ? part_unseen[row * CompactSampleScratch::kParts + tid]
                    : -INFINITY;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) u_loc = fmaxf(u_loc, __shfl_xor(u_loc, off, 32));
  const int wave = tid >> 5, lane = tid & 31;
  if (lane == 0) sh_u[wave] = u_loc;
  __syncthreads();
  if (tid == 0) {
    float u_max = sh_v[256];
    for (int w = 0; w < 4; ++w) u_max = fmaxf(u_max, sh_u[w]);
    out_rows[row].max_logit = sh_v[0];
    out_rows[row].unseen_max = u_max;
    out_rows[row].total_exp_sum = 0.0;
  }
  out_rows[row].cand_val[tid] = sh_v[tid];
  out_rows[row].cand_id[tid] = (sh_i[tid] < V) ? sh_i[tid] : -1;
}

__global__ void __launch_bounds__(256)
    k_compact_exact_expsum(const float* __restrict__ logits, int n_rows, int V,
                           const double* __restrict__ d_temps,
                           const CompactSampleSummary* __restrict__ summaries,
                           double* __restrict__ part_dsum) {
  __shared__ double sd[256];
  const int part = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= n_rows) return;
  const double temp = d_temps[row];
  const int tid = threadIdx.x;
  if (!(temp > 0.0)) {
    if (tid == 0) part_dsum[row * CompactSampleScratch::kParts + part] = 0.0;
    return;
  }
  const double max_l = static_cast<double>(summaries[row].max_logit);
  if (!isfinite(max_l)) {
    if (tid == 0) part_dsum[row * CompactSampleScratch::kParts + part] = 0.0;
    return;
  }
  const float* rp = logits + (size_t)row * V;
  const int stride = gridDim.x * blockDim.x;
  double acc = 0.0;
  for (int idx = part * blockDim.x + tid; idx < V; idx += stride) {
    const float v = rp[idx];
    if (isfinite(v)) acc += exp((static_cast<double>(v) - max_l) / temp);
  }
  sd[tid] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sd[tid] += sd[tid + s];
    __syncthreads();
  }
  if (tid == 0) part_dsum[row * CompactSampleScratch::kParts + part] = sd[0];
}

__global__ void __launch_bounds__(128)
    k_compact_finish_expsum(const double* __restrict__ part_dsum, int n_rows,
                            CompactSampleSummary* __restrict__ out_rows) {
  __shared__ double sd[128];
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  const int tid = threadIdx.x;
  sd[tid] = part_dsum[row * CompactSampleScratch::kParts + tid];
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (tid < s) sd[tid] += sd[tid + s];
    __syncthreads();
  }
  if (tid == 0) out_rows[row].total_exp_sum = sd[0];
}

// ---------------- Two-stage GPU greedy argmax (tie-break matches sampling::IsBetterCandidate) ----------------
__global__ void __launch_bounds__(256)
    k_argmax_part(const float* __restrict__ logits, int n_rows, int V, float* __restrict__ part_v,
                  int* __restrict__ part_i) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int part = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= n_rows) return;
  const float* rp = logits + (size_t)row * V;
  float bv = -INFINITY;
  int bi = V;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = part * blockDim.x + threadIdx.x; idx < V; idx += stride) {
    const float v = rp[idx];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(bv, off, 32);
    const int oi = __shfl_xor(bi, off, 32);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sv[wave] = bv;
    si[wave] = bi;
  }
  __syncthreads();
  if (wave == 0) {
    float wv = (lane < 8) ? sv[lane] : -INFINITY;
    int wi = (lane < 8) ? si[lane] : V;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor(wv, off, 32);
      const int oi = __shfl_xor(wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      part_v[row * 32 + part] = wv;
      part_i[row * 32 + part] = wi;
    }
  }
}

__global__ void __launch_bounds__(32)
    k_argmax_reduce(const float* __restrict__ part_v, const int* __restrict__ part_i, int* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  float bv = part_v[row * 32 + lane];
  int bi = part_i[row * 32 + lane];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(bv, off, 32);
    const int oi = __shfl_xor(bi, off, 32);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) out_ids[row] = bi;
}

// ---------------- small ops ----------------
__device__ __forceinline__ float block_sum(float v, float* red /*[32]*/) {
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
  v = wsum(v);
  __syncthreads();
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i) t += red[i];
  return t;
}


// post-conv + residual: out = (x + w . history) * scale; block: blk = cur, cur = out; else cur += out.
__device__ __forceinline__ void conv_resid_elem(const ConvResidArgs& a, int c, int tok = 0) {
  const size_t to = (size_t)tok * 2304;
  float* st = a.slot[tok * 48].conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
  float xc;
  if (a.nsum == 8) {
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = a.x[((size_t)tok * 8 + e) * 2304 + c];
    xc = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) xc += v[e];
  } else if (a.nsum > 1) {
    xc = 0.f;
    for (int e = 0; e < a.nsum; ++e) xc += a.x[((size_t)tok * a.nsum + e) * 2304 + c];
  } else {
    xc = a.x[to + c];
  }
  const float xin[4] = {st[0], st[1], st[2], xc};
  float y = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) y += a.w[(size_t)c * 4 + i] * xin[i];
  st[0] = xin[1]; st[1] = xin[2]; st[2] = xin[3];
  const float o = (xin[3] + y) * a.scale;
  const float cv = a.cur[to + c];
  if (a.blk) {
    a.blk[to + c] = cv;
    a.cur[to + c] = o;
  } else {
    a.cur[to + c] = cv + o;
  }
}
// The same for a whole 512-thread block (k_mix prologue): every load of the 5 elements per thread is issued before
// the first one is consumed, instead of one dependent chain per element.
__device__ __forceinline__ void conv_resid_block(const ConvResidArgs& a, int tok) {
  constexpr int R = 5;  // ceil(2304 / 512)
  const size_t to = (size_t)tok * 2304;
  const SlotEntry* sl = a.slot + tok * 48;
  float xin[R][4], wv[R][4], cv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 512;
    if (c < 2304) {
      const float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
      xin[r][0] = st[0]; xin[r][1] = st[1]; xin[r][2] = st[2];
      float xc;
      if (a.nsum == 8) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = a.x[((size_t)tok * 8 + e) * 2304 + c];
        xc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) xc += v[e];
      } else {
        xc = a.x[to + c];
      }
      xin[r][3] = xc;
#pragma unroll
      for (int i = 0; i < 4; ++i) wv[r][i] = a.w[(size_t)c * 4 + i];
      cv[r] = a.cur[to + c];
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 512;
    if (c < 2304) {
      float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
      float y = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) y += wv[r][i] * xin[r][i];
      st[0] = xin[r][1]; st[1] = xin[r][2]; st[2] = xin[r][3];
      const float o = (xin[r][3] + y) * a.scale;
      if (a.blk) {
        a.blk[to + c] = cv[r];
        a.cur[to + c] = o;
      } else {
        a.cur[to + c] = cv[r] + o;
      }
    }
  }
}
__global__ void __launch_bounds__(256) k_conv_resid(ConvResidArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c < 2304) conv_resid_elem(a, c, blockIdx.z);
}

// Attention-residual mix, one block (16 waves) per query row. Optional prologue: the previous
// op's post-conv + residual (single-row jobs); optional epilogue: RMS norm with weights.
__global__ void __launch_bounds__(512) k_mix(MixJob j, float eps) {
  __shared__ float sc[8], coef[8], red[16];
  const int q = blockIdx.x, tok = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t toff = (size_t)tok * 2304;
  if (j.has_cr) {
    conv_resid_block(j.cr, tok);
    __syncthreads();
  }
  const float* qv = j.query + (size_t)q * 2304;
  if (wave < j.n) {
    const float4* xp = (const float4*)(j.st[wave] + toff);
    const float4* qp = (const float4*)qv;
    float ss = 0.f, d = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      const float4 x = xp[lane + 32 * i], y = qp[lane + 32 * i];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
      d += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    ss = wsum(ss);
    d = wsum(d);
    if (lane == 0) {
      const float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
      sc[wave] = d * inv * 0.020833333f;  // 1/sqrt(2304) = 1/48
      coef[wave] = inv;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int i = 0; i < j.n; ++i) m = fmaxf(m, sc[i]);
    float z = 0.f;
    for (int i = 0; i < j.n; ++i) {
      sc[i] = expf(sc[i] - m);
      z += sc[i];
    }
    for (int i = 0; i < j.n; ++i) sc[i] = sc[i] / z * coef[i];
  }
  __syncthreads();
  float4 a[2];
  float ssq = 0.f;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = threadIdx.x + r * 512;
    a[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < 576) {
      for (int k = 0; k < j.n; ++k) {
        const float4 x = ((const float4*)(j.st[k] + toff))[i];
        a[r].x += sc[k] * x.x; a[r].y += sc[k] * x.y; a[r].z += sc[k] * x.z; a[r].w += sc[k] * x.w;
      }
      ssq += a[r].x * a[r].x + a[r].y * a[r].y + a[r].z * a[r].z + a[r].w * a[r].w;
    }
  }
  float scale = 1.0f;
  const float* nw = j.nw[q];
  if (nw) {
    ssq = wsum(ssq);
    if (lane == 0) red[wave] = ssq;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 16; ++k) t += red[k];
    scale = rsqrtf(t * (1.0f / 2304.0f) + eps);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = threadIdx.x + r * 512;
    if (i < 576) {
      float4 o = a[r];
      if (nw) {
        const float4 w = ((const float4*)nw)[i];
        o.x *= scale * w.x; o.y *= scale * w.y; o.z *= scale * w.z; o.w *= scale * w.w;
      }
      float* ob = j.outq[q] ? j.outq[q] + toff
                            : j.out + (j.ostride ? (size_t)tok * j.ostride : (size_t)tok * j.nq * 2304) + (size_t)q * 2304;
      ((float4*)ob)[i] = o;
      if (j.outq[q] && j.outq16[q]) {
        _Float16 h4[4] = {(_Float16)o.x, (_Float16)o.y, (_Float16)o.z, (_Float16)o.w};
        ((uint2*)(static_cast<_Float16*>(j.outq16[q]) + toff))[i] = *(const uint2*)h4;
      }
    }
  }
}

// Multi-query prefill Attention-residual mix (templated NQ in {2, 3} -> priv=0, zero register spill)
template <int NQ>
__global__ void __launch_bounds__(512) k_mix_prefill_nq(MixJob j, float eps) {
  __shared__ float sc[NQ][8], coef[8], red[NQ][16];
  const int tok = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t toff = (size_t)tok * 2304;
  if (wave < j.n) {
    const float4* xp = (const float4*)(j.st[wave] + toff);
    const float4* qp0 = (const float4*)(j.query);
    const float4* qp1 = (const float4*)(j.query + 2304);
    const float4* qp2 = (NQ > 2) ? (const float4*)(j.query + 2 * 2304) : qp0;
    float ss = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      const float4 x = xp[lane + 32 * i];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
      const float4 y0 = qp0[lane + 32 * i];
      d0 += x.x * y0.x + x.y * y0.y + x.z * y0.z + x.w * y0.w;
      const float4 y1 = qp1[lane + 32 * i];
      d1 += x.x * y1.x + x.y * y1.y + x.z * y1.z + x.w * y1.w;
      if constexpr (NQ > 2) {
        const float4 y2 = qp2[lane + 32 * i];
        d2 += x.x * y2.x + x.y * y2.y + x.z * y2.z + x.w * y2.w;
      }
    }
    ss = wsum(ss);
    d0 = wsum(d0);
    d1 = wsum(d1);
    if constexpr (NQ > 2) d2 = wsum(d2);
    if (lane == 0) {
      const float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
      sc[0][wave] = d0 * inv * 0.020833333f;
      sc[1][wave] = d1 * inv * 0.020833333f;
      if constexpr (NQ > 2) sc[2][wave] = d2 * inv * 0.020833333f;
      coef[wave] = inv;
    }
  }
  __syncthreads();
  if (threadIdx.x < static_cast<unsigned>(NQ)) {
    const int q = threadIdx.x;
    float m = -INFINITY;
    for (int i = 0; i < j.n; ++i) m = fmaxf(m, sc[q][i]);
    float z = 0.f;
    for (int i = 0; i < j.n; ++i) {
      sc[q][i] = expf(sc[q][i] - m);
      z += sc[q][i];
    }
    for (int i = 0; i < j.n; ++i) sc[q][i] = sc[q][i] / z * coef[i];
  }
  __syncthreads();
  float4 a0_0 = {0,0,0,0}, a0_1 = {0,0,0,0}, a1_0 = {0,0,0,0}, a1_1 = {0,0,0,0}, a2_0 = {0,0,0,0}, a2_1 = {0,0,0,0};
  float ssq0 = 0.f, ssq1 = 0.f, ssq2 = 0.f;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = threadIdx.x + r * 512;
    if (i < 576) {
      float4 v0 = {0,0,0,0}, v1 = {0,0,0,0}, v2 = {0,0,0,0};
      for (int k = 0; k < j.n; ++k) {
        const float4 x = ((const float4*)(j.st[k] + toff))[i];
        const float w0 = sc[0][k], w1 = sc[1][k];
        v0.x += w0 * x.x; v0.y += w0 * x.y; v0.z += w0 * x.z; v0.w += w0 * x.w;
        v1.x += w1 * x.x; v1.y += w1 * x.y; v1.z += w1 * x.z; v1.w += w1 * x.w;
        if constexpr (NQ > 2) {
          const float w2 = sc[2][k];
          v2.x += w2 * x.x; v2.y += w2 * x.y; v2.z += w2 * x.z; v2.w += w2 * x.w;
        }
      }
      if (r == 0) { a0_0 = v0; a1_0 = v1; a2_0 = v2; }
      else        { a0_1 = v0; a1_1 = v1; a2_1 = v2; }
      ssq0 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
      ssq1 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
      if constexpr (NQ > 2) ssq2 += v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w;
    }
  }
  bool need_sync = false;
  if (j.nw[0]) { const float s = wsum(ssq0); if (lane == 0) red[0][wave] = s; need_sync = true; }
  if (j.nw[1]) { const float s = wsum(ssq1); if (lane == 0) red[1][wave] = s; need_sync = true; }
  if constexpr (NQ > 2) { if (j.nw[2]) { const float s = wsum(ssq2); if (lane == 0) red[2][wave] = s; need_sync = true; } }
  if (need_sync) __syncthreads();
  auto emit_q = [&](int q, float4 ar0, float4 ar1) __attribute__((always_inline)) {
    const float* nw = j.nw[q];
    float scale = 1.0f;
    if (nw) {
      float t = 0.f;
      for (int k = 0; k < 16; ++k) t += red[q][k];
      scale = rsqrtf(t * (1.0f / 2304.0f) + eps);
    }
    float* ob = j.outq[q] ? j.outq[q] + toff
                          : j.out + (j.ostride ? (size_t)tok * j.ostride : (size_t)tok * NQ * 2304) + (size_t)q * 2304;
    for (int r = 0; r < 2; ++r) {
      const int i = threadIdx.x + r * 512;
      if (i < 576) {
        float4 o = (r == 0) ? ar0 : ar1;
        if (nw) {
          const float4 w = ((const float4*)nw)[i];
          o.x *= scale * w.x; o.y *= scale * w.y; o.z *= scale * w.z; o.w *= scale * w.w;
        }
        ((float4*)ob)[i] = o;
        if (j.outq[q] && j.outq16[q]) {
          _Float16 h4[4] = {(_Float16)o.x, (_Float16)o.y, (_Float16)o.z, (_Float16)o.w};
          ((uint2*)(static_cast<_Float16*>(j.outq16[q]) + toff))[i] = *(const uint2*)h4;
        }
      }
    }
  };
  emit_q(0, a0_0, a0_1);
  emit_q(1, a1_0, a1_1);
  if constexpr (NQ > 2) emit_q(2, a2_0, a2_1);
}

struct NormP {
  NormJobs j;
};
__global__ void __launch_bounds__(256) k_rms(NormJobs j, float eps) {
  __shared__ float red[32];
  const int r = blockIdx.x, tk = blockIdx.y;
  const float* x = j.x[r] + (size_t)tk * j.xs[r];
  const float* w = j.w[r];
  float* o = j.out[r] + (size_t)tk * j.os[r];
  float ss = 0.f;
  for (int i = threadIdx.x; i < 2304; i += blockDim.x) ss += x[i] * x[i];
  const float tot = block_sum(ss, red);
  const float inv = rsqrtf(tot * (1.0f / 2304.0f) + eps);
  for (int i = threadIdx.x; i < 2304; i += blockDim.x) o[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// Loop controller gate: g64[row] = down[row] . [x/rms(x); msg/rms(msg)]. One block per (row, stream).
__device__ __forceinline__ float4 ld4w(const void* base, size_t i4, bool h) {  // 4 weights starting at element 4*i4
  if (!h) return ((const float4*)base)[i4];
  const uint2 u = ((const uint2*)base)[i4];
  return make_float4(__half2float(__ushort_as_half((unsigned short)(u.x & 0xFFFFu))),
                     __half2float(__ushort_as_half((unsigned short)(u.x >> 16))),
                     __half2float(__ushort_as_half((unsigned short)(u.y & 0xFFFFu))),
                     __half2float(__ushort_as_half((unsigned short)(u.y >> 16))));
}
template <bool H>
__global__ void __launch_bounds__(256) k_ctl_gate(CtlJobs j, float eps) {
  __shared__ float red[4][8];
  const int row = blockIdx.x, s = blockIdx.y, tk = blockIdx.z;
  const float4* x = (const float4*)(j.x[s] + (size_t)tk * j.xs[s]);
  const float4* m = (const float4*)(j.msg[s] + (size_t)tk * j.ms[s]);
  const size_t drow = (size_t)row * 1152;  // 4608 / 4 groups of four weights per row
  float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
  for (int i = threadIdx.x; i < 576; i += blockDim.x) {
    const float4 xv = x[i], mv = m[i], d0 = ld4w(j.down[s], drow + i, H), d1 = ld4w(j.down[s], drow + 576 + i, H);
    sx += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    sm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
    dx += d0.x * xv.x + d0.y * xv.y + d0.z * xv.z + d0.w * xv.w;
    dm += d1.x * mv.x + d1.y * mv.y + d1.z * mv.z + d1.w * mv.w;
  }
  sx = wsum(sx); sm = wsum(sm); dx = wsum(dx); dm = wsum(dm);
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) {
    red[0][wid] = sx; red[1][wid] = sm; red[2][wid] = dx; red[3][wid] = dm;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < 8; ++w)
      for (int k = 0; k < 4; ++k) t[k] += red[k][w];
    j.g64[s][(size_t)tk * j.gs[s] + row] = t[2] * rsqrtf(t[0] * (1.0f / 2304.0f) + eps) + t[3] * rsqrtf(t[1] * (1.0f / 2304.0f) + eps);
  }
}
template <bool H>
__global__ void __launch_bounds__(256) k_ctl_apply(CtlJobs j) {
  const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, tk = blockIdx.z;
  if (i >= 2304) return;
  const float4* g = (const float4*)(j.g64[s] + (size_t)tk * j.gs[s]);
  float ga = 0.f, fo = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float4 gv = g[k], a = ld4w(j.gain[s], (size_t)i * 16 + k, H), b = ld4w(j.forget[s], (size_t)i * 16 + k, H);
    ga += a.x * gv.x + a.y * gv.y + a.z * gv.z + a.w * gv.w;
    fo += b.x * gv.x + b.y * gv.y + b.z * gv.z + b.w * gv.w;
  }
  const float cv = j.x[s][(size_t)tk * j.xs[s] + i];
  j.out[s][(size_t)tk * j.os[s] + i] = cv - tanhf(fo) * cv + tanhf(ga) * j.msg[s][(size_t)tk * j.ms[s] + i];
}

// y[r] = W[r] . x for a few small matrices (K = 2304). One wave per row.
__device__ __forceinline__ float ld_w(const void* w, int type, size_t i) {
  if (type == 0) return ((const float*)w)[i];
  if (type == 1) return __half2float(((const __half*)w)[i]);
  return __uint_as_float((uint32_t)((const uint16_t*)w)[i] << 16);
}
__global__ void __launch_bounds__(256) k_tiny(TinyJobs j) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = blockIdx.x * 8 + wave;
  int m = 0;
  while (m < j.n && row >= j.rows[m]) {
    row -= j.rows[m];
    ++m;
  }
  if (m >= j.n) return;
  const void* W = j.w[m];
  const int ty = j.type[m];
  const float* x = j.x[m] + (size_t)blockIdx.y * j.xs[m];
  float s = 0.f;
  for (int i = lane; i < 2304; i += 32) s += ld_w(W, ty, (size_t)row * 2304 + i) * x[i];
  s = wsum(s);
  if (lane == 0) j.y[m][(size_t)blockIdx.y * j.ys[m] + row] = s;
}

// K/V conv (+ conv-state update), K clip / V rms, f16 KV write. One block per kv head.
__global__ void __launch_bounds__(128) k_kvprep(KvPrepArgs a) {
  __shared__ float red[32];
  const int kvh = blockIdx.x, d = threadIdx.x, c = kvh * 128 + d;
  const int tk = blockIdx.z;
  const int pos = a.pos[tk];
  const SlotEntry* slot = a.slot + tk * 48;
  const float* ak = a.k + (size_t)tk * a.ld;
  const float* av = a.v + (size_t)tk * a.ld;
  float* sk = slot->conv + (size_t)a.conv_off_k * 3 + (size_t)c * 3;
  float* sv = slot->conv + (size_t)a.conv_off_v * 3 + (size_t)c * 3;
  float kx[4] = {sk[0], sk[1], sk[2], ak[c]};
  float vx[4] = {sv[0], sv[1], sv[2], av[c]};
  float ky = 0.f, vy = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ky += a.wk[(size_t)c * 4 + i] * kx[i];
    vy += a.wv[(size_t)c * 4 + i] * vx[i];
  }
  if (a.dk) {
    const float* dk = a.dk + (size_t)tk * a.ldd;
    const float* dv = a.dv + (size_t)tk * a.ldd;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      ky += dk[kvh * 4 + lag] * kx[3 - lag];
      vy += dv[kvh * 4 + lag] * vx[3 - lag];
    }
  }
  sk[0] = kx[1]; sk[1] = kx[2]; sk[2] = kx[3];
  sv[0] = vx[1]; sv[1] = vx[2]; sv[2] = vx[3];
  const float kc = (kx[3] + ky) * a.scale, vc = (vx[3] + vy) * a.scale;
  const float kss = block_sum(kc * kc, red);
  const float vss = block_sum(vc * vc, red);
  const float kf = fminf(1.0f, a.qk_thr / (sqrtf(kss) + 1e-6f));
  const float vf = rsqrtf(vss * (1.0f / 128.0f) + a.eps);
  const int cell = pos % slot->cap;
  ((__half*)slot->k)[(size_t)cell * 1024 + c] = __float2half(kc * kf);
  ((__half*)slot->v)[(size_t)cell * 1024 + c] = __float2half(vc * vf);
}

// Sequential ShortConv4 over `nb` consecutive tokens of a single session, saving per-step snapshots.
__global__ void __launch_bounds__(256)
    k_conv_resid_seq(ConvResidArgs a, int nb, float* __restrict__ snap_base, int snap_slot_idx) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 2304) return;
  float* st_ptr = a.slot->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
  float h0 = st_ptr[0], h1 = st_ptr[1], h2 = st_ptr[2];
  float w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w[i] = a.w[(size_t)c * 4 + i];
  constexpr size_t kSlotStride = 6656ull * 3ull;
  for (int b = 0; b < nb; ++b) {
    const size_t to = (size_t)b * 2304;
    float xc;
    if (a.nsum == 8) {
      xc = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) xc += a.x[((size_t)b * 8 + e) * 2304 + c];
    } else {
      xc = a.x[to + c];
    }
    const float xin[4] = {h0, h1, h2, xc};
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) y += w[i] * xin[i];
    h0 = h1; h1 = h2; h2 = xc;
    float* sn = snap_base + ((size_t)b * 48 + snap_slot_idx) * kSlotStride + (size_t)a.conv_off * 3 +
                (size_t)c * 3;
    sn[0] = h0; sn[1] = h1; sn[2] = h2;
    const float o = (xc + y) * a.scale;
    const float cv = a.cur[to + c];
    if (a.blk) {
      a.blk[to + c] = cv;
      a.cur[to + c] = o;
    } else {
      a.cur[to + c] = cv + o;
    }
  }
  st_ptr[0] = h0; st_ptr[1] = h1; st_ptr[2] = h2;
}

__global__ void __launch_bounds__(128)
    k_kvprep_seq(KvPrepArgs a, int nb, float* __restrict__ snap_base, int snap_slot_idx) {
  __shared__ float red[32];
  const int kvh = blockIdx.x, d = threadIdx.x, c = kvh * 128 + d;
  const SlotEntry* slot = a.slot;
  const int pos0 = a.pos[0];
  float* sk = slot->conv + (size_t)a.conv_off_k * 3 + (size_t)c * 3;
  float* sv = slot->conv + (size_t)a.conv_off_v * 3 + (size_t)c * 3;
  float kh0 = sk[0], kh1 = sk[1], kh2 = sk[2];
  float vh0 = sv[0], vh1 = sv[1], vh2 = sv[2];
  float wk[4], wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    wk[i] = a.wk[(size_t)c * 4 + i];
    wv[i] = a.wv[(size_t)c * 4 + i];
  }
  constexpr size_t kSlotStride = 6656ull * 3ull;
  for (int b = 0; b < nb; ++b) {
    const float* ak = a.k + (size_t)b * a.ld;
    const float* av = a.v + (size_t)b * a.ld;
    const float kcur = ak[c];
    const float vcur = av[c];
    const float k4[4] = {kh0, kh1, kh2, kcur};
    const float v4[4] = {vh0, vh1, vh2, vcur};
    float ky = 0.f, vy = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ky += a.wk[(size_t)c * 4 + i] * k4[i];
      vy += a.wv[(size_t)c * 4 + i] * v4[i];
    }
    if (a.dk) {
      const float* dk = a.dk + (size_t)b * a.ldd;
      const float* dv = a.dv + (size_t)b * a.ldd;
#pragma unroll
      for (int lag = 0; lag < 4; ++lag) {
        ky += dk[kvh * 4 + lag] * k4[3 - lag];
        vy += dv[kvh * 4 + lag] * v4[3 - lag];
      }
    }
    kh0 = kh1; kh1 = kh2; kh2 = kcur;
    vh0 = vh1; vh1 = vh2; vh2 = vcur;
    const size_t snap_base_b = ((size_t)b * 48 + snap_slot_idx) * kSlotStride;
    float* snk = snap_base + snap_base_b + (size_t)a.conv_off_k * 3 + (size_t)c * 3;
    float* snv = snap_base + snap_base_b + (size_t)a.conv_off_v * 3 + (size_t)c * 3;
    snk[0] = kh0; snk[1] = kh1; snk[2] = kh2;
    snv[0] = vh0; snv[1] = vh1; snv[2] = vh2;
    const float kc = (kcur + ky) * a.scale, vc = (vcur + vy) * a.scale;
    const float kss = block_sum(kc * kc, red);
    const float vss = block_sum(vc * vc, red);
    const float kf = fminf(1.0f, a.qk_thr / (sqrtf(kss) + 1e-6f));
    const float vf = rsqrtf(vss * (1.0f / 128.0f) + a.eps);
    const int cell = (pos0 + b) % slot->cap;
    ((__half*)slot->k)[(size_t)cell * 1024 + c] = __float2half(kc * kf);
    ((__half*)slot->v)[(size_t)cell * 1024 + c] = __float2half(vc * vf);
  }
  sk[0] = kh0; sk[1] = kh1; sk[2] = kh2;
  sv[0] = vh0; sv[1] = vh1; sv[2] = vh2;
}


__global__ void __launch_bounds__(256)
    k_sum8_rows(const float* __restrict__ x, float* __restrict__ out, int nb) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (c >= 2304 || m >= nb) return;
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = x[((size_t)m * 8 + e) * 2304 + c];
  float xc = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) xc += v[e];
  out[(size_t)m * 2304 + c] = xc;
}

__global__ void __launch_bounds__(256)
    k_conv_resid_tree(ConvResidArgs a, const float* __restrict__ src, const TreeVerifyMeta* __restrict__ meta,
                      float* __restrict__ rec_base, int snap_slot_idx) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.z;
  if (c >= 2304) return;
  const SlotEntry* slot = a.slot + (size_t)m * 48;
  const float* st_ptr = slot->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
  const float h0 = st_ptr[0], h1 = st_ptr[1], h2 = st_ptr[2];
  const float xc = src[(size_t)m * 2304 + c];
  auto get_lag = [&](int idx) -> float {
    if (idx >= 0) return src[(size_t)idx * 2304 + c];
    if (idx == -1) return h2;
    if (idx == -2) return h1;
    return h0;
  };
  const float xin[4] = {
    get_lag(meta->anc3[m][2]),
    get_lag(meta->anc3[m][1]),
    get_lag(meta->anc3[m][0]),
    xc
  };
  float y = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) y += a.w[(size_t)c * 4 + i] * xin[i];
  constexpr size_t kSlotStride = 6656ull;
  rec_base[((size_t)m * 48 + snap_slot_idx) * kSlotStride + (size_t)a.conv_off + c] = xc;
  const float o = (xc + y) * a.scale;
  const size_t to = (size_t)m * 2304;
  const float cv = a.cur[to + c];
  if (a.blk) {
    a.blk[to + c] = cv;
    a.cur[to + c] = o;
  } else {
    a.cur[to + c] = cv + o;
  }
}

__global__ void __launch_bounds__(128)
    k_kvprep_tree(KvPrepArgs a, const TreeVerifyMeta* __restrict__ meta,
                  float* __restrict__ rec_base, int snap_slot_idx) {
  __shared__ float red[32];
  const int kvh = blockIdx.x, d = threadIdx.x, c = kvh * 128 + d;
  const int m = blockIdx.z;
  const SlotEntry* slot = a.slot + (size_t)m * 48;
  const float* sk = slot->conv + (size_t)a.conv_off_k * 3 + (size_t)c * 3;
  const float* sv = slot->conv + (size_t)a.conv_off_v * 3 + (size_t)c * 3;
  const float kh0 = sk[0], kh1 = sk[1], kh2 = sk[2];
  const float vh0 = sv[0], vh1 = sv[1], vh2 = sv[2];

  const float xc_k = a.k[(size_t)m * a.ld + c];
  const float xc_v = a.v[(size_t)m * a.ld + c];
  auto get_k = [&](int idx) -> float {
    if (idx >= 0) return a.k[(size_t)idx * a.ld + c];
    if (idx == -1) return kh2;
    if (idx == -2) return kh1;
    return kh0;
  };
  auto get_v = [&](int idx) -> float {
    if (idx >= 0) return a.v[(size_t)idx * a.ld + c];
    if (idx == -1) return vh2;
    if (idx == -2) return vh1;
    return vh0;
  };
  const int i0 = meta->anc3[m][2], i1 = meta->anc3[m][1], i2 = meta->anc3[m][0];
  const float kx[4] = {get_k(i0), get_k(i1), get_k(i2), xc_k};
  const float vx[4] = {get_v(i0), get_v(i1), get_v(i2), xc_v};

  float ky = 0.f, vy = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ky += a.wk[(size_t)c * 4 + i] * kx[i];
    vy += a.wv[(size_t)c * 4 + i] * vx[i];
  }
  if (a.dk) {
    const float* dk = a.dk + (size_t)m * a.ldd;
    const float* dv = a.dv + (size_t)m * a.ldd;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      ky += dk[kvh * 4 + lag] * kx[3 - lag];
      vy += dv[kvh * 4 + lag] * vx[3 - lag];
    }
  }
  constexpr size_t kSlotStride = 6656ull;
  float* rec_slot = rec_base + ((size_t)m * 48 + snap_slot_idx) * kSlotStride;
  rec_slot[(size_t)a.conv_off_k + c] = xc_k;
  rec_slot[(size_t)a.conv_off_v + c] = xc_v;

  const float kc = (kx[3] + ky) * a.scale, vc = (vx[3] + vy) * a.scale;
  const float kss = block_sum(kc * kc, red);
  const float vss = block_sum(vc * vc, red);
  const float kf = fminf(1.0f, a.qk_thr / (sqrtf(kss) + 1e-6f));
  const float vf = rsqrtf(vss * (1.0f / 128.0f) + a.eps);
  const int cell = (meta->root_pos[m] + meta->local_slot[m]) % slot->cap;
  ((__half*)slot->k)[(size_t)cell * 1024 + c] = __float2half(kc * kf);
  ((__half*)slot->v)[(size_t)cell * 1024 + c] = __float2half(vc * vf);
}

__global__ void __launch_bounds__(128)
    k_commit_tree_kv(const SlotEntry* __restrict__ slots48, WinCommitArgs w) {
  const int kvh = blockIdx.x, visit = blockIdx.y;
  const int d = threadIdx.x, c = kvh * 128 + d;
  const SlotEntry& sl = slots48[visit];
  __half* kc = (__half*)sl.k;
  __half* vc = (__half*)sl.v;
  const int cap = sl.cap;
  __half rk[12], rv[12];
  for (int i = 0; i < w.n_acc; ++i) {
    const int src_cell = (w.pos0 + (w.win_nodes[i] - w.slot_base)) % cap;
    rk[i] = kc[(size_t)src_cell * 1024 + c];
    rv[i] = vc[(size_t)src_cell * 1024 + c];
  }
  for (int i = 0; i < w.n_acc; ++i) {
    const int dst_cell = (w.pos0 + i) % cap;
    kc[(size_t)dst_cell * 1024 + c] = rk[i];
    vc[(size_t)dst_cell * 1024 + c] = rv[i];
  }
}

__global__ void __launch_bounds__(256)
    k_commit_tree_conv(const SlotEntry* __restrict__ slots48, const float* __restrict__ rec_base,
                       WinCommitArgs w) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int visit = blockIdx.y;
  if (c >= 6656) return;
  constexpr size_t kSlotStride = 6656ull;
  float* st = slots48[visit].conv + (size_t)c * 3;
  const float old_h[3] = {st[0], st[1], st[2]};
  float new_h[3];
  for (int j = 0; j < 3; ++j) {
    const int idx = w.n_acc - 3 + j;
    if (idx >= 0) {
      const int wn = w.win_nodes[idx];
      new_h[j] = rec_base[((size_t)wn * 48 + visit) * kSlotStride + c];
    } else {
      new_h[j] = old_h[3 + idx];
    }
  }
  st[0] = new_h[0];
  st[1] = new_h[1];
  st[2] = new_h[2];
}

struct TreeTapPtrs {
  float* dst[4];
  const float* src[4];
};
__global__ void __launch_bounds__(256)
    k_gather_tree_taps(TreeTapPtrs p, WinCommitArgs w) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  const int k = blockIdx.z;
  if (c >= 2304 || row >= w.n_acc) return;
  const int wn = w.win_nodes[row];
  p.dst[k][(size_t)row * 2304 + c] = p.src[k][(size_t)wn * 2304 + c];
}

__global__ void __launch_bounds__(256)
    k_restore_conv_snap(const SlotEntry* __restrict__ slots48, const float* __restrict__ snap_src) {
  const int v = blockIdx.y;
  const size_t nfloats = 6656ull * 3ull;
  const float* src = snap_src + (size_t)v * nfloats;
  float* dst = slots48[v].conv;
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < nfloats; i += (size_t)gridDim.x * 256)
    dst[i] = src[i];
}

// Plain-load sweep over byte ranges (MALL warm-up for the next GEMV). Result is discarded.
__global__ void __launch_bounds__(256) k_prefetch(PrefetchJob j, float* sink) {
  float acc = 0.f;
  for (int r = 0; r < j.n; ++r) {
    const float4* a = (const float4*)j.p[r];
    const size_t n = j.bytes[r] / 16;
#pragma unroll 8
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
      const float4 v = a[i];
      acc += v.x + v.w;
    }
  }
  if (acc == 1234.5f) sink[0] = acc;
}

// single-block counting sort of (token, slot) pairs by expert
__global__ void __launch_bounds__(1024) k_route_build(const int* ids, int P, int E, int* off, int* sorted) {
  __shared__ int cnt[256], cur[256];
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int run = 0;
    for (int e = 0; e < E; ++e) {
      off[e] = run;
      cur[e] = run;
      run += cnt[e];
    }
    off[E] = run;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) sorted[atomicAdd(&cur[ids[p]], 1)] = p;
}


// ---------------- prefill: tiled SIMT kernels for the skinny F32 matrices ----------------
// out[t][r] = sum_k W[r][k] * in[t][k] with the input read from up to two segments (x, msg), each
// RMS-normalised per token when `rms`. Block: 8 tokens x 64 rows, K in chunks of 128.
struct GateP {
  const float* x; int ldx;
  const float* msg; int ldm;
  const float* W; int ldw;
  int k1, k2, rms;
  float* out; int ldo;
  int rows;  // valid output rows of the tile range (<= 64 per tile; 0 = all)
};
struct GateJobs {
  GateP j[3];
};
__global__ void __launch_bounds__(256) k_gate_p(GateJobs jobs, int T, float eps) {
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Wt[64][129];
  __shared__ float xs[8][128];
  __shared__ float inv[2][8];
  const int tid = threadIdx.x, t0 = blockIdx.x * 8, r0 = blockIdx.y * 64;
  const int wave = tid / 32, lane = tid % 32;
  // per-token inverse RMS of each segment (wave = token)
  {
    const int t = min(t0 + wave, T - 1);
    float s1 = 1.f, s2 = 1.f;
    if (p.rms) {
      float a = 0.f, b = 0.f;
      for (int i = lane; i < p.k1; i += 32) { float v = p.x[(size_t)t * p.ldx + i]; a += v * v; }
      for (int i = lane; i < p.k2; i += 32) { float v = p.msg[(size_t)t * p.ldm + i]; b += v * v; }
      a = wsum(a);
      b = wsum(b);
      s1 = rsqrtf(a / p.k1 + eps);
      s2 = p.k2 ? rsqrtf(b / p.k2 + eps) : 1.f;
    }
    if (lane == 0) { inv[0][wave] = s1; inv[1][wave] = s2; }
  }
  __syncthreads();
  const int r = tid & 63, tg = tid >> 6;
  float a0 = 0.f, a1 = 0.f;
  const int ktot = p.k1 + p.k2;
  for (int kc = 0; kc < ktot; kc += 128) {
    __syncthreads();
    // weight tile 64 x 128
    for (int i = tid; i < 64 * 32; i += 256) {
      const int row = i >> 5, c4 = i & 31;
      const float4 v = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + c4 * 4);
      Wt[row][c4 * 4] = v.x; Wt[row][c4 * 4 + 1] = v.y; Wt[row][c4 * 4 + 2] = v.z; Wt[row][c4 * 4 + 3] = v.w;
    }
    // activation tile 8 x 128
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    for (int i = tid; i < 8 * 32; i += 256) {
      const int tk = i >> 5, c4 = i & 31;
      const int t = min(t0 + tk, T - 1);
      float4 v = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
      const float sc = inv[seg2 ? 1 : 0][tk];
      xs[tk][c4 * 4] = v.x * sc; xs[tk][c4 * 4 + 1] = v.y * sc; xs[tk][c4 * 4 + 2] = v.z * sc; xs[tk][c4 * 4 + 3] = v.w * sc;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < 128; ++k) {
      const float w = Wt[r][k];
      a0 += w * xs[2 * tg][k];
      a1 += w * xs[2 * tg + 1][k];
    }
  }
  const int ta = t0 + 2 * tg, tb = ta + 1;
  if (p.rows && r0 + r >= p.rows) return;
  if (ta < T) p.out[(size_t)ta * p.ldo + r0 + r] = a0;
  if (tb < T) p.out[(size_t)tb * p.ldo + r0 + r] = a1;
}

// out = x - tanh(forget) x + tanh(gain) msg with gain/forget = W g64 (K = 64). Block: 8 tokens x 64 channels.
__global__ void __launch_bounds__(256) k_ctl_apply_p(CtlPJobs jobs, int T) {
  const CtlPJob& p = jobs.j[blockIdx.z];
  __shared__ float wg[64][65], wf[64][65];
  __shared__ float gs[8][64];
  const int tid = threadIdx.x, t0 = blockIdx.x * 8, c0 = blockIdx.y * 64;
  for (int i = tid; i < 64 * 16; i += 256) {
    const int row = i >> 4, c4 = i & 15;
    const float4 a = *(const float4*)(p.gain + (size_t)(c0 + row) * 64 + c4 * 4);
    const float4 b = *(const float4*)(p.forget + (size_t)(c0 + row) * 64 + c4 * 4);
    wg[row][c4 * 4] = a.x; wg[row][c4 * 4 + 1] = a.y; wg[row][c4 * 4 + 2] = a.z; wg[row][c4 * 4 + 3] = a.w;
    wf[row][c4 * 4] = b.x; wf[row][c4 * 4 + 1] = b.y; wf[row][c4 * 4 + 2] = b.z; wf[row][c4 * 4 + 3] = b.w;
  }
  for (int i = tid; i < 8 * 16; i += 256) {
    const int tk = i >> 4, c4 = i & 15;
    const int t = min(t0 + tk, T - 1);
    const float4 v = *(const float4*)(p.g64 + (size_t)t * 64 + c4 * 4);
    gs[tk][c4 * 4] = v.x; gs[tk][c4 * 4 + 1] = v.y; gs[tk][c4 * 4 + 2] = v.z; gs[tk][c4 * 4 + 3] = v.w;
  }
  __syncthreads();
  const int c = tid & 63, tg = tid >> 6;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int tk = 2 * tg + u, t = t0 + tk;
    float ga = 0.f, fo = 0.f;
#pragma unroll 16
    for (int k = 0; k < 64; ++k) {
      ga += wg[c][k] * gs[tk][k];
      fo += wf[c][k] * gs[tk][k];
    }
    if (t < T) {
      const float cv = p.x[(size_t)t * p.ldx + c0 + c];
      p.out[(size_t)t * 2304 + c0 + c] = cv - tanhf(fo) * cv + tanhf(ga) * p.msg[(size_t)t * p.ldm + c0 + c];
    }
  }
}


// Precomputes per-(job, seg, token) inv_rms once per CtlPrefill launch (8 waves = 8 tokens/WG)
__global__ void __launch_bounds__(256)
    k_ctl_rms_p(GateJobs jobs, int T, float eps, float* __restrict__ inv_out) {
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), seg = blockIdx.y, job = blockIdx.z, lane = threadIdx.x & 31;
  if (t >= T) return;
  const GateP& p = jobs.j[job];
  if (seg == 0 && job > 0 && p.x == jobs.j[0].x && p.ldx == jobs.j[0].ldx) return;
  const int dim = seg ? p.k2 : p.k1;
  if (dim <= 0) {
    if (lane == 0) inv_out[(size_t)(job * 2 + seg) * T + t] = 1.f;
    return;
  }
  const float* src = seg ? p.msg : p.x;
  const int ld = seg ? p.ldm : p.ldx;
  const float* row = src + (size_t)t * ld;
  float a = 0.f;
  for (int i = lane; i < dim; i += 32) {
    const float v = row[i];
    a += v * v;
  }
  a = wsum(a);
  if (lane == 0) inv_out[(size_t)(job * 2 + seg) * T + t] = rsqrtf(a / dim + eps);
}

// Coalesced BR-row tiled gate/router/skinny with optional precomputed inv_rms buffer (BT*BR*KS)
template <int BT, int BR, int KS>
__global__ void __launch_bounds__(256)
    k_gate_p_tile_v2(GateJobs jobs, int T, const float* __restrict__ inv_buf) {
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Wt[BR][KS + 1];
  __shared__ float xs[BT][KS + 1];
  __shared__ float inv[2][BT];
  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * BT, r0 = blockIdx.y * BR;
  for (int tk = tid; tk < BT; tk += 256) {
    if (inv_buf) {
      const int t = min(t0 + tk, T - 1);
      const int inv_j0 = (blockIdx.z > 0 && p.x == jobs.j[0].x && p.ldx == jobs.j[0].ldx) ? 0 : blockIdx.z;
      inv[0][tk] = inv_buf[(size_t)(inv_j0 * 2 + 0) * T + t];
      inv[1][tk] = inv_buf[(size_t)(blockIdx.z * 2 + 1) * T + t];
    } else {
      inv[0][tk] = 1.f;
      inv[1][tk] = 1.f;
    }
  }
  __syncthreads();

  constexpr int TG_CNT = 256 / BR;
  constexpr int TPW = BT / TG_CNT;
  const int r = tid & (BR - 1), tg = tid / BR;
  float acc[TPW];
#pragma unroll
  for (int u = 0; u < TPW; ++u) acc[u] = 0.f;

  const int ktot = p.k1 + p.k2;
  constexpr int W4 = (BR * KS) / 4;
  constexpr int X4 = (BT * KS) / 4;
  constexpr int K4 = KS / 4;

  for (int kc = 0; kc < ktot; kc += KS) {
    __syncthreads();
#pragma unroll
    for (int i = tid; i < W4; i += 256) {
      const int row = i / K4, c4 = i % K4;
      const float4 v = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + c4 * 4);
      Wt[row][c4 * 4] = v.x; Wt[row][c4 * 4 + 1] = v.y;
      Wt[row][c4 * 4 + 2] = v.z; Wt[row][c4 * 4 + 3] = v.w;
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    const int si = seg2 ? 1 : 0;
#pragma unroll
    for (int i = tid; i < X4; i += 256) {
      const int tk = i / K4, c4 = i % K4;
      const int t = min(t0 + tk, T - 1);
      const float4 v = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
      const float sc = inv[si][tk];
      xs[tk][c4 * 4] = v.x * sc; xs[tk][c4 * 4 + 1] = v.y * sc;
      xs[tk][c4 * 4 + 2] = v.z * sc; xs[tk][c4 * 4 + 3] = v.w * sc;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float w = Wt[r][k];
#pragma unroll
      for (int u = 0; u < TPW; ++u) acc[u] += w * xs[tg * TPW + u][k];
    }
  }
  if (p.rows && r0 + r >= p.rows) return;
#pragma unroll
  for (int u = 0; u < TPW; ++u) {
    const int t = t0 + tg * TPW + u;
    if (t < T) p.out[(size_t)t * p.ldo + r0 + r] = acc[u];
  }
}

// Low-VGPR high-occupancy BT=32, BC=64, KS=32 CtlApply (22,016 B LDS -> 2 WGs/CU, vg ~ 108)
__global__ void __launch_bounds__(128, 2) k_ctl_apply_p_v4(CtlPJobs jobs, int T) {
  const CtlPJob& p = jobs.j[blockIdx.z];
  constexpr int BT = 32, BC = 64, KS = 32;
  __shared__ __attribute__((aligned(16))) float wg[KS][BC + 4];
  __shared__ __attribute__((aligned(16))) float wf[KS][BC + 4];
  __shared__ __attribute__((aligned(16))) float gs[KS][BT + 4];
  const int tid = threadIdx.x, t0 = blockIdx.x * BT, c0 = blockIdx.y * BC;
  const int c4 = (tid & 15) * 4, tg = tid >> 4;  // 8 token groups of 4 tokens each
  float4 ga[4], fo[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    ga[u] = {0.f, 0.f, 0.f, 0.f};
    fo[u] = {0.f, 0.f, 0.f, 0.f};
  }
  for (int kc = 0; kc < 64; kc += KS) {
    __syncthreads();
#pragma unroll
    for (int i = tid; i < 512; i += 128) {
      const int row = i >> 3, col4 = (i & 7) << 2;
      const float4 a = *(const float4*)(p.gain + (size_t)(c0 + row) * 64 + kc + col4);
      const float4 b = *(const float4*)(p.forget + (size_t)(c0 + row) * 64 + kc + col4);
      wg[col4 + 0][row] = a.x; wg[col4 + 1][row] = a.y; wg[col4 + 2][row] = a.z; wg[col4 + 3][row] = a.w;
      wf[col4 + 0][row] = b.x; wf[col4 + 1][row] = b.y; wf[col4 + 2][row] = b.z; wf[col4 + 3][row] = b.w;
      if (i < 256) {
        const int t = min(t0 + row, T - 1);
        const float4 gv = *(const float4*)(p.g64 + (size_t)t * 64 + kc + col4);
        gs[col4 + 0][row] = gv.x; gs[col4 + 1][row] = gv.y; gs[col4 + 2][row] = gv.z; gs[col4 + 3][row] = gv.w;
      }
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float4 wga = *(const float4*)&wg[k][c4];
      const float4 wfo = *(const float4*)&wf[k][c4];
      const float4 gv = *(const float4*)&gs[k][tg * 4];
      ga[0].x += wga.x * gv.x; ga[0].y += wga.y * gv.x; ga[0].z += wga.z * gv.x; ga[0].w += wga.w * gv.x;
      fo[0].x += wfo.x * gv.x; fo[0].y += wfo.y * gv.x; fo[0].z += wfo.z * gv.x; fo[0].w += wfo.w * gv.x;
      ga[1].x += wga.x * gv.y; ga[1].y += wga.y * gv.y; ga[1].z += wga.z * gv.y; ga[1].w += wga.w * gv.y;
      fo[1].x += wfo.x * gv.y; fo[1].y += wfo.y * gv.y; fo[1].z += wfo.z * gv.y; fo[1].w += wfo.w * gv.y;
      ga[2].x += wga.x * gv.z; ga[2].y += wga.y * gv.z; ga[2].z += wga.z * gv.z; ga[2].w += wga.w * gv.z;
      fo[2].x += wfo.x * gv.z; fo[2].y += wfo.y * gv.z; fo[2].z += wfo.z * gv.z; fo[2].w += wfo.w * gv.z;
      ga[3].x += wga.x * gv.w; ga[3].y += wga.y * gv.w; ga[3].z += wga.z * gv.w; ga[3].w += wga.w * gv.w;
      fo[3].x += wfo.x * gv.w; fo[3].y += wfo.y * gv.w; fo[3].z += wfo.z * gv.w; fo[3].w += wfo.w * gv.w;
    }
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int t = t0 + tg * 4 + u;
    if (t < T) {
      const float4 cv = *(const float4*)(p.x + (size_t)t * p.ldx + c0 + c4);
      const float4 mv = *(const float4*)(p.msg + (size_t)t * p.ldm + c0 + c4);
      float4 ov;
      ov.x = cv.x - tanhf(fo[u].x) * cv.x + tanhf(ga[u].x) * mv.x;
      ov.y = cv.y - tanhf(fo[u].y) * cv.y + tanhf(ga[u].y) * mv.y;
      ov.z = cv.z - tanhf(fo[u].z) * cv.z + tanhf(ga[u].z) * mv.z;
      ov.w = cv.w - tanhf(fo[u].w) * cv.w + tanhf(ga[u].w) * mv.w;
      *(float4*)(p.out + (size_t)t * 2304 + c0 + c4) = ov;
    }
  }
}

// Fine-grained 64-thread Gate/Router/Skinny (BT=32, BR=32, KS=32, 9,472 B LDS -> 6 WGs/CU!)
__global__ void __launch_bounds__(64, 6)
    k_gate_p_t32_r32(GateJobs jobs, int T, const float* __restrict__ inv_buf) {
  const GateP& p = jobs.j[blockIdx.z];
  constexpr int BT = 32, BR = 32, KS = 32;
  __shared__ __attribute__((aligned(16))) float Wt[KS][BR + 4];
  __shared__ __attribute__((aligned(16))) float xs[KS][BT + 4];
  __shared__ float inv[2][BT];
  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * BT, r0 = blockIdx.y * BR;
  if (tid < BT) {
    if (inv_buf) {
      const int t = min(t0 + tid, T - 1);
      const int inv_j0 = (blockIdx.z > 0 && p.x == jobs.j[0].x && p.ldx == jobs.j[0].ldx) ? 0 : blockIdx.z;
      inv[0][tid] = inv_buf[(size_t)(inv_j0 * 2 + 0) * T + t];
      inv[1][tid] = inv_buf[(size_t)(blockIdx.z * 2 + 1) * T + t];
    } else {
      inv[0][tid] = 1.f;
      inv[1][tid] = 1.f;
    }
  }
  __syncthreads();

  const int r4 = (tid & 7) * 4, tg = tid >> 3;
  float4 acc[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) acc[u] = {0.f, 0.f, 0.f, 0.f};

  const int ktot = p.k1 + p.k2;
  for (int kc = 0; kc < ktot; kc += KS) {
    __syncthreads();
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    const int si = seg2 ? 1 : 0;
#pragma unroll
    for (int i = tid; i < 256; i += 64) {
      const int row = i >> 3, col4 = (i & 7) << 2;
      const float4 wv = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + col4);
      Wt[col4 + 0][row] = wv.x; Wt[col4 + 1][row] = wv.y; Wt[col4 + 2][row] = wv.z; Wt[col4 + 3][row] = wv.w;
      const int t = min(t0 + row, T - 1);
      const float4 xv = *(const float4*)(src + (size_t)t * ld + kk + col4);
      const float sc = inv[si][row];
      xs[col4 + 0][row] = xv.x * sc; xs[col4 + 1][row] = xv.y * sc;
      xs[col4 + 2][row] = xv.z * sc; xs[col4 + 3][row] = xv.w * sc;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float4 w = *(const float4*)&Wt[k][r4];
      const float4 x = *(const float4*)&xs[k][tg * 4];
      acc[0].x += w.x * x.x; acc[0].y += w.y * x.x; acc[0].z += w.z * x.x; acc[0].w += w.w * x.x;
      acc[1].x += w.x * x.y; acc[1].y += w.y * x.y; acc[1].z += w.z * x.y; acc[1].w += w.w * x.y;
      acc[2].x += w.x * x.z; acc[2].y += w.y * x.z; acc[2].z += w.z * x.z; acc[2].w += w.w * x.z;
      acc[3].x += w.x * x.w; acc[3].y += w.y * x.w; acc[3].z += w.z * x.w; acc[3].w += w.w * x.w;
    }
  }
  if (p.rows && r0 + r4 >= p.rows) return;
  const bool vec4 = ((p.ldo & 3) == 0) && (((uintptr_t)p.out & 15) == 0) && (!p.rows || r0 + r4 + 4 <= p.rows);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int t = t0 + tg * 4 + u;
    if (t >= T) break;
    float* dst = p.out + (size_t)t * p.ldo + r0 + r4;
    if (vec4) {
      *(float4*)dst = acc[u];
    } else {
      const float av[4] = {acc[u].x, acc[u].y, acc[u].z, acc[u].w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (!p.rows || r0 + r4 + q < p.rows) dst[q] = av[q];
    }
  }
}

// Vectorized ds_read_b128 + XOR-swizzled LDS + kc=32 register prefetch CtlApply (24,576 B LDS -> 2 WGs/CU)
__global__ void __launch_bounds__(128, 2) k_ctl_apply_p_v3(CtlPJobs jobs, int T, int job_offset = 0) {
  const CtlPJob& p = jobs.j[blockIdx.z + job_offset];
  constexpr int BT = 64, BC = 64, KS = 32;
  __shared__ __attribute__((aligned(16))) float wg[KS][16][4];
  __shared__ __attribute__((aligned(16))) float wf[KS][16][4];
  __shared__ __attribute__((aligned(16))) float gs[KS][16][4];
  const int tid = threadIdx.x, t0 = blockIdx.x * BT, c0 = blockIdx.y * BC;
  const int c4_slot = tid & 15, c4 = c4_slot * 4, tg = tid >> 4;
  float4 ga[8], fo[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    ga[u] = {0.f, 0.f, 0.f, 0.f};
    fo[u] = {0.f, 0.f, 0.f, 0.f};
  }
  auto gfetch = [&](int kc, float4 (&ar)[4], float4 (&br)[4], float4 (&gr)[4]) __attribute__((always_inline)) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, col4 = (i & 7) << 2;
      ar[m] = *(const float4*)(p.gain + (size_t)(c0 + row) * 64 + kc + col4);
      br[m] = *(const float4*)(p.forget + (size_t)(c0 + row) * 64 + kc + col4);
      const int t = min(t0 + row, T - 1);
      gr[m] = *(const float4*)(p.g64 + (size_t)t * 64 + kc + col4);
    }
  };
  auto sstore = [&](const float4 (&ar)[4], const float4 (&br)[4], const float4 (&gr)[4]) __attribute__((always_inline)) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, k_base = (i & 7) << 2;
      const int g4 = row >> 2, sub = row & 3, slot = g4 ^ (k_base >> 2);
      const float4 a = ar[m], b = br[m], gv = gr[m];
      wg[k_base + 0][slot][sub] = a.x; wg[k_base + 1][slot][sub] = a.y;
      wg[k_base + 2][slot][sub] = a.z; wg[k_base + 3][slot][sub] = a.w;
      wf[k_base + 0][slot][sub] = b.x; wf[k_base + 1][slot][sub] = b.y;
      wf[k_base + 2][slot][sub] = b.z; wf[k_base + 3][slot][sub] = b.w;
      gs[k_base + 0][slot][sub] = gv.x; gs[k_base + 1][slot][sub] = gv.y;
      gs[k_base + 2][slot][sub] = gv.z; gs[k_base + 3][slot][sub] = gv.w;
    }
  };
  auto mac_tile = [&]() __attribute__((always_inline)) {
    const int g0 = tg * 2, g1 = tg * 2 + 1;
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const int sw = k >> 2;
      const float4 wga = *(const float4*)wg[k][c4_slot ^ sw];
      const float4 wfo = *(const float4*)wf[k][c4_slot ^ sw];
      const float4 gv0 = *(const float4*)gs[k][g0 ^ sw];
      const float4 gv1 = *(const float4*)gs[k][g1 ^ sw];
      ga[0].x += wga.x * gv0.x; ga[0].y += wga.y * gv0.x; ga[0].z += wga.z * gv0.x; ga[0].w += wga.w * gv0.x;
      fo[0].x += wfo.x * gv0.x; fo[0].y += wfo.y * gv0.x; fo[0].z += wfo.z * gv0.x; fo[0].w += wfo.w * gv0.x;
      ga[1].x += wga.x * gv0.y; ga[1].y += wga.y * gv0.y; ga[1].z += wga.z * gv0.y; ga[1].w += wga.w * gv0.y;
      fo[1].x += wfo.x * gv0.y; fo[1].y += wfo.y * gv0.y; fo[1].z += wfo.z * gv0.y; fo[1].w += wfo.w * gv0.y;
      ga[2].x += wga.x * gv0.z; ga[2].y += wga.y * gv0.z; ga[2].z += wga.z * gv0.z; ga[2].w += wga.w * gv0.z;
      fo[2].x += wfo.x * gv0.z; fo[2].y += wfo.y * gv0.z; fo[2].z += wfo.z * gv0.z; fo[2].w += wfo.w * gv0.z;
      ga[3].x += wga.x * gv0.w; ga[3].y += wga.y * gv0.w; ga[3].z += wga.z * gv0.w; ga[3].w += wga.w * gv0.w;
      fo[3].x += wfo.x * gv0.w; fo[3].y += wfo.y * gv0.w; fo[3].z += wfo.z * gv0.w; fo[3].w += wfo.w * gv0.w;
      ga[4].x += wga.x * gv1.x; ga[4].y += wga.y * gv1.x; ga[4].z += wga.z * gv1.x; ga[4].w += wga.w * gv1.x;
      fo[4].x += wfo.x * gv1.x; fo[4].y += wfo.y * gv1.x; fo[4].z += wfo.z * gv1.x; fo[4].w += wfo.w * gv1.x;
      ga[5].x += wga.x * gv1.y; ga[5].y += wga.y * gv1.y; ga[5].z += wga.z * gv1.y; ga[5].w += wga.w * gv1.y;
      fo[5].x += wfo.x * gv1.y; fo[5].y += wfo.y * gv1.y; fo[5].z += wfo.z * gv1.y; fo[5].w += wfo.w * gv1.y;
      ga[6].x += wga.x * gv1.z; ga[6].y += wga.y * gv1.z; ga[6].z += wga.z * gv1.z; ga[6].w += wga.w * gv1.z;
      fo[6].x += wfo.x * gv1.z; fo[6].y += wfo.y * gv1.z; fo[6].z += wfo.z * gv1.z; fo[6].w += wfo.w * gv1.z;
      ga[7].x += wga.x * gv1.w; ga[7].y += wga.y * gv1.w; ga[7].z += wga.z * gv1.w; ga[7].w += wga.w * gv1.w;
      fo[7].x += wfo.x * gv1.w; fo[7].y += wfo.y * gv1.w; fo[7].z += wfo.z * gv1.w; fo[7].w += wfo.w * gv1.w;
    }
  };
  float4 ar[4], br[4], gr[4];
  gfetch(0, ar, br, gr);
  sstore(ar, br, gr);
  __syncthreads();
  gfetch(32, ar, br, gr);
  mac_tile();
  __syncthreads();
  sstore(ar, br, gr);
  __syncthreads();
  mac_tile();
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int t = t0 + tg * 8 + u;
    if (t < T) {
      const float4 cv = *(const float4*)(p.x + (size_t)t * p.ldx + c0 + c4);
      const float4 mv = *(const float4*)(p.msg + (size_t)t * p.ldm + c0 + c4);
      float4 ov;
      ov.x = cv.x - tanhf(fo[u].x) * cv.x + tanhf(ga[u].x) * mv.x;
      ov.y = cv.y - tanhf(fo[u].y) * cv.y + tanhf(ga[u].y) * mv.y;
      ov.z = cv.z - tanhf(fo[u].z) * cv.z + tanhf(ga[u].z) * mv.z;
      ov.w = cv.w - tanhf(fo[u].w) * cv.w + tanhf(ga[u].w) * mv.w;
      *(float4*)(p.out + (size_t)t * 2304 + c0 + c4) = ov;
    }
  }
}

// Vectorized ds_read_b128 + XOR-swizzled LDS + register-pipelined Gate/Router/Skinny (16,896 B LDS -> 3 WGs/CU)
template <int BT = 64, int BR = 64, int KS = 32>
__global__ void __launch_bounds__(128, 3)
    k_gate_p_v3(GateJobs jobs, int T, const float* __restrict__ inv_buf) {
  static_assert(BT == 64 && BR == 64 && KS == 32, "v3 fixed at 64x64x32");
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ __attribute__((aligned(16))) float Wt[KS][16][4];
  __shared__ __attribute__((aligned(16))) float xs[KS][16][4];
  __shared__ float inv[2][BT];
  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * BT, r0 = blockIdx.y * BR;
  if (tid < BT) {
    if (inv_buf) {
      const int t = min(t0 + tid, T - 1);
      const int inv_j0 = (blockIdx.z > 0 && p.x == jobs.j[0].x && p.ldx == jobs.j[0].ldx) ? 0 : blockIdx.z;
      inv[0][tid] = inv_buf[(size_t)(inv_j0 * 2 + 0) * T + t];
      inv[1][tid] = inv_buf[(size_t)(blockIdx.z * 2 + 1) * T + t];
    } else {
      inv[0][tid] = 1.f;
      inv[1][tid] = 1.f;
    }
  }
  __syncthreads();

  const int r4_slot = tid & 15, r4 = r4_slot * 4, tg = tid >> 4;
  float4 acc[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) acc[u] = {0.f, 0.f, 0.f, 0.f};

  const int ktot = p.k1 + p.k2;
  auto gfetch = [&](int kc, float4 (&wr)[4], float4 (&xr)[4]) __attribute__((always_inline)) {
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    const int si = seg2 ? 1 : 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, col4 = (i & 7) << 2;
      wr[m] = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + col4);
      const int t = min(t0 + row, T - 1);
      const float4 xv = *(const float4*)(src + (size_t)t * ld + kk + col4);
      const float sc = inv[si][row];
      xr[m] = make_float4(xv.x * sc, xv.y * sc, xv.z * sc, xv.w * sc);
    }
  };
  auto sstore = [&](const float4 (&wr)[4], const float4 (&xr)[4]) __attribute__((always_inline)) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, k_base = (i & 7) << 2;
      const int g4 = row >> 2, sub = row & 3, slot = g4 ^ (k_base >> 2);
      const float4 wv = wr[m], xv = xr[m];
      Wt[k_base + 0][slot][sub] = wv.x; Wt[k_base + 1][slot][sub] = wv.y;
      Wt[k_base + 2][slot][sub] = wv.z; Wt[k_base + 3][slot][sub] = wv.w;
      xs[k_base + 0][slot][sub] = xv.x; xs[k_base + 1][slot][sub] = xv.y;
      xs[k_base + 2][slot][sub] = xv.z; xs[k_base + 3][slot][sub] = xv.w;
    }
  };
  float4 wr[4], xr[4];
  gfetch(0, wr, xr);
  sstore(wr, xr);
  __syncthreads();
  const int g0 = tg * 2, g1 = tg * 2 + 1;
  for (int kc = 0; kc < ktot; kc += KS) {
    const bool has_next = (kc + KS < ktot);
    if (has_next) gfetch(kc + KS, wr, xr);
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const int sw = k >> 2;
      const float4 w = *(const float4*)Wt[k][r4_slot ^ sw];
      const float4 x0 = *(const float4*)xs[k][g0 ^ sw];
      const float4 x1 = *(const float4*)xs[k][g1 ^ sw];
      acc[0].x += w.x * x0.x; acc[0].y += w.y * x0.x; acc[0].z += w.z * x0.x; acc[0].w += w.w * x0.x;
      acc[1].x += w.x * x0.y; acc[1].y += w.y * x0.y; acc[1].z += w.z * x0.y; acc[1].w += w.w * x0.y;
      acc[2].x += w.x * x0.z; acc[2].y += w.y * x0.z; acc[2].z += w.z * x0.z; acc[2].w += w.w * x0.z;
      acc[3].x += w.x * x0.w; acc[3].y += w.y * x0.w; acc[3].z += w.z * x0.w; acc[3].w += w.w * x0.w;
      acc[4].x += w.x * x1.x; acc[4].y += w.y * x1.x; acc[4].z += w.z * x1.x; acc[4].w += w.w * x1.x;
      acc[5].x += w.x * x1.y; acc[5].y += w.y * x1.y; acc[5].z += w.z * x1.y; acc[5].w += w.w * x1.y;
      acc[6].x += w.x * x1.z; acc[6].y += w.y * x1.z; acc[6].z += w.z * x1.z; acc[6].w += w.w * x1.z;
      acc[7].x += w.x * x1.w; acc[7].y += w.y * x1.w; acc[7].z += w.z * x1.w; acc[7].w += w.w * x1.w;
    }
    if (has_next) {
      __syncthreads();
      sstore(wr, xr);
      __syncthreads();
    }
  }
  if (p.rows && r0 + r4 >= p.rows) return;
  const bool vec4 = ((p.ldo & 3) == 0) && (((uintptr_t)p.out & 15) == 0) && (!p.rows || r0 + r4 + 4 <= p.rows);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int t = t0 + tg * 8 + u;
    if (t >= T) break;
    float* dst = p.out + (size_t)t * p.ldo + r0 + r4;
    if (vec4) {
      *(float4*)dst = acc[u];
    } else {
      const float av[4] = {acc[u].x, acc[u].y, acc[u].z, acc[u].w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (!p.rows || r0 + r4 + q < p.rows) dst[q] = av[q];
    }
  }
}

// BR=32 Specialization (BT=64, BR=32, KS=32, 128 threads, 12,800 B LDS -> 4 WGs/CU!)
__global__ void __launch_bounds__(128, 4)
    k_gate_p_v3_r32(GateJobs jobs, int T, const float* __restrict__ inv_buf) {
  const GateP& p = jobs.j[blockIdx.z];
  constexpr int BT = 64, BR = 32, KS = 32;
  __shared__ __attribute__((aligned(16))) float Wt[KS][8][4];
  __shared__ __attribute__((aligned(16))) float xs[KS][16][4];
  __shared__ float inv[2][BT];
  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * BT, r0 = blockIdx.y * BR;
  if (tid < BT) {
    if (inv_buf) {
      const int t = min(t0 + tid, T - 1);
      const int inv_j0 = (blockIdx.z > 0 && p.x == jobs.j[0].x && p.ldx == jobs.j[0].ldx) ? 0 : blockIdx.z;
      inv[0][tid] = inv_buf[(size_t)(inv_j0 * 2 + 0) * T + t];
      inv[1][tid] = inv_buf[(size_t)(blockIdx.z * 2 + 1) * T + t];
    } else {
      inv[0][tid] = 1.f;
      inv[1][tid] = 1.f;
    }
  }
  __syncthreads();

  const int r4_slot = tid & 7, r4 = r4_slot * 4, tg = tid >> 3;
  float4 acc[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) acc[u] = {0.f, 0.f, 0.f, 0.f};

  const int ktot = p.k1 + p.k2;
  auto gfetch = [&](int kc, float4 (&wr)[2], float4 (&xr)[4]) __attribute__((always_inline)) {
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    const int si = seg2 ? 1 : 0;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, col4 = (i & 7) << 2;
      wr[m] = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + col4);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, col4 = (i & 7) << 2;
      const int t = min(t0 + row, T - 1);
      const float4 xv = *(const float4*)(src + (size_t)t * ld + kk + col4);
      const float sc = inv[si][row];
      xr[m] = make_float4(xv.x * sc, xv.y * sc, xv.z * sc, xv.w * sc);
    }
  };
  auto sstore = [&](const float4 (&wr)[2], const float4 (&xr)[4]) __attribute__((always_inline)) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, k_base = (i & 7) << 2;
      const int g4 = row >> 2, sub = row & 3, slot = g4 ^ (k_base >> 2);
      const float4 wv = wr[m];
      Wt[k_base + 0][slot][sub] = wv.x; Wt[k_base + 1][slot][sub] = wv.y;
      Wt[k_base + 2][slot][sub] = wv.z; Wt[k_base + 3][slot][sub] = wv.w;
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = tid + m * 128;
      const int row = i >> 3, k_base = (i & 7) << 2;
      const int g4 = row >> 2, sub = row & 3, slot = g4 ^ (k_base >> 2);
      const float4 xv = xr[m];
      xs[k_base + 0][slot][sub] = xv.x; xs[k_base + 1][slot][sub] = xv.y;
      xs[k_base + 2][slot][sub] = xv.z; xs[k_base + 3][slot][sub] = xv.w;
    }
  };
  float4 wr[2], xr[4];
  gfetch(0, wr, xr);
  sstore(wr, xr);
  __syncthreads();
  for (int kc = 0; kc < ktot; kc += KS) {
    const bool has_next = (kc + KS < ktot);
    if (has_next) gfetch(kc + KS, wr, xr);
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const int sw = k >> 2;
      const float4 w = *(const float4*)Wt[k][r4_slot ^ sw];
      const float4 x = *(const float4*)xs[k][tg ^ sw];
      acc[0].x += w.x * x.x; acc[0].y += w.y * x.x; acc[0].z += w.z * x.x; acc[0].w += w.w * x.x;
      acc[1].x += w.x * x.y; acc[1].y += w.y * x.y; acc[1].z += w.z * x.y; acc[1].w += w.w * x.y;
      acc[2].x += w.x * x.z; acc[2].y += w.y * x.z; acc[2].z += w.z * x.z; acc[2].w += w.w * x.z;
      acc[3].x += w.x * x.w; acc[3].y += w.y * x.w; acc[3].z += w.z * x.w; acc[3].w += w.w * x.w;
    }
    if (has_next) {
      __syncthreads();
      sstore(wr, xr);
      __syncthreads();
    }
  }
  if (p.rows && r0 + r4 >= p.rows) return;
  const bool vec4 = ((p.ldo & 3) == 0) && (((uintptr_t)p.out & 15) == 0) && (!p.rows || r0 + r4 + 4 <= p.rows);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int t = t0 + tg * 4 + u;
    if (t >= T) break;
    float* dst = p.out + (size_t)t * p.ldo + r0 + r4;
    if (vec4) {
      *(float4*)dst = acc[u];
    } else {
      const float av[4] = {acc[u].x, acc[u].y, acc[u].z, acc[u].w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (!p.rows || r0 + r4 + q < p.rows) dst[q] = av[q];
    }
  }
}

// 100% coalesced BT=64, BC=64, KS=32 CtlApply (25,344 B LDS -> 2 WGs/CU)
__global__ void __launch_bounds__(256) k_ctl_apply_p_c64(CtlPJobs jobs, int T) {
  const CtlPJob& p = jobs.j[blockIdx.z];
  constexpr int BT = 64, BC = 64, KS = 32, K4 = KS / 4;
  __shared__ float wg[BC][KS + 1], wf[BC][KS + 1], gs[BT][KS + 1];
  const int tid = threadIdx.x, t0 = blockIdx.x * BT, c0 = blockIdx.y * BC;
  const int c = tid & 63, tg = tid >> 6;  // 4 token-groups of 16 tokens each; 32-lane waves access contiguous c=0..31 / 32..63
  float ga[16], fo[16];
#pragma unroll
  for (int u = 0; u < 16; ++u) { ga[u] = 0.f; fo[u] = 0.f; }
  for (int kc = 0; kc < 64; kc += KS) {
    __syncthreads();
#pragma unroll
    for (int i = tid; i < 512; i += 256) {
      const int row = i / K4, c4 = i % K4;
      const float4 a = *(const float4*)(p.gain + (size_t)(c0 + row) * 64 + kc + c4 * 4);
      const float4 b = *(const float4*)(p.forget + (size_t)(c0 + row) * 64 + kc + c4 * 4);
      wg[row][c4 * 4] = a.x; wg[row][c4 * 4 + 1] = a.y; wg[row][c4 * 4 + 2] = a.z; wg[row][c4 * 4 + 3] = a.w;
      wf[row][c4 * 4] = b.x; wf[row][c4 * 4 + 1] = b.y; wf[row][c4 * 4 + 2] = b.z; wf[row][c4 * 4 + 3] = b.w;
      const int t = min(t0 + row, T - 1);
      const float4 gv = *(const float4*)(p.g64 + (size_t)t * 64 + kc + c4 * 4);
      gs[row][c4 * 4] = gv.x; gs[row][c4 * 4 + 1] = gv.y; gs[row][c4 * 4 + 2] = gv.z; gs[row][c4 * 4 + 3] = gv.w;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float wga = wg[c][k], wfo = wf[c][k];
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const float gv = gs[tg * 16 + u][k];
        ga[u] += wga * gv;
        fo[u] += wfo * gv;
      }
    }
  }
#pragma unroll
  for (int u = 0; u < 16; ++u) {
    const int t = t0 + tg * 16 + u;
    if (t < T) {
      const float cv = p.x[(size_t)t * p.ldx + c0 + c];
      p.out[(size_t)t * 2304 + c0 + c] =
          cv - tanhf(fo[u]) * cv + tanhf(ga[u]) * p.msg[(size_t)t * p.ldm + c0 + c];
    }
  }
}

// 0-ULP sequential tiled gate/router/skinny and ctl_apply kernels (32..128 tokens/block, <= 26 KB LDS)
template <int BT, int BR, int KS>
__global__ void __launch_bounds__(256) k_gate_p_tile(GateJobs jobs, int T, float eps) {
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Wt[BR][KS + 1];
  __shared__ float xs[BT][KS + 1];
  __shared__ float inv[2][BT];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int t0 = blockIdx.x * BT, r0 = blockIdx.y * BR;
  if (p.rms) {
    for (int tk = wave; tk < BT; tk += 8) {
      const int t = min(t0 + tk, T - 1);
      float a = 0.f, b = 0.f;
      for (int i = lane; i < p.k1; i += 32) {
        const float v = p.x[(size_t)t * p.ldx + i];
        a += v * v;
      }
      for (int i = lane; i < p.k2; i += 32) {
        const float v = p.msg[(size_t)t * p.ldm + i];
        b += v * v;
      }
      a = wsum(a);
      b = wsum(b);
      if (lane == 0) {
        inv[0][tk] = rsqrtf(a / p.k1 + eps);
        inv[1][tk] = p.k2 ? rsqrtf(b / p.k2 + eps) : 1.f;
      }
    }
  } else {
    for (int tk = tid; tk < BT; tk += 256) {
      inv[0][tk] = 1.f;
      inv[1][tk] = 1.f;
    }
  }
  __syncthreads();

  constexpr int TG_CNT = 256 / BR;
  constexpr int TPW = BT / TG_CNT;
  const int r = tid & (BR - 1), tg = tid / BR;
  float acc[TPW];
#pragma unroll
  for (int u = 0; u < TPW; ++u) acc[u] = 0.f;

  const int ktot = p.k1 + p.k2;
  constexpr int W4 = (BR * KS) / 4;
  constexpr int X4 = (BT * KS) / 4;
  constexpr int K4 = KS / 4;

  for (int kc = 0; kc < ktot; kc += KS) {
    __syncthreads();
#pragma unroll
    for (int i = tid; i < W4; i += 256) {
      const int row = i / K4, c4 = i % K4;
      const float4 v = *(const float4*)(p.W + (size_t)(r0 + row) * p.ldw + kc + c4 * 4);
      Wt[row][c4 * 4] = v.x; Wt[row][c4 * 4 + 1] = v.y;
      Wt[row][c4 * 4 + 2] = v.z; Wt[row][c4 * 4 + 3] = v.w;
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    const int si = seg2 ? 1 : 0;
#pragma unroll
    for (int i = tid; i < X4; i += 256) {
      const int tk = i / K4, c4 = i % K4;
      const int t = min(t0 + tk, T - 1);
      const float4 v = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
      const float sc = inv[si][tk];
      xs[tk][c4 * 4] = v.x * sc; xs[tk][c4 * 4 + 1] = v.y * sc;
      xs[tk][c4 * 4 + 2] = v.z * sc; xs[tk][c4 * 4 + 3] = v.w * sc;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float w = Wt[r][k];
#pragma unroll
      for (int u = 0; u < TPW; ++u) acc[u] += w * xs[tg * TPW + u][k];
    }
  }
  if (p.rows && r0 + r >= p.rows) return;
#pragma unroll
  for (int u = 0; u < TPW; ++u) {
    const int t = t0 + tg * TPW + u;
    if (t < T) p.out[(size_t)t * p.ldo + r0 + r] = acc[u];
  }
}

template <int BT>
__global__ void __launch_bounds__(256) k_ctl_apply_p_tile(CtlPJobs jobs, int T) {
  const CtlPJob& p = jobs.j[blockIdx.z];
  constexpr int BC = 16, KS = 32, K4 = KS / 4;
  __shared__ float wg[BC][KS + 1], wf[BC][KS + 1], gs[BT][KS + 1];
  const int tid = threadIdx.x, t0 = blockIdx.x * BT, c0 = blockIdx.y * BC;
  const int c = tid & 15, tg = tid >> 4;
  constexpr int TPW = BT / 16;
  float ga[TPW], fo[TPW];
#pragma unroll
  for (int u = 0; u < TPW; ++u) { ga[u] = 0.f; fo[u] = 0.f; }
  constexpr int W4 = (BC * KS) / 4;
  constexpr int G4 = (BT * KS) / 4;
  for (int kc = 0; kc < 64; kc += KS) {
    __syncthreads();
    if (tid < W4) {
      const int row = tid / K4, c4 = tid % K4;
      const float4 a = *(const float4*)(p.gain + (size_t)(c0 + row) * 64 + kc + c4 * 4);
      const float4 b = *(const float4*)(p.forget + (size_t)(c0 + row) * 64 + kc + c4 * 4);
      wg[row][c4 * 4] = a.x; wg[row][c4 * 4 + 1] = a.y; wg[row][c4 * 4 + 2] = a.z; wg[row][c4 * 4 + 3] = a.w;
      wf[row][c4 * 4] = b.x; wf[row][c4 * 4 + 1] = b.y; wf[row][c4 * 4 + 2] = b.z; wf[row][c4 * 4 + 3] = b.w;
    }
#pragma unroll
    for (int i = tid; i < G4; i += 256) {
      const int tk = i / K4, c4 = i % K4;
      const int t = min(t0 + tk, T - 1);
      const float4 v = *(const float4*)(p.g64 + (size_t)t * 64 + kc + c4 * 4);
      gs[tk][c4 * 4] = v.x; gs[tk][c4 * 4 + 1] = v.y; gs[tk][c4 * 4 + 2] = v.z; gs[tk][c4 * 4 + 3] = v.w;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KS; ++k) {
      const float wga = wg[c][k], wfo = wf[c][k];
#pragma unroll
      for (int u = 0; u < TPW; ++u) {
        const float gv = gs[tg * TPW + u][k];
        ga[u] += wga * gv;
        fo[u] += wfo * gv;
      }
    }
  }
#pragma unroll
  for (int u = 0; u < TPW; ++u) {
    const int t = t0 + tg * TPW + u;
    if (t < T) {
      const float cv = p.x[(size_t)t * p.ldx + c0 + c];
      p.out[(size_t)t * 2304 + c0 + c] =
          cv - tanhf(fo[u]) * cv + tanhf(ga[u]) * p.msg[(size_t)t * p.ldm + c0 + c];
    }
  }
}

__global__ void __launch_bounds__(256)
    k_gemv_q8_exact_softcap(const uint8_t* __restrict__ W, int m, int k, const float* __restrict__ x,
                            float* __restrict__ out, float cap) {
  __shared__ float sx[3072];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * 8 + wave;
  const int k4 = k >> 2;
  for (int i = tid; i < k4; i += 256) {
    ((float4*)sx)[i] = ((const float4*)x)[i];
  }
  __syncthreads();
  if (row >= m) return;
  const int nitems = k >> 5;
  const size_t rb = (size_t)nitems * 34;
  const uint8_t* wr = W + (size_t)row * rb;
  float acc = 0.f;
  for (int it = lane; it < nitems; it += 32) {
    const uint8_t* b = wr + (size_t)it * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
    const float* xp = sx + it * 32;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) s += (d * static_cast<float>(qs[j])) * xp[j];
    acc += s;
  }
  acc = wsum(acc);
  if (lane == 0) out[row] = cap > 0.f ? cap * tanhf(acc / cap) : acc;
}

// sigmoid + biased top-8 + renormalise, one wave per token (router logits [T][128])
__global__ void __launch_bounds__(256) k_topk_p(const float* __restrict__ logit, const float* __restrict__ bias,
                                                 int* __restrict__ ids, float* __restrict__ wts, int T,
                                                 float rscale, int prefix_cut, int k_eff) {
  const int lane = threadIdx.x % 32, tok = blockIdx.x * 8 + threadIdx.x / 32;
  if (tok >= T) return;
  float sc[4], sel[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int i = lane + 32 * k;
    float l = logit[(size_t)tok * 128 + i];
    sc[k] = 1.f / (1.f + expf(-l));
    sel[k] = sc[k] + bias[i];
  }
  const int tk_lim = (tok < prefix_cut) ? k_eff : 8;
  float ssum = 0.f;
  float myw[8];
  int myi[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    if (r < tk_lim) {
      float bv = -1e30f;
      int bi = 0;
#pragma unroll
      for (int k = 0; k < 4; k++)
        if (sel[k] > bv) {
          bv = sel[k];
          bi = lane + 32 * k;
        }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor(bv, o, 32);
        int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      float scv = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++)
        if (lane + 32 * k == bi) {
          scv = sc[k];
          sel[k] = -1e30f;
        }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) scv += __shfl_xor(scv, o, 32);
      myw[r] = scv;
      myi[r] = bi;
      ssum += scv;
    } else {
      myw[r] = 0.f;
      myi[r] = -1;
    }
  }
  if (lane < 8) {
    float w = 0.f;
    int id = -1;
#pragma unroll
    for (int r = 0; r < 8; r++)
      if (r == lane) {
        w = myw[r];
        id = myi[r];
      }
    ids[(size_t)tok * 8 + lane] = id;
    wts[(size_t)tok * 8 + lane] = (id >= 0) ? (w / (ssum + 1e-20f) * rscale) : 0.f;
  }
}

// ---------------- attention decode (lab/attn/attn_kernels.h, device-side position) ----------------
namespace ia {
constexpr int HD = 128, NH = 24, NKV = 8, RD = 16, WIN = 1024, CELL = NKV * HD;
typedef _Float16 h16;
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float tau_of(int pos, float floor_, float alpha) {
  float x = (float)(pos + 1) / floor_;
  return 1.0f + alpha * logf(fmaxf(1.0f, x));
}
__device__ __forceinline__ v16h cat16(uint4 a, uint4 b) {
  union { uint4 u[2]; v16h v; } x;
  x.u[0] = a;
  x.u[1] = b;
  return x.v;
}
__device__ __forceinline__ v2h as_v2h(uint32_t u) { return __builtin_bit_cast(v2h, u); }
__device__ __forceinline__ void cbar() { asm volatile("" ::: "memory"); }
__device__ __forceinline__ float2 h2_to_f2(uint32_t u) {
  v2h v = as_v2h(u);
  return make_float2((float)v[0], (float)v[1]);
}
__device__ __forceinline__ float bias_dot(const v2h* rp, const __half* bt, int d) {
  const uint4* bp = (const uint4*)(bt + (size_t)d * RD);
  uint4 b0 = bp[0], b1 = bp[1];
  float s = 0.f;
  s = __builtin_amdgcn_fdot2(rp[0], as_v2h(b0.x), s, false);
  s = __builtin_amdgcn_fdot2(rp[1], as_v2h(b0.y), s, false);
  s = __builtin_amdgcn_fdot2(rp[2], as_v2h(b0.z), s, false);
  s = __builtin_amdgcn_fdot2(rp[3], as_v2h(b0.w), s, false);
  s = __builtin_amdgcn_fdot2(rp[4], as_v2h(b1.x), s, false);
  s = __builtin_amdgcn_fdot2(rp[5], as_v2h(b1.y), s, false);
  s = __builtin_amdgcn_fdot2(rp[6], as_v2h(b1.z), s, false);
  s = __builtin_amdgcn_fdot2(rp[7], as_v2h(b1.w), s, false);
  return s;
}

// NQ = 1 (3 rows: the 3 q heads of one kv head)
template <int NW>
__global__ __launch_bounds__(NW * 32) void attn_decode(AttnArgs a) {
  constexpr int NR = 3;
  __shared__ __attribute__((aligned(16))) __half sQ[16][HD + 8];
  __shared__ float sR[16][16];
  __shared__ __attribute__((aligned(16))) float sP[NW][16][16];
  __shared__ float sA[NW][16];
  __shared__ __attribute__((aligned(16))) float sO[NW][NR][HD];
  __shared__ float sM[NW][16], sL[NW][16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = blockIdx.x, split = blockIdx.y, tk = blockIdx.z;
  const int p0 = a.pos[tk];
  const SlotEntry* slot = a.slot + tk * 48;
  const float* aq_ = a.q + (size_t)tk * a.ldp;
  const float* ar_ = a.r + (size_t)tk * a.ldp;
  float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
  float* ws_m = a.ws_m + (size_t)tk * a.ws_tok;
  float* ws_l = a.ws_l + (size_t)tk * a.ws_tok;
  const __half* kc = (const __half*)slot->k;
  const __half* vc = (const __half*)slot->v;
  const int cap = slot->cap;
  const int kb = a.swa ? max(0, p0 - (WIN - 1)) : 0;
  const int lo = kb + split * a.chunk;
  const int hi = min(lo + a.chunk, p0 + 1);
  const __half* bt = (const __half*)a.bt;

  for (int r = w; r < 16; r += NW) {
    if (r < NR) {
      const int h = kvh * 3 + r;
      const float tau = a.swa ? 1.0f : tau_of(p0, a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x; x.y *= s.y; x.z *= s.z; x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
      qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      float rv = 0.f;
      if (lane < RD) rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
      float rs = wsum(rv * rv);
      float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
      if (lane < RD) sR[r][lane] = rv * rf;
    } else {
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(0.f, 0.f);
      qp[1] = __floats2half2_rn(0.f, 0.f);
      if (lane < RD) sR[r][lane] = 0.f;
    }
  }
  __syncthreads();
  const int q16 = lane & 15, half = lane >> 4;
  v16h bq[8];
#pragma unroll
  for (int s = 0; s < 8; s++)
    bq[s] = cat16(*(const uint4*)&sQ[q16][s * 16], *(const uint4*)&sQ[q16][s * 16 + 8]);
  v2h rp[8];
#pragma unroll
  for (int c = 0; c < 8; c++) {
    rp[c][0] = (h16)sR[q16][2 * c];
    rp[c][1] = (h16)sR[q16][2 * c + 1];
  }
  const int posq = (q16 < NR) ? p0 : -1;

  float m = -INFINITY, l = 0.f;
  float acc[NR][4];
#pragma unroll
  for (int r = 0; r < NR; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

  for (int jt = lo + w * 16; jt < hi; jt += NW * 16) {
    const int pk = min(jt + q16, hi - 1);
    const uint4* kp = (const uint4*)(kc + (size_t)(pk % cap) * CELL + kvh * HD);
    uint4 kr[16];
#pragma unroll
    for (int u = 0; u < 16; u++) kr[u] = kp[u];
    uint2 vr[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int pv = min(jt + k, hi - 1);
      vr[k] = *(const uint2*)(vc + (size_t)(pv % cap) * CELL + kvh * HD + lane * 4);
    }
    v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; s++)
      c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cat16(kr[2 * s], kr[2 * s + 1]), bq[s], c);

    float sv[8], mx = -INFINITY;
    const bool needb = (posq >= 0) && (posq - (jt + 15) < WIN);
    const bool anyb = __any(needb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int pos = jt + 2 * i + half, d = posq - pos;
      const bool ok = (d >= 0) && (pos < hi) && (!a.swa || d < WIN);
      float s = c[i];
      if (anyb && ok && d < WIN) s += bias_dot(rp, bt, d);
      sv[i] = ok ? s : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    float alpha = 1.f, ps = 0.f;
    if (mn != -INFINITY) {
      alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float p = __expf(sv[i] - mn);
        ps += p;
        sP[w][2 * i + half][q16] = p;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) sP[w][2 * i + half][q16] = 0.f;
    }
    l = l * alpha + ps;
    m = mn;
    sA[w][q16] = alpha;
    cbar();
    float al[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) al[r] = sA[w][r];
#pragma unroll
    for (int r = 0; r < NR; r++) {
      acc[r][0] *= al[r]; acc[r][1] *= al[r]; acc[r][2] *= al[r]; acc[r][3] *= al[r];
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      float2 v01 = h2_to_f2(vr[k].x), v23 = h2_to_f2(vr[k].y);
      float p[NR];
      {
        float4 t4 = *(const float4*)&sP[w][k][0];
        p[0] = t4.x; p[1] = t4.y; p[2] = t4.z;
      }
#pragma unroll
      for (int r = 0; r < NR; r++) {
        acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
        acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
        acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
        acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
      }
    }
    cbar();
  }
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
#pragma unroll
  for (int r = 0; r < NR; r++)
    *(float4*)&sO[w][r][lane * 4] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  const size_t base = ((size_t)split * NKV + kvh) * 12;
  for (int idx = tid; idx < NR * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    ws_o[(base + r) * HD + dim] = o;
  }
  if (tid < NR) {
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    ws_m[base + tid] = M;
    ws_l[base + tid] = L;
  }
}


template <int NW, int NB>
__global__ __launch_bounds__(NW * 32) void attn_decode_seq(AttnArgs a) {
  constexpr int NR = 3 * NB;
  __shared__ __attribute__((aligned(16))) __half sQ[16][HD + 8];
  __shared__ float sR[16][16];
  __shared__ __attribute__((aligned(16))) float sP[NW][16][16];
  __shared__ float sA[NW][16];
  __shared__ __attribute__((aligned(16))) float sO[NW][NR][HD];
  __shared__ float sM[NW][16], sL[NW][16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int p0 = a.pos[0], pmax = a.pos[NB - 1];
  const SlotEntry* slot = a.slot;
  const __half* kc = (const __half*)slot->k;
  const __half* vc = (const __half*)slot->v;
  const int cap = slot->cap;
  const int kb = a.swa ? max(0, p0 - (WIN - 1)) : 0;
  const int lo = kb + split * a.chunk;
  const int hi = min(lo + a.chunk, pmax + 1);
  const __half* bt = (const __half*)a.bt;

  for (int r = w; r < 16; r += NW) {
    if (r < NR) {
      const int tk = r / 3, qh = r % 3, h = kvh * 3 + qh;
      const int p_tk = a.pos[tk];
      const float* aq_ = a.q + (size_t)tk * a.ldp;
      const float* ar_ = a.r + (size_t)tk * a.ldp;
      const float tau = a.swa ? 1.0f : tau_of(p_tk, a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x; x.y *= s.y; x.z *= s.z; x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
      qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      float rv = 0.f;
      if (lane < RD) rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
      float rs = wsum(rv * rv);
      float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
      if (lane < RD) sR[r][lane] = rv * rf;
    } else {
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(0.f, 0.f);
      qp[1] = __floats2half2_rn(0.f, 0.f);
      if (lane < RD) sR[r][lane] = 0.f;
    }
  }
  __syncthreads();
  const int q16 = lane & 15, half = lane >> 4;
  v2h rp[8];
#pragma unroll
  for (int c = 0; c < 8; c++) {
    rp[c][0] = (h16)sR[q16][2 * c];
    rp[c][1] = (h16)sR[q16][2 * c + 1];
  }
  const int posq = (q16 < NR) ? a.pos[q16 / 3] : -1;
  const int hi_q = posq + 1;

  float m = -INFINITY, l = 0.f;
  float acc[NR][4];
#pragma unroll
  for (int r = 0; r < NR; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

  for (int jt = lo + w * 16; jt < hi; jt += NW * 16) {
    const int pk = min(jt + q16, hi - 1);
    const uint4* kp = (const uint4*)(kc + (size_t)(pk % cap) * CELL + kvh * HD);
    uint4 kr[16];
#pragma unroll
    for (int u = 0; u < 16; u++) kr[u] = kp[u];
    v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; s++) {
      v16h bq_s = cat16(*(const uint4*)&sQ[q16][s * 16], *(const uint4*)&sQ[q16][s * 16 + 8]);
      c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cat16(kr[2 * s], kr[2 * s + 1]), bq_s, c);
    }

    uint2 vr[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int pv = min(jt + k, hi - 1);
      vr[k] = *(const uint2*)(vc + (size_t)(pv % cap) * CELL + kvh * HD + lane * 4);
    }

    float sv[8], mx = -INFINITY;
    const bool needb = (posq >= 0) && (posq - (jt + 15) < WIN);
    const bool anyb = __any(needb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int pos = jt + 2 * i + half, d = posq - pos;
      const bool ok = (posq >= 0) && (d >= 0) && (pos < hi_q) && (!a.swa || d < WIN);
      float s = c[i];
      if (anyb && ok && d < WIN) s += bias_dot(rp, bt, d);
      sv[i] = ok ? s : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    float alpha = 1.f, ps = 0.f;
    if (mn != -INFINITY) {
      alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float p = __expf(sv[i] - mn);
        ps += p;
        sP[w][2 * i + half][q16] = p;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) sP[w][2 * i + half][q16] = 0.f;
    }
    l = l * alpha + ps;
    m = mn;
    sA[w][q16] = alpha;
    cbar();
    float al[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) al[r] = sA[w][r];
#pragma unroll
    for (int r = 0; r < NR; r++) {
      acc[r][0] *= al[r]; acc[r][1] *= al[r]; acc[r][2] *= al[r]; acc[r][3] *= al[r];
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      float2 v01 = h2_to_f2(vr[k].x), v23 = h2_to_f2(vr[k].y);
      float p[NR];
      const float4* sp4 = (const float4*)&sP[w][k][0];
      {
        float4 t0 = sp4[0];
        p[0] = t0.x; p[1] = t0.y; p[2] = t0.z; p[3] = t0.w;
      }
      if constexpr (NR > 4) {
        float4 t1 = sp4[1];
        p[4] = t1.x; p[5] = t1.y;
        if constexpr (NR > 6) { p[6] = t1.z; p[7] = t1.w; }
      }
      if constexpr (NR > 8) {
        float4 t2 = sp4[2];
        p[8] = t2.x;
        if constexpr (NR > 9) { p[9] = t2.y; p[10] = t2.z; p[11] = t2.w; }
      }
      if constexpr (NR > 12) {
        float4 t3 = sp4[3];
        p[12] = t3.x; p[13] = t3.y; p[14] = t3.z;
      }
#pragma unroll
      for (int r = 0; r < NR; r++) {
        acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
        acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
        acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
        acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
      }
    }
    cbar();
  }
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
#pragma unroll
  for (int r = 0; r < NR; r++)
    *(float4*)&sO[w][r][lane * 4] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  const size_t base = ((size_t)split * NKV + kvh) * 12;
  for (int idx = tid; idx < NR * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    const int tk = r / 3, qh = r % 3;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
    ws_o[(base + qh) * HD + dim] = o;
  }
  if (tid < NR) {
    const int tk = tid / 3, qh = tid % 3;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    a.ws_m[(size_t)tk * a.ws_tok + base + qh] = M;
    a.ws_l[(size_t)tk * a.ws_tok + base + qh] = L;
  }
}


template <int NW>
__global__ __launch_bounds__(NW * 32) void attn_decode_tree(AttnArgs a, const TreeVerifyMeta* __restrict__ meta) {
  constexpr int NR = 3;
  __shared__ __attribute__((aligned(16))) __half sQ[16][HD + 8];
  __shared__ float sR[16][16];
  __shared__ __attribute__((aligned(16))) float sP[NW][16][16];
  __shared__ float sA[NW][16];
  __shared__ __attribute__((aligned(16))) float sO[NW][NR][HD];
  __shared__ float sM[NW][16], sL[NW][16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = blockIdx.x, split = blockIdx.y, tk = blockIdx.z;
  const int p0 = meta->pos[tk];
  const int root_pos = meta->root_pos[tk];
  const int* anc_dep = meta->anc_by_dep[tk];
  const SlotEntry* slot = a.slot + tk * 48;
  const float* aq_ = a.q + (size_t)tk * a.ldp;
  const float* ar_ = a.r + (size_t)tk * a.ldp;
  float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
  float* ws_m = a.ws_m + (size_t)tk * a.ws_tok;
  float* ws_l = a.ws_l + (size_t)tk * a.ws_tok;
  const __half* kc = (const __half*)slot->k;
  const __half* vc = (const __half*)slot->v;
  const int cap = slot->cap;
  const int kb = a.swa ? max(0, p0 - (WIN - 1)) : 0;
  const int lo = kb + split * a.chunk;
  const int hi = min(lo + a.chunk, p0 + 1);
  const __half* bt = (const __half*)a.bt;

  for (int r = w; r < 16; r += NW) {
    if (r < NR) {
      const int h = kvh * 3 + r;
      const float tau = a.swa ? 1.0f : tau_of(p0, a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x; x.y *= s.y; x.z *= s.z; x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
      qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      float rv = 0.f;
      if (lane < RD) rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
      float rs = wsum(rv * rv);
      float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
      if (lane < RD) sR[r][lane] = rv * rf;
    } else {
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(0.f, 0.f);
      qp[1] = __floats2half2_rn(0.f, 0.f);
      if (lane < RD) sR[r][lane] = 0.f;
    }
  }
  __syncthreads();
  const int q16 = lane & 15, half = lane >> 4;
  v16h bq[8];
#pragma unroll
  for (int s = 0; s < 8; s++)
    bq[s] = cat16(*(const uint4*)&sQ[q16][s * 16], *(const uint4*)&sQ[q16][s * 16 + 8]);
  v2h rp[8];
#pragma unroll
  for (int c = 0; c < 8; c++) {
    rp[c][0] = (h16)sR[q16][2 * c];
    rp[c][1] = (h16)sR[q16][2 * c + 1];
  }
  const int posq = (q16 < NR) ? p0 : -1;

  auto phys_pos = [&](int p) -> int {
    return (p < root_pos) ? p : (root_pos + anc_dep[p - root_pos]);
  };

  float m = -INFINITY, l = 0.f;
  float acc[NR][4];
#pragma unroll
  for (int r = 0; r < NR; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

  for (int jt = lo + w * 16; jt < hi; jt += NW * 16) {
    const int pk = min(jt + q16, hi - 1);
    const int pkp = phys_pos(pk);
    const uint4* kp = (const uint4*)(kc + (size_t)(pkp % cap) * CELL + kvh * HD);
    uint4 kr[16];
#pragma unroll
    for (int u = 0; u < 16; u++) kr[u] = kp[u];
    uint2 vr[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int pv = min(jt + k, hi - 1);
      const int pvp = phys_pos(pv);
      vr[k] = *(const uint2*)(vc + (size_t)(pvp % cap) * CELL + kvh * HD + lane * 4);
    }
    v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; s++)
      c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cat16(kr[2 * s], kr[2 * s + 1]), bq[s], c);

    float sv[8], mx = -INFINITY;
    const bool needb = (posq >= 0) && (posq - (jt + 15) < WIN);
    const bool anyb = __any(needb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int pos = jt + 2 * i + half, d = posq - pos;
      const bool ok = (d >= 0) && (pos < hi) && (!a.swa || d < WIN);
      float s = c[i];
      if (anyb && ok && d < WIN) s += bias_dot(rp, bt, d);
      sv[i] = ok ? s : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    float alpha = 1.f, ps = 0.f;
    if (mn != -INFINITY) {
      alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float p = __expf(sv[i] - mn);
        ps += p;
        sP[w][2 * i + half][q16] = p;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) sP[w][2 * i + half][q16] = 0.f;
    }
    l = l * alpha + ps;
    m = mn;
    sA[w][q16] = alpha;
    cbar();
    float al[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) al[r] = sA[w][r];
#pragma unroll
    for (int r = 0; r < NR; r++) {
      acc[r][0] *= al[r]; acc[r][1] *= al[r]; acc[r][2] *= al[r]; acc[r][3] *= al[r];
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      float2 v01 = h2_to_f2(vr[k].x), v23 = h2_to_f2(vr[k].y);
      float p[NR];
      {
        float4 t4 = *(const float4*)&sP[w][k][0];
        p[0] = t4.x; p[1] = t4.y; p[2] = t4.z;
      }
#pragma unroll
      for (int r = 0; r < NR; r++) {
        acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
        acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
        acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
        acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
      }
    }
    cbar();
  }
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
#pragma unroll
  for (int r = 0; r < NR; r++)
    *(float4*)&sO[w][r][lane * 4] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  const size_t base = ((size_t)split * NKV + kvh) * 12;
  for (int idx = tid; idx < NR * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    ws_o[(base + r) * HD + dim] = o;
  }
  if (tid < NR) {
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    ws_m[base + tid] = M;
    ws_l[base + tid] = L;
  }
}

__global__ __launch_bounds__(128) void decode_reduce(AttnArgs a) {
  __shared__ float sc[1024];
  __shared__ float sred[4], sZ;
  const int h = blockIdx.x, kvh = h / 3, r = h % 3, dim = threadIdx.x, tk = blockIdx.z;
  const float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
  const float* ws_m = a.ws_m + (size_t)tk * a.ws_tok;
  const float* ws_l = a.ws_l + (size_t)tk * a.ws_tok;
  const float sk = a.sink[tk * 24 + h];
  float mmax = sk;
  for (int s = dim; s < a.nsplit; s += 128) {
    sc[s] = ws_m[((size_t)s * NKV + kvh) * 12 + r];
    mmax = fmaxf(mmax, sc[s]);
  }
  mmax = fmaxf(mmax, __shfl_xor(mmax, 16, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 8, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 4, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 2, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 1, 32));
  if ((dim & 31) == 0) sred[dim >> 5] = mmax;
  __syncthreads();
  const float M = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
  float zp = 0.f;
  for (int s = dim; s < a.nsplit; s += 128) {
    const float ms = sc[s];
    const float e = (ms == -INFINITY) ? 0.f : __expf(ms - M);
    sc[s] = e;
    zp += e * ((ms == -INFINITY) ? 0.f : ws_l[((size_t)s * NKV + kvh) * 12 + r]);
  }
  zp = wsum(zp);
  __syncthreads();
  if ((dim & 31) == 0) sred[dim >> 5] = zp;
  __syncthreads();
  const float Z = __expf(sk - M) + sred[0] + sred[1] + sred[2] + sred[3];
  float o = 0.f;
#pragma unroll 8
  for (int s = 0; s < a.nsplit; s++) o += sc[s] * ws_o[(((size_t)s * NKV + kvh) * 12 + r) * HD + dim];
  o /= Z;
  if (a.gate) o *= 1.0f / (1.0f + __expf(-a.gate[(size_t)tk * a.ldp + (size_t)h * HD + dim]));
  a.out[(size_t)tk * 3072 + (size_t)h * HD + dim] = o;
}
}  // namespace ia


// ================================================================================================
// Prefill (T > 1): LDS-tiled f16-WMMA grouped GEMM (lab kern3.h / kern4.h `k_gemm4`), GPU-side
// expert grouping, and the WMMA flash attention (lab/attn/attn_kernels.h `attn_prefill`).
// ================================================================================================
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v16h_a16 __attribute__((ext_vector_type(16), aligned(16)));
typedef uint32_t v4u_a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

struct GP3 {
  const uint8_t* W;
  size_t wexp;
  const float* escale;
  const _Float16* ah;
  const int* actrow;
  const int* nitems;
  const int* item_e;
  const int* item_start;
  const int* item_n;
  float* out;
  _Float16* outh;
  int ldo;
  const int* postok;
  const int* pair;  // EPI 2: (token * 8 + slot) of each sorted position: deterministic, non-atomic write
  const float* posw;
  float beta, lb;
};

__device__ __forceinline__ void nib4_to_half(uint32_t n, uint32_t& a, uint32_t& b) {
  uint32_t m = n & 0x07070707u, t = (n << 4) & 0x80808080u;
  uint32_t sA = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x05000400u),
           sB = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x07000600u);
  a = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sA) | __builtin_amdgcn_perm(t, 0u, 0x050C040Cu);
  b = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sB) | __builtin_amdgcn_perm(t, 0u, 0x070C060Cu);
}
__device__ __forceinline__ v16h dq_nv16(uint32_t w0, uint32_t w1, float ds) {
  v8u r;
  uint32_t a, b;
  nib4_to_half(w0 & 0x0F0F0F0Fu, a, b); r[0] = a; r[1] = b;
  nib4_to_half(w1 & 0x0F0F0F0Fu, a, b); r[2] = a; r[3] = b;
  nib4_to_half((w0 >> 4) & 0x0F0F0F0Fu, a, b); r[4] = a; r[5] = b;
  nib4_to_half((w1 >> 4) & 0x0F0F0F0Fu, a, b); r[6] = a; r[7] = b;
  return __builtin_bit_cast(v16h, r) * (_Float16)ds;
}
__device__ __forceinline__ v16h dq_q8_16(v4u w, float d) {
  v8u r;
  uint32_t x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t u = x[i] ^ 0x80808080u;
    r[2 * i] = __builtin_amdgcn_perm(u, 0x64646464u, 0x00050004u);
    r[2 * i + 1] = __builtin_amdgcn_perm(u, 0x64646464u, 0x00070006u);
  }
  return (__builtin_bit_cast(v16h, r) - (_Float16)1152.0f) * (_Float16)d;
}

// Helpers for 32-byte (2 x 16B) 8-way XOR bank-swizzled LDS (STR = 64 -> 32,768 B exact @ BM=64, BN=64!)
__device__ __forceinline__ void st_swz32(_Float16* base, int row, int c16, v16h v) {
  const uint4* u = reinterpret_cast<const uint4*>(&v);
  *(uint4*)&base[row * 64 + (((2 * c16) ^ (row & 7)) * 8)] = u[0];
  *(uint4*)&base[row * 64 + (((2 * c16 + 1) ^ (row & 7)) * 8)] = u[1];
}
__device__ __forceinline__ v16h ld_swz32(const _Float16* base, int row, int ks) {
  const uint4 lo = *(const uint4*)&base[row * 64 + (((2 * ks) ^ (row & 7)) * 8)];
  const uint4 hi = *(const uint4*)&base[row * 64 + (((2 * ks + 1) ^ (row & 7)) * 8)];
  return ia::cat16(lo, hi);
}

// FP16 WMMA prefill router: out[T][128] = ah[T][2304] * W[128][2304]^T (priv=0, 2 WGs/CU)
__global__ __launch_bounds__(128, 2) void k_router_wmma_f16(
    const _Float16* __restrict__ w, const _Float16* __restrict__ ah, float* __restrict__ out, int T) {
  constexpr int BM = 64, BN = 64, STR = 64, NK = 2304 / 64;
  __shared__ __attribute__((aligned(16))) _Float16 Ws[2][BM * STR];
  __shared__ __attribute__((aligned(16))) _Float16 As[2][BN * STR];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4;
  const int rg = wave & 1, th = wave >> 1;
  const int t0 = blockIdx.x * BN, r0 = blockIdx.y * BM, n = min(BN, T - t0);
  if (n <= 0) return;

  const int idx0 = tid, r_0 = idx0 >> 3, c_0 = idx0 & 7;
  const int idx1 = tid + 128, r_1 = idx1 >> 3, c_1 = idx1 & 7;
  const int idx2 = tid + 256, r_2 = idx2 >> 3, c_2 = idx2 & 7;
  const int idx3 = tid + 384, r_3 = idx3 >> 3, c_3 = idx3 & 7;

  const int sw0 = r_0 * STR + ((c_0 ^ (r_0 & 7)) * 8);
  const int sw1 = r_1 * STR + ((c_1 ^ (r_1 & 7)) * 8);
  const int sw2 = r_2 * STR + ((c_2 ^ (r_2 & 7)) * 8);
  const int sw3 = r_3 * STR + ((c_3 ^ (r_3 & 7)) * 8);

  const _Float16* wp0 = w + (size_t)(r0 + r_0) * 2304 + c_0 * 8;
  const _Float16* wp1 = w + (size_t)(r0 + r_1) * 2304 + c_1 * 8;
  const _Float16* wp2 = w + (size_t)(r0 + r_2) * 2304 + c_2 * 8;
  const _Float16* wp3 = w + (size_t)(r0 + r_3) * 2304 + c_3 * 8;

  const _Float16* ap0 = ah + (size_t)(r_0 < n ? t0 + r_0 : t0) * 2304 + c_0 * 8;
  const _Float16* ap1 = ah + (size_t)(r_1 < n ? t0 + r_1 : t0) * 2304 + c_1 * 8;
  const _Float16* ap2 = ah + (size_t)(r_2 < n ? t0 + r_2 : t0) * 2304 + c_2 * 8;
  const _Float16* ap3 = ah + (size_t)(r_3 < n ? t0 + r_3 : t0) * 2304 + c_3 * 8;

  uint4 wreg0, wreg1, wreg2, wreg3, areg0, areg1, areg2, areg3;
  {
    wreg0 = *(const uint4*)wp0; wreg1 = *(const uint4*)wp1;
    wreg2 = *(const uint4*)wp2; wreg3 = *(const uint4*)wp3;
    areg0 = *(const uint4*)ap0; areg1 = *(const uint4*)ap1;
    areg2 = *(const uint4*)ap2; areg3 = *(const uint4*)ap3;
    *(uint4*)&Ws[0][sw0] = wreg0; *(uint4*)&Ws[0][sw1] = wreg1;
    *(uint4*)&Ws[0][sw2] = wreg2; *(uint4*)&Ws[0][sw3] = wreg3;
    *(uint4*)&As[0][sw0] = areg0; *(uint4*)&As[0][sw1] = areg1;
    *(uint4*)&As[0][sw2] = areg2; *(uint4*)&As[0][sw3] = areg3;
  }
  __syncthreads();

  ia::v8f facc00 = {0, 0, 0, 0, 0, 0, 0, 0}, facc01 = {0, 0, 0, 0, 0, 0, 0, 0};
  ia::v8f facc10 = {0, 0, 0, 0, 0, 0, 0, 0}, facc11 = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int kb = 0; kb < NK; ++kb) {
    const int cur = kb & 1;
    if (kb + 1 < NK) {
      const int koff = (kb + 1) * 64;
      wreg0 = *(const uint4*)(wp0 + koff); wreg1 = *(const uint4*)(wp1 + koff);
      wreg2 = *(const uint4*)(wp2 + koff); wreg3 = *(const uint4*)(wp3 + koff);
      areg0 = *(const uint4*)(ap0 + koff); areg1 = *(const uint4*)(ap1 + koff);
      areg2 = *(const uint4*)(ap2 + koff); areg3 = *(const uint4*)(ap3 + koff);
    }
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const ia::v16h bf0 = ld_swz32(&Ws[cur][0], rg * 32 + ln, ks);
      const ia::v16h bf1 = ld_swz32(&Ws[cur][0], rg * 32 + 16 + ln, ks);
      const ia::v16h a0 = ld_swz32(&As[cur][0], th * 32 + ln, ks);
      const ia::v16h a1 = ld_swz32(&As[cur][0], th * 32 + 16 + ln, ks);
      facc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf0, facc00);
      facc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf1, facc01);
      facc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf0, facc10);
      facc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf1, facc11);
    }
    if (kb + 1 < NK) {
      const int nxt = cur ^ 1;
      *(uint4*)&Ws[nxt][sw0] = wreg0; *(uint4*)&Ws[nxt][sw1] = wreg1;
      *(uint4*)&Ws[nxt][sw2] = wreg2; *(uint4*)&Ws[nxt][sw3] = wreg3;
      *(uint4*)&As[nxt][sw0] = areg0; *(uint4*)&As[nxt][sw1] = areg1;
      *(uint4*)&As[nxt][sw2] = areg2; *(uint4*)&As[nxt][sw3] = areg3;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int pl0 = th * 32 + 2 * i + hi;
    const int pl1 = th * 32 + 16 + 2 * i + hi;
    if (pl0 < n) {
      float* dst = out + (size_t)(t0 + pl0) * 128 + r0 + rg * 32 + ln;
      dst[0] = facc00[i]; dst[16] = facc01[i];
    }
    if (pl1 < n) {
      float* dst = out + (size_t)(t0 + pl1) * 128 + r0 + rg * 32 + ln;
      dst[0] = facc10[i]; dst[16] = facc11[i];
    }
  }
}

// FP16 WMMA LoopController down: g64[T][64] = norm(x, msg)[T][4608] * down_h[64][4608]^T (priv=0, 2 WGs/CU)
__device__ __forceinline__ uint4 pack_f8_sc(const float* p, float sc) {
  const float4 f0 = *(const float4*)(p + 0);
  const float4 f1 = *(const float4*)(p + 4);
  uint4 u;
  u.x = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.x * sc, f0.y * sc));
  u.y = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.z * sc, f0.w * sc));
  u.z = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.x * sc, f1.y * sc));
  u.w = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.z * sc, f1.w * sc));
  return u;
}

__global__ __launch_bounds__(128, 2) void k_ctl_down_wmma_f16(
    CtlPJob j0, CtlPJob j1, CtlPJob j2, int T, const float* __restrict__ inv_buf) {
  constexpr int BM = 64, BN = 64, STR = 64, NK = 72;
  __shared__ __attribute__((aligned(16))) _Float16 Ws[2][BM * STR];
  __shared__ __attribute__((aligned(16))) _Float16 As[2][BN * STR];
  const int job_idx = blockIdx.z;
  const CtlPJob c = (job_idx == 0) ? j0 : (job_idx == 1 ? j1 : j2);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4;
  const int rg = wave & 1, th = wave >> 1;
  const int t0 = blockIdx.x * BN, n = min(BN, T - t0);
  if (n <= 0) return;

  const _Float16* w_down = static_cast<const _Float16*>(c.down_h);
  const int inv_j0 = (job_idx > 0 && c.x == j0.x && c.ldx == j0.ldx) ? 0 : job_idx;

  const int r_0 = tid >> 3, c8_0 = (tid & 7) * 8;
  const int r_1 = (tid + 128) >> 3, c8_1 = ((tid + 128) & 7) * 8;
  const int r_2 = (tid + 256) >> 3, c8_2 = ((tid + 256) & 7) * 8;
  const int r_3 = (tid + 384) >> 3, c8_3 = ((tid + 384) & 7) * 8;

  const int sw0 = r_0 * STR + (((tid & 7) ^ (r_0 & 7)) * 8);
  const int sw1 = r_1 * STR + ((((tid + 128) & 7) ^ (r_1 & 7)) * 8);
  const int sw2 = r_2 * STR + ((((tid + 256) & 7) ^ (r_2 & 7)) * 8);
  const int sw3 = r_3 * STR + ((((tid + 384) & 7) ^ (r_3 & 7)) * 8);

  const int tc0 = min(t0 + r_0, T - 1), tc1 = min(t0 + r_1, T - 1);
  const int tc2 = min(t0 + r_2, T - 1), tc3 = min(t0 + r_3, T - 1);

  const float sc0_0 = inv_buf ? inv_buf[(size_t)(inv_j0 * 2 + 0) * T + tc0] : 1.f;
  const float sc0_1 = inv_buf ? inv_buf[(size_t)(inv_j0 * 2 + 0) * T + tc1] : 1.f;
  const float sc0_2 = inv_buf ? inv_buf[(size_t)(inv_j0 * 2 + 0) * T + tc2] : 1.f;
  const float sc0_3 = inv_buf ? inv_buf[(size_t)(inv_j0 * 2 + 0) * T + tc3] : 1.f;

  const float sc1_0 = inv_buf ? inv_buf[(size_t)(job_idx * 2 + 1) * T + tc0] : 1.f;
  const float sc1_1 = inv_buf ? inv_buf[(size_t)(job_idx * 2 + 1) * T + tc1] : 1.f;
  const float sc1_2 = inv_buf ? inv_buf[(size_t)(job_idx * 2 + 1) * T + tc2] : 1.f;
  const float sc1_3 = inv_buf ? inv_buf[(size_t)(job_idx * 2 + 1) * T + tc3] : 1.f;

  uint4 wreg0, wreg1, wreg2, wreg3, areg0, areg1, areg2, areg3;
  {
    wreg0 = *(const uint4*)(w_down + (size_t)r_0 * 4608 + c8_0);
    wreg1 = *(const uint4*)(w_down + (size_t)r_1 * 4608 + c8_1);
    wreg2 = *(const uint4*)(w_down + (size_t)r_2 * 4608 + c8_2);
    wreg3 = *(const uint4*)(w_down + (size_t)r_3 * 4608 + c8_3);
    areg0 = pack_f8_sc(c.x + (size_t)tc0 * c.ldx + c8_0, sc0_0);
    areg1 = pack_f8_sc(c.x + (size_t)tc1 * c.ldx + c8_1, sc0_1);
    areg2 = pack_f8_sc(c.x + (size_t)tc2 * c.ldx + c8_2, sc0_2);
    areg3 = pack_f8_sc(c.x + (size_t)tc3 * c.ldx + c8_3, sc0_3);
    *(uint4*)&Ws[0][sw0] = wreg0; *(uint4*)&Ws[0][sw1] = wreg1;
    *(uint4*)&Ws[0][sw2] = wreg2; *(uint4*)&Ws[0][sw3] = wreg3;
    *(uint4*)&As[0][sw0] = areg0; *(uint4*)&As[0][sw1] = areg1;
    *(uint4*)&As[0][sw2] = areg2; *(uint4*)&As[0][sw3] = areg3;
  }
  __syncthreads();

  ia::v8f facc00 = {0, 0, 0, 0, 0, 0, 0, 0}, facc01 = {0, 0, 0, 0, 0, 0, 0, 0};
  ia::v8f facc10 = {0, 0, 0, 0, 0, 0, 0, 0}, facc11 = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int kb = 0; kb < NK; ++kb) {
    const int cur = kb & 1;
    if (kb + 1 < NK) {
      const int nkb = kb + 1;
      const int koff = nkb * 64;
      const bool seg2 = (nkb >= 36);
      const float* src = seg2 ? c.msg : c.x;
      const int ld = seg2 ? c.ldm : c.ldx;
      const int k_seg = (seg2 ? (nkb - 36) : nkb) * 64;
      wreg0 = *(const uint4*)(w_down + (size_t)r_0 * 4608 + koff + c8_0);
      wreg1 = *(const uint4*)(w_down + (size_t)r_1 * 4608 + koff + c8_1);
      wreg2 = *(const uint4*)(w_down + (size_t)r_2 * 4608 + koff + c8_2);
      wreg3 = *(const uint4*)(w_down + (size_t)r_3 * 4608 + koff + c8_3);
      areg0 = pack_f8_sc(src + (size_t)tc0 * ld + k_seg + c8_0, seg2 ? sc1_0 : sc0_0);
      areg1 = pack_f8_sc(src + (size_t)tc1 * ld + k_seg + c8_1, seg2 ? sc1_1 : sc0_1);
      areg2 = pack_f8_sc(src + (size_t)tc2 * ld + k_seg + c8_2, seg2 ? sc1_2 : sc0_2);
      areg3 = pack_f8_sc(src + (size_t)tc3 * ld + k_seg + c8_3, seg2 ? sc1_3 : sc0_3);
    }
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const ia::v16h bf0 = ld_swz32(&Ws[cur][0], rg * 32 + ln, ks);
      const ia::v16h bf1 = ld_swz32(&Ws[cur][0], rg * 32 + 16 + ln, ks);
      const ia::v16h a0 = ld_swz32(&As[cur][0], th * 32 + ln, ks);
      const ia::v16h a1 = ld_swz32(&As[cur][0], th * 32 + 16 + ln, ks);
      facc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf0, facc00);
      facc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf1, facc01);
      facc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf0, facc10);
      facc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf1, facc11);
    }
    if (kb + 1 < NK) {
      const int nxt = cur ^ 1;
      *(uint4*)&Ws[nxt][sw0] = wreg0; *(uint4*)&Ws[nxt][sw1] = wreg1;
      *(uint4*)&Ws[nxt][sw2] = wreg2; *(uint4*)&Ws[nxt][sw3] = wreg3;
      *(uint4*)&As[nxt][sw0] = areg0; *(uint4*)&As[nxt][sw1] = areg1;
      *(uint4*)&As[nxt][sw2] = areg2; *(uint4*)&As[nxt][sw3] = areg3;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int pl0 = th * 32 + 2 * i + hi;
    const int pl1 = th * 32 + 16 + 2 * i + hi;
    if (pl0 < n) {
      float* dst = c.g64 + (size_t)(t0 + pl0) * 64 + rg * 32 + ln;
      dst[0] = facc00[i]; dst[16] = facc01[i];
    }
    if (pl1 < n) {
      float* dst = c.g64 + (size_t)(t0 + pl1) * 64 + rg * 32 + ln;
      dst[0] = facc10[i]; dst[16] = facc11[i];
    }
  }
}

// FP16 WMMA LoopController apply: out = x - tanhf(forget@g64)*x + tanhf(gain@g64)*msg (priv=0, 2 WGs/CU)
__global__ __launch_bounds__(128, 2) void k_ctl_apply_wmma_f16(
    CtlPJob j0, CtlPJob j1, CtlPJob j2, int T, int job_offset) {
  constexpr int BT = 64, BC = 64, STR = 64;
  __shared__ __attribute__((aligned(16))) _Float16 Wg[BC * STR];
  __shared__ __attribute__((aligned(16))) _Float16 Wf[BC * STR];
  __shared__ __attribute__((aligned(16))) _Float16 Gs[BT * STR];
  const int job_idx = blockIdx.z + job_offset;
  const CtlPJob p = (job_idx == 0) ? j0 : (job_idx == 1 ? j1 : j2);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4;
  const int rg = wave & 1, th = wave >> 1;
  const int t0 = blockIdx.x * BT, c0 = blockIdx.y * BC, n = min(BT, T - t0);
  if (n <= 0) return;

  const _Float16* gain_h = static_cast<const _Float16*>(p.gain_h);
  const _Float16* forget_h = static_cast<const _Float16*>(p.forget_h);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
    const int sw = row * STR + ((ch ^ (row & 7)) * 8);
    *(uint4*)&Wg[sw] = *(const uint4*)(gain_h + (size_t)(c0 + row) * 64 + ch * 8);
    *(uint4*)&Wf[sw] = *(const uint4*)(forget_h + (size_t)(c0 + row) * 64 + ch * 8);
    const int pos = (row < n) ? (t0 + row) : t0;
    *(uint4*)&Gs[sw] = pack_f8_sc(p.g64 + (size_t)pos * 64 + ch * 8, 1.f);
  }
  __syncthreads();

  ia::v8f ga00 = {0, 0, 0, 0, 0, 0, 0, 0}, ga01 = {0, 0, 0, 0, 0, 0, 0, 0};
  ia::v8f ga10 = {0, 0, 0, 0, 0, 0, 0, 0}, ga11 = {0, 0, 0, 0, 0, 0, 0, 0};
  ia::v8f fo00 = {0, 0, 0, 0, 0, 0, 0, 0}, fo01 = {0, 0, 0, 0, 0, 0, 0, 0};
  ia::v8f fo10 = {0, 0, 0, 0, 0, 0, 0, 0}, fo11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
  for (int ks = 0; ks < 4; ++ks) {
    const ia::v16h bg0 = ld_swz32(Wg, rg * 32 + ln, ks);
    const ia::v16h bg1 = ld_swz32(Wg, rg * 32 + 16 + ln, ks);
    const ia::v16h bf0 = ld_swz32(Wf, rg * 32 + ln, ks);
    const ia::v16h bf1 = ld_swz32(Wf, rg * 32 + 16 + ln, ks);
    const ia::v16h a0 = ld_swz32(Gs, th * 32 + ln, ks);
    const ia::v16h a1 = ld_swz32(Gs, th * 32 + 16 + ln, ks);
    ga00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, ga00);
    ga01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg1, ga01);
    ga10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg0, ga10);
    ga11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, ga11);
    fo00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf0, fo00);
    fo01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf1, fo01);
    fo10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf0, fo10);
    fo11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf1, fo11);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int pl0 = th * 32 + 2 * i + hi;
    const int pl1 = th * 32 + 16 + 2 * i + hi;
    if (pl0 < n) {
      const int row = t0 + pl0, c = c0 + rg * 32 + ln;
      const float* xp = p.x + (size_t)row * p.ldx + c;
      const float* mp = p.msg + (size_t)row * p.ldm + c;
      float* op = p.out + (size_t)row * 2304 + c;
      const float x0 = xp[0], m0 = mp[0], x1 = xp[16], m1 = mp[16];
      op[0]  = x0 - tanhf(fo00[i]) * x0 + tanhf(ga00[i]) * m0;
      op[16] = x1 - tanhf(fo01[i]) * x1 + tanhf(ga01[i]) * m1;
    }
    if (pl1 < n) {
      const int row = t0 + pl1, c = c0 + rg * 32 + ln;
      const float* xp = p.x + (size_t)row * p.ldx + c;
      const float* mp = p.msg + (size_t)row * p.ldm + c;
      float* op = p.out + (size_t)row * 2304 + c;
      const float x0 = xp[0], m0 = mp[0], x1 = xp[16], m1 = mp[16];
      op[0]  = x0 - tanhf(fo10[i]) * x0 + tanhf(ga10[i]) * m0;
      op[16] = x1 - tanhf(fo11[i]) * x1 + tanhf(ga11[i]) * m1;
    }
  }
}

// Legacy unswizzled k_gemm4 retained for INKLING2_FAST_WMMA_P=0 fallback
template <int FMT, int EPI, int BN, int K, int RG, bool DIRECT = false>
__global__ void __launch_bounds__(64 * RG) k_gemm4(GP3 p, int rgn, int direct_ntok = 0) {
  constexpr int FF = 1152, STR = 72, NT = 64 * RG, BM = 32 * RG, TTW = BN / 32, NK = K / 64,
                NCH = (BN * 8 + NT - 1) / NT;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ _Float16 Ws[2][BM * STR];
  __shared__ _Float16 As[2][BN * STR];
  const int total = DIRECT ? (((direct_ntok + BN - 1) / BN) * rgn) : (*p.nitems * rgn);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4,
            rg = wave % RG, th = wave / RG;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = DIRECT ? 0 : p.item_e[item];
    const int start = DIRECT ? (item * BN) : p.item_start[item];
    const int n = DIRECT ? min(BN, direct_ntok - start) : p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    int wr = tid >> 1, wh = tid & 1, srow;
    if (EPI == 1) {
      int h2 = wr >> 5, sub = (wr >> 4) & 1, r = wr & 15;
      srow = (sub ? FF : 0) + rgi * (16 * RG) + h2 * 16 + r;
    } else {
      srow = rgi * BM + wr;
    }
    const uint8_t* wp = We + (size_t)srow * RB;
    uint32_t raw[9];
    v4u areg[NCH];
    const _Float16* ap[NCH];
    int arow_l[NCH];
    bool aok[NCH];
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      int idx = tid + NT * i, row = idx >> 3, ch = idx & 7;
      aok[i] = idx < BN * 8;
      arow_l[i] = row * STR + ch * 8;
      int pos = row < n ? start + row : start;
      int ar = p.actrow ? p.actrow[pos] : pos;
      ap[i] = p.ah + (size_t)ar * K + ch * 8;
    }
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x; raw[2] = q.y; raw[3] = q.z; raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x; raw[2] = a.y; raw[3] = a.z; raw[4] = a.w;
        raw[5] = c.x; raw[6] = c.y; raw[7] = c.z; raw[8] = c.w;
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i]) areg[i] = *(const v4u*)(ap[i] + kb * 64);
    };
    auto sstore = [&](int buf) {
      _Float16* dst = &Ws[buf][wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) = dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) = dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i]) *(v4u_a16*)&As[buf][arow_l[i]] = areg[i];
    };
    v8f facc[TTW][2];
#pragma unroll
    for (int t = 0; t < TTW; t++) {
      facc[t][0] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      facc[t][1] = facc[t][0];
    }
    gload(0);
    sstore(0);
    __syncthreads();
    for (int kb = 0; kb < NK; kb++) {
      int cur = kb & 1;
      if (kb + 1 < NK) gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2];
#pragma unroll
        for (int r = 0; r < 2; r++) bf[r] = *(const v16h_a16*)&Ws[cur][(rg * 32 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < TTW; t++) {
          v16h a = *(const v16h_a16*)&As[cur][(th * (BN / 2) + 16 * t + ln) * STR + ks * 16];
#pragma unroll
          for (int r = 0; r < 2; r++)
            facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bf[r], facc[t][r]);
        }
      }
      if (kb + 1 < NK) sstore(cur ^ 1);
      __syncthreads();
    }
    float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < TTW; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int pl = th * (BN / 2) + 16 * t + 2 * i + hi;
        if (pl >= n) continue;
        int pd = start + pl;
        if (EPI == 0) {
          int row = rgi * BM + rg * 32 + ln;
          p.out[(size_t)pd * p.ldo + row] = facc[t][0][i];
          p.out[(size_t)pd * p.ldo + row + 16] = facc[t][1][i];
        } else if (EPI == 1) {
          int j = rgi * (16 * RG) + rg * 16 + ln;
          p.outh[(size_t)pd * FF + j] =
              (_Float16)situ(facc[t][0][i] * esc, facc[t][1][i] * esc, p.beta, p.lb);
        } else {
          float w = p.posw[pd] * esc;
          size_t o = (size_t)p.pair[pd] * p.ldo;
          int row = rgi * BM + rg * 32 + ln;
          p.out[o + row] = w * facc[t][0][i];
          p.out[o + row + 16] = w * facc[t][1][i];
        }
      }
    __syncthreads();
  }
}

// High-occupancy XOR-swizzled STR=64 WMMA kernel:
// - RG=2, BN=64 -> 32,768 B LDS (2 WGs/CU, 4 WGs/WGP!) + unroll(1) ks -> <=128 VGPRs
// - EPI==2 reuses smem as float Es[BN][BM] for 128-byte coalesced float4 stores into ye
// - MULTI==true fuses up to 5 contiguous dense matrices sharing the same activation ah[T][K]
template <int FMT, int EPI, int BN, int K, int RG, bool DIRECT = false, bool MULTI = false>
__global__ void __launch_bounds__(64 * RG, RG == 2 ? 2 : 1)
    k_gemm4_xor(GP3 p, int rgn, int direct_ntok = 0, DenseMultiSpec ms = {}) {
  constexpr int FF = 1152, STR = 64, NT = 64 * RG, BM = 32 * RG, TTW = BN / 32, NK = K / 64,
                NCH = (BN * 8 + NT - 1) / NT;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ union {
    struct {
      _Float16 Ws[2][BM * STR];
      _Float16 As[2][BN * STR];
    } gemm;
    float Es[BN][BM];
  } smem;
  const int eff_rgn = MULTI ? ms.tot_rgn : rgn;
  const int total = DIRECT ? (((direct_ntok + BN - 1) / BN) * eff_rgn) : (*p.nitems * eff_rgn);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4,
            rg = wave % RG, th = wave / RG;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / eff_rgn, rgi_all = unit % eff_rgn;
    const uint8_t* Wbase = p.W;
    float* out_ptr = p.out;
    int ldo_val = p.ldo;
    int rgi = rgi_all;
    if (MULTI) {
      int mi = 0;
      while (mi + 1 < ms.n && rgi_all >= ms.cum_rgn[mi + 1]) ++mi;
      Wbase = static_cast<const uint8_t*>(ms.w[mi]);
      out_ptr = ms.out[mi];
      ldo_val = ms.m[mi];
      rgi = rgi_all - ms.cum_rgn[mi];
    }
    const int e = (DIRECT || MULTI) ? 0 : p.item_e[item];
    const int start = (DIRECT || MULTI) ? (item * BN) : p.item_start[item];
    const int n = (DIRECT || MULTI) ? min(BN, direct_ntok - start) : p.item_n[item];
    const uint8_t* We = Wbase + (size_t)e * p.wexp;
    int wr = tid >> 1, wh = tid & 1, srow;
    if (EPI == 1) {
      int h2 = wr >> 5, sub = (wr >> 4) & 1, r = wr & 15;
      srow = (sub ? FF : 0) + rgi * (16 * RG) + h2 * 16 + r;
    } else {
      srow = rgi * BM + wr;
    }
    const uint8_t* wp = We + (size_t)srow * RB;
    uint32_t raw[9];
    v4u areg[NCH];
    const _Float16* ap[NCH];
    int arow_l[NCH];
    bool aok[NCH];
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      int idx = tid + NT * i, row = idx >> 3, ch = idx & 7;
      aok[i] = idx < BN * 8;
      arow_l[i] = row * 64 + ((ch ^ (row & 7)) * 8);
      int pos = row < n ? start + row : start;
      int ar = p.actrow ? p.actrow[pos] : pos;
      ap[i] = p.ah + (size_t)ar * K + ch * 8;
    }
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x; raw[2] = q.y; raw[3] = q.z; raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x; raw[2] = a.y; raw[3] = a.z; raw[4] = a.w;
        raw[5] = c.x; raw[6] = c.y; raw[7] = c.z; raw[8] = c.w;
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i]) areg[i] = *(const v4u*)(ap[i] + kb * 64);
    };
    auto sstore = [&](int buf) {
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          st_swz32(&smem.gemm.Ws[buf][0], wr, 2 * wh + s2,
                   dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds));
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        st_swz32(&smem.gemm.Ws[buf][0], wr, 2 * wh + 0,
                 dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d));
        st_swz32(&smem.gemm.Ws[buf][0], wr, 2 * wh + 1,
                 dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d));
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i]) *(v4u_a16*)&smem.gemm.As[buf][arow_l[i]] = areg[i];
    };
    v8f facc[TTW][2];
#pragma unroll
    for (int t = 0; t < TTW; t++) {
      facc[t][0] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      facc[t][1] = facc[t][0];
    }
    gload(0);
    sstore(0);
    __syncthreads();
    for (int kb = 0; kb < NK; kb++) {
      int cur = kb & 1;
      if (kb + 1 < NK) gload(kb + 1);
#pragma unroll 1
      for (int ks = 0; ks < 4; ks++) {
        v16h bf0 = ld_swz32(&smem.gemm.Ws[cur][0], rg * 32 + ln, ks);
        v16h bf1 = ld_swz32(&smem.gemm.Ws[cur][0], rg * 32 + 16 + ln, ks);
#pragma unroll
        for (int t = 0; t < TTW; t++) {
          v16h a = ld_swz32(&smem.gemm.As[cur][0], th * (BN / 2) + 16 * t + ln, ks);
          facc[t][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bf0, facc[t][0]);
          facc[t][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bf1, facc[t][1]);
        }
      }
      if (kb + 1 < NK) sstore(cur ^ 1);
      __syncthreads();
    }
    float esc = p.escale ? p.escale[e] : 1.f;
    if (EPI == 2) {
#pragma unroll
      for (int t = 0; t < TTW; t++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          int pl = th * (BN / 2) + 16 * t + 2 * i + hi;
          if (pl < n) {
            int pd = start + pl;
            float w = p.posw[pd] * esc;
            smem.Es[pl][rg * 32 + ln] = w * facc[t][0][i];
            smem.Es[pl][rg * 32 + ln + 16] = w * facc[t][1][i];
          }
        }
      __syncthreads();
      constexpr int F4_PER_ROW = BM / 4;
      for (int pl = tid / F4_PER_ROW; pl < n; pl += NT / F4_PER_ROW) {
        const int r4 = (tid % F4_PER_ROW) * 4;
        const int pd = start + pl;
        float* dst = out_ptr + (size_t)p.pair[pd] * ldo_val + rgi * BM + r4;
        *(float4*)dst = *(const float4*)&smem.Es[pl][r4];
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int t = 0; t < TTW; t++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          int pl = th * (BN / 2) + 16 * t + 2 * i + hi;
          if (pl >= n) continue;
          int pd = start + pl;
          if (EPI == 0) {
            int row = rgi * BM + rg * 32 + ln;
            out_ptr[(size_t)pd * ldo_val + row] = facc[t][0][i];
            out_ptr[(size_t)pd * ldo_val + row + 16] = facc[t][1][i];
          } else {
            int j = rgi * (16 * RG) + rg * 16 + ln;
            p.outh[(size_t)pd * FF + j] =
                (_Float16)situ(facc[t][0][i] * esc, facc[t][1][i] * esc, p.beta, p.lb);
          }
        }
      __syncthreads();
    }
  }
}

// Helpers for 16-byte (8-half) XOR bank-swizzled LDS with STR = 32 (BK = 32)
__device__ __forceinline__ void st_swz16_bk32(_Float16* base, int row, int s2, v16h v) {
  const uint4* u = reinterpret_cast<const uint4*>(&v);
  const int sw = (row >> 1) & 3;
  *(uint4*)&base[row * 32 + (((2 * s2) ^ sw) * 8)] = u[0];
  *(uint4*)&base[row * 32 + (((2 * s2 + 1) ^ sw) * 8)] = u[1];
}

// High-occupancy BK=32 XOR-swizzled WMMA kernel: 8 waves (256 threads), RG=4 (BM=128), BN=64 or 32
// 24,576 B (BN=64) / 20,480 B (BN=32) LDS -> 2 WGs/CU (16 waves/CU), unrolled ks=0..1, vg <= 128
template <int FMT, int EPI, int BN, int K, bool DIRECT = false, bool MULTI = false>
__global__ void __launch_bounds__(256, 2)
    k_gemm_bk32_m128_n64(GP3 p, int rgn, int direct_ntok = 0, DenseMultiSpec ms = {}, int rgi_major = 1) {
  static_assert(BN == 64 || BN == 32, "BK32 m128 supports BN=64 or 32");
  constexpr int FF = 1152, STR = 32, NT = 256, RG = 4, BM = 128, TTW = BN / 32, NK = K / 32;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ __attribute__((aligned(16))) _Float16 Ws[2][BM * STR];
  __shared__ __attribute__((aligned(16))) _Float16 As[2][BN * STR];
  const int eff_rgn = MULTI ? ms.tot_rgn : rgn;
  const int total = DIRECT ? (((direct_ntok + BN - 1) / BN) * eff_rgn) : (*p.nitems * eff_rgn);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4,
            rg = wave & 3, th = wave >> 2;
  const int wr = tid >> 1, s2 = tid & 1;
  const int arow = tid >> 2, c8 = tid & 3;
  const int lsw = (ln >> 1) & 3;
  const int sw0 = (0 ^ lsw) * 8, sw1 = (1 ^ lsw) * 8, sw2 = (2 ^ lsw) * 8, sw3 = (3 ^ lsw) * 8;
  const int w_r_base = rg * 32 + ln;
  const int a_r_base = th * (BN / 2) + ln;
  const int arow_swz = arow * 32 + ((c8 ^ ((arow >> 1) & 3)) * 8);

  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int u_s = __builtin_amdgcn_readfirstlane(unit);
    int item, rgi_all;
    if ((DIRECT || MULTI) && rgi_major) {
      const int nt_tiles = (direct_ntok + BN - 1) / BN;
      rgi_all = u_s / nt_tiles;
      item = u_s % nt_tiles;
    } else {
      item = u_s / eff_rgn;
      rgi_all = u_s % eff_rgn;
    }
    const uint8_t* Wbase = p.W;
    float* out_ptr = p.out;
    int ldo_val = p.ldo;
    int rgi = rgi_all;
    if (MULTI) {
      int mi = 0;
      while (mi + 1 < ms.n && rgi_all >= ms.cum_rgn[mi + 1]) ++mi;
      Wbase = static_cast<const uint8_t*>(ms.w[mi]);
      out_ptr = ms.out[mi];
      ldo_val = ms.m[mi];
      rgi = rgi_all - ms.cum_rgn[mi];
    }
    const int e = (DIRECT || MULTI) ? 0 : p.item_e[item];
    const int start = (DIRECT || MULTI) ? (item * BN) : p.item_start[item];
    const int n = (DIRECT || MULTI) ? min(BN, direct_ntok - start) : p.item_n[item];
    if (n <= 0) continue;
    const uint8_t* We = Wbase + (size_t)e * p.wexp;
    int srow;
    if (EPI == 1) {
      int h2 = wr >> 5, sub = (wr >> 4) & 1, r = wr & 15;
      srow = (sub ? FF : 0) + rgi * 64 + h2 * 16 + r;
    } else {
      srow = rgi * BM + wr;
    }
    const uint8_t* wp = We + (size_t)srow * RB;
    const bool a_active = (BN == 64) ? true : (tid < 128);
    const _Float16* ap = nullptr;
    if (a_active) {
      int pos = (arow < n) ? (start + arow) : start;
      int ar = p.actrow ? p.actrow[pos] : pos;
      ap = p.ah + (size_t)ar * K + c8 * 8;
    }
    uint16_t d_q8 = 0;
    v4u q_q8{};
    uint8_t sc_nv = 0;
    v2u_a4 q_nv{};
    v4u areg{};
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const int sb = kb >> 1, h32 = kb & 1;
        const uint8_t* b = wp + (size_t)sb * 36;
        sc_nv = b[2 * h32 + s2];
        q_nv = *(const v2u_a4*)(b + 4 + 16 * h32 + 8 * s2);
      } else {
        const uint8_t* b = wp + (size_t)kb * 34;
        d_q8 = *(const uint16_t*)b;
        q_q8 = *(const v4u_a2*)(b + 2 + 16 * s2);
      }
      if (a_active) areg = *(const v4u*)(ap + kb * 32);
    };
    auto sstore = [&](int buf) {
      if (FMT == FMT_NVFP4) {
        st_swz16_bk32(&Ws[buf][0], wr, s2, dq_nv16(q_nv[0], q_nv[1], ue4m3(sc_nv)));
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)d_q8));
        st_swz16_bk32(&Ws[buf][0], wr, s2, dq_q8_16(q_q8, d));
      }
      if (a_active) *(v4u_a16*)&As[buf][arow_swz] = areg;
    };
    v8f facc[TTW][2];
#pragma unroll
    for (int t = 0; t < TTW; ++t) {
      facc[t][0] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      facc[t][1] = facc[t][0];
    }
    gload(0);
    sstore(0);
    __syncthreads();
    const bool do_th = (th * (BN / 2) < n);
    for (int kb = 0; kb < NK; ++kb) {
      const int cur = kb & 1;
      if (kb + 1 < NK) gload(kb + 1);
      if (do_th) {
        auto ld_b = [&](int ks, int off_r) __attribute__((always_inline)) {
          const int c_lo = ks ? sw2 : sw0, c_hi = ks ? sw3 : sw1;
          return ia::cat16(*(const uint4*)&Ws[cur][(w_r_base + off_r) * 32 + c_lo],
                           *(const uint4*)&Ws[cur][(w_r_base + off_r) * 32 + c_hi]);
        };
        auto ld_a = [&](int ks, int t) __attribute__((always_inline)) {
          const int c_lo = ks ? sw2 : sw0, c_hi = ks ? sw3 : sw1;
          const int ar_idx = (a_r_base + 16 * t) * 32;
          return ia::cat16(*(const uint4*)&As[cur][ar_idx + c_lo],
                           *(const uint4*)&As[cur][ar_idx + c_hi]);
        };
        v16h a0[TTW];
#pragma unroll
        for (int t = 0; t < TTW; ++t) a0[t] = ld_a(0, t);
        v16h bf0 = ld_b(0, 0), bf1 = ld_b(0, 16);
#pragma unroll
        for (int t = 0; t < TTW; ++t) facc[t][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[t], bf0, facc[t][0]);
        __builtin_amdgcn_sched_barrier(0);
        bf0 = ld_b(1, 0);
#pragma unroll
        for (int t = 0; t < TTW; ++t) facc[t][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[t], bf1, facc[t][1]);
        __builtin_amdgcn_sched_barrier(0);
        bf1 = ld_b(1, 16);
#pragma unroll
        for (int t = 0; t < TTW; ++t) a0[t] = ld_a(1, t);
#pragma unroll
        for (int t = 0; t < TTW; ++t) {
          facc[t][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[t], bf0, facc[t][0]);
          facc[t][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[t], bf1, facc[t][1]);
        }
      }
      if (kb + 1 < NK) sstore(cur ^ 1);
      __syncthreads();
    }
    if (do_th) {
      const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
      for (int t = 0; t < TTW; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int pl = th * (BN / 2) + 16 * t + 2 * i + hi;
          if (pl >= n) continue;
          const int pd = start + pl;
          if (EPI == 0) {
            const int row = rgi * BM + rg * 32 + ln;
            out_ptr[(size_t)pd * ldo_val + row] = facc[t][0][i];
            out_ptr[(size_t)pd * ldo_val + row + 16] = facc[t][1][i];
          } else if (EPI == 1) {
            const int j = rgi * 64 + rg * 16 + ln;
            p.outh[(size_t)pd * FF + j] =
                (_Float16)situ(facc[t][0][i] * esc, facc[t][1][i] * esc, p.beta, p.lb);
          } else {
            const float w = p.posw[pd] * esc;
            const size_t o = (size_t)p.pair[pd] * ldo_val;
            const int row = rgi * BM + rg * 32 + ln;
            out_ptr[o + row] = w * facc[t][0][i];
            out_ptr[o + row + 16] = w * facc[t][1][i];
          }
        }
    }
    __syncthreads();
  }
}

// High-occupancy BK=32 Generalized 128x128 WMMA kernel (FMT in {Q8, NVFP4}, EPI in {0, 1, 2})
// 32,768 B LDS exact -> 2 WGs/CU (16 waves/CU), sched_barrier + readfirstlane -> vg <= 192
template <int FMT, int EPI, int K, bool DIRECT = false, bool MULTI = false>
__global__ void __launch_bounds__(256, 2)
    k_gemm_bk32_m128_n128(GP3 p, int rgn, int direct_ntok = 0, DenseMultiSpec ms = {}, int rgi_major = 1) {
  constexpr int FF = 1152, STR = 32, BM = 128, BN = 128, NK = K / 32;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ __attribute__((aligned(16))) _Float16 Ws[2][BM * STR];
  __shared__ __attribute__((aligned(16))) _Float16 As[2][BN * STR];
  const int eff_rgn = MULTI ? ms.tot_rgn : rgn;
  const int total = DIRECT ? (((direct_ntok + BN - 1) / BN) * eff_rgn) : (*p.nitems * eff_rgn);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4,
            rg = wave & 1, th = wave >> 1;
  const int wr = tid >> 1, s2 = tid & 1;
  const int arow0 = tid >> 2, c8 = tid & 3;
  const int lsw = (ln >> 1) & 3;
  const int sw0 = (0 ^ lsw) * 8, sw1 = (1 ^ lsw) * 8, sw2 = (2 ^ lsw) * 8, sw3 = (3 ^ lsw) * 8;
  const int w_r_base = rg * 64 + ln;
  const int a_r_base = th * 32 + ln;
  const int arow0_swz = arow0 * 32 + ((c8 ^ ((arow0 >> 1) & 3)) * 8);
  const int arow1_swz = arow0_swz + 64 * 32;

  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int u_s = __builtin_amdgcn_readfirstlane(unit);
    int item, rgi_all;
    if ((DIRECT || MULTI) && rgi_major) {
      const int nt_tiles = (direct_ntok + BN - 1) / BN;
      rgi_all = u_s / nt_tiles;
      item = u_s % nt_tiles;
    } else {
      item = u_s / eff_rgn;
      rgi_all = u_s % eff_rgn;
    }
    int mi = 0;
    if (MULTI) {
      while (mi + 1 < ms.n && rgi_all >= ms.cum_rgn[mi + 1]) ++mi;
      mi = __builtin_amdgcn_readfirstlane(mi);
    }
    const uint8_t* Wbase = MULTI ? static_cast<const uint8_t*>(ms.w[mi]) : p.W;
    float* out_ptr = MULTI ? ms.out[mi] : p.out;
    const int ldo_val = __builtin_amdgcn_readfirstlane(MULTI ? ms.m[mi] : p.ldo);
    const int rgi = __builtin_amdgcn_readfirstlane(MULTI ? (rgi_all - ms.cum_rgn[mi]) : rgi_all);
    const int e = __builtin_amdgcn_readfirstlane((DIRECT || MULTI) ? 0 : p.item_e[item]);
    const int start = __builtin_amdgcn_readfirstlane((DIRECT || MULTI) ? (item * BN) : p.item_start[item]);
    const int n = __builtin_amdgcn_readfirstlane((DIRECT || MULTI) ? min(BN, direct_ntok - start) : p.item_n[item]);
    if (n <= 0) continue;
    int srow;
    if (EPI == 1) {
      const int rg_w = wr >> 6, sub = (wr >> 5) & 1, r32 = wr & 31;
      srow = (sub ? FF : 0) + rgi * 64 + rg_w * 32 + r32;
    } else {
      srow = rgi * BM + wr;
    }
    const uint8_t* wp = Wbase + (size_t)e * p.wexp + (size_t)srow * RB;
    const int pos0 = (arow0 < n) ? (start + arow0) : start;
    const int pos1 = (arow0 + 64 < n) ? (start + arow0 + 64) : start;
    const _Float16* ap0 = p.ah + (size_t)(p.actrow ? p.actrow[pos0] : pos0) * K + c8 * 8;
    const _Float16* ap1 = p.ah + (size_t)(p.actrow ? p.actrow[pos1] : pos1) * K + c8 * 8;

    uint16_t d_q8 = 0;
    v4u q_q8{};
    uint8_t sc_nv = 0;
    v2u_a4 q_nv{};
    v4u areg0{}, areg1{};
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const int sb = kb >> 1, h32 = kb & 1;
        const uint8_t* b = wp + (size_t)sb * 36;
        sc_nv = b[2 * h32 + s2];
        q_nv = *(const v2u_a4*)(b + 4 + 16 * h32 + 8 * s2);
      } else {
        const uint8_t* b = wp + (size_t)kb * 34;
        d_q8 = *(const uint16_t*)b;
        q_q8 = *(const v4u_a2*)(b + 2 + 16 * s2);
      }
      areg0 = *(const v4u*)(ap0 + kb * 32);
      areg1 = *(const v4u*)(ap1 + kb * 32);
    };
    auto sstore = [&](int buf) {
      if (FMT == FMT_NVFP4) {
        st_swz16_bk32(&Ws[buf][0], wr, s2, dq_nv16(q_nv[0], q_nv[1], ue4m3(sc_nv)));
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)d_q8));
        st_swz16_bk32(&Ws[buf][0], wr, s2, dq_q8_16(q_q8, d));
      }
      *(v4u_a16*)&As[buf][arow0_swz] = areg0;
      *(v4u_a16*)&As[buf][arow1_swz] = areg1;
    };
    v8f facc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int r = 0; r < 4; ++r) facc[t][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    gload(0);
    sstore(0);
    __syncthreads();
    const bool do_th = (th * 32 < n);
    for (int kb = 0; kb < NK; ++kb) {
      const int cur = kb & 1;
      if (kb + 1 < NK) gload(kb + 1);
      if (do_th) {
        auto ld_b_slot = [&](int ks, int sl) __attribute__((always_inline)) {
          const int c_lo = ks ? sw2 : sw0, c_hi = ks ? sw3 : sw1;
          const int off_r = (EPI == 1) ? ((sl & 1 ? 32 : 0) + (sl >> 1) * 16) : (sl * 16);
          return ia::cat16(*(const uint4*)&Ws[cur][(w_r_base + off_r) * 32 + c_lo],
                           *(const uint4*)&Ws[cur][(w_r_base + off_r) * 32 + c_hi]);
        };
        auto ld_a_slot = [&](int ks, int tr) __attribute__((always_inline)) {
          const int c_lo = ks ? sw2 : sw0, c_hi = ks ? sw3 : sw1;
          return ia::cat16(*(const uint4*)&As[cur][(a_r_base + 16 * tr) * 32 + c_lo],
                           *(const uint4*)&As[cur][(a_r_base + 16 * tr) * 32 + c_hi]);
        };
        v16h a0 = ld_a_slot(0, 0), a1 = ld_a_slot(0, 1);
        v16h b0 = ld_b_slot(0, 0), b1 = ld_b_slot(0, 1), b2 = ld_b_slot(0, 2), b3 = ld_b_slot(0, 3);
        facc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, facc[0][0]);
        facc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, facc[1][0]);
        facc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, facc[0][1]);
        facc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, facc[1][1]);
        __builtin_amdgcn_sched_barrier(0);
        b0 = ld_b_slot(1, 0);
        b1 = ld_b_slot(1, 1);
        facc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, facc[0][2]);
        facc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, facc[1][2]);
        facc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, facc[0][3]);
        facc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, facc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        a0 = ld_a_slot(1, 0);
        a1 = ld_a_slot(1, 1);
        b2 = ld_b_slot(1, 2);
        b3 = ld_b_slot(1, 3);
        facc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, facc[0][0]);
        facc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, facc[1][0]);
        facc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, facc[0][1]);
        facc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, facc[1][1]);
        facc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, facc[0][2]);
        facc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, facc[1][2]);
        facc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, facc[0][3]);
        facc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, facc[1][3]);
      }
      if (kb + 1 < NK) sstore(cur ^ 1);
      __syncthreads();
    }
    if (do_th) {
      const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int pl = th * 32 + 16 * t + 2 * i + hi;
          if (pl >= n) continue;
          const int pd = start + pl;
          if (EPI == 0) {
            float* dst = out_ptr + (size_t)pd * ldo_val + rgi * 128 + rg * 64 + ln;
#pragma unroll
            for (int r = 0; r < 4; ++r) dst[16 * r] = facc[t][r][i];
          } else if (EPI == 1) {
#pragma unroll
            for (int r2 = 0; r2 < 2; ++r2) {
              const int j = rgi * 64 + rg * 32 + 16 * r2 + ln;
              p.outh[(size_t)pd * FF + j] =
                  (_Float16)situ(facc[t][2 * r2][i] * esc, facc[t][2 * r2 + 1][i] * esc, p.beta, p.lb);
            }
          } else {
            const float w = p.posw[pd] * esc;
            float* dst = out_ptr + (size_t)p.pair[pd] * ldo_val + rgi * 128 + rg * 64 + ln;
#pragma unroll
            for (int r = 0; r < 4; ++r) dst[16 * r] = w * facc[t][r][i];
          }
        }
    }
    __syncthreads();
  }
}

// Tail BN=16 MoE WMMA kernel (2 waves = 64 threads, 20,480 B LDS -> 3 WGs/CU, BM=32 gate+up / 64 down)
template <int FMT, int EPI, int K>
__global__ void __launch_bounds__(64, 3) k_gemm4_n16(GP3 p, int rgn) {
  constexpr int FF = 1152, BM = 64, BN = 16, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ union {
    struct {
      _Float16 Ws[2][BM * 64];
      _Float16 As[2][BN * 64];
    } gemm;
    float Es[BN][BM];
  } smem;
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item], n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    int srow;
    if (EPI == 1) {
      int sub = tid >> 5, r = tid & 31;
      srow = (sub ? FF : 0) + rgi * 32 + r;
    } else {
      srow = rgi * 64 + tid;
    }
    const uint8_t* wp = We + (size_t)srow * RB;
    uint32_t raw0[5], raw1[5];
    v4u areg[2];
    const _Float16* ap[2];
    int arow_l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int idx = tid + 64 * i, row = idx >> 3, ch = idx & 7;
      arow_l[i] = row * 64 + ((ch ^ (row & 7)) * 8);
      int pos = row < n ? start + row : start;
      int ar = p.actrow ? p.actrow[pos] : pos;
      ap[i] = p.ah + (size_t)ar * K + ch * 8;
    }
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw0[0] = *(const uint32_t*)b;
        v4u q0 = *(const v4u_a4*)(b + 4);
        v4u q1 = *(const v4u_a4*)(b + 20);
        raw0[1] = q0.x; raw0[2] = q0.y; raw0[3] = q0.z; raw0[4] = q0.w;
        raw1[1] = q1.x; raw1[2] = q1.y; raw1[3] = q1.z; raw1[4] = q1.w;
      } else {
        const uint8_t* b0 = wp + (size_t)(2 * kb) * 34;
        const uint8_t* b1 = b0 + 34;
        raw0[0] = *(const uint16_t*)b0;
        raw1[0] = *(const uint16_t*)b1;
        v4u a0 = *(const v4u_a2*)(b0 + 2), c0 = *(const v4u_a2*)(b0 + 18);
        v4u a1 = *(const v4u_a2*)(b1 + 2), c1 = *(const v4u_a2*)(b1 + 18);
        raw0[1] = a0.x; raw0[2] = a0.y; raw0[3] = a0.z; raw0[4] = a0.w;
        raw1[1] = c0.x; raw1[2] = c0.y; raw1[3] = c0.z; raw1[4] = c0.w;
        // store second block in raw1[0] + reuse below by loading second block carefully
        // wait: reuse raw0/raw1 cleanly with 2 extra uint32 for hi/lo Q8
      }
      areg[0] = *(const v4u*)(ap[0] + kb * 64);
      areg[1] = *(const v4u*)(ap[1] + kb * 64);
    };
    uint32_t q8_extra[8];
    auto gload_all = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        gload(kb);
      } else {
        const uint8_t* b0 = wp + (size_t)(2 * kb) * 34;
        const uint8_t* b1 = b0 + 34;
        raw0[0] = *(const uint16_t*)b0;
        raw1[0] = *(const uint16_t*)b1;
        v4u a0 = *(const v4u_a2*)(b0 + 2), c0 = *(const v4u_a2*)(b0 + 18);
        v4u a1 = *(const v4u_a2*)(b1 + 2), c1 = *(const v4u_a2*)(b1 + 18);
        raw0[1] = a0.x; raw0[2] = a0.y; raw0[3] = a0.z; raw0[4] = a0.w;
        raw1[1] = c0.x; raw1[2] = c0.y; raw1[3] = c0.z; raw1[4] = c0.w;
        q8_extra[0] = a1.x; q8_extra[1] = a1.y; q8_extra[2] = a1.z; q8_extra[3] = a1.w;
        q8_extra[4] = c1.x; q8_extra[5] = c1.y; q8_extra[6] = c1.z; q8_extra[7] = c1.w;
        areg[0] = *(const v4u*)(ap[0] + kb * 64);
        areg[1] = *(const v4u*)(ap[1] + kb * 64);
      }
    };
    auto sstore = [&](int buf) {
      if (FMT == FMT_NVFP4) {
        for (int wv = 0; wv < 2; ++wv) {
          const uint32_t* q = (wv == 0) ? raw0 : raw1;
#pragma unroll
          for (int s2 = 0; s2 < 2; ++s2) {
            float ds = ue4m3((raw0[0] >> (16 * wv + 8 * s2)) & 0xFFu);
            st_swz32(&smem.gemm.Ws[buf][0], tid, 2 * wv + s2, dq_nv16(q[1 + 2 * s2], q[2 + 2 * s2], ds));
          }
        }
      } else {
        float d0 = __half2float(__ushort_as_half((unsigned short)raw0[0]));
        float d1 = __half2float(__ushort_as_half((unsigned short)raw1[0]));
        st_swz32(&smem.gemm.Ws[buf][0], tid, 0, dq_q8_16((v4u){raw0[1], raw0[2], raw0[3], raw0[4]}, d0));
        st_swz32(&smem.gemm.Ws[buf][0], tid, 1, dq_q8_16((v4u){raw1[1], raw1[2], raw1[3], raw1[4]}, d0));
        st_swz32(&smem.gemm.Ws[buf][0], tid, 2, dq_q8_16((v4u){q8_extra[0], q8_extra[1], q8_extra[2], q8_extra[3]}, d1));
        st_swz32(&smem.gemm.Ws[buf][0], tid, 3, dq_q8_16((v4u){q8_extra[4], q8_extra[5], q8_extra[6], q8_extra[7]}, d1));
      }
      *(v4u_a16*)&smem.gemm.As[buf][arow_l[0]] = areg[0];
      *(v4u_a16*)&smem.gemm.As[buf][arow_l[1]] = areg[1];
    };
    v8f f0 = {0,0,0,0,0,0,0,0}, f1 = {0,0,0,0,0,0,0,0};
    gload_all(0);
    sstore(0);
    __syncthreads();
    for (int kb = 0; kb < NK; kb++) {
      int cur = kb & 1;
      if (kb + 1 < NK) gload_all(kb + 1);
#pragma unroll 1
      for (int ks = 0; ks < 4; ks++) {
        v16h a = ld_swz32(&smem.gemm.As[cur][0], ln, ks);
        if (EPI == 1) {
          v16h b0 = ld_swz32(&smem.gemm.Ws[cur][0], 16 * wave + ln, ks);
          v16h b1 = ld_swz32(&smem.gemm.Ws[cur][0], 32 + 16 * wave + ln, ks);
          f0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, f0);
          f1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, f1);
        } else {
          v16h b0 = ld_swz32(&smem.gemm.Ws[cur][0], wave * 32 + ln, ks);
          v16h b1 = ld_swz32(&smem.gemm.Ws[cur][0], wave * 32 + 16 + ln, ks);
          f0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, f0);
          f1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, f1);
        }
      }
      if (kb + 1 < NK) sstore(cur ^ 1);
      __syncthreads();
    }
    float esc = p.escale ? p.escale[e] : 1.f;
    if (EPI == 2) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int pl = 2 * i + hi;
        if (pl < n) {
          int pd = start + pl;
          float w = p.posw[pd] * esc;
          smem.Es[pl][wave * 32 + ln] = w * f0[i];
          smem.Es[pl][wave * 32 + ln + 16] = w * f1[i];
        }
      }
      __syncthreads();
      for (int pl = tid / 16; pl < n; pl += 4) {
        const int r4 = (tid & 15) * 4;
        const int pd = start + pl;
        float* dst = p.out + (size_t)p.pair[pd] * p.ldo + rgi * 64 + r4;
        *(float4*)dst = *(const float4*)&smem.Es[pl][r4];
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int pl = 2 * i + hi;
        if (pl >= n) continue;
        int pd = start + pl;
        int j = rgi * 32 + 16 * wave + ln;
        p.outh[(size_t)pd * FF + j] = (_Float16)situ(f0[i] * esc, f1[i] * esc, p.beta, p.lb);
      }
      __syncthreads();
    }
  }
}

// y[t][r] = sum over the 8 slots of pairs[t * 8 + k][r], in slot order (deterministic).
__global__ void k_sum_pairs(const float* __restrict__ pairs, float* __restrict__ y, int d,
                            int prefix_cut, int k_eff) {
  const size_t t = blockIdx.x;
  const int nk = ((int)t < prefix_cut) ? k_eff : 8;
  for (int r = threadIdx.x * 4; r < d; r += blockDim.x * 4) {
    float4 a = *(const float4*)(pairs + (t * 8) * d + r);
    for (int k = 1; k < nk; k++) {
      float4 b = *(const float4*)(pairs + (t * 8 + k) * d + r);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    *(float4*)(y + t * d + r) = a;
  }
}

__global__ void k_cvt_f16(const float* __restrict__ x, _Float16* __restrict__ h, size_t n) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    float4 v = *(const float4*)(x + i);
    h[i] = (_Float16)v.x; h[i + 1] = (_Float16)v.y; h[i + 2] = (_Float16)v.z; h[i + 3] = (_Float16)v.w;
  } else {
    for (; i < n; ++i) h[i] = (_Float16)x[i];
  }
}

// Exact 0-ULP multi-job RMSNorm (K = 2304) producing optional F32 and FP16 outputs in one pass
__global__ void __launch_bounds__(256)
    k_rmsnorm_exact_f16(const RmsF16Job* jobs_ptr, RmsF16Job j0, RmsF16Job j1, RmsF16Job j2, int njobs,
                        int T, float eps) {
  (void)jobs_ptr;
  const RmsF16Job& job = (blockIdx.y == 0) ? j0 : ((blockIdx.y == 1) ? j1 : j2);
  const int t = blockIdx.x;
  const float* __restrict__ xr = job.x + (size_t)t * job.ldx;
  __shared__ float red[8];
  float ss = 0.f;
  for (int i = threadIdx.x; i < 2304; i += 256) {
    const float v = xr[i];
    ss += v * v;
  }
  ss = wsum(ss);
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  float tot = 0.f;
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float inv = rsqrtf(tot / 2304.0f + eps);
  const float* __restrict__ w = job.w;
  float* __restrict__ of32 = job.out_f32 ? (job.out_f32 + (size_t)t * 2304) : nullptr;
  _Float16* __restrict__ of16 = job.out_f16 ? (static_cast<_Float16*>(job.out_f16) + (size_t)t * 2304) : nullptr;
  for (int i4 = threadIdx.x * 4; i4 < 2304; i4 += 1024) {
    const float4 xv = *(const float4*)(xr + i4);
    const float4 wv = w ? *(const float4*)(w + i4) : (float4){1.f, 1.f, 1.f, 1.f};
    const float4 ov = {xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w};
    if (of32) *(float4*)(of32 + i4) = ov;
    if (of16) {
      _Float16 h4[4] = {(_Float16)ov.x, (_Float16)ov.y, (_Float16)ov.z, (_Float16)ov.w};
      *(uint2*)(of16 + i4) = *(const uint2*)h4;
    }
  }
}

// GPU-side expert grouping (E = 128)
__global__ void k_hist(const int* __restrict__ ids, int P, int* cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < P) {
    const int e = ids[i];
    if (e >= 0) atomicAdd(&cnt[e], 1);
  }
}
__global__ void k_scan_items(const int* cnt, int tile, int* goff, int* fill, int* nitems, int* ie,
                             int* is, int* in) {
  __shared__ int sc[128], st[128];
  int e = threadIdx.x;
  int c = cnt[e], tiles = (c + tile - 1) / tile;
  sc[e] = c;
  st[e] = tiles;
  __syncthreads();
  for (int o = 1; o < 128; o <<= 1) {
    int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
    __syncthreads();
    sc[e] += a;
    st[e] += b;
    __syncthreads();
  }
  int ec = sc[e] - c, et = st[e] - tiles;
  goff[e] = ec;
  fill[e] = 0;
  for (int t = 0; t < tiles; t++) {
    int idx = et + t;
    ie[idx] = e;
    is[idx] = ec + t * tile;
    in[idx] = min(tile, c - t * tile);
  }
  if (e == 127) {
    *nitems = st[127];
    goff[128] = sc[127];
  }
}
__global__ void k_scan_items_128_32(const int* cnt, int* goff, int* fill, int* n128, int* ie128,
                                    int* is128, int* in128, int* n32, int* ie32, int* is32, int* in32) {
  __shared__ int sc[128], s128[128], s32[128];
  const int e = threadIdx.x;
  const int c = cnt[e];
  int k128 = c >> 7;
  const int rem = c & 127;
  int k32 = 0;
  if (rem > 32) {
    k128 += 1;
  } else if (rem > 0) {
    k32 = 1;
  }
  sc[e] = c;
  s128[e] = k128;
  s32[e] = k32;
  __syncthreads();
  for (int o = 1; o < 128; o <<= 1) {
    const int a = e >= o ? sc[e - o] : 0;
    const int b = e >= o ? s128[e - o] : 0;
    const int d = e >= o ? s32[e - o] : 0;
    __syncthreads();
    sc[e] += a;
    s128[e] += b;
    s32[e] += d;
    __syncthreads();
  }
  const int ec = sc[e] - c, et128 = s128[e] - k128, et32 = s32[e] - k32;
  goff[e] = ec;
  fill[e] = 0;
  for (int t = 0; t < k128; ++t) {
    const int idx = et128 + t;
    ie128[idx] = e;
    is128[idx] = ec + t * 128;
    in128[idx] = min(128, c - t * 128);
  }
  if (k32) {
    ie32[et32] = e;
    is32[et32] = ec + (c & ~127);
    in32[et32] = rem;
  }
  if (e == 127) {
    *n128 = s128[127];
    *n32 = s32[127];
    goff[128] = sc[127];
  }
}
__global__ void k_scan_items_mt(const int* cnt, int* goff, int* fill, int* n64, int* ie64,
                                int* is64, int* in64, int* n32, int* ie32, int* is32, int* in32,
                                int* n16, int* ie16, int* is16, int* in16) {
  __shared__ int sc[128], s6[128], s3[128], s1[128];
  int e = threadIdx.x;
  int c = cnt[e];
  int k64 = c >> 6;
  int rem = c & 63;
  if (rem >= 49) {
    k64 += 1;
    rem = 0;
  }
  int k32 = (rem >= 17) ? 1 : 0;
  int rem16 = (rem >= 33) ? (rem - 32) : ((rem <= 16) ? rem : 0);
  int k16 = (rem16 > 0) ? 1 : 0;

  sc[e] = c;
  s6[e] = k64;
  s3[e] = k32;
  s1[e] = k16;
  __syncthreads();
  for (int o = 1; o < 128; o <<= 1) {
    int a = e >= o ? sc[e - o] : 0;
    int b6 = e >= o ? s6[e - o] : 0;
    int b3 = e >= o ? s3[e - o] : 0;
    int b1 = e >= o ? s1[e - o] : 0;
    __syncthreads();
    sc[e] += a;
    s6[e] += b6;
    s3[e] += b3;
    s1[e] += b1;
    __syncthreads();
  }
  int ec = sc[e] - c;
  int et6 = s6[e] - k64, et3 = s3[e] - k32, et1 = s1[e] - k16;
  goff[e] = ec;
  fill[e] = 0;
  int pos = ec;
  for (int t = 0; t < k64; ++t) {
    int idx = et6 + t;
    ie64[idx] = e;
    is64[idx] = pos;
    in64[idx] = min(64, ec + c - pos);
    pos += 64;
  }
  if (k32) {
    ie32[et3] = e;
    is32[et3] = pos;
    in32[et3] = min(32, ec + c - pos);
    pos += 32;
  }
  if (k16) {
    ie16[et1] = e;
    is16[et1] = pos;
    in16[et1] = ec + c - pos;
  }
  if (e == 127) {
    *n64 = s6[127];
    *n32 = s3[127];
    *n16 = s1[127];
    goff[128] = sc[127];
  }
}
__global__ void k_scatter(const int* __restrict__ ids, const float* __restrict__ w, int P,
                          const int* goff, int* fill, int* postok, int* pair, float* posw) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P) return;
  int e = ids[i];
  if (e < 0) return;
  int pos = goff[e] + atomicAdd(&fill[e], 1);
  postok[pos] = i / 8;
  pair[pos] = i;
  posw[pos] = w[i];
}

// ---------------- prefill attention prologue / KV write / flash attention ----------------
// 0-ULP fused ShortConv4 + state update + KV clip/norm/half write (1 wave per (t, kvh), float4/lane)
#pragma clang fp contract(off)
__device__ __forceinline__ float kv_scale_nofma(float a, float b) { return a * b; }
#pragma clang fp contract(on)
__global__ __launch_bounds__(128) void k_kv_conv_write_p(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ cs_k,
    const float* __restrict__ cs_v, const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ dk, const float* __restrict__ dv, int n, int pos0, int cap,
    __half* __restrict__ kc, __half* __restrict__ vc, float conv_scale, float qk_thr, float eps) {
  using namespace ia;
  const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= n * NKV) return;
  const int t = gw / NKV, kvh = gw % NKV;
  const int c0 = kvh * HD + lane * 4;
  float4 xk[4], xv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = t - 3 + i;
    if (idx >= 0) {
      const size_t off = (size_t)idx * CELL + c0;
      xk[i] = *(const float4*)(kb + off);
      xv[i] = *(const float4*)(vb + off);
    } else {
      const int sidx = idx + 3;
      xk[i] = make_float4(cs_k[(size_t)(c0 + 0) * 3 + sidx], cs_k[(size_t)(c0 + 1) * 3 + sidx],
                          cs_k[(size_t)(c0 + 2) * 3 + sidx], cs_k[(size_t)(c0 + 3) * 3 + sidx]);
      xv[i] = make_float4(cs_v[(size_t)(c0 + 0) * 3 + sidx], cs_v[(size_t)(c0 + 1) * 3 + sidx],
                          cs_v[(size_t)(c0 + 2) * 3 + sidx], cs_v[(size_t)(c0 + 3) * 3 + sidx]);
    }
  }
  const float4 wk0 = *(const float4*)(wk + (size_t)(c0 + 0) * 4);
  const float4 wk1 = *(const float4*)(wk + (size_t)(c0 + 1) * 4);
  const float4 wk2 = *(const float4*)(wk + (size_t)(c0 + 2) * 4);
  const float4 wk3 = *(const float4*)(wk + (size_t)(c0 + 3) * 4);
  const float4 wv0 = *(const float4*)(wv + (size_t)(c0 + 0) * 4);
  const float4 wv1 = *(const float4*)(wv + (size_t)(c0 + 1) * 4);
  const float4 wv2 = *(const float4*)(wv + (size_t)(c0 + 2) * 4);
  const float4 wv3 = *(const float4*)(wv + (size_t)(c0 + 3) * 4);

  float yk0 = 0.f, yk1 = 0.f, yk2 = 0.f, yk3 = 0.f;
  yk0 += wk0.x * xk[0].x; yk0 += wk0.y * xk[1].x; yk0 += wk0.z * xk[2].x; yk0 += wk0.w * xk[3].x;
  yk1 += wk1.x * xk[0].y; yk1 += wk1.y * xk[1].y; yk1 += wk1.z * xk[2].y; yk1 += wk1.w * xk[3].y;
  yk2 += wk2.x * xk[0].z; yk2 += wk2.y * xk[1].z; yk2 += wk2.z * xk[2].z; yk2 += wk2.w * xk[3].z;
  yk3 += wk3.x * xk[0].w; yk3 += wk3.y * xk[1].w; yk3 += wk3.z * xk[2].w; yk3 += wk3.w * xk[3].w;

  float yv0 = 0.f, yv1 = 0.f, yv2 = 0.f, yv3 = 0.f;
  yv0 += wv0.x * xv[0].x; yv0 += wv0.y * xv[1].x; yv0 += wv0.z * xv[2].x; yv0 += wv0.w * xv[3].x;
  yv1 += wv1.x * xv[0].y; yv1 += wv1.y * xv[1].y; yv1 += wv1.z * xv[2].y; yv1 += wv1.w * xv[3].y;
  yv2 += wv2.x * xv[0].z; yv2 += wv2.y * xv[1].z; yv2 += wv2.z * xv[2].z; yv2 += wv2.w * xv[3].z;
  yv3 += wv3.x * xv[0].w; yv3 += wv3.y * xv[1].w; yv3 += wv3.z * xv[2].w; yv3 += wv3.w * xv[3].w;

  if (dk) {
    const float4 dkv = *(const float4*)(dk + (size_t)t * 32 + kvh * 4);
    const float4 dvv = *(const float4*)(dv + (size_t)t * 32 + kvh * 4);
    yk0 += dkv.x * xk[3].x; yk0 += dkv.y * xk[2].x; yk0 += dkv.z * xk[1].x; yk0 += dkv.w * xk[0].x;
    yk1 += dkv.x * xk[3].y; yk1 += dkv.y * xk[2].y; yk1 += dkv.z * xk[1].y; yk1 += dkv.w * xk[0].y;
    yk2 += dkv.x * xk[3].z; yk2 += dkv.y * xk[2].z; yk2 += dkv.z * xk[1].z; yk2 += dkv.w * xk[0].z;
    yk3 += dkv.x * xk[3].w; yk3 += dkv.y * xk[2].w; yk3 += dkv.z * xk[1].w; yk3 += dkv.w * xk[0].w;
    yv0 += dvv.x * xv[3].x; yv0 += dvv.y * xv[2].x; yv0 += dvv.z * xv[1].x; yv0 += dvv.w * xv[0].x;
    yv1 += dvv.x * xv[3].y; yv1 += dvv.y * xv[2].y; yv1 += dvv.z * xv[1].y; yv1 += dvv.w * xv[0].y;
    yv2 += dvv.x * xv[3].z; yv2 += dvv.y * xv[2].z; yv2 += dvv.z * xv[1].z; yv2 += dvv.w * xv[0].z;
    yv3 += dvv.x * xv[3].w; yv3 += dvv.y * xv[2].w; yv3 += dvv.z * xv[1].w; yv3 += dvv.w * xv[0].w;
  }

  float4 kx = make_float4(kv_scale_nofma(xk[3].x + yk0, conv_scale), kv_scale_nofma(xk[3].y + yk1, conv_scale),
                          kv_scale_nofma(xk[3].z + yk2, conv_scale), kv_scale_nofma(xk[3].w + yk3, conv_scale));
  float4 vx = make_float4(kv_scale_nofma(xv[3].x + yv0, conv_scale), kv_scale_nofma(xv[3].y + yv1, conv_scale),
                          kv_scale_nofma(xv[3].z + yv2, conv_scale), kv_scale_nofma(xv[3].w + yv3, conv_scale));

  const float ks = wsum(kx.x * kx.x + kx.y * kx.y + kx.z * kx.z + kx.w * kx.w);
  const float vs = wsum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
  const float kf = fminf(1.0f, qk_thr / (sqrtf(ks) + 1e-6f));
  const float vf = rsqrtf(vs * (1.0f / HD) + eps);
  const int cell = (pos0 + t) % cap;
  __half2* kp = (__half2*)(kc + (size_t)cell * CELL + c0);
  __half2* vp = (__half2*)(vc + (size_t)cell * CELL + c0);
  kp[0] = __floats2half2_rn(kx.x * kf, kx.y * kf);
  kp[1] = __floats2half2_rn(kx.z * kf, kx.w * kf);
  vp[0] = __floats2half2_rn(vx.x * vf, vx.y * vf);
  vp[1] = __floats2half2_rn(vx.z * vf, vx.w * vf);
}

// Race-free 0-priv ShortConv4 state update for K+V pair (grid=8 blocks) or single C=2304 (grid=9)
__global__ __launch_bounds__(256) void k_conv_state_pair_p(
    const float* __restrict__ kb, const float* __restrict__ vb, float* __restrict__ cs_k,
    float* __restrict__ cs_v, int t_count) {
  const bool is_v = blockIdx.x >= 4;
  const int c = (blockIdx.x & 3) * 256 + threadIdx.x;
  const float* x = is_v ? vb : kb;
  float* st = is_v ? cs_v : cs_k;
  const float o0 = st[(size_t)c * 3 + 0];
  const float o1 = st[(size_t)c * 3 + 1];
  const float o2 = st[(size_t)c * 3 + 2];
  auto get_h = [&](int idx) -> float {
    if (idx == 0) return o0;
    if (idx == 1) return o1;
    if (idx == 2) return o2;
    return x[(size_t)(idx - 3) * 1024 + c];
  };
  const float n0 = get_h(t_count);
  const float n1 = get_h(t_count + 1);
  const float n2 = get_h(t_count + 2);
  st[(size_t)c * 3 + 0] = n0;
  st[(size_t)c * 3 + 1] = n1;
  st[(size_t)c * 3 + 2] = n2;
}

__global__ __launch_bounds__(256) void k_conv_state_single_p(
    const float* __restrict__ x, float* __restrict__ st, int t_count) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 2304) return;
  const float o0 = st[(size_t)c * 3 + 0];
  const float o1 = st[(size_t)c * 3 + 1];
  const float o2 = st[(size_t)c * 3 + 2];
  auto get_h = [&](int idx) -> float {
    if (idx == 0) return o0;
    if (idx == 1) return o1;
    if (idx == 2) return o2;
    return x[(size_t)(idx - 3) * 2304 + c];
  };
  const float n0 = get_h(t_count);
  const float n1 = get_h(t_count + 1);
  const float n2 = get_h(t_count + 2);
  st[(size_t)c * 3 + 0] = n0;
  st[(size_t)c * 3 + 1] = n1;
  st[(size_t)c * 3 + 2] = n2;
}

#pragma clang fp contract(off)
__device__ __forceinline__ float scale_add_nofma(float x3, float y, float scale, float cv) {
  const float o = (x3 + y) * scale;
  return cv + o;
}
#pragma clang fp contract(on)

__global__ __launch_bounds__(64) void k_post_conv_resid_p(
    const float* __restrict__ x, const float* __restrict__ st, const float* __restrict__ w,
    float* __restrict__ cur, float* __restrict__ blk, int T, int BT, float scale) {
  const int c = (blockIdx.x * 64 + threadIdx.x) * 4;
  if (c >= 2304) return;
  const int t0 = blockIdx.y * BT, tend = min(T, t0 + BT);
  const float4 w0 = *(const float4*)(w + (size_t)(c + 0) * 4);
  const float4 w1 = *(const float4*)(w + (size_t)(c + 1) * 4);
  const float4 w2 = *(const float4*)(w + (size_t)(c + 2) * 4);
  const float4 w3 = *(const float4*)(w + (size_t)(c + 3) * 4);
  float4 h0, h1, h2;
  if (t0 == 0) {
    h0 = make_float4(st[(size_t)(c + 0) * 3 + 0], st[(size_t)(c + 1) * 3 + 0],
                     st[(size_t)(c + 2) * 3 + 0], st[(size_t)(c + 3) * 3 + 0]);
    h1 = make_float4(st[(size_t)(c + 0) * 3 + 1], st[(size_t)(c + 1) * 3 + 1],
                     st[(size_t)(c + 2) * 3 + 1], st[(size_t)(c + 3) * 3 + 1]);
    h2 = make_float4(st[(size_t)(c + 0) * 3 + 2], st[(size_t)(c + 1) * 3 + 2],
                     st[(size_t)(c + 2) * 3 + 2], st[(size_t)(c + 3) * 3 + 2]);
  } else {
    h0 = *(const float4*)(x + (size_t)(t0 - 3) * 2304 + c);
    h1 = *(const float4*)(x + (size_t)(t0 - 2) * 2304 + c);
    h2 = *(const float4*)(x + (size_t)(t0 - 1) * 2304 + c);
  }
  for (int t = t0; t < tend; ++t) {
    const float4 x3 = *(const float4*)(x + (size_t)t * 2304 + c);
    float y0 = 0.f; y0 += w0.x * h0.x; y0 += w0.y * h1.x; y0 += w0.z * h2.x; y0 += w0.w * x3.x;
    float y1 = 0.f; y1 += w1.x * h0.y; y1 += w1.y * h1.y; y1 += w1.z * h2.y; y1 += w1.w * x3.y;
    float y2 = 0.f; y2 += w2.x * h0.z; y2 += w2.y * h1.z; y2 += w2.z * h2.z; y2 += w2.w * x3.z;
    float y3 = 0.f; y3 += w3.x * h0.w; y3 += w3.y * h1.w; y3 += w3.z * h2.w; y3 += w3.w * x3.w;
    h0 = h1; h1 = h2; h2 = x3;
    const size_t idx = (size_t)t * 2304 + c;
    if (blk) {
      *(float4*)(blk + idx) = *(const float4*)(cur + idx);
      *(float4*)(cur + idx) = make_float4(kv_scale_nofma(x3.x + y0, scale), kv_scale_nofma(x3.y + y1, scale),
                                          kv_scale_nofma(x3.z + y2, scale), kv_scale_nofma(x3.w + y3, scale));
    } else {
      const float4 cv = *(const float4*)(cur + idx);
      *(float4*)(cur + idx) = make_float4(scale_add_nofma(x3.x, y0, scale, cv.x),
                                          scale_add_nofma(x3.y, y1, scale, cv.y),
                                          scale_add_nofma(x3.z, y2, scale, cv.z),
                                          scale_add_nofma(x3.w, y3, scale, cv.w));
    }
  }
}

__device__ __forceinline__ float sum8_slot(const float* __restrict__ pairs, int tok, int c,
                                               int prefix_cut, int k_eff) {
  const size_t base = ((size_t)tok * 8) * 2304 + c;
  const int nk = (tok < prefix_cut) ? k_eff : 8;
  float a = pairs[base];
  for (int k = 1; k < nk; ++k) a += pairs[base + (size_t)k * 2304];
  return a;
}

__device__ __forceinline__ float4 sum8_slot4(const float* __restrict__ pairs, int tok, int c,
                                                 int prefix_cut, int k_eff) {
  const size_t base = ((size_t)tok * 8) * 2304 + c;
  const int nk = (tok < prefix_cut) ? k_eff : 8;
  float4 a = *(const float4*)(pairs + base);
  for (int k = 1; k < nk; ++k) {
    const float4 b = *(const float4*)(pairs + base + (size_t)k * 2304);
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
  }
  return a;
}

__global__ __launch_bounds__(64) void k_sum_pairs_conv_resid_p(
    const float* __restrict__ pairs, const float* __restrict__ st, const float* __restrict__ w,
    float* __restrict__ cur, int T, int BT, float scale, int prefix_cut, int k_eff) {
  const int c = (blockIdx.x * 64 + threadIdx.x) * 4;
  if (c >= 2304) return;
  const int t0 = blockIdx.y * BT, tend = min(T, t0 + BT);
  const float4 w0 = *(const float4*)(w + (size_t)(c + 0) * 4);
  const float4 w1 = *(const float4*)(w + (size_t)(c + 1) * 4);
  const float4 w2 = *(const float4*)(w + (size_t)(c + 2) * 4);
  const float4 w3 = *(const float4*)(w + (size_t)(c + 3) * 4);
  float4 h0, h1, h2;
  if (t0 == 0) {
    h0 = make_float4(st[(size_t)(c + 0) * 3 + 0], st[(size_t)(c + 1) * 3 + 0],
                     st[(size_t)(c + 2) * 3 + 0], st[(size_t)(c + 3) * 3 + 0]);
    h1 = make_float4(st[(size_t)(c + 0) * 3 + 1], st[(size_t)(c + 1) * 3 + 1],
                     st[(size_t)(c + 2) * 3 + 1], st[(size_t)(c + 3) * 3 + 1]);
    h2 = make_float4(st[(size_t)(c + 0) * 3 + 2], st[(size_t)(c + 1) * 3 + 2],
                     st[(size_t)(c + 2) * 3 + 2], st[(size_t)(c + 3) * 3 + 2]);
  } else {
    h0 = sum8_slot4(pairs, t0 - 3, c, prefix_cut, k_eff);
    h1 = sum8_slot4(pairs, t0 - 2, c, prefix_cut, k_eff);
    h2 = sum8_slot4(pairs, t0 - 1, c, prefix_cut, k_eff);
  }
  for (int t = t0; t < tend; ++t) {
    const float4 x3 = sum8_slot4(pairs, t, c, prefix_cut, k_eff);
    float y0 = 0.f; y0 += w0.x * h0.x; y0 += w0.y * h1.x; y0 += w0.z * h2.x; y0 += w0.w * x3.x;
    float y1 = 0.f; y1 += w1.x * h0.y; y1 += w1.y * h1.y; y1 += w1.z * h2.y; y1 += w1.w * x3.y;
    float y2 = 0.f; y2 += w2.x * h0.z; y2 += w2.y * h1.z; y2 += w2.z * h2.z; y2 += w2.w * x3.z;
    float y3 = 0.f; y3 += w3.x * h0.w; y3 += w3.y * h1.w; y3 += w3.z * h2.w; y3 += w3.w * x3.w;
    h0 = h1; h1 = h2; h2 = x3;
    const size_t idx = (size_t)t * 2304 + c;
    const float4 cv = *(const float4*)(cur + idx);
    *(float4*)(cur + idx) = make_float4(scale_add_nofma(x3.x, y0, scale, cv.x),
                                        scale_add_nofma(x3.y, y1, scale, cv.y),
                                        scale_add_nofma(x3.z, y2, scale, cv.z),
                                        scale_add_nofma(x3.w, y3, scale, cv.w));
  }
}

__global__ __launch_bounds__(256) void k_conv_state_sum8_p(
    const float* __restrict__ pairs, float* __restrict__ st, int t_count, int prefix_cut, int k_eff) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 2304) return;
  const float o0 = st[(size_t)c * 3 + 0];
  const float o1 = st[(size_t)c * 3 + 1];
  const float o2 = st[(size_t)c * 3 + 2];
  auto get_h = [&](int idx) -> float {
    if (idx == 0) return o0;
    if (idx == 1) return o1;
    if (idx == 2) return o2;
    return sum8_slot(pairs, idx - 3, c, prefix_cut, k_eff);
  };
  const float n0 = get_h(t_count);
  const float n1 = get_h(t_count + 1);
  const float n2 = get_h(t_count + 2);
  st[(size_t)c * 3 + 0] = n0;
  st[(size_t)c * 3 + 1] = n1;
  st[(size_t)c * 3 + 2] = n2;
}

__global__ __launch_bounds__(128) void k_kv_write(const float* __restrict__ k, const float* __restrict__ v,
                                                  int n, int pos0, int cap, __half* kc, __half* vc,
                                                  float qk_thr, float eps) {
  using namespace ia;
  const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= n * NKV) return;
  const int t = gw / NKV, kvh = gw % NKV;
  const size_t off = (size_t)t * CELL + kvh * HD;
  float4 kx = ((const float4*)(k + off))[lane];
  float4 vx = ((const float4*)(v + off))[lane];
  float ks = wsum(kx.x * kx.x + kx.y * kx.y + kx.z * kx.z + kx.w * kx.w);
  float vs = wsum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
  float kf = fminf(1.0f, qk_thr / (sqrtf(ks) + 1e-6f));
  float vf = rsqrtf(vs * (1.0f / HD) + eps);
  int cell = (pos0 + t) % cap;
  __half2* kp = (__half2*)(kc + (size_t)cell * CELL + kvh * HD + lane * 4);
  __half2* vp = (__half2*)(vc + (size_t)cell * CELL + kvh * HD + lane * 4);
  kp[0] = __floats2half2_rn(kx.x * kf, kx.y * kf);
  kp[1] = __floats2half2_rn(kx.z * kf, kx.w * kf);
  vp[0] = __floats2half2_rn(vx.x * vf, vx.y * vf);
  vp[1] = __floats2half2_rn(vx.z * vf, vx.w * vf);
}

__global__ __launch_bounds__(128) void k_qr_prep(const float* __restrict__ q, const float* __restrict__ r,
                                                 const float* __restrict__ qscale, const float* __restrict__ rclip,
                                                 int n, int pos0, int swa, float qk_thr, float r_thr,
                                                 float tau_floor, float tau_alpha, __half* qn, float* rn) {
  using namespace ia;
  const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= n * NH) return;
  const int t = gw / NH, h = gw % NH;
  const float tau = swa ? 1.0f : tau_of(pos0 + t, tau_floor, tau_alpha);
  float4 x = ((const float4*)(q + (size_t)gw * HD))[lane];
  float4 s = ((const float4*)(qscale + h * HD))[lane];
  x.x *= s.x; x.y *= s.y; x.z *= s.z; x.w *= s.w;
  float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
  float sc = fminf(1.0f, qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
  __half2* qp = (__half2*)(qn + (size_t)gw * HD + lane * 4);
  qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
  qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
  float rv = 0.f;
  if (lane < RD) rv = r[(size_t)gw * RD + lane] * rclip[h * RD + lane];
  float rs = wsum(rv * rv);
  float rf = fminf(1.0f, r_thr / (sqrtf(rs) + 1e-6f)) * tau;
  if (lane < RD) rn[(size_t)gw * RD + lane] = rv * rf;
}

struct PfArgs {
  const __half* kc;
  const __half* vc;
  int cap, swa, U, p0;
  const __half* qn;
  const float* rn;
  const float* sink;
  const float* gate;
  const __half* bt;
  float* out;
  const int* sel_tiles = nullptr;
  const int* sel_cnt = nullptr;
  int max_sel = 0;
};
namespace ia {
constexpr int PF_KT = 64, PF_KS = HD + 8, PF_VS = PF_KT + 8;
__device__ __forceinline__ uint32_t as_u32(v2h v) { return __builtin_bit_cast(uint32_t, v); }
}  // namespace ia

template <int NTT>
__global__ __launch_bounds__(NTT * 96) void attn_prefill(PfArgs a) {
  using namespace ia;
  constexpr int NT = NTT * 96;
  __shared__ __attribute__((aligned(16))) __half sK[PF_KT][PF_KS];
  __shared__ __attribute__((aligned(16))) __half sVt[HD][PF_VS];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = blockIdx.y;
  const int hh = w % 3, tt = w / 3, h = kvh * 3 + hh;
  const int q16 = lane & 15, half = lane >> 4;
  const int tbase = blockIdx.x * 16 * NTT;
  const int tb = tbase + tt * 16;
  const int t = tb + q16;
  const bool rowvalid = t < a.U;
  const int tcl = min(t, a.U - 1);
  const int posq = rowvalid ? a.p0 + t : -1;

  v16h bq[8];
  {
    const uint4* qp = (const uint4*)(a.qn + ((size_t)tcl * NH + h) * HD);
#pragma unroll
    for (int s = 0; s < 8; s++) bq[s] = cat16(qp[2 * s], qp[2 * s + 1]);
  }
  v2h rp[8];
  {
    const float2* rq = (const float2*)(a.rn + ((size_t)tcl * NH + h) * RD);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float2 f = rq[c];
      rp[c][0] = (h16)f.x;
      rp[c][1] = (h16)f.y;
    }
  }
  float m = rowvalid ? a.sink[(size_t)t * NH + h] : 0.f;
  float l = (half == 0) ? 1.f : 0.f;
  v8f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int pfirst = a.p0 + tbase;
  const int plast = min(a.p0 + a.U - 1, a.p0 + tbase + 16 * NTT - 1);
  const int kfirst = a.swa ? max(0, pfirst - (WIN - 1)) : 0;
  const int ntiles = (plast - kfirst + PF_KT) / PF_KT;
  const int wmin = a.p0 + tb, wmax = a.p0 + tb + 15;

  for (int tile = 0; tile < ntiles; tile++) {
    const int kbase = kfirst + tile * PF_KT;
    __syncthreads();
    for (int idx = tid; idx < PF_KT * 16; idx += NT) {
      const int key = idx >> 4, c = idx & 15;
      const int pos = min(kbase + key, plast);
      *(uint4*)&sK[key][c * 8] = *(const uint4*)(a.kc + (size_t)(pos % a.cap) * CELL + kvh * HD + c * 8);
    }
    for (int idx = tid; idx < (PF_KT / 2) * 16; idx += NT) {
      const int kp = idx >> 4, c = idx & 15;
      const int p0_ = min(kbase + 2 * kp, plast), p1_ = min(kbase + 2 * kp + 1, plast);
      uint4 v0 = *(const uint4*)(a.vc + (size_t)(p0_ % a.cap) * CELL + kvh * HD + c * 8);
      uint4 v1 = *(const uint4*)(a.vc + (size_t)(p1_ % a.cap) * CELL + kvh * HD + c * 8);
      uint32_t* dst = (uint32_t*)&sVt[c * 8][2 * kp];
      constexpr int RS = PF_VS / 2;
      uint32_t x0[4] = {v0.x, v0.y, v0.z, v0.w}, x1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        dst[(2 * e) * RS] = (x0[e] & 0xffffu) | (x1[e] << 16);
        dst[(2 * e + 1) * RS] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < PF_KT / 16; kt++) {
      const int pos0 = kbase + kt * 16;
      if (pos0 > wmax) continue;
      if (a.swa && (wmin - (pos0 + 15)) >= WIN) continue;
      v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)&sK[kt * 16 + q16][s * 16], *(const uint4*)&sK[kt * 16 + q16][s * 16 + 8]),
            bq[s], c);
      float sv[8], mx = -INFINITY;
      const bool needb = rowvalid && (posq - (pos0 + 15) < WIN);
      const bool anyb = __any(needb);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pos = pos0 + 2 * i + half, d = posq - pos;
        const bool ok = (d >= 0) && (pos <= plast) && (!a.swa || d < WIN);
        float s = c[i];
        if (anyb && ok && d < WIN) s += bias_dot(rp, a.bt, d);
        sv[i] = ok ? s : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
      const float mn = fmaxf(m, mx);
      const float alpha = __expf(m - mn);
      float p[8], ps = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        p[i] = __expf(sv[i] - mn);
        ps += p[i];
      }
      l = l * alpha + ps;
      m = mn;
      uint32_t mine[4], theirs[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        v2h pr;
        pr[0] = (h16)p[2 * i];
        pr[1] = (h16)p[2 * i + 1];
        mine[i] = as_u32(pr);
        theirs[i] = __shfl_xor(mine[i], 16, 32);
      }
      v16h pf;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        v2h mv = as_v2h(mine[i]), tv = as_v2h(theirs[i]);
        pf[4 * i + 0] = half ? tv[0] : mv[0];
        pf[4 * i + 1] = half ? mv[0] : tv[0];
        pf[4 * i + 2] = half ? tv[1] : mv[1];
        pf[4 * i + 3] = half ? mv[1] : tv[1];
      }
#pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        acc[dt] *= alpha;
        const __half* vp = &sVt[dt * 16 + q16][kt * 16];
        acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cat16(*(const uint4*)vp, *(const uint4*)(vp + 8)),
                                                             pf, acc[dt]);
      }
    }
  }
  if (!rowvalid) return;
  const float inv = 1.0f / (l + __shfl_xor(l, 16, 32));
  float* op = a.out + ((size_t)t * NH + h) * HD;
  const float* gp = a.gate ? a.gate + (size_t)t * (NH * HD) + h * HD : nullptr;
#pragma unroll
  for (int dt = 0; dt < 8; dt++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int dim = dt * 16 + 2 * i + half;
      float o = acc[dt][i] * inv;
      if (gp) o *= 1.0f / (1.0f + __expf(-gp[dim]));
      op[dim] = o;
    }
}

template <int NTT>
__global__ __launch_bounds__(NTT * 96) void attn_prefill_xor(PfArgs a) {
  using namespace ia;
  constexpr int NT = NTT * 96;
  __shared__ __attribute__((aligned(16))) __half sK[PF_KT][HD];
  __shared__ __attribute__((aligned(16))) __half sVt[HD][PF_KT];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = blockIdx.y;
  const int hh = w % 3, tt = w / 3, h = kvh * 3 + hh;
  const int q16 = lane & 15, half = lane >> 4;
  const int tbase = blockIdx.x * 16 * NTT;
  const int tb = tbase + tt * 16;
  const int t = tb + q16;
  const bool rowvalid = t < a.U;
  const int tcl = min(t, a.U - 1);
  const int posq = rowvalid ? a.p0 + t : -1;

  v16h bq[8];
  {
    const uint4* qp = (const uint4*)(a.qn + ((size_t)tcl * NH + h) * HD);
#pragma unroll
    for (int s = 0; s < 8; s++) bq[s] = cat16(qp[2 * s], qp[2 * s + 1]);
  }
  v2h rp[8];
  {
    const float2* rq = (const float2*)(a.rn + ((size_t)tcl * NH + h) * RD);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float2 f = rq[c];
      rp[c][0] = (h16)f.x;
      rp[c][1] = (h16)f.y;
    }
  }
  float m = rowvalid ? a.sink[(size_t)t * NH + h] : 0.f;
  float l = (half == 0) ? 1.f : 0.f;
  v8f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int pfirst = a.p0 + tbase;
  const int plast = min(a.p0 + a.U - 1, a.p0 + tbase + 16 * NTT - 1);
  const int kfirst = a.swa ? max(0, pfirst - (WIN - 1)) : 0;
  const int ntiles = (plast - kfirst + PF_KT) / PF_KT;
  const int wmin = a.p0 + tb, wmax = a.p0 + tb + 15;
  const int qsw = q16 & 7;

  for (int tile = 0; tile < ntiles; tile++) {
    const int kbase = kfirst + tile * PF_KT;
    __syncthreads();
    for (int idx = tid; idx < PF_KT * 16; idx += NT) {
      const int key = idx >> 4, c = idx & 15;
      const int pos = min(kbase + key, plast);
      *(uint4*)&sK[key][(c ^ (key & 7)) * 8] =
          *(const uint4*)(a.kc + (size_t)(pos % a.cap) * CELL + kvh * HD + c * 8);
    }
    for (int idx = tid; idx < (PF_KT / 2) * 16; idx += NT) {
      const int kp = idx >> 4, c = idx & 15;
      const int p0_ = min(kbase + 2 * kp, plast), p1_ = min(kbase + 2 * kp + 1, plast);
      const uint4 v0 = *(const uint4*)(a.vc + (size_t)(p0_ % a.cap) * CELL + kvh * HD + c * 8);
      const uint4 v1 = *(const uint4*)(a.vc + (size_t)(p1_ % a.cap) * CELL + kvh * HD + c * 8);
      const uint32_t x0[4] = {v0.x, v0.y, v0.z, v0.w}, x1[4] = {v1.x, v1.y, v1.z, v1.w};
      const int ck = kp >> 2, col2 = kp & 3;
      constexpr int RS = PF_KT / 2;  // 32 uint32_t per row
#pragma unroll
      for (int e = 0; e < 4; e++) {
        uint32_t* dst0 = (uint32_t*)&sVt[c * 8 + 2 * e][0];
        uint32_t* dst1 = dst0 + RS;
        dst0[((ck ^ (2 * e)) * 4) + col2] = (x0[e] & 0xffffu) | (x1[e] << 16);
        dst1[((ck ^ (2 * e + 1)) * 4) + col2] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < PF_KT / 16; kt++) {
      const int pos0 = kbase + kt * 16;
      if (pos0 > wmax) continue;
      if (a.swa && (wmin - (pos0 + 15)) >= WIN) continue;
      v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
      const int rk = kt * 16 + q16;
#pragma unroll
      for (int s = 0; s < 8; s++)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)&sK[rk][((2 * s) ^ qsw) * 8],
                  *(const uint4*)&sK[rk][((2 * s + 1) ^ qsw) * 8]),
            bq[s], c);
      float sv[8], mx = -INFINITY;
      const bool needb = rowvalid && (posq - (pos0 + 15) < WIN);
      const bool anyb = __any(needb);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pos = pos0 + 2 * i + half, d = posq - pos;
        const bool ok = (d >= 0) && (pos <= plast) && (!a.swa || d < WIN);
        float s = c[i];
        if (anyb && ok && d < WIN) s += bias_dot(rp, a.bt, d);
        sv[i] = ok ? s : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
      const float mn = fmaxf(m, mx);
      const float alpha = __expf(m - mn);
      float p[8], ps = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        p[i] = __expf(sv[i] - mn);
        ps += p[i];
      }
      l = l * alpha + ps;
      m = mn;
      uint32_t mine[4], theirs[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        v2h pr;
        pr[0] = (h16)p[2 * i];
        pr[1] = (h16)p[2 * i + 1];
        mine[i] = as_u32(pr);
        theirs[i] = __shfl_xor(mine[i], 16, 32);
      }
      v16h pf;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        v2h mv = as_v2h(mine[i]), tv = as_v2h(theirs[i]);
        pf[4 * i + 0] = half ? tv[0] : mv[0];
        pf[4 * i + 1] = half ? mv[0] : tv[0];
        pf[4 * i + 2] = half ? tv[1] : mv[1];
        pf[4 * i + 3] = half ? mv[1] : tv[1];
      }
      const int cl0 = ((2 * kt) ^ qsw) * 8, cl1 = ((2 * kt + 1) ^ qsw) * 8;
#pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        acc[dt] *= alpha;
        const int rv = dt * 16 + q16;
        acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)&sVt[rv][cl0], *(const uint4*)&sVt[rv][cl1]), pf, acc[dt]);
      }
    }
  }
  if (!rowvalid) return;
  const float inv = 1.0f / (l + __shfl_xor(l, 16, 32));
  float* op = a.out + ((size_t)t * NH + h) * HD;
  const float* gp = a.gate ? a.gate + (size_t)t * (NH * HD) + h * HD : nullptr;
#pragma unroll
  for (int dt = 0; dt < 8; dt++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int dim = dt * 16 + 2 * i + half;
      float o = acc[dt][i] * inv;
      if (gp) o *= 1.0f / (1.0f + __expf(-gp[dim]));
      op[dim] = o;
    }
}

// Phase 9: Long-Context Global FlashAttention (0-ULP Bit-Exact, ZERO Lambda, ZERO Spill)
// Variant A (mode 3): 256 threads/block (vg <= 192 -> 2 WGs/CU), kvh-major reverse-bx LPT,
// clean_tiles branch, __any(mn > m) alpha-skip, 0-read-conflict swizzled sK/sVt (32,768 B LDS).
__global__ __launch_bounds__(256, 2) void attn_prefill_g256(PfArgs a, int nbx) {
  using namespace ia;
  constexpr int NT = 256;
  __shared__ __attribute__((aligned(16))) __half sK[PF_KT][HD];
  __shared__ __attribute__((aligned(16))) __half sVt[HD][PF_KT];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int q16 = lane & 15, half = lane >> 4, qsw = q16 & 7, vsw_hi = q16 >> 3;

  const int kvh = __builtin_amdgcn_readfirstlane(blockIdx.x / nbx);
  const int bx = __builtin_amdgcn_readfirstlane((nbx - 1) - (blockIdx.x % nbx));
  const int nq16 = __builtin_amdgcn_readfirstlane((a.U + 15) >> 4);
  const int nw_kvh = __builtin_amdgcn_readfirstlane(nq16 * 3);

  const int wjob = bx * 8 + w;
  const bool wave_active = (wjob < nw_kvh);
  const int tt_g = wave_active ? (wjob / 3) : (nq16 - 1);
  const int hh = wave_active ? (wjob % 3) : 0;
  const int h = kvh * 3 + hh;
  const int tb = tt_g * 16;
  const int t = tb + q16;
  const bool rowvalid = wave_active && (t < a.U);
  const int tcl = min(t, a.U - 1);
  const int posq = rowvalid ? (a.p0 + t) : -1;

  const uint4* __restrict__ qp = (const uint4*)(a.qn + ((size_t)tcl * NH + h) * HD);
  v16h bq[3];
#pragma unroll
  for (int s = 0; s < 3; s++) bq[s] = cat16(qp[2 * s], qp[2 * s + 1]);

  v2h rp[8];
  {
    const float2* rq = (const float2*)(a.rn + ((size_t)tcl * NH + h) * RD);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float2 f = rq[c];
      rp[c][0] = (h16)f.x;
      rp[c][1] = (h16)f.y;
    }
  }
  float m = rowvalid ? a.sink[(size_t)t * NH + h] : 0.f;
  float l = (half == 0) ? 1.f : 0.f;
  v8f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int tt_min = __builtin_amdgcn_readfirstlane((bx * 8) / 3);
  const int tt_max = __builtin_amdgcn_readfirstlane(min(nq16 - 1, (bx * 8 + 7) / 3));
  const int pfirst = __builtin_amdgcn_readfirstlane(a.p0 + tt_min * 16);
  const int plast = __builtin_amdgcn_readfirstlane(min(a.p0 + a.U - 1, a.p0 + tt_max * 16 + 15));
  const int wmax = a.p0 + tb + 15;
  const int ntiles = __builtin_amdgcn_readfirstlane((plast + PF_KT) / PF_KT);
  const bool block_all_valid = __builtin_amdgcn_readfirstlane((bx * 8 + 7 < nw_kvh) && (tt_max * 16 + 15 < a.U));
  const int clean_tiles = __builtin_amdgcn_readfirstlane((block_all_valid && pfirst >= WIN) ? ((pfirst - WIN) / PF_KT) : 0);

  const __half* __restrict__ kc_head = a.kc + kvh * HD;
  const __half* __restrict__ vc_head = a.vc + kvh * HD;

  for (int tile = 0; tile < ntiles; tile++) {
    const int kbase = __builtin_amdgcn_readfirstlane(tile * PF_KT);
    const bool is_clean = __builtin_amdgcn_readfirstlane(tile < clean_tiles);
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < PF_KT * 16; idx += NT) {
      const int key = idx >> 4, c = idx & 15;
      const int pos = min(kbase + key, plast);
      *(uint4*)&sK[key][(c ^ (key & 7)) * 8] = *(const uint4*)(kc_head + (size_t)pos * CELL + c * 8);
    }
#pragma unroll 1
    for (int idx = tid; idx < (PF_KT / 2) * 16; idx += NT) {
      const int kp = idx >> 4, c = idx & 15;
      const int p0_ = min(kbase + 2 * kp, plast), p1_ = min(kbase + 2 * kp + 1, plast);
      const uint4 v0 = *(const uint4*)(vc_head + (size_t)p0_ * CELL + c * 8);
      const uint4 v1 = *(const uint4*)(vc_head + (size_t)p1_ * CELL + c * 8);
      const uint32_t x0[4] = {v0.x, v0.y, v0.z, v0.w}, x1[4] = {v1.x, v1.y, v1.z, v1.w};
      const int ck = kp >> 2, col2 = kp & 3, csw = c & 7;
      constexpr int RS = PF_KT / 2;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        uint32_t* dst0 = (uint32_t*)&sVt[c * 8 + 2 * e][0];
        uint32_t* dst1 = dst0 + RS;
        const int u4 = ck ^ (2 * e) ^ csw;
        dst0[u4 * 4 + col2] = (x0[e] & 0xffffu) | (x1[e] << 16);
        dst1[(u4 ^ 1) * 4 + col2] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < PF_KT / 16; kt++) {
      const int pos0 = kbase + kt * 16;
      if (!is_clean && pos0 > wmax) continue;
      v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
      const int rk = kt * 16 + q16;
      // Stream bq[3..7] from L1-resident qp overlapped with bq[0..2] WMMAs
      v16h bn = cat16(qp[6], qp[7]);
#pragma unroll
      for (int s = 0; s < 3; s++) {
        const v16h ks = cat16(*(const uint4*)&sK[rk][((2 * s) ^ qsw) * 8],
                              *(const uint4*)&sK[rk][((2 * s + 1) ^ qsw) * 8]);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ks, bq[s], c);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int s = 3; s < 8; s++) {
        const v16h cur_q = bn;
        if (s + 1 < 8) bn = cat16(qp[2 * (s + 1)], qp[2 * (s + 1) + 1]);
        const v16h ks = cat16(*(const uint4*)&sK[rk][((2 * s) ^ qsw) * 8],
                              *(const uint4*)&sK[rk][((2 * s + 1) ^ qsw) * 8]);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ks, cur_q, c);
        __builtin_amdgcn_sched_barrier(0);
      }
      float mx = -INFINITY;
      float p[8];
      if (!is_clean) {
        const bool needb = rowvalid && (posq - (pos0 + 15) < WIN);
        const bool anyb = __any(needb);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pos = pos0 + 2 * i + half, d = posq - pos;
          const bool ok = (d >= 0) && (pos <= plast);
          float s = c[i];
          if (anyb && ok && d < WIN) s += bias_dot(rp, a.bt, d);
          const float sv = ok ? s : -INFINITY;
          p[i] = sv;
          mx = fmaxf(mx, sv);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          p[i] = c[i];
          mx = fmaxf(mx, c[i]);
        }
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
      const float mn = fmaxf(m, mx);
      float ps = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        p[i] = __expf(p[i] - mn);
        ps += p[i];
      }
      const bool upd = __any(mn > m);
      const float alpha = upd ? __expf(m - mn) : 1.0f;
      if (__builtin_expect(upd, 0)) {
        l = l * alpha + ps;
      } else {
        l += ps;
      }
      m = mn;
      __builtin_amdgcn_sched_barrier(0);
      v16h pf;
      {
        uint32_t pf_u[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v2h pr;
          pr[0] = (h16)p[2 * i];
          pr[1] = (h16)p[2 * i + 1];
          const uint32_t mine = as_u32(pr);
          const uint32_t theirs = __shfl_xor(mine, 16, 32);
          const uint32_t h0 = half ? theirs : mine;
          const uint32_t h1 = half ? mine : theirs;
          pf_u[2 * i + 0] = (h0 & 0xffffu) | (h1 << 16);
          pf_u[2 * i + 1] = (h0 >> 16) | (h1 & 0xffff0000u);
        }
        pf = __builtin_bit_cast(v16h, pf_u);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        if (__builtin_expect(upd, 0)) acc[dt] *= alpha;
        const int rv = dt * 16 + q16;
        const int sw_r = qsw ^ ((2 * dt + vsw_hi) & 7);
        const int cl0 = ((2 * kt) ^ sw_r) * 8, cl1 = ((2 * kt + 1) ^ sw_r) * 8;
        const v16h vs = cat16(*(const uint4*)&sVt[rv][cl0], *(const uint4*)&sVt[rv][cl1]);
        acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vs, pf, acc[dt]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }

  if (!rowvalid) return;
  const float inv = 1.0f / (l + __shfl_xor(l, 16, 32));
  float* op = a.out + ((size_t)t * NH + h) * HD;
  const float* gp = a.gate ? a.gate + (size_t)t * (NH * HD) + h * HD : nullptr;
#pragma unroll
  for (int dt = 0; dt < 8; dt++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int dim = dt * 16 + 2 * i + half;
      float o = acc[dt][i] * inv;
      if (gp) o *= 1.0f / (1.0f + __expf(-gp[dim]));
      op[dim] = o;
    }
}

// Variant B (modes 4 & 5): 384 threads/block (NTT=4, 1 WG/CU), register double-buffered KV prefetch,
// kvh-major reverse-bx LPT, clean_tiles branch, __any(mn > m) alpha-skip, zero-spill.
__global__ __launch_bounds__(64) void k_build_k_minmax(
    const __half* __restrict__ kc, int total_keys, __half* __restrict__ k_mm) {
  using namespace ia;
  const int tile = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
  const int pos0 = tile * PF_KT;
  const int n = min(PF_KT, total_keys - pos0);
  float2 mn = {1e30f, 1e30f}, mx = {-1e30f, -1e30f};
  const __half* base = kc + (size_t)pos0 * CELL + kvh * HD + tid * 2;
  for (int k = 0; k < n; ++k) {
    const __half2 h2 = *(const __half2*)(base + (size_t)k * CELL);
    const float2 f = __half22float2(h2);
    mn.x = fminf(mn.x, f.x); mn.y = fminf(mn.y, f.y);
    mx.x = fmaxf(mx.x, f.x); mx.y = fmaxf(mx.y, f.y);
  }
  if (n <= 0) {
    mn = {0.f, 0.f};
    mx = {0.f, 0.f};
  }
  __half2* out = (__half2*)(k_mm + ((size_t)tile * NKV + kvh) * 2 * HD + tid * 2);
  out[0] = __float22half2_rn(mn);
  out[HD / 2] = __float22half2_rn(mx);
}

__global__ __launch_bounds__(128) void k_select_quest_tiles(
    const __half* __restrict__ qn, const __half* __restrict__ k_mm,
    int p0, int U, int nbx, int budget_tiles, int is_last_ubatch,
    int* __restrict__ sel_tiles, int* __restrict__ sel_cnt) {
  using namespace ia;
  constexpr int S_SINK = 4;
  constexpr int MAX_MID = 64;
  constexpr int BUF_N = 1024;
  constexpr int CHUNK_CAP = BUF_N - MAX_MID;
  const int bx = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, tt = tid >> 5;
  const int tbase = bx * PF_KT;
  const int pfirst = p0 + tbase;
  const int plast = min(p0 + U - 1, p0 + tbase + PF_KT - 1);
  const int ntiles_bx = (plast + PF_KT) / PF_KT;

  if ((is_last_ubatch && bx == nbx - 1) || ntiles_bx <= budget_tiles) {
    if (tid == 0) sel_cnt[kvh * nbx + bx] = -1;
    return;
  }
  const int local_win = (pfirst >= WIN) ? ((pfirst - WIN) / PF_KT) : 0;
  const int local_first = max(S_SINK, local_win);
  const int uncond = S_SINK + (ntiles_bx - local_first);
  const int m_mid = budget_tiles - uncond;
  if (local_first <= S_SINK || m_mid <= 0 || m_mid > MAX_MID) {
    if (tid == 0) sel_cnt[kvh * nbx + bx] = -1;
    return;
  }

  __shared__ __half2 s_qpos[4][3][64];
  __shared__ __half2 s_qneg[4][3][64];
  __shared__ float s_val[BUF_N];
  __shared__ int s_idx[BUF_N];
  __shared__ float s_top_v[MAX_MID];
  __shared__ int s_top_i[MAX_MID];
  __shared__ float s_red_v[4];
  __shared__ int s_red_i[4];

  const int q0 = tbase + tt * 16;
  const int q1 = min(U, q0 + 16);
  const int n_valid_tt = max(1, (min(U, tbase + PF_KT) - tbase + 15) / 16);
  for (int hh = 0; hh < 3; ++hh) {
    const int h = kvh * 3 + hh;
    float2 mx0 = {0.f, 0.f}, mx1 = {0.f, 0.f};
    float2 mn0 = {0.f, 0.f}, mn1 = {0.f, 0.f};
    for (int t = q0; t < q1; ++t) {
      const uint2 q4 = *(const uint2*)(qn + ((size_t)t * NH + h) * HD + lane * 4);
      const float2 f0 = __half22float2(__builtin_bit_cast(__half2, q4.x));
      const float2 f1 = __half22float2(__builtin_bit_cast(__half2, q4.y));
      mx0.x = fmaxf(mx0.x, f0.x); mx0.y = fmaxf(mx0.y, f0.y);
      mx1.x = fmaxf(mx1.x, f1.x); mx1.y = fmaxf(mx1.y, f1.y);
      mn0.x = fminf(mn0.x, f0.x); mn0.y = fminf(mn0.y, f0.y);
      mn1.x = fminf(mn1.x, f1.x); mn1.y = fminf(mn1.y, f1.y);
    }
    s_qpos[tt][hh][2 * lane + 0] = __float22half2_rn(mx0);
    s_qpos[tt][hh][2 * lane + 1] = __float22half2_rn(mx1);
    s_qneg[tt][hh][2 * lane + 0] = __float22half2_rn(mn0);
    s_qneg[tt][hh][2 * lane + 1] = __float22half2_rn(mn1);
  }
  __syncthreads();

  int carry = 0;
  for (int c0 = S_SINK; c0 < local_first; c0 += CHUNK_CAP) {
    const int cend = min(local_first, c0 + CHUNK_CAP);
    const int n_new = cend - c0;
    for (int it = tt; it < n_new; it += 4) {
      const int tile = c0 + it;
      const __half2* km = (const __half2*)(k_mm + ((size_t)tile * NKV + kvh) * 2 * HD);
      const uint2 mn4 = *(const uint2*)(km + 2 * lane);
      const uint2 mx4 = *(const uint2*)(km + HD / 2 + 2 * lane);
      const v2h kmn0 = as_v2h(mn4.x), kmn1 = as_v2h(mn4.y);
      const v2h kmx0 = as_v2h(mx4.x), kmx1 = as_v2h(mx4.y);
      float best = -1e30f;
      for (int qt = 0; qt < n_valid_tt; ++qt) {
        for (int hh = 0; hh < 3; ++hh) {
          const v2h qp0 = __builtin_bit_cast(v2h, s_qpos[qt][hh][2 * lane + 0]);
          const v2h qp1 = __builtin_bit_cast(v2h, s_qpos[qt][hh][2 * lane + 1]);
          const v2h qn0 = __builtin_bit_cast(v2h, s_qneg[qt][hh][2 * lane + 0]);
          const v2h qn1 = __builtin_bit_cast(v2h, s_qneg[qt][hh][2 * lane + 1]);
          float acc = 0.f;
          acc = __builtin_amdgcn_fdot2(qp0, kmx0, acc, false);
          acc = __builtin_amdgcn_fdot2(qp1, kmx1, acc, false);
          acc = __builtin_amdgcn_fdot2(qn0, kmn0, acc, false);
          acc = __builtin_amdgcn_fdot2(qn1, kmn1, acc, false);
          for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
          best = fmaxf(best, acc);
        }
      }
      if (lane == 0) {
        s_val[carry + it] = best;
        s_idx[carry + it] = tile;
      }
    }
    __syncthreads();
    const int tot = carry + n_new;
    const int keep = min(m_mid, tot);
    for (int r = 0; r < keep; ++r) {
      float bv = -1e37f;
      int bi = -1;
      for (int i = tid; i < tot; i += 128) {
        const float v = s_val[i];
        if (v > bv || (v == bv && i < bi)) {
          bv = v;
          bi = i;
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        s_red_v[tt] = bv;
        s_red_i[tt] = bi;
      }
      __syncthreads();
      if (tid == 0) {
        float g_v = -1e37f;
        int g_i = -1;
        for (int w = 0; w < 4; ++w) {
          const float wv = s_red_v[w];
          const int wi = s_red_i[w];
          if (wi >= 0 && (wv > g_v || (wv == g_v && (g_i < 0 || wi < g_i)))) {
            g_v = wv;
            g_i = wi;
          }
        }
        if (g_i < 0) g_i = 0;
        s_top_v[r] = s_val[g_i];
        s_top_i[r] = s_idx[g_i];
        s_val[g_i] = -1e38f;
      }
      __syncthreads();
    }
    if (tid < keep) {
      s_val[tid] = s_top_v[tid];
      s_idx[tid] = s_top_i[tid];
    }
    carry = keep;
    __syncthreads();
  }

  if (tid == 0) {
    for (int i = 1; i < m_mid; ++i) {
      const int key = s_top_i[i];
      int j = i - 1;
      while (j >= 0 && s_top_i[j] > key) {
        s_top_i[j + 1] = s_top_i[j];
        --j;
      }
      s_top_i[j + 1] = key;
    }
  }
  __syncthreads();

  const size_t out_base = ((size_t)kvh * nbx + bx) * budget_tiles;
  if (tid < budget_tiles) {
    int val = 0;
    if (tid < S_SINK) val = tid;
    else if (tid < S_SINK + m_mid) val = s_top_i[tid - S_SINK];
    else val = local_first + (tid - (S_SINK + m_mid));
    sel_tiles[out_base + tid] = val;
  }
  if (tid == 0) sel_cnt[kvh * nbx + bx] = budget_tiles;
}

template <bool USE_XOR>
__global__ __launch_bounds__(384, 1) void attn_prefill_g384_pf(PfArgs a, int nbx) {
  using namespace ia;
  constexpr int NT = 384, NTT = 4;
  constexpr int KS_STRIDE = USE_XOR ? HD : PF_KS;
  constexpr int VS_STRIDE = USE_XOR ? PF_KT : PF_VS;
  __shared__ __attribute__((aligned(16))) __half sK[PF_KT][KS_STRIDE];
  __shared__ __attribute__((aligned(16))) __half sVt[HD][VS_STRIDE];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = __builtin_amdgcn_readfirstlane(blockIdx.x / nbx);
  const int bx = __builtin_amdgcn_readfirstlane((nbx - 1) - (blockIdx.x % nbx));
  const int hh = w % 3, tt = w / 3, h = kvh * 3 + hh;
  const int q16 = lane & 15, half = lane >> 4, qsw = q16 & 7, vsw_hi = q16 >> 3;
  const int tbase = bx * 16 * NTT;
  const int tb = tbase + tt * 16;
  const int t = tb + q16;
  const bool rowvalid = t < a.U;
  const int tcl = min(t, a.U - 1);
  const int posq = rowvalid ? a.p0 + t : -1;

  v16h bq[8];
  {
    const uint4* qp = (const uint4*)(a.qn + ((size_t)tcl * NH + h) * HD);
#pragma unroll
    for (int s = 0; s < 8; s++) bq[s] = cat16(qp[2 * s], qp[2 * s + 1]);
  }
  v2h rp[8];
  {
    const float2* rq = (const float2*)(a.rn + ((size_t)tcl * NH + h) * RD);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float2 f = rq[c];
      rp[c][0] = (h16)f.x;
      rp[c][1] = (h16)f.y;
    }
  }
  float m = rowvalid ? a.sink[(size_t)t * NH + h] : 0.f;
  float l = (half == 0) ? 1.f : 0.f;
  v8f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int pfirst = __builtin_amdgcn_readfirstlane(a.p0 + tbase);
  const int plast = __builtin_amdgcn_readfirstlane(min(a.p0 + a.U - 1, a.p0 + tbase + 16 * NTT - 1));
  const int ntiles = __builtin_amdgcn_readfirstlane((plast + PF_KT) / PF_KT);
  const int sc = a.sel_cnt ? __builtin_amdgcn_readfirstlane(a.sel_cnt[kvh * nbx + bx]) : -1;
  const int* __restrict__ stiles = (sc >= 0) ? (a.sel_tiles + ((size_t)kvh * nbx + bx) * a.max_sel) : nullptr;
  const int nsteps = (sc >= 0) ? sc : ntiles;
  const int wmax = a.p0 + tb + 15;
  const bool block_all_valid = __builtin_amdgcn_readfirstlane(tbase + 16 * NTT <= a.U);
  const int clean_tiles = __builtin_amdgcn_readfirstlane((block_all_valid && pfirst >= WIN) ? ((pfirst - WIN) / PF_KT) : 0);

  const __half* __restrict__ kc_head = a.kc + kvh * HD;
  const __half* __restrict__ vc_head = a.vc + kvh * HD;

  auto store_k = [&](int idx, uint4 kv) __attribute__((always_inline)) {
    const int key = idx >> 4, c = idx & 15;
    const int kc = USE_XOR ? (c ^ (key & 7)) : c;
    *(uint4*)&sK[key][kc * 8] = kv;
  };
  auto store_v = [&](int idx, uint4 v0, uint4 v1) __attribute__((always_inline)) {
    const int kp = idx >> 4, c = idx & 15;
    const uint32_t x0[4] = {v0.x, v0.y, v0.z, v0.w}, x1[4] = {v1.x, v1.y, v1.z, v1.w};
    constexpr int RS = VS_STRIDE / 2;
    if constexpr (USE_XOR) {
      const int ck = kp >> 2, col2 = kp & 3, csw = c & 7;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        uint32_t* dst0 = (uint32_t*)&sVt[c * 8 + 2 * e][0];
        uint32_t* dst1 = dst0 + RS;
        const int u4 = ck ^ (2 * e) ^ csw;
        dst0[u4 * 4 + col2] = (x0[e] & 0xffffu) | (x1[e] << 16);
        dst1[(u4 ^ 1) * 4 + col2] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
      }
    } else {
      uint32_t* dst = (uint32_t*)&sVt[c * 8][2 * kp];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        dst[(2 * e) * RS] = (x0[e] & 0xffffu) | (x1[e] << 16);
        dst[(2 * e + 1) * RS] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
      }
    }
  };

  uint4 kpf0 = {}, kpf1 = {}, kpf2 = {};
  uint4 v0pf0 = {}, v1pf0 = {}, v0pf1 = {}, v1pf1 = {};
  if (nsteps > 0) {
    const int k0_tile = stiles ? __builtin_amdgcn_readfirstlane(stiles[0]) : 0;
    const int k0_base = __builtin_amdgcn_readfirstlane(k0_tile * PF_KT);
    if (tid < PF_KT * 16) {
      const int key = tid >> 4, c = tid & 15;
      store_k(tid, *(const uint4*)(kc_head + (size_t)min(k0_base + key, plast) * CELL + c * 8));
    }
    if (tid + NT < PF_KT * 16) {
      const int idx = tid + NT, key = idx >> 4, c = idx & 15;
      store_k(idx, *(const uint4*)(kc_head + (size_t)min(k0_base + key, plast) * CELL + c * 8));
    }
    if (tid + 2 * NT < PF_KT * 16) {
      const int idx = tid + 2 * NT, key = idx >> 4, c = idx & 15;
      store_k(idx, *(const uint4*)(kc_head + (size_t)min(k0_base + key, plast) * CELL + c * 8));
    }
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * NT;
      if (idx < (PF_KT / 2) * 16) {
        const int kp = idx >> 4, c = idx & 15;
        store_v(idx,
                *(const uint4*)(vc_head + (size_t)min(k0_base + 2 * kp, plast) * CELL + c * 8),
                *(const uint4*)(vc_head + (size_t)min(k0_base + 2 * kp + 1, plast) * CELL + c * 8));
      }
    }
    __syncthreads();
  }

  for (int step = 0; step < nsteps; step++) {
    const int tile = stiles ? __builtin_amdgcn_readfirstlane(stiles[step]) : step;
    const int kbase = __builtin_amdgcn_readfirstlane(tile * PF_KT);
    const bool is_clean = __builtin_amdgcn_readfirstlane(tile < clean_tiles);
    const bool has_next = __builtin_amdgcn_readfirstlane(step + 1 < nsteps);
    if (has_next) {
      const int ntile = stiles ? __builtin_amdgcn_readfirstlane(stiles[step + 1]) : (step + 1);
      const int nkbase = __builtin_amdgcn_readfirstlane(ntile * PF_KT);
      if (tid < PF_KT * 16) {
        const int key = tid >> 4, c = tid & 15;
        kpf0 = *(const uint4*)(kc_head + (size_t)min(nkbase + key, plast) * CELL + c * 8);
      }
      if (tid + NT < PF_KT * 16) {
        const int idx = tid + NT, key = idx >> 4, c = idx & 15;
        kpf1 = *(const uint4*)(kc_head + (size_t)min(nkbase + key, plast) * CELL + c * 8);
      }
      if (tid + 2 * NT < PF_KT * 16) {
        const int idx = tid + 2 * NT, key = idx >> 4, c = idx & 15;
        kpf2 = *(const uint4*)(kc_head + (size_t)min(nkbase + key, plast) * CELL + c * 8);
      }
      if (tid < (PF_KT / 2) * 16) {
        const int kp = tid >> 4, c = tid & 15;
        v0pf0 = *(const uint4*)(vc_head + (size_t)min(nkbase + 2 * kp, plast) * CELL + c * 8);
        v1pf0 = *(const uint4*)(vc_head + (size_t)min(nkbase + 2 * kp + 1, plast) * CELL + c * 8);
      }
      if (tid + NT < (PF_KT / 2) * 16) {
        const int idx = tid + NT, kp = idx >> 4, c = idx & 15;
        v0pf1 = *(const uint4*)(vc_head + (size_t)min(nkbase + 2 * kp, plast) * CELL + c * 8);
        v1pf1 = *(const uint4*)(vc_head + (size_t)min(nkbase + 2 * kp + 1, plast) * CELL + c * 8);
      }
    }
#pragma unroll 1
    for (int kt = 0; kt < PF_KT / 16; kt++) {
      const int pos0 = kbase + kt * 16;
      if (!is_clean && pos0 > wmax) continue;
      v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
      const int rk = kt * 16 + q16;
#pragma unroll
      for (int s = 0; s < 8; s++) {
        if constexpr (USE_XOR) {
          c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              cat16(*(const uint4*)&sK[rk][((2 * s) ^ qsw) * 8],
                    *(const uint4*)&sK[rk][((2 * s + 1) ^ qsw) * 8]),
              bq[s], c);
        } else {
          c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              cat16(*(const uint4*)&sK[rk][s * 16], *(const uint4*)&sK[rk][s * 16 + 8]),
              bq[s], c);
        }
      }
      float mx = -INFINITY;
      float p[8];
      if (!is_clean) {
        const bool needb = rowvalid && (posq - (pos0 + 15) < WIN);
        const bool anyb = __any(needb);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pos = pos0 + 2 * i + half, d = posq - pos;
          const bool ok = (d >= 0) && (pos <= plast);
          float s = c[i];
          if (anyb && ok && d < WIN) s += bias_dot(rp, a.bt, d);
          const float sv = ok ? s : -INFINITY;
          p[i] = sv;
          mx = fmaxf(mx, sv);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          p[i] = c[i];
          mx = fmaxf(mx, c[i]);
        }
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
      const float mn = fmaxf(m, mx);
      float ps = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        p[i] = __expf(p[i] - mn);
        ps += p[i];
      }
      const bool upd = __any(mn > m);
      const float alpha = upd ? __expf(m - mn) : 1.0f;
      if (__builtin_expect(upd, 0)) {
        l = l * alpha + ps;
      } else {
        l += ps;
      }
      m = mn;
      __builtin_amdgcn_sched_barrier(0);
      v16h pf;
      {
        uint32_t pf_u[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v2h pr;
          pr[0] = (h16)p[2 * i];
          pr[1] = (h16)p[2 * i + 1];
          const uint32_t mine = as_u32(pr);
          const uint32_t theirs = __shfl_xor(mine, 16, 32);
          const uint32_t h0 = half ? theirs : mine;
          const uint32_t h1 = half ? mine : theirs;
          pf_u[2 * i + 0] = (h0 & 0xffffu) | (h1 << 16);
          pf_u[2 * i + 1] = (h0 >> 16) | (h1 & 0xffff0000u);
        }
        pf = __builtin_bit_cast(v16h, pf_u);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        if (__builtin_expect(upd, 0)) acc[dt] *= alpha;
        const int rv = dt * 16 + q16;
        if constexpr (USE_XOR) {
          const int sw_r = qsw ^ ((2 * dt + vsw_hi) & 7);
          const int cl0 = ((2 * kt) ^ sw_r) * 8, cl1 = ((2 * kt + 1) ^ sw_r) * 8;
          acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              cat16(*(const uint4*)&sVt[rv][cl0], *(const uint4*)&sVt[rv][cl1]), pf, acc[dt]);
        } else {
          const __half* vp = &sVt[rv][kt * 16];
          acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              cat16(*(const uint4*)vp, *(const uint4*)(vp + 8)), pf, acc[dt]);
        }
      }
    }
    if (has_next) {
      __syncthreads();
      if (tid < PF_KT * 16) store_k(tid, kpf0);
      if (tid + NT < PF_KT * 16) store_k(tid + NT, kpf1);
      if (tid + 2 * NT < PF_KT * 16) store_k(tid + 2 * NT, kpf2);
      if (tid < (PF_KT / 2) * 16) store_v(tid, v0pf0, v1pf0);
      if (tid + NT < (PF_KT / 2) * 16) store_v(tid + NT, v0pf1, v1pf1);
      __syncthreads();
    }
  }

  if (!rowvalid) return;
  const float inv = 1.0f / (l + __shfl_xor(l, 16, 32));
  float* op = a.out + ((size_t)t * NH + h) * HD;
  const float* gp = a.gate ? a.gate + (size_t)t * (NH * HD) + h * HD : nullptr;
#pragma unroll
  for (int dt = 0; dt < 8; dt++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int dim = dt * 16 + 2 * i + half;
      float o = acc[dt][i] * inv;
      if (gp) o *= 1.0f / (1.0f + __expf(-gp[dim]));
      op[dim] = o;
    }
}
template <int N> using I = std::integral_constant<int, N>;
void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 fast ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

int g_tune[4] = {1, 2, 17, 0};
int g_res = 1;  // 1: second int8 plane with the quantisation residual of the activations
bool LossyPrefillEnabled() {
  static const bool on = []() {
    const char* v = std::getenv("INKLING2_LOSSY_PREFILL");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return on;
}
void SetActResidual(bool on) { g_res = on ? 1 : 0; }
void SetTune(int proj, int gu, int down) {
  g_tune[0] = proj;
  g_tune[1] = gu;
  g_tune[2] = down;
}

// ---------------------------------------------------------------------------------------------
static void ProjMultiChunk(hipStream_t s, const ProjSpec& p, const float* x, int ni, float* y, int nb, int ldx, int ldy) {
  MultiP mp{};
  mp.ldx = ldx;
  mp.ldy = ldy;
  int cum = 0;
  for (int i = 0; i < p.n; ++i) {
    mp.W[i] = static_cast<const uint8_t*>(p.w[i]);
    mp.M[i] = p.m[i];
    mp.in[i] = p.in[i];
    mp.yoff[i] = cum;
    mp.cum[i] = cum;
    cum += p.m[i];
  }
  mp.cum[p.n] = cum;
  mp.n = p.n;
  mp.res = g_res;
  int trows_total = 0;
  mp.tn = p.tn;
  for (int i = 0; i < p.tn; ++i) {
    mp.tw[i] = p.tw[i];
    mp.ttype[i] = p.ttype[i] == 0 ? 0 : (p.ttype[i] == 1 ? 1 : 2);
    mp.trows[i] = p.trows[i];
    mp.tin[i] = p.tin[i];
    mp.ty[i] = p.ty[i];
    mp.tys[i] = p.tys[i];
    trows_total += p.trows[i];
  }
  static const bool proj_v2 = (std::getenv("INKLING2_PROJ_V2") == nullptr ||
                               std::atoi(std::getenv("INKLING2_PROJ_V2")) != 0);
  auto run = [&](auto lpr, auto nit, auto bw) {
    constexpr int LPR = decltype(lpr)::value, NIT = decltype(nit)::value, BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    mp.ntb = (trows_total + BW - 1) / BW;
    const dim3 grid((cum + RPB - 1) / RPB + mp.ntb);

    if (nb == 1) {
      if (ni == 1)
        k_gemv_multi<2304, LPR, NIT, BW, 1><<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else
        k_gemv_multi<2304, LPR, NIT, BW, 3><<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
    } else if (ni == 1) {
      switch (nb) {
        case 2: k_gemv_multi<2304, LPR, NIT, BW, 1, 2><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 3: k_gemv_multi<2304, LPR, NIT, BW, 1, 3><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 4: k_gemv_multi<2304, LPR, NIT, BW, 1, 4><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 5: k_gemv_multi<2304, LPR, NIT, BW, 1, 5><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 6: k_gemv_multi<2304, LPR, NIT, BW, 1, 6><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 7: k_gemv_multi<2304, LPR, NIT, BW, 1, 7><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 8: k_gemv_multi<2304, LPR, NIT, BW, 1, 8><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        case 9: k_gemv_multi<2304, LPR, NIT, BW, 1, 9><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
        default: k_gemv_multi<2304, LPR, NIT, BW, 1, 10><<<grid, BW * WS, 0, s>>>(mp, x, y, cum); break;
      }
    } else if (proj_v2 || nb >= 4) {
      for (int u = 0; u < 3; ++u) {
        MultiP mpu{};
        mpu.res = mp.res;
        mpu.ldx = mp.ldx;
        mpu.ldy = mp.ldy;
        int cum_u = 0;
        for (int i = 0; i < mp.n; ++i) {
          if (mp.in[i] != u) continue;
          const int k = mpu.n++;
          mpu.W[k] = mp.W[i];
          mpu.M[k] = mp.M[i];
          mpu.in[k] = 0;
          mpu.yoff[k] = mp.yoff[i];
          mpu.cum[k] = cum_u;
          cum_u += mp.M[i];
        }
        mpu.cum[mpu.n] = cum_u;
        int trows_u = 0;
        for (int i = 0; i < mp.tn; ++i) {
          if (mp.tin[i] != u) continue;
          const int k = mpu.tn++;
          mpu.tw[k] = mp.tw[i];
          mpu.ttype[k] = mp.ttype[i];
          mpu.trows[k] = mp.trows[i];
          mpu.tin[k] = 0;
          mpu.ty[k] = mp.ty[i];
          mpu.tys[k] = mp.tys[i];
          trows_u += mp.trows[i];
        }
        if (mpu.n == 0 && mpu.tn == 0) continue;
        mpu.ntb = trows_u ? (trows_u + BW - 1) / BW : 0;
        const dim3 ugrid(mpu.ntb + (cum_u + RPB - 1) / RPB);
        const float* xu = x + (size_t)u * 2304;
        switch (nb) {
          case 2: k_gemv_multi<2304, LPR, NIT, BW, 1, 2><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 3: k_gemv_multi<2304, LPR, NIT, BW, 1, 3><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 4: k_gemv_multi<2304, LPR, NIT, BW, 1, 4><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 5: k_gemv_multi<2304, LPR, NIT, BW, 1, 5><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 6: k_gemv_multi<2304, LPR, NIT, BW, 1, 6><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 7: k_gemv_multi<2304, LPR, NIT, BW, 1, 7><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 8: k_gemv_multi<2304, LPR, NIT, BW, 1, 8><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          case 9: k_gemv_multi<2304, LPR, NIT, BW, 1, 9><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
          default: k_gemv_multi<2304, LPR, NIT, BW, 1, 10><<<ugrid, BW * WS, 0, s>>>(mpu, xu, y, cum_u); break;
        }
      }
    } else {
      if (nb == 2) k_gemv_multi<2304, LPR, NIT, BW, 3, 2><<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else k_gemv_multi<2304, LPR, NIT, BW, 3, 3><<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
    }
  };
  switch (g_tune[0]) {
    case 1: run(I<16>{}, I<2>{}, I<4>{}); break;
    case 2: run(I<16>{}, I<4>{}, I<8>{}); break;
    case 3: run(I<32>{}, I<2>{}, I<4>{}); break;
    case 4: run(I<8>{}, I<4>{}, I<4>{}); break;
    case 5: run(I<16>{}, I<8>{}, I<4>{}); break;
    default: run(I<16>{}, I<4>{}, I<4>{}); break;
  }
  Chk("proj_multi");
}
void ProjMulti(hipStream_t s, const ProjSpec& p, const float* x, int ni, float* y, int nb, int ldx, int ldy) {
  if (nb <= 10) {
    ProjMultiChunk(s, p, x, ni, y, nb, ldx, ldy);
    return;
  }
  for (int done = 0; done < nb; done += 10) {
    const int c = std::min(10, nb - done);
    ProjSpec pc = p;
    for (int i = 0; i < pc.tn; ++i) pc.ty[i] = p.ty[i] + (size_t)done * p.tys[i];
    ProjMultiChunk(s, pc, x + (size_t)done * ldx, ni, y + (size_t)done * ldy, c, ldx, ldy);
  }
}

static void GemvQ8Chunk(hipStream_t s, int k, const void* w, const float* x, float* y, int m, float softcap, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  if (k == 2304) {
    constexpr int LPR = 32, NIT = 1, BW = 4, RPB = BW * (WS / LPR) * NIT;
    const dim3 grid((m + RPB - 1) / RPB);
    switch (nb) {
      case 1: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 1><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 2: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 2><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 3: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 3><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 4: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 4><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 5: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 5><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 6: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 6><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 7: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 7><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 8: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 8><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 9: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 9><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      default: k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 10><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
    }
  } else if (k == 3072) {
    constexpr int LPR = 16, NIT = 1, BW = 4, RPB = BW * (WS / LPR) * NIT;
    const dim3 grid((m + RPB - 1) / RPB);
    switch (nb) {
      case 1: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 1><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 2: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 2><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 3: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 3><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 4: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 4><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 5: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 5><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 6: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 6><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      case 7: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 7><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
      default: k_gemv<FMT_Q8, 3072, LPR, NIT, BW, 8><<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res); break;
    }
  } else {
    throw std::runtime_error("inkling2 fast: unsupported gemv K");
  }
  Chk("gemv");
}
void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y, int m, float softcap, int nb) {
  const int cap = (k == 2304) ? 10 : 8;
  if (nb <= cap) {
    GemvQ8Chunk(s, k, w, x, y, m, softcap, nb);
    return;
  }
  for (int done = 0; done < nb; done += cap) {
    const int c = std::min(cap, nb - done);
    GemvQ8Chunk(s, k, w, x + (size_t)done * k, y + (size_t)done * m, m, softcap, c);
  }
}

void Router(hipStream_t s, const void* w, const float* bias, const float* x, float* logit_ws,
            unsigned* counter, int* ids, float* wts, float rscale, int nb, bool half) {
  if (half)
    k_router<2304, true><<<dim3(16, nb), 256, 0, s>>>(w, bias, x, logit_ws, counter, ids, wts, rscale);
  else
    k_router<2304, false><<<dim3(16, nb), 256, 0, s>>>(w, bias, x, logit_ws, counter, ids, wts, rscale);
  Chk("router");
}

void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
           const int* ids, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu<FM, 2304, LPR, NIT, BW>
        <<<dim3(8 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, x, ids, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[1]) {
      case 1: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 3: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 4: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 5: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<2>{}); break;
      case 6: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 7: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      case 8: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<8>{}); break;
      case 9: run(I<FMT_NVFP4>{}, I<16>{}, I<4>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  }
  Chk("moe_gu");
}

void MoeDown(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
             const int* ids, const float* wts, float* y, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down<FM, 1152, LPR, NIT, BW><<<dim3((d + RPB - 1) / RPB, nb), BW * WS, 0, s>>>(W, escale, a, ids, wts, y, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 1: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 3: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 4: run(I<FMT_NVFP4>{}, I<32>{}, I<2>{}, I<4>{}); break;
      case 5: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<2>{}); break;
      default: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<8>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{});
  }
  Chk("moe_down");
}

void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale, const float* a, const int* ids,
              const float* wts, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e<FM, 1152, LPR, NIT, BW>
        <<<dim3(8 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, a, ids, wts, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 11: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 12: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 13: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<4>{}); break;
      case 14: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 15: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 16: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 17: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 18: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<2>{}); break;
      case 19: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<4>{}); break;
      case 20: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<8>{}); break;
      case 21: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<1>{}); break;
      case 22: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    switch (g_tune[2]) {
      case 31: run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 32: run(I<FMT_Q8>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 33: run(I<FMT_Q8>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 34: run(I<FMT_Q8>{}, I<32>{}, I<1>{}, I<4>{}); break;
      default: run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{}); break;
    }
  }
  Chk("moe_down_e");
}

void BuildMoeCoal(hipStream_t s, const int* ids, const float* wts, int n, CoalGroup* out) {
  k_build_moe_coal<<<1, 128, 0, s>>>(ids, wts, n, out);
  Chk("build_moe_coal");
}

void MoeGuCoal(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
               const CoalGroup* coal, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu_coal<FM, 2304, LPR, NIT, BW>
        <<<dim3(8 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, x, coal, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[1]) {
      case 1: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 3: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 4: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 5: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<2>{}); break;
      case 6: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 7: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      case 8: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<8>{}); break;
      case 9: run(I<FMT_NVFP4>{}, I<16>{}, I<4>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  }
  Chk("moe_gu_coal");
}

void MoeDownECoal(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
                  const CoalGroup* coal, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e_coal<FM, 1152, LPR, NIT, BW>
        <<<dim3(8 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, a, coal, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 11: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 12: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 13: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<4>{}); break;
      case 14: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 15: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 16: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 17: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 18: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<2>{}); break;
      case 19: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<4>{}); break;
      case 20: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<8>{}); break;
      case 21: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<1>{}); break;
      case 22: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    switch (g_tune[2]) {
      case 31: run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 32: run(I<FMT_Q8>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 33: run(I<FMT_Q8>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 34: run(I<FMT_Q8>{}, I<32>{}, I<1>{}, I<4>{}); break;
      default: run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{}); break;
    }
  }
  Chk("moe_down_e_coal");
}

void QuantRows(hipStream_t s, int k, int fmt, const float* x, int n_rows, void* out_aq, float* out_asc) {
  v4u* aq = static_cast<v4u*>(out_aq);
  if (k == 2304) {
    if (fmt == kFmtNvfp4)
      k_quant_rows<2304, 64><<<n_rows, 8 * WS, 0, s>>>(x, aq, out_asc, g_res);
    else
      k_quant_rows<2304, 32><<<n_rows, 8 * WS, 0, s>>>(x, aq, out_asc, g_res);
  } else if (k == 1152) {
    if (fmt == kFmtNvfp4)
      k_quant_rows<1152, 64><<<n_rows, 8 * WS, 0, s>>>(x, aq, out_asc, g_res);
    else
      k_quant_rows<1152, 32><<<n_rows, 8 * WS, 0, s>>>(x, aq, out_asc, g_res);
  } else {
    throw std::runtime_error("inkling2 fast: unsupported quant_rows K");
  }
  Chk("quant_rows");
}

void MoeGuPreq(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
               const float* asc, const int* ids, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* iq = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu_preq<FM, 2304, LPR, NIT, BW>
        <<<dim3(8 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, iq, asc, ids, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[1]) {
      case 1: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 3: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 4: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 5: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<2>{}); break;
      case 6: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 7: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  }
  Chk("moe_gu_preq");
}

void MoeDownEPreq(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                  const float* asc, const int* ids, const float* wts, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* iq = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e_preq<FM, 1152, LPR, NIT, BW>
        <<<dim3(8 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, iq, asc, ids, wts, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 11: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 12: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 13: run(I<FMT_NVFP4>{}, I<32>{}, I<1>{}, I<4>{}); break;
      case 14: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 15: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<4>{}); break;
      case 16: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 17: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      case 18: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<2>{}); break;
      case 19: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<4>{}); break;
      case 20: run(I<FMT_NVFP4>{}, I<8>{}, I<2>{}, I<8>{}); break;
      case 21: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<1>{}); break;
      case 22: run(I<FMT_NVFP4>{}, I<4>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    switch (g_tune[2]) {
      case 31: run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 32: run(I<FMT_Q8>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 33: run(I<FMT_Q8>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 34: run(I<FMT_Q8>{}, I<32>{}, I<1>{}, I<4>{}); break;
      default: run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{}); break;
    }
  }
  Chk("moe_down_e_preq");
}

void BuildMoeSplit(hipStream_t s, const int* ids, const float* wts, int n, int* solo, DupGroup* dup) {
  k_build_moe_split<<<1, 128, 0, s>>>(ids, wts, n, solo, dup);
  Chk("build_moe_split");
}

void MoeGuSolo(hipStream_t s, int fmt, const void* w, const float* escale, const float* x,
               const int* ids, const int* solo, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu_solo<FM, 2304, LPR, NIT, BW>
        <<<dim3(8 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, x, ids, solo, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[1]) {
      case 1: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 5: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<2>{}); break;
      default: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  }
  Chk("moe_gu_solo");
}

void MoeGuDup(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
              const float* asc, const DupGroup* dup, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* iq = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu_dup<FM, 2304, LPR, NIT, BW>
        <<<dim3(4 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, iq, asc, dup, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4)
    run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{});
  else
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  Chk("moe_gu_dup");
}

void MoeDownESolo(hipStream_t s, int fmt, const void* w, const float* escale, const float* a,
                  const int* ids, const float* wts, const int* solo, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e_solo<FM, 1152, LPR, NIT, BW>
        <<<dim3(8 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, a, ids, wts, solo, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 12: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
      case 17: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{});
  }
  Chk("moe_down_e_solo");
}

void MoeDownEDup(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                 const float* asc, const DupGroup* dup, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* iq = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e_dup<FM, 1152, LPR, NIT, BW>
        <<<dim3(4 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, iq, asc, dup, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4)
    run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{});
  else
    run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{});
  Chk("moe_down_e_dup");
}



void MoeGuCoalV2(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                 const float* asc, const CoalGroup* coal, float* a, int ff, float beta, float lb, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* AQ = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    k_moe_gu_coal_v2<FM, 2304, LPR, NIT, BW>
        <<<dim3(8 * nb, (ff + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, AQ, asc, coal, a, ff, beta, lb, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[1]) {
      case 1: run(I<FMT_NVFP4>{}, I<16>{}, I<2>{}, I<4>{}); break;
      case 2: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{});
  }
  Chk("moe_gu_coal_v2");
}

void MoeDownECoalV2(hipStream_t s, int fmt, const void* w, const float* escale, const void* aq,
                    const float* asc, const CoalGroup* coal, float* yp, int d, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const v4u* AQ = static_cast<const v4u*>(aq);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    k_moe_down_e_coal_v2<FM, 1152, LPR, NIT, BW>
        <<<dim3(8 * nb, (d + RPB - 1) / RPB), BW * WS, 0, s>>>(W, escale, AQ, asc, coal, yp, d, g_res);
  };
  if (fmt == kFmtNvfp4) {
    switch (g_tune[2]) {
      case 11: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<4>{}); break;
      case 16: run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}); break;
      case 17: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}); break;
      default: run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<4>{}); break;
    }
  } else {
    run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{});
  }
  Chk("moe_down_e_coal_v2");
}

void ArgmaxRows(hipStream_t s, const float* logits, int n_rows, int V, float* tmp_v, int* tmp_i,
                int* out_ids) {
  if (n_rows <= 0) return;
  k_argmax_part<<<dim3(32, n_rows), 256, 0, s>>>(logits, n_rows, V, tmp_v, tmp_i);
  k_argmax_reduce<<<n_rows, 32, 0, s>>>(tmp_v, tmp_i, out_ids);
  Chk("argmax_rows");
}

void CompactSampleRows(hipStream_t s, const float* logits, int n_rows, int V,
                       const double* d_temps, const CompactSampleScratch& ws) {
  if (n_rows <= 0) return;
  k_compact_part_top4<<<dim3(CompactSampleScratch::kParts, n_rows), 256, 0, s>>>(
      logits, n_rows, V, ws.part_top_v, ws.part_top_i, ws.part_unseen);
  k_compact_merge_top256<<<dim3(1, n_rows), 256, 0, s>>>(
      ws.part_top_v, ws.part_top_i, ws.part_unseen, n_rows, V, ws.d_out);
  k_compact_exact_expsum<<<dim3(CompactSampleScratch::kParts, n_rows), 256, 0, s>>>(
      logits, n_rows, V, d_temps, ws.d_out, ws.part_dsum);
  k_compact_finish_expsum<<<n_rows, CompactSampleScratch::kParts, 0, s>>>(
      ws.part_dsum, n_rows, ws.d_out);
  Chk("compact_sample_rows");
}

static bool FastMixNqEnabled() {
  static const bool on = []() {
    const char* v = std::getenv("INKLING2_FAST_MIX_NQ");
    return v != nullptr && std::atoi(v) != 0;
  }();
  return on;
}
void Mix(hipStream_t s, const MixJob& j, float eps) {
  if (FastMixNqEnabled() && j.ntok >= 64 && !j.has_cr && j.nq > 1 && j.nq <= 3) {
    if (j.nq == 2) k_mix_prefill_nq<2><<<dim3(1, j.ntok), 512, 0, s>>>(j, eps);
    else k_mix_prefill_nq<3><<<dim3(1, j.ntok), 512, 0, s>>>(j, eps);
  } else {
    k_mix<<<dim3(j.nq, j.ntok), 512, 0, s>>>(j, eps);
  }
  Chk("mix");
}
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb) {
  k_rms<<<dim3(j.n, nb), 256, 0, s>>>(j, eps);
  Chk("rms");
}
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb) {
  if (j.half) k_ctl_gate<true><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  else k_ctl_gate<false><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  Chk("ctl_gate");
}
void CtlApply(hipStream_t s, const CtlJobs& j, int nb) {
  if (j.half) k_ctl_apply<true><<<dim3(9, j.n, nb), 256, 0, s>>>(j);
  else k_ctl_apply<false><<<dim3(9, j.n, nb), 256, 0, s>>>(j);
  Chk("ctl_apply");
}
void Tiny(hipStream_t s, const TinyJobs& j, int nb) {
  int rows = 0;
  for (int i = 0; i < j.n; ++i) rows += j.rows[i];
  k_tiny<<<dim3((rows + 7) / 8, nb), 256, 0, s>>>(j);
  Chk("tiny");
}
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb) {
  k_kvprep<<<dim3(8, 1, nb), 128, 0, s>>>(a);
  Chk("kvprep");
}
void AttnDecode(hipStream_t s, const AttnArgs& a, int nb) {
  ia::attn_decode<4><<<dim3(8, a.nsplit, nb), 128, 0, s>>>(a);
  ia::decode_reduce<<<dim3(24, 1, nb), 128, 0, s>>>(a);
  Chk("attn_decode");
}
void AttnDecodeSeq(hipStream_t s, const AttnArgs& a, int nb) {
  switch (nb) {
    case 2: ia::attn_decode_seq<4, 2><<<dim3(8, a.nsplit, 1), 128, 0, s>>>(a); break;
    case 3: ia::attn_decode_seq<4, 3><<<dim3(8, a.nsplit, 1), 128, 0, s>>>(a); break;
    case 4: ia::attn_decode_seq<4, 4><<<dim3(8, a.nsplit, 1), 128, 0, s>>>(a); break;
    case 5: ia::attn_decode_seq<4, 5><<<dim3(8, a.nsplit, 1), 128, 0, s>>>(a); break;
    default: ia::attn_decode<4><<<dim3(8, a.nsplit, nb), 128, 0, s>>>(a); break;
  }
  ia::decode_reduce<<<dim3(24, 1, nb), 128, 0, s>>>(a);
  Chk("attn_decode_seq");
}
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb) {
  k_conv_resid<<<dim3(9, 1, nb), 256, 0, s>>>(a);
  Chk("conv_resid");
}
void ConvResidSeq(hipStream_t s, const ConvResidArgs& a, int nb, float* snap_base, int snap_slot_idx) {
  k_conv_resid_seq<<<9, 256, 0, s>>>(a, nb, snap_base, snap_slot_idx);
  Chk("conv_resid_seq");
}
void KvPrepSeq(hipStream_t s, const KvPrepArgs& a, int nb, float* snap_base, int snap_slot_idx) {
  k_kvprep_seq<<<8, 128, 0, s>>>(a, nb, snap_base, snap_slot_idx);
  Chk("kvprep_seq");
}
void RestoreConvSnap(hipStream_t s, const SlotEntry* slots48, const float* snap_src) {
  k_restore_conv_snap<<<dim3(24, 48), 256, 0, s>>>(slots48, snap_src);
  Chk("restore_conv_snap");
}
void KvPrepTree(hipStream_t s, const KvPrepArgs& a, int nb, const TreeVerifyMeta* meta,
                float* rec_base, int slot_idx) {
  k_kvprep_tree<<<dim3(8, 1, nb), 128, 0, s>>>(a, meta, rec_base, slot_idx);
  Chk("kvprep_tree");
}
void ConvResidTree(hipStream_t s, const ConvResidArgs& a, int nb, float* conv_in_ws,
                   const TreeVerifyMeta* meta, float* rec_base, int slot_idx) {
  const float* src = a.x;
  if (a.nsum == 8) {
    k_sum8_rows<<<dim3(9, nb), 256, 0, s>>>(a.x, conv_in_ws, nb);
    src = conv_in_ws;
  }
  k_conv_resid_tree<<<dim3(9, 1, nb), 256, 0, s>>>(a, src, meta, rec_base, slot_idx);
  Chk("conv_resid_tree");
}
void AttnDecodeTree(hipStream_t s, const AttnArgs& a, int nb, const TreeVerifyMeta* meta) {
  ia::attn_decode_tree<4><<<dim3(8, a.nsplit, nb), 128, 0, s>>>(a, meta);
  ia::decode_reduce<<<dim3(24, 1, nb), 128, 0, s>>>(a);
  Chk("attn_decode_tree");
}
void CommitTreeWin(hipStream_t s, const SlotEntry* slots48, const float* rec_base,
                   const WinCommitArgs& w, float* const dst_taps[4], const float* const src_taps[4]) {
  k_commit_tree_kv<<<dim3(8, 48), 128, 0, s>>>(slots48, w);
  k_commit_tree_conv<<<dim3(26, 48), 256, 0, s>>>(slots48, rec_base, w);
  if (dst_taps && src_taps && w.n_acc > 0) {
    TreeTapPtrs tp{};
    for (int k = 0; k < 4; ++k) { tp.dst[k] = dst_taps[k]; tp.src[k] = src_taps[k]; }
    k_gather_tree_taps<<<dim3(9, w.n_acc, 4), 256, 0, s>>>(tp, w);
  }
  Chk("commit_tree_win");
}
void Prefetch(hipStream_t s, const PrefetchJob& j, float* sink, int blocks) {
  k_prefetch<<<blocks, 256, 0, s>>>(j, sink);
  Chk("prefetch");
}
void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off, int* sorted) {
  k_route_build<<<1, 1024, 0, s>>>(ids, p, e, off, sorted);
  Chk("route_build");
}


// ---------------------------------------------------------------------------------------------
// prefill host API
void CvtF16(hipStream_t s, const float* x, void* h, size_t n) {
  k_cvt_f16<<<(unsigned)((n / 4 + 255) / 256), 256, 0, s>>>(x, static_cast<_Float16*>(h), n);
  Chk("cvt_f16");
}

static int FastWmmaMode() {
  static const int mode = []() {
    const char* v = std::getenv("INKLING2_FAST_WMMA_P");
    if (!v) return 1;  // 1 = BK32 high-occupancy default, 2 = Step4 XOR BK64, 0 = legacy k_gemm4
    return std::atoi(v);
  }();
  return mode;
}
static bool FastWmmaEnabled() { return FastWmmaMode() != 0; }
static bool MoeMultiTileEnabled() {
  static const bool on = []() {
    const char* v = std::getenv("INKLING2_MOE_MULTITILE");
    return v != nullptr && std::atoi(v) != 0;
  }();
  return on;
}
static int DenseRgPref() {
  static const int v = []() {
    const char* s = std::getenv("INKLING2_DENSE_RG");
    return (s && std::atoi(s) == 4) ? 4 : 2;
  }();
  return v;
}
static int DenseRgiMajor() {
  static const int v = []() {
    const char* s = std::getenv("INKLING2_DENSE_RGI_MAJOR");
    return (s && std::atoi(s) == 0) ? 0 : 1;
  }();
  return v;
}
static int DenseBnPref() {
  static const int v = []() {
    const char* s = std::getenv("INKLING2_DENSE_BN");
    return (s && std::atoi(s) == 64) ? 64 : 128;
  }();
  return v;
}
static int MoeRgPref() {
  static const int v = []() {
    const char* s = std::getenv("INKLING2_MOE_RG");
    return (s && std::atoi(s) == 4) ? 4 : 2;
  }();
  return v;
}
int MoeTilePref() {
  static const int v = []() {
    const char* s = std::getenv("INKLING2_MOE_BN");
    if (!s) return 129;  // 129 = 128 + 32 split bucket; 128 = uniform 128; 64 = BN=64
    const int n = std::atoi(s);
    return (n == 64 || n == 128 || n == 129) ? n : 129;
  }();
  return v;
}

void RmsNormExactF16(hipStream_t s, const RmsF16Job* jobs, int njobs, int T, float eps) {
  if (njobs <= 0 || T <= 0) return;
  if (njobs > 3) throw std::runtime_error("inkling2 fast: RmsNormExactF16 njobs > 3");
  RmsF16Job j0 = jobs[0];
  RmsF16Job j1 = njobs > 1 ? jobs[1] : j0;
  RmsF16Job j2 = njobs > 2 ? jobs[2] : j0;
  k_rmsnorm_exact_f16<<<dim3(T, njobs), 256, 0, s>>>(nullptr, j0, j1, j2, njobs, T, eps);
  Chk("rms_norm_exact_f16");
}

void GemmQ8Direct(hipStream_t s, const void* w, int m, int k, const void* ah, float* out, int n) {
  if (n <= 0) return;
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = 0;
  p.ah = static_cast<const _Float16*>(ah);
  p.out = out;
  p.ldo = m;
  const int wmode = FastWmmaMode();
  const int rgi_maj = DenseRgiMajor();
  if (wmode == 1 && (m % 128 == 0)) {
    const int rgn = m / 128;
    const bool use128 = (n >= 96 && DenseBnPref() == 128);
    if (use128) {
      const dim3 grid(((n + 127) / 128) * rgn);
      if (k == 2304) k_gemm_bk32_m128_n128<FMT_Q8, 0, 2304, true, false><<<grid, 256, 0, s>>>(p, rgn, n, {}, rgi_maj);
      else if (k == 3072) k_gemm_bk32_m128_n128<FMT_Q8, 0, 3072, true, false><<<grid, 256, 0, s>>>(p, rgn, n, {}, rgi_maj);
      else throw std::runtime_error("inkling2 fast: unsupported GemmQ8Direct K");
    } else {
      const dim3 grid(((n + 63) / 64) * rgn);
      if (k == 2304) k_gemm_bk32_m128_n64<FMT_Q8, 0, 64, 2304, true, false><<<grid, 256, 0, s>>>(p, rgn, n, {}, rgi_maj);
      else if (k == 3072) k_gemm_bk32_m128_n64<FMT_Q8, 0, 64, 3072, true, false><<<grid, 256, 0, s>>>(p, rgn, n, {}, rgi_maj);
      else throw std::runtime_error("inkling2 fast: unsupported GemmQ8Direct K");
    }
    Chk("gemm_q8_direct");
    return;
  }
  const int rg = (wmode && (m % 128 == 0)) ? DenseRgPref() : 2;
  const int bm = 32 * rg;
  if (m % bm) throw std::runtime_error("inkling2 fast: GemmQ8Direct rows not aligned");
  const int rgn = m / bm;
  const int nt = (n + 63) / 64;
  const dim3 grid(nt * rgn);
  if (wmode) {
    if (rg == 4) {
      if (k == 2304) k_gemm4_xor<FMT_Q8, 0, 64, 2304, 4, true><<<grid, 256, 0, s>>>(p, rgn, n);
      else if (k == 3072) k_gemm4_xor<FMT_Q8, 0, 64, 3072, 4, true><<<grid, 256, 0, s>>>(p, rgn, n);
      else throw std::runtime_error("inkling2 fast: unsupported GemmQ8Direct K");
    } else {
      if (k == 2304) k_gemm4_xor<FMT_Q8, 0, 64, 2304, 2, true><<<grid, 128, 0, s>>>(p, rgn, n);
      else if (k == 3072) k_gemm4_xor<FMT_Q8, 0, 64, 3072, 2, true><<<grid, 128, 0, s>>>(p, rgn, n);
      else throw std::runtime_error("inkling2 fast: unsupported GemmQ8Direct K");
    }
  } else {
    if (k == 2304) k_gemm4<FMT_Q8, 0, 64, 2304, 2, true><<<grid, 128, 0, s>>>(p, rgn, n);
    else if (k == 3072) k_gemm4<FMT_Q8, 0, 64, 3072, 2, true><<<grid, 128, 0, s>>>(p, rgn, n);
    else throw std::runtime_error("inkling2 fast: unsupported GemmQ8Direct K");
  }
  Chk("gemm_q8_direct");
}

void GemmDenseMulti(hipStream_t s, const DenseProjJob* jobs, int njobs, int k, const void* ah, int ntok) {
  if (njobs <= 0 || ntok <= 0) return;
  if (njobs > 5) throw std::runtime_error("inkling2 fast: GemmDenseMulti njobs > 5");
  const int wmode = FastWmmaMode();
  if (!wmode) {
    for (int i = 0; i < njobs; ++i)
      GemmQ8Direct(s, jobs[i].w, jobs[i].m, k, ah, jobs[i].out, ntok);
    return;
  }
  bool m128 = true;
  for (int i = 0; i < njobs; ++i)
    if (jobs[i].m % 128) m128 = false;
  const int rgi_maj = DenseRgiMajor();
  if (wmode == 1 && m128) {
    DenseMultiSpec ms{};
    ms.n = njobs;
    ms.cum_rgn[0] = 0;
    for (int i = 0; i < njobs; ++i) {
      ms.w[i] = jobs[i].w;
      ms.out[i] = jobs[i].out;
      ms.m[i] = jobs[i].m;
      ms.cum_rgn[i + 1] = ms.cum_rgn[i] + jobs[i].m / 128;
    }
    ms.tot_rgn = ms.cum_rgn[njobs];
    GP3 p{};
    p.ah = static_cast<const _Float16*>(ah);
    const bool use128 = (ntok >= 96 && DenseBnPref() == 128);
    if (use128) {
      const dim3 grid(((ntok + 127) / 128) * ms.tot_rgn);
      if (k == 2304) k_gemm_bk32_m128_n128<FMT_Q8, 0, 2304, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms, rgi_maj);
      else if (k == 3072) k_gemm_bk32_m128_n128<FMT_Q8, 0, 3072, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms, rgi_maj);
      else throw std::runtime_error("inkling2 fast: unsupported GemmDenseMulti K");
    } else {
      const dim3 grid(((ntok + 63) / 64) * ms.tot_rgn);
      if (k == 2304) k_gemm_bk32_m128_n64<FMT_Q8, 0, 64, 2304, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms, rgi_maj);
      else if (k == 3072) k_gemm_bk32_m128_n64<FMT_Q8, 0, 64, 3072, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms, rgi_maj);
      else throw std::runtime_error("inkling2 fast: unsupported GemmDenseMulti K");
    }
    Chk("gemm_dense_multi");
    return;
  }
  const int rg = (m128 && DenseRgPref() == 4) ? 4 : 2;
  const int bm = 32 * rg;
  DenseMultiSpec ms{};
  ms.n = njobs;
  ms.cum_rgn[0] = 0;
  for (int i = 0; i < njobs; ++i) {
    if (jobs[i].m % bm) throw std::runtime_error("inkling2 fast: GemmDenseMulti m not aligned");
    ms.w[i] = jobs[i].w;
    ms.out[i] = jobs[i].out;
    ms.m[i] = jobs[i].m;
    ms.cum_rgn[i + 1] = ms.cum_rgn[i] + jobs[i].m / bm;
  }
  ms.tot_rgn = ms.cum_rgn[njobs];
  GP3 p{};
  p.ah = static_cast<const _Float16*>(ah);
  const int nt = (ntok + 63) / 64;
  const dim3 grid(nt * ms.tot_rgn);
  if (rg == 4) {
    if (k == 2304) k_gemm4_xor<FMT_Q8, 0, 64, 2304, 4, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms);
    else if (k == 3072) k_gemm4_xor<FMT_Q8, 0, 64, 3072, 4, true, true><<<grid, 256, 0, s>>>(p, 0, ntok, ms);
    else throw std::runtime_error("inkling2 fast: unsupported GemmDenseMulti K");
  } else {
    if (k == 2304) k_gemm4_xor<FMT_Q8, 0, 64, 2304, 2, true, true><<<grid, 128, 0, s>>>(p, 0, ntok, ms);
    else if (k == 3072) k_gemm4_xor<FMT_Q8, 0, 64, 3072, 2, true, true><<<grid, 128, 0, s>>>(p, 0, ntok, ms);
    else throw std::runtime_error("inkling2 fast: unsupported GemmDenseMulti K");
  }
  Chk("gemm_dense_multi");
}

void GemvQ8ExactSoftcap(hipStream_t s, const void* w, int m, int k, const float* x, float* out,
                        float softcap) {
  if (k > 3072 || (k & 31)) throw std::runtime_error("inkling2 fast: unsupported GemvQ8ExactSoftcap K");
  k_gemv_q8_exact_softcap<<<(m + 7) / 8, 256, 0, s>>>(static_cast<const uint8_t*>(w), m, k, x, out,
                                                      softcap);
  Chk("gemv_q8_exact_softcap");
}

void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah, float* out,
               const GemmItems& it) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = 0;
  p.ah = static_cast<const _Float16*>(ah);
  p.nitems = it.nitems;
  p.item_e = it.item_e;
  p.item_start = it.item_start;
  p.item_n = it.item_n;
  p.out = out;
  p.ldo = m;
  constexpr int RG = 2, BM = 32 * RG;
  if (m % BM) throw std::runtime_error("inkling2 fast: dense gemm rows not a multiple of 64");
  const int rgn = m / BM;
  const dim3 grid(it.max_items * rgn);
  if (k == 2304)
    k_gemm4<FMT_Q8, 0, 64, 2304, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else if (k == 3072)
    k_gemm4<FMT_Q8, 0, 64, 3072, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else
    throw std::runtime_error("inkling2 fast: unsupported dense gemm K");
  Chk("gemm_dense");
}

void MoeRoute(hipStream_t s, const int* ids, const float* wts, int p, int tile, const MoeWs& ws) {
  hipMemsetAsync(ws.cnt, 0, 128 * 4, s);
  k_hist<<<(p + 255) / 256, 256, 0, s>>>(ids, p, ws.cnt);
  if (FastWmmaEnabled() && MoeMultiTileEnabled()) {
    k_scan_items_mt<<<1, 128, 0, s>>>(ws.cnt, ws.goff, ws.fill,
                                      ws.nitems, ws.item_e, ws.item_start, ws.item_n,
                                      ws.nitems32, ws.item_e32, ws.item_start32, ws.item_n32,
                                      ws.nitems16, ws.item_e16, ws.item_start16, ws.item_n16);
  } else if (FastWmmaMode() == 1 && tile >= 128 && MoeTilePref() == 129) {
    k_scan_items_128_32<<<1, 128, 0, s>>>(ws.cnt, ws.goff, ws.fill,
                                          ws.nitems, ws.item_e, ws.item_start, ws.item_n,
                                          ws.nitems32, ws.item_e32, ws.item_start32, ws.item_n32);
  } else {
    k_scan_items<<<1, 128, 0, s>>>(ws.cnt, tile, ws.goff, ws.fill, ws.nitems, ws.item_e, ws.item_start,
                                   ws.item_n);
  }
  k_scatter<<<(p + 255) / 256, 256, 0, s>>>(ids, wts, p, ws.goff, ws.fill, ws.postok, ws.pair, ws.posw);
  Chk("moe_route");
}

template <int FMT, int BN, int RG, int KIND>
static void gu_launch(hipStream_t s, GP3& p, int max_items) {
  constexpr int rgn = 1152 / (16 * RG);
  if constexpr (KIND == 2) {
    if constexpr (BN == 128)
      k_gemm_bk32_m128_n128<FMT, 1, 2304><<<dim3(max_items * rgn), 256, 0, s>>>(p, rgn);
    else
      k_gemm_bk32_m128_n64<FMT, 1, BN, 2304><<<dim3(max_items * rgn), 256, 0, s>>>(p, rgn);
  } else if constexpr (KIND == 1) {
    k_gemm4_xor<FMT, 1, BN, 2304, RG><<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
  } else {
    k_gemm4<FMT, 1, BN, 2304, RG><<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
  }
}
template <int FMT, int BN, int RG, int KIND>
static void dn_launch(hipStream_t s, GP3& p, int max_items) {
  constexpr int rgn = 2304 / (32 * RG);
  if constexpr (KIND == 2) {
    if constexpr (BN == 128)
      k_gemm_bk32_m128_n128<FMT, 2, 1152><<<dim3(max_items * rgn), 256, 0, s>>>(p, rgn);
    else
      k_gemm_bk32_m128_n64<FMT, 2, BN, 1152><<<dim3(max_items * rgn), 256, 0, s>>>(p, rgn);
  } else if constexpr (KIND == 1) {
    k_gemm4_xor<FMT, 2, BN, 1152, RG><<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
  } else {
    k_gemm4<FMT, 2, BN, 1152, RG><<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
  }
}

void MoeGuPrefill(hipStream_t s, int fmt, int tile, const void* w, const float* escale, const void* ah,
                  void* act16, const MoeWs& ws, int max_items, float beta, float lb, int ff) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = (size_t)(fmt == kFmtNvfp4 ? 2304 / 64 * 36 : 2304 / 32 * 34) * 2 * ff;
  p.escale = escale;
  p.ah = static_cast<const _Float16*>(ah);
  p.actrow = ws.postok;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.outh = static_cast<_Float16*>(act16);
  p.beta = beta;
  p.lb = lb;
  const int wmode = FastWmmaMode();
  if (!wmode) {
    if (fmt == kFmtNvfp4) {
      if (tile == 32) gu_launch<FMT_NVFP4, 32, 2, 0>(s, p, max_items);
      else gu_launch<FMT_NVFP4, 64, 4, 0>(s, p, max_items);
    } else {
      if (tile == 32) gu_launch<FMT_Q8, 32, 2, 0>(s, p, max_items);
      else gu_launch<FMT_Q8, 64, 4, 0>(s, p, max_items);
    }
    Chk("moe_gu_prefill");
    return;
  }
  if (wmode == 1 && !MoeMultiTileEnabled()) {
    auto launch_tile = [&](int tsz) {
      if (fmt == kFmtNvfp4) {
        if (tsz >= 128) {
          gu_launch<FMT_NVFP4, 128, 4, 2>(s, p, max_items);
          if (MoeTilePref() == 129) {
            GP3 pt = p;
            pt.nitems = ws.nitems32; pt.item_e = ws.item_e32; pt.item_start = ws.item_start32; pt.item_n = ws.item_n32;
            gu_launch<FMT_NVFP4, 32, 4, 2>(s, pt, 128);
          }
        } else if (tsz == 32) gu_launch<FMT_NVFP4, 32, 4, 2>(s, p, max_items);
        else gu_launch<FMT_NVFP4, 64, 4, 2>(s, p, max_items);
      } else {
        if (tsz >= 128) {
          gu_launch<FMT_Q8, 128, 4, 2>(s, p, max_items);
          if (MoeTilePref() == 129) {
            GP3 pt = p;
            pt.nitems = ws.nitems32; pt.item_e = ws.item_e32; pt.item_start = ws.item_start32; pt.item_n = ws.item_n32;
            gu_launch<FMT_Q8, 32, 4, 2>(s, pt, 128);
          }
        } else if (tsz == 32) gu_launch<FMT_Q8, 32, 4, 2>(s, p, max_items);
        else gu_launch<FMT_Q8, 64, 4, 2>(s, p, max_items);
      }
    };
    launch_tile(tile);
    Chk("moe_gu_prefill");
    return;
  }
  const int mrg = MoeRgPref();
  if (MoeMultiTileEnabled()) {
    if (fmt == kFmtNvfp4) {
      if (mrg == 4) gu_launch<FMT_NVFP4, 64, 4, 1>(s, p, max_items);
      else gu_launch<FMT_NVFP4, 64, 2, 1>(s, p, max_items);
      p.nitems = ws.nitems32; p.item_e = ws.item_e32; p.item_start = ws.item_start32; p.item_n = ws.item_n32;
      gu_launch<FMT_NVFP4, 32, 2, 1>(s, p, 128);
      p.nitems = ws.nitems16; p.item_e = ws.item_e16; p.item_start = ws.item_start16; p.item_n = ws.item_n16;
      k_gemm4_n16<FMT_NVFP4, 1, 2304><<<dim3(128 * 36), 64, 0, s>>>(p, 36);
    } else {
      if (mrg == 4) gu_launch<FMT_Q8, 64, 4, 1>(s, p, max_items);
      else gu_launch<FMT_Q8, 64, 2, 1>(s, p, max_items);
      p.nitems = ws.nitems32; p.item_e = ws.item_e32; p.item_start = ws.item_start32; p.item_n = ws.item_n32;
      gu_launch<FMT_Q8, 32, 2, 1>(s, p, 128);
      p.nitems = ws.nitems16; p.item_e = ws.item_e16; p.item_start = ws.item_start16; p.item_n = ws.item_n16;
      k_gemm4_n16<FMT_Q8, 1, 2304><<<dim3(128 * 36), 64, 0, s>>>(p, 36);
    }
  } else {
    if (fmt == kFmtNvfp4) {
      if (tile == 32) gu_launch<FMT_NVFP4, 32, 2, 1>(s, p, max_items);
      else if (mrg == 4) gu_launch<FMT_NVFP4, 64, 4, 1>(s, p, max_items);
      else gu_launch<FMT_NVFP4, 64, 2, 1>(s, p, max_items);
    } else {
      if (tile == 32) gu_launch<FMT_Q8, 32, 2, 1>(s, p, max_items);
      else if (mrg == 4) gu_launch<FMT_Q8, 64, 4, 1>(s, p, max_items);
      else gu_launch<FMT_Q8, 64, 2, 1>(s, p, max_items);
    }
  }
  Chk("moe_gu_prefill");
}

void MoeDownPrefill(hipStream_t s, int fmt, int tile, const void* w, const float* escale,
                    const void* act16, float* y, float* pairs, int ntok, const MoeWs& ws, int max_items,
                    int d, bool sum_pairs, int prefix_cut, int k_eff) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = (size_t)(fmt == kFmtNvfp4 ? 1152 / 64 * 36 : 1152 / 32 * 34) * d;
  p.escale = escale;
  p.ah = static_cast<const _Float16*>(act16);
  p.actrow = nullptr;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.out = pairs;
  p.ldo = d;
  p.postok = ws.postok;
  p.pair = ws.pair;
  p.posw = ws.posw;
  const int wmode = FastWmmaMode();
  if (!wmode) {
    if (fmt == kFmtNvfp4) {
      if (tile == 32) dn_launch<FMT_NVFP4, 32, 2, 0>(s, p, max_items);
      else dn_launch<FMT_NVFP4, 64, 4, 0>(s, p, max_items);
    } else {
      if (tile == 32) dn_launch<FMT_Q8, 32, 2, 0>(s, p, max_items);
      else dn_launch<FMT_Q8, 64, 4, 0>(s, p, max_items);
    }
    if (sum_pairs) k_sum_pairs<<<ntok, 256, 0, s>>>(pairs, y, d, prefix_cut, k_eff);
    Chk("moe_down_prefill");
    return;
  }
  if (wmode == 1 && !MoeMultiTileEnabled()) {
    auto launch_tile = [&](int tsz) {
      if (fmt == kFmtNvfp4) {
        if (tsz >= 128) {
          dn_launch<FMT_NVFP4, 128, 4, 2>(s, p, max_items);
          if (MoeTilePref() == 129) {
            GP3 pt = p;
            pt.nitems = ws.nitems32; pt.item_e = ws.item_e32; pt.item_start = ws.item_start32; pt.item_n = ws.item_n32;
            dn_launch<FMT_NVFP4, 32, 4, 2>(s, pt, 128);
          }
        } else if (tsz == 32) dn_launch<FMT_NVFP4, 32, 4, 2>(s, p, max_items);
        else dn_launch<FMT_NVFP4, 64, 4, 2>(s, p, max_items);
      } else {
        if (tsz >= 128) {
          dn_launch<FMT_Q8, 128, 4, 2>(s, p, max_items);
          if (MoeTilePref() == 129) {
            GP3 pt = p;
            pt.nitems = ws.nitems32; pt.item_e = ws.item_e32; pt.item_start = ws.item_start32; pt.item_n = ws.item_n32;
            dn_launch<FMT_Q8, 32, 4, 2>(s, pt, 128);
          }
        } else if (tsz == 32) dn_launch<FMT_Q8, 32, 4, 2>(s, p, max_items);
        else dn_launch<FMT_Q8, 64, 4, 2>(s, p, max_items);
      }
    };
    launch_tile(tile);
    if (sum_pairs) k_sum_pairs<<<ntok, 256, 0, s>>>(pairs, y, d, prefix_cut, k_eff);
    Chk("moe_down_prefill");
    return;
  }
  const int mrg = MoeRgPref();
  if (MoeMultiTileEnabled()) {
    if (fmt == kFmtNvfp4) {
      if (mrg == 4) dn_launch<FMT_NVFP4, 64, 4, 1>(s, p, max_items);
      else dn_launch<FMT_NVFP4, 64, 2, 1>(s, p, max_items);
      p.nitems = ws.nitems32; p.item_e = ws.item_e32; p.item_start = ws.item_start32; p.item_n = ws.item_n32;
      dn_launch<FMT_NVFP4, 32, 2, 1>(s, p, 128);
      p.nitems = ws.nitems16; p.item_e = ws.item_e16; p.item_start = ws.item_start16; p.item_n = ws.item_n16;
      k_gemm4_n16<FMT_NVFP4, 2, 1152><<<dim3(128 * 36), 64, 0, s>>>(p, 36);
    } else {
      if (mrg == 4) dn_launch<FMT_Q8, 64, 4, 1>(s, p, max_items);
      else dn_launch<FMT_Q8, 64, 2, 1>(s, p, max_items);
      p.nitems = ws.nitems32; p.item_e = ws.item_e32; p.item_start = ws.item_start32; p.item_n = ws.item_n32;
      dn_launch<FMT_Q8, 32, 2, 1>(s, p, 128);
      p.nitems = ws.nitems16; p.item_e = ws.item_e16; p.item_start = ws.item_start16; p.item_n = ws.item_n16;
      k_gemm4_n16<FMT_Q8, 2, 1152><<<dim3(128 * 36), 64, 0, s>>>(p, 36);
    }
  } else {
    if (fmt == kFmtNvfp4) {
      if (tile == 32) dn_launch<FMT_NVFP4, 32, 2, 1>(s, p, max_items);
      else if (mrg == 4) dn_launch<FMT_NVFP4, 64, 4, 1>(s, p, max_items);
      else dn_launch<FMT_NVFP4, 64, 2, 1>(s, p, max_items);
    } else {
      if (tile == 32) dn_launch<FMT_Q8, 32, 2, 1>(s, p, max_items);
      else if (mrg == 4) dn_launch<FMT_Q8, 64, 4, 1>(s, p, max_items);
      else dn_launch<FMT_Q8, 64, 2, 1>(s, p, max_items);
    }
  }
  if (sum_pairs) k_sum_pairs<<<ntok, 256, 0, s>>>(pairs, y, d, prefix_cut, k_eff);
  Chk("moe_down_prefill");
}

void AttnPrefill(hipStream_t s, const PrefillAttn& a) {
  if (a.fuse_kv_conv) {
    k_kv_conv_write_p<<<(a.n * 8 + 3) / 4, 128, 0, s>>>(
        a.k, a.v, a.cs_k, a.cs_v, a.wk, a.wv, a.dk, a.dv, a.n, a.pos0, a.cap,
        static_cast<__half*>(a.kc), static_cast<__half*>(a.vc), a.conv_scale, a.qk_thr, a.eps);
    k_conv_state_pair_p<<<8, 256, 0, s>>>(a.k, a.v, a.cs_k, a.cs_v, a.n);
  } else {
    k_kv_write<<<(a.n * 8 + 3) / 4, 128, 0, s>>>(a.k, a.v, a.n, a.pos0, a.cap,
                                                static_cast<__half*>(a.kc),
                                                static_cast<__half*>(a.vc), a.qk_thr, a.eps);
  }
  k_qr_prep<<<(a.n * 24 + 3) / 4, 128, 0, s>>>(a.q, a.r, a.qscale, a.rclip, a.n, a.pos0, a.swa, a.qk_thr,
                                                a.r_thr, a.tau_floor, a.tau_alpha,
                                                static_cast<__half*>(a.qn), a.rn);
  PfArgs pa{};
  pa.kc = static_cast<const __half*>(a.kc);
  pa.vc = static_cast<const __half*>(a.vc);
  pa.cap = a.cap;
  pa.swa = a.swa;
  pa.U = a.n;
  pa.p0 = a.pos0;
  pa.qn = static_cast<const __half*>(a.qn);
  pa.rn = a.rn;
  pa.sink = a.sink;
  pa.gate = a.gate;
  pa.bt = static_cast<const __half*>(a.bt);
  pa.out = a.out;
  static const int attn_mode = []() {
    const char* v = std::getenv("INKLING2_FAST_ATTN_P");
    return v ? std::atoi(v) : 4;
  }();
  if (!a.swa && attn_mode == 3) {
    const int nq16 = (a.n + 15) / 16;
    const int nbx = (nq16 * 3 + 7) / 8;
    attn_prefill_g256<<<dim3(nbx * 8), 256, 0, s>>>(pa, nbx);
  } else if (!a.swa && attn_mode == 4) {
    const int nbx = (a.n + 63) / 64;
    static const bool sparse_on = []() {
      const char* v = std::getenv("INKLING2_SPARSE_ATTN_P");
      return v == nullptr || std::atoi(v) != 0;
    }();
    static const int sparse_budget_tiles = []() {
      const char* v = std::getenv("INKLING2_SPARSE_TOPK");
      int tok = v ? std::atoi(v) : 2048;
      int tiles = tok / ia::PF_KT;
      if (tiles < 16) tiles = 16;
      if (tiles > 64) tiles = 64;
      return tiles;
    }();
    const int total_keys = a.pos0 + a.n;
    const int ntiles_all = (total_keys + ia::PF_KT - 1) / ia::PF_KT;
    if (LossyPrefillEnabled() && sparse_on && ntiles_all > sparse_budget_tiles) {
      static __half* d_k_mm = nullptr;
      static int k_mm_tiles_cap = 0;
      static int* d_sel_tiles = nullptr;
      static size_t sel_tiles_cap = 0;
      static int* d_sel_cnt = nullptr;
      static size_t sel_cnt_cap = 0;
      if (ntiles_all > k_mm_tiles_cap) {
        if (d_k_mm) (void)hipFree(d_k_mm);
        k_mm_tiles_cap = std::max(ntiles_all, 1024);
        const size_t mm_bytes = static_cast<size_t>(k_mm_tiles_cap) * ia::NKV * 2 * ia::HD * sizeof(__half);
        if (hipMalloc(&d_k_mm, mm_bytes) != hipSuccess) throw std::runtime_error("inkling2 fast: alloc k_mm");
      }
      const size_t need_sel = static_cast<size_t>(ia::NKV) * nbx * sparse_budget_tiles;
      if (need_sel > sel_tiles_cap) {
        if (d_sel_tiles) (void)hipFree(d_sel_tiles);
        sel_tiles_cap = std::max(need_sel, static_cast<size_t>(ia::NKV) * 64 * 64);
        if (hipMalloc(&d_sel_tiles, sel_tiles_cap * sizeof(int)) != hipSuccess)
          throw std::runtime_error("inkling2 fast: alloc sel_tiles");
      }
      const size_t need_cnt = static_cast<size_t>(ia::NKV) * nbx;
      if (need_cnt > sel_cnt_cap) {
        if (d_sel_cnt) (void)hipFree(d_sel_cnt);
        sel_cnt_cap = std::max(need_cnt, static_cast<size_t>(ia::NKV) * 64);
        if (hipMalloc(&d_sel_cnt, sel_cnt_cap * sizeof(int)) != hipSuccess)
          throw std::runtime_error("inkling2 fast: alloc sel_cnt");
      }
      k_build_k_minmax<<<dim3(ntiles_all, ia::NKV), 64, 0, s>>>(pa.kc, total_keys, d_k_mm);
      k_select_quest_tiles<<<dim3(nbx, ia::NKV), 128, 0, s>>>(
          pa.qn, d_k_mm, a.pos0, a.n, nbx, sparse_budget_tiles, a.is_last_ubatch,
          d_sel_tiles, d_sel_cnt);
      pa.sel_tiles = d_sel_tiles;
      pa.sel_cnt = d_sel_cnt;
      pa.max_sel = sparse_budget_tiles;
    }
    attn_prefill_g384_pf<true><<<dim3(nbx * 8), 384, 0, s>>>(pa, nbx);
  } else if (!a.swa && attn_mode == 5) {
    const int nbx = (a.n + 63) / 64;
    attn_prefill_g384_pf<false><<<dim3(nbx * 8), 384, 0, s>>>(pa, nbx);
  } else if (attn_mode == 2) {
    attn_prefill_xor<2><<<dim3((a.n + 31) / 32, 8), 192, 0, s>>>(pa);
  } else if (attn_mode == 1) {
    attn_prefill_xor<4><<<dim3((a.n + 63) / 64, 8), 384, 0, s>>>(pa);
  } else {
    attn_prefill<4><<<dim3((a.n + 63) / 64, 8), 384, 0, s>>>(pa);
  }
  Chk("attn_prefill");
}


static bool WmmaCtlEnabled() {
  static const bool on = []() {
    const char* v = std::getenv("INKLING2_WMMA_CTL_P");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return on && LossyPrefillEnabled();
}
static bool AllHaveDownH(const CtlPJobs& jobs) {
  for (int i = 0; i < jobs.n; ++i)
    if (!jobs.j[i].down_h) return false;
  return jobs.n > 0;
}
static bool AllHaveGainForgetH(const CtlPJobs& jobs) {
  for (int i = 0; i < jobs.n; ++i)
    if (!jobs.j[i].gain_h || !jobs.j[i].forget_h) return false;
  return jobs.n > 0;
}
static bool FastCtlEnabled() {
  static const bool on = []() {
    const char* v = std::getenv("INKLING2_FAST_CTL_P");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return on;
}
static int FastCtlV3Mode() {
  static const int mode = []() {
    const char* v = std::getenv("INKLING2_FAST_CTL_V3");
    return v ? std::atoi(v) : 2;  // 2 = swizzled v3+r32 default, 1 = fine 64t, 0 = v2
  }();
  return mode;
}

static float* EnsureCtlInvBuf(int n_jobs, int t) {
  static float* d_inv = nullptr;
  static size_t cap = 0;
  const size_t need = static_cast<size_t>(n_jobs) * 2 * t;
  if (need > cap) {
    if (d_inv) (void)hipFree(d_inv);
    cap = std::max<size_t>(need, 3ull * 2ull * 4096ull);
    const hipError_t e = hipMalloc(&d_inv, cap * sizeof(float));
    if (e != hipSuccess) throw std::runtime_error("inkling2 fast: alloc ctl inv failed");
  }
  return d_inv;
}

static void LaunchCtlGate(hipStream_t s, const GateJobs& g, int njobs, int t, float eps, const float* inv_buf) {
  const int v3 = FastCtlV3Mode();
  if (v3 == 1 && t >= 128) {
    k_gate_p_t32_r32<<<dim3((t + 31) / 32, 2, njobs), 64, 0, s>>>(g, t, inv_buf);
  } else if (v3 >= 2 && t >= 256) {
    if (njobs == 1) {
      k_gate_p_v3_r32<<<dim3((t + 63) / 64, 2, 1), 128, 0, s>>>(g, t, inv_buf);
    } else {
      k_gate_p_v3<64, 64, 32><<<dim3((t + 63) / 64, 1, njobs), 128, 0, s>>>(g, t, inv_buf);
    }
  } else {
    if (t >= 1280 && njobs >= 3) {
      k_gate_p_tile_v2<64, 64, 32><<<dim3((t + 63) / 64, 1, njobs), 256, 0, s>>>(g, t, inv_buf);
    } else if (t >= 512) {
      k_gate_p_tile_v2<64, 32, 32><<<dim3((t + 63) / 64, 2, njobs), 256, 0, s>>>(g, t, inv_buf);
    } else {
      k_gate_p_tile_v2<32, 16, 64><<<dim3((t + 31) / 32, 4, njobs), 256, 0, s>>>(g, t, inv_buf);
    }
  }
  (void)eps;
}

void CtlGateOnlyPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps) {
  GateJobs g{};
  for (int i = 0; i < jobs.n; ++i) {
    const CtlPJob& c = jobs.j[i];
    g.j[i] = {c.x, c.ldx, c.msg, c.ldm, c.down, 4608, 2304, 2304, 1, c.g64, 64, 0};
  }
  if (!FastCtlEnabled()) {
    k_gate_p<<<dim3((t + 7) / 8, 1, jobs.n), 256, 0, s>>>(g, t, eps);
    Chk("ctl_gate_only_p");
    return;
  }
  float* inv_buf = EnsureCtlInvBuf(jobs.n, t);
  k_ctl_rms_p<<<dim3((t + 7) / 8, 2, jobs.n), 256, 0, s>>>(g, t, eps, inv_buf);
  if (WmmaCtlEnabled() && t >= 256 && AllHaveDownH(jobs)) {
    k_ctl_down_wmma_f16<<<dim3((t + 63) / 64, 1, jobs.n), 128, 0, s>>>(jobs.j[0], jobs.j[1], jobs.j[2], t, inv_buf);
  } else {
    LaunchCtlGate(s, g, jobs.n, t, eps, inv_buf);
  }
  Chk("ctl_gate_only_p");
}

void CtlApplyOnePrefill(hipStream_t s, const CtlPJobs& jobs, int job_idx, int t) {
  if (!FastCtlEnabled()) {
    CtlPJobs single{};
    single.n = 1;
    single.j[0] = jobs.j[job_idx];
    k_ctl_apply_p<<<dim3((t + 7) / 8, 36, 1), 256, 0, s>>>(single, t);
    Chk("ctl_apply_one_p");
    return;
  }
  const int v3 = FastCtlV3Mode();
  if (WmmaCtlEnabled() && t >= 256 && jobs.j[job_idx].gain_h && jobs.j[job_idx].forget_h) {
    k_ctl_apply_wmma_f16<<<dim3((t + 63) / 64, 36, 1), 128, 0, s>>>(jobs.j[0], jobs.j[1], jobs.j[2], t, job_idx);
  } else if (v3 == 1 && t >= 128) {
    CtlPJobs single{};
    single.n = 1;
    single.j[0] = jobs.j[job_idx];
    k_ctl_apply_p_v4<<<dim3((t + 31) / 32, 36, 1), 128, 0, s>>>(single, t);
  } else if (v3 >= 2 && t >= 256) {
    k_ctl_apply_p_v3<<<dim3((t + 63) / 64, 36, 1), 128, 0, s>>>(jobs, t, job_idx);
  } else if (t >= 256) {
    CtlPJobs single{};
    single.n = 1;
    single.j[0] = jobs.j[job_idx];
    k_ctl_apply_p_c64<<<dim3((t + 63) / 64, 36, 1), 256, 0, s>>>(single, t);
  } else {
    CtlPJobs single{};
    single.n = 1;
    single.j[0] = jobs.j[job_idx];
    k_ctl_apply_p_tile<64><<<dim3((t + 63) / 64, 144, 1), 256, 0, s>>>(single, t);
  }
  Chk("ctl_apply_one_p");
}

void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps) {
  GateJobs g{};
  for (int i = 0; i < jobs.n; ++i) {
    const CtlPJob& c = jobs.j[i];
    g.j[i] = {c.x, c.ldx, c.msg, c.ldm, c.down, 4608, 2304, 2304, 1, c.g64, 64, 0};
  }
  if (!FastCtlEnabled()) {
    k_gate_p<<<dim3((t + 7) / 8, 1, jobs.n), 256, 0, s>>>(g, t, eps);
    k_ctl_apply_p<<<dim3((t + 7) / 8, 36, jobs.n), 256, 0, s>>>(jobs, t);
    Chk("ctl_prefill");
    return;
  }
  float* inv_buf = EnsureCtlInvBuf(jobs.n, t);
  k_ctl_rms_p<<<dim3((t + 7) / 8, 2, jobs.n), 256, 0, s>>>(g, t, eps, inv_buf);
  if (WmmaCtlEnabled() && t >= 256 && AllHaveDownH(jobs)) {
    k_ctl_down_wmma_f16<<<dim3((t + 63) / 64, 1, jobs.n), 128, 0, s>>>(jobs.j[0], jobs.j[1], jobs.j[2], t, inv_buf);
  } else {
    LaunchCtlGate(s, g, jobs.n, t, eps, inv_buf);
  }
  const int v3 = FastCtlV3Mode();
  if (WmmaCtlEnabled() && t >= 256 && AllHaveGainForgetH(jobs)) {
    k_ctl_apply_wmma_f16<<<dim3((t + 63) / 64, 36, jobs.n), 128, 0, s>>>(jobs.j[0], jobs.j[1], jobs.j[2], t, 0);
  } else if (v3 == 1 && t >= 128) {
    k_ctl_apply_p_v4<<<dim3((t + 31) / 32, 36, jobs.n), 128, 0, s>>>(jobs, t);
  } else if (v3 >= 2 && t >= 256) {
    k_ctl_apply_p_v3<<<dim3((t + 63) / 64, 36, jobs.n), 128, 0, s>>>(jobs, t);
  } else {
    if (t >= 256) {
      k_ctl_apply_p_c64<<<dim3((t + 63) / 64, 36, jobs.n), 256, 0, s>>>(jobs, t);
    } else {
      k_ctl_apply_p_tile<64><<<dim3((t + 63) / 64, 144, jobs.n), 256, 0, s>>>(jobs, t);
    }
  }
  Chk("ctl_prefill");
}

void RouterPrefill(hipStream_t s, const float* w, const float* x, float* logits, int t) {
  GateJobs g{};
  g.j[0] = {x, 2304, nullptr, 0, w, 2304, 2304, 0, 0, logits, 128, 0};
  if (!FastCtlEnabled()) {
    k_gate_p<<<dim3((t + 7) / 8, 2, 1), 256, 0, s>>>(g, t, 0.f);
    Chk("router_prefill");
    return;
  }
  const int v3 = FastCtlV3Mode();
  if (v3 == 1 && t >= 128) {
    k_gate_p_t32_r32<<<dim3((t + 31) / 32, 4, 1), 64, 0, s>>>(g, t, nullptr);
  } else if (v3 >= 2 && t >= 256) {
    k_gate_p_v3_r32<<<dim3((t + 63) / 64, 4, 1), 128, 0, s>>>(g, t, nullptr);
  } else if (t >= 1280) {
    k_gate_p_tile_v2<64, 64, 32><<<dim3((t + 63) / 64, 2, 1), 256, 0, s>>>(g, t, nullptr);
  } else if (t >= 512) {
    k_gate_p_tile_v2<64, 16, 64><<<dim3((t + 63) / 64, 8, 1), 256, 0, s>>>(g, t, nullptr);
  } else {
    k_gate_p_tile_v2<32, 16, 64><<<dim3((t + 31) / 32, 8, 1), 256, 0, s>>>(g, t, nullptr);
  }
  Chk("router_prefill");
}

void RouterWmmaF16(hipStream_t s, const void* w_f16, const void* ah_f16, float* logits, int t) {
  k_router_wmma_f16<<<dim3((t + 63) / 64, 2), 128, 0, s>>>(
      static_cast<const _Float16*>(w_f16), static_cast<const _Float16*>(ah_f16), logits, t);
  Chk("router_wmma_f16");
}

void TopkPrefill(hipStream_t s, const float* logits, const float* bias, int* ids, float* wts, int t,
                 float rscale, int prefix_cut, int k_eff) {
  k_topk_p<<<(t + 7) / 8, 256, 0, s>>>(logits, bias, ids, wts, t, rscale, prefix_cut, k_eff);
  Chk("topk_prefill");
}

void PostConvResidPrefill(hipStream_t s, const float* x, float* state, const float* w,
                          float* cur, float* blk, int t_count, float scale) {
  if (t_count <= 0) return;
  const int bt = (t_count >= 512) ? 32 : 8;
  k_post_conv_resid_p<<<dim3(9, (t_count + bt - 1) / bt), 64, 0, s>>>(x, state, w, cur, blk, t_count, bt,
                                                                      scale);
  k_conv_state_single_p<<<9, 256, 0, s>>>(x, state, t_count);
  Chk("post_conv_resid_p");
}

void SumPairsConvResidPrefill(hipStream_t s, const float* pairs, float* state, const float* w,
                              float* cur, int t_count, float scale, int prefix_cut, int k_eff) {
  if (t_count <= 0) return;
  const int bt = (t_count >= 512) ? 32 : 8;
  k_sum_pairs_conv_resid_p<<<dim3(9, (t_count + bt - 1) / bt), 64, 0, s>>>(pairs, state, w, cur,
                                                                           t_count, bt, scale,
                                                                           prefix_cut, k_eff);
  k_conv_state_sum8_p<<<9, 256, 0, s>>>(pairs, state, t_count, prefix_cut, k_eff);
  Chk("sum_pairs_conv_resid_p");
}

void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w, int rows, float* out,
                   int ldo, int t) {
  SkinnyJob sj{x, ldx, w, rows, out, ldo};
  SkinnyPrefillMulti(s, &sj, 1, t);
}

void SkinnyPrefillMulti(hipStream_t s, const SkinnyJob* jobs, int njobs, int t) {
  if (njobs <= 0 || t <= 0) return;
  GateJobs g{};
  int max_rows = 0;
  for (int i = 0; i < njobs; ++i) {
    g.j[i] = {jobs[i].x, jobs[i].ldx, nullptr, 0, jobs[i].w, 2304, 2304, 0, 0, jobs[i].out, jobs[i].ldo,
              jobs[i].rows};
    if (jobs[i].rows > max_rows) max_rows = jobs[i].rows;
  }
  if (!FastCtlEnabled()) {
    k_gate_p<<<dim3((t + 7) / 8, 1, njobs), 256, 0, s>>>(g, t, 0.f);
    Chk("skinny_prefill_multi");
    return;
  }
  const int gy = (max_rows + 15) / 16;
  const int v3 = FastCtlV3Mode();
  if (v3 == 1 && t >= 128 && max_rows <= 32) {
    k_gate_p_t32_r32<<<dim3((t + 31) / 32, 1, njobs), 64, 0, s>>>(g, t, nullptr);
  } else if (v3 >= 2 && t >= 256 && max_rows <= 32) {
    k_gate_p_v3_r32<<<dim3((t + 63) / 64, 1, njobs), 128, 0, s>>>(g, t, nullptr);
  } else if (v3 >= 2 && t >= 256 && max_rows <= 64) {
    k_gate_p_v3<64, 64, 32><<<dim3((t + 63) / 64, 1, njobs), 128, 0, s>>>(g, t, nullptr);
  } else if (t >= 64) {
    k_gate_p_tile_v2<32, 16, 64><<<dim3((t + 31) / 32, gy, njobs), 256, 0, s>>>(g, t, nullptr);
  } else {
    k_gate_p<<<dim3((t + 7) / 8, 1, njobs), 256, 0, s>>>(g, t, 0.f);
  }
  Chk("skinny_prefill_multi");
}

}  // namespace gufo::models::inkling2::fast
