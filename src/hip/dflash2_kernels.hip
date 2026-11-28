#include "src/hip/dflash2_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::inkling2::dflash2 {
namespace {

constexpr int k_warp = 32;

typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v4u_a2 __attribute__((ext_vector_type(4), aligned(2)));

void check_hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("inkling2 dflash2: ") + what + ": " +
                             hipGetErrorString(err));
  }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor(val, off, 32);
  }
  return val;
}

__device__ __forceinline__ float warp_max(float val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = fmaxf(val, __shfl_xor(val, off, 32));
  }
  return val;
}

__device__ __forceinline__ float block_sum_256(float val, float* shared_red) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  val = warp_sum(val);
  if (lane == 0) shared_red[wid] = val;
  __syncthreads();
  float sum = (threadIdx.x < 8) ? shared_red[threadIdx.x] : 0.0f;
  if (wid == 0) sum = warp_sum(sum);
  if (threadIdx.x == 0) shared_red[0] = sum;
  __syncthreads();
  return shared_red[0];
}

__device__ __forceinline__ int dot4_s8(uint32_t a, uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d) {
  auto clamp_i8 = [](float v) -> uint32_t {
    int iv = static_cast<int>(rintf(v));
    iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
  };
  return clamp_i8(a) | (clamp_i8(b) << 8) | (clamp_i8(c) << 16) | (clamp_i8(d) << 24);
}

// ---------------- 1. Concatenate 4 target visit taps ----------------
struct tap_ptrs {
  const float* t0;
  const float* t1;
  const float* t2;
  const float* t3;
};

__global__ void __launch_bounds__(256) k_cat_taps(tap_ptrs src, int row_offset, int n_rows,
                                                  float* __restrict__ dst) {
  const int row = blockIdx.y;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (row >= n_rows || idx >= k_dim) return;
  const size_t src_idx = static_cast<size_t>(row + row_offset) * k_dim + idx;
  float* out_row = dst + static_cast<size_t>(row) * (4 * k_dim);
  out_row[idx] = src.t0[src_idx];
  out_row[k_dim + idx] = src.t1[src_idx];
  out_row[2 * k_dim + idx] = src.t2[src_idx];
  out_row[3 * k_dim + idx] = src.t3[src_idx];
}

// ---------------- 2. RMSNorm (width = 2304) ----------------
__global__ void __launch_bounds__(256) k_rms_norm_2304(const float* __restrict__ x,
                                                       const float* __restrict__ w,
                                                       float* __restrict__ y, float eps) {
  __shared__ float shared_red[8];
  const size_t base_off = static_cast<size_t>(blockIdx.x) * k_dim;
  float vals[9];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    const float v = x[base_off + d];
    vals[i] = v;
    sum_sq += v * v;
  }
  const float inv_rms = rsqrtf(block_sum_256(sum_sq, shared_red) * (1.0f / 2304.0f) + eps);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    y[base_off + d] = vals[i] * inv_rms * w[d];
  }
}

// ---------------- 3A. V4 Zero-LDS, Zero-Barrier Pre-Quantized Dual-Plane sudot4 ----------------
// Quantizes `n_rows x K` once into MALL/L2 (`<= 116 KB` total!) using 8 warps per block,
// so all downstream Q8_0 GEMMs (`qkv_proj`, `o_proj`, `gate+up`, `down_proj`, `conv_proj`)
// run with **0 bytes LDS**, **0 `__syncthreads()`**, and **100% 32-wave/WGP RDNA3.5 occupancy**!
__global__ void __launch_bounds__(256)
    k_prequant_act_dual(const float* __restrict__ x, int k_full, int total_blocks,
                        v4u* __restrict__ out_hi, v4u* __restrict__ out_lo,
                        float* __restrict__ out_sc) {
  const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = threadIdx.x & 31;
  const int k_nu = k_full >> 5;
  const int b = blk / k_nu;
  const int u = blk % k_nu;

  const float v = x[static_cast<size_t>(b) * k_full + u * 32 + lane];
  const float amax = warp_max(fabsf(v));
  const float sc = amax * (1.0f / 127.0f);
  const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const float h_f = rintf(v * inv_sc);
  const int hi_i = max(-127, min(127, static_cast<int>(h_f)));
  const float rem = (v - static_cast<float>(hi_i) * sc) * (inv_sc * 256.0f);
  const int lo_i = max(-127, min(127, static_cast<int>(rintf(rem))));

  const uint32_t u_hi = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi_i)));
  const uint32_t u_lo = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lo_i)));

  // Pack 4 consecutive lanes into 1 uint32_t on `lane & 3 == 0`
  const uint32_t p_hi = u_hi | (__shfl_xor(u_hi, 1, 32) << 8) |
                        (__shfl_xor(u_hi, 2, 32) << 16) | (__shfl_xor(u_hi, 3, 32) << 24);
  const uint32_t p_lo = u_lo | (__shfl_xor(u_lo, 1, 32) << 8) |
                        (__shfl_xor(u_lo, 2, 32) << 16) | (__shfl_xor(u_lo, 3, 32) << 24);

  uint32_t* dst_hi32 = reinterpret_cast<uint32_t*>(out_hi + static_cast<size_t>(blk) * 2);
  uint32_t* dst_lo32 = reinterpret_cast<uint32_t*>(out_lo + static_cast<size_t>(blk) * 2);
  if ((lane & 3) == 0) {
    const int word = lane >> 2;  // 0..7
    dst_hi32[word] = p_hi;
    dst_lo32[word] = p_lo;
  }
  if (lane == 0) {
    out_sc[blk] = sc;
  }
}

template <int K_FULL, int NB, int WAVES, int LPR>
__global__ void __launch_bounds__(WAVES * k_warp)
    k_gemm_q8_preq_dual(const uint8_t* __restrict__ w_q8, const v4u* __restrict__ aq_hi,
                        const v4u* __restrict__ aq_lo, const float* __restrict__ asc,
                        float* __restrict__ y, int m) {
  constexpr int k_nu = K_FULL / 32;
  constexpr int k_rpw = k_warp / LPR;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = (LPR == 32) ? 0 : (lane / LPR);
  const int lir = (LPR == 32) ? lane : (lane % LPR);
  const int row = (blockIdx.x * WAVES + wave) * k_rpw + g;
  if (row >= m) return;

  const uint8_t* wrow = w_q8 + static_cast<size_t>(row) * (k_nu * 34);
  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

  for (int u = lir; u < k_nu; u += LPR) {
    const uint8_t* p = wrow + static_cast<size_t>(u) * 34;
    const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
    const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
    const float dw = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int blk = b * k_nu + u;
      const v4u ah0 = aq_hi[blk * 2 + 0], ah1 = aq_hi[blk * 2 + 1];
      const v4u al0 = aq_lo[blk * 2 + 0], al1 = aq_lo[blk * 2 + 1];
      int shi = dot4_s8(w0.x, ah0.x, 0);
      shi = dot4_s8(w0.y, ah0.y, shi);
      shi = dot4_s8(w0.z, ah0.z, shi);
      shi = dot4_s8(w0.w, ah0.w, shi);
      shi = dot4_s8(w1.x, ah1.x, shi);
      shi = dot4_s8(w1.y, ah1.y, shi);
      shi = dot4_s8(w1.z, ah1.z, shi);
      shi = dot4_s8(w1.w, ah1.w, shi);

      int slo = dot4_s8(w0.x, al0.x, 0);
      slo = dot4_s8(w0.y, al0.y, slo);
      slo = dot4_s8(w0.z, al0.z, slo);
      slo = dot4_s8(w0.w, al0.w, slo);
      slo = dot4_s8(w1.x, al1.x, slo);
      slo = dot4_s8(w1.y, al1.y, slo);
      slo = dot4_s8(w1.z, al1.z, slo);
      slo = dot4_s8(w1.w, al1.w, slo);

      const float exact_dot =
          fmaf(static_cast<float>(slo), 1.0f / 256.0f, static_cast<float>(shi));
      acc[b] = fmaf(exact_dot, dw * asc[blk], acc[b]);
    }
  }

#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float v = acc[b];
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, LPR);
    if (lir == 0) y[static_cast<size_t>(b) * m + row] = v;
  }
}

template <int NB, int WAVES>
__global__ void __launch_bounds__(WAVES * k_warp)
    k_gate_up_swiglu_q8_preq_dual(const uint8_t* __restrict__ w_gate,
                                  const uint8_t* __restrict__ w_up,
                                  const v4u* __restrict__ aq_hi,
                                  const v4u* __restrict__ aq_lo,
                                  const float* __restrict__ asc,
                                  float* __restrict__ y, int m) {
  constexpr int K_FULL = 2304;
  constexpr int k_nu = K_FULL / 32;  // 72
  constexpr int k_lpr = 16;
  constexpr int k_rpw = k_warp / k_lpr;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane / k_lpr;
  const int lir = lane % k_lpr;
  const int row = (blockIdx.x * WAVES + wave) * k_rpw + g;
  if (row >= m) return;

  const size_t full_rb = static_cast<size_t>(k_nu) * 34;
  const uint8_t* wg_row = w_gate + full_rb * row;
  const uint8_t* wu_row = w_up + full_rb * row;

  float acc_g[NB], acc_u[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int u = lir; u < k_nu; u += k_lpr) {
    const uint8_t* pg = wg_row + static_cast<size_t>(u) * 34;
    const uint8_t* pu = wu_row + static_cast<size_t>(u) * 34;
    const v4u wg0 = *reinterpret_cast<const v4u_a2*>(pg + 2);
    const v4u wg1 = *reinterpret_cast<const v4u_a2*>(pg + 18);
    const float dg = __half2float(*reinterpret_cast<const __half*>(pg));
    const v4u wu0 = *reinterpret_cast<const v4u_a2*>(pu + 2);
    const v4u wu1 = *reinterpret_cast<const v4u_a2*>(pu + 18);
    const float du = __half2float(*reinterpret_cast<const __half*>(pu));

#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int blk = b * k_nu + u;
      const v4u ah0 = aq_hi[blk * 2 + 0], ah1 = aq_hi[blk * 2 + 1];
      const v4u al0 = aq_lo[blk * 2 + 0], al1 = aq_lo[blk * 2 + 1];
      const float sc = asc[blk];

      int g_hi = dot4_s8(wg0.x, ah0.x, 0);
      g_hi = dot4_s8(wg0.y, ah0.y, g_hi);
      g_hi = dot4_s8(wg0.z, ah0.z, g_hi);
      g_hi = dot4_s8(wg0.w, ah0.w, g_hi);
      g_hi = dot4_s8(wg1.x, ah1.x, g_hi);
      g_hi = dot4_s8(wg1.y, ah1.y, g_hi);
      g_hi = dot4_s8(wg1.z, ah1.z, g_hi);
      g_hi = dot4_s8(wg1.w, ah1.w, g_hi);

      int g_lo = dot4_s8(wg0.x, al0.x, 0);
      g_lo = dot4_s8(wg0.y, al0.y, g_lo);
      g_lo = dot4_s8(wg0.z, al0.z, g_lo);
      g_lo = dot4_s8(wg0.w, al0.w, g_lo);
      g_lo = dot4_s8(wg1.x, al1.x, g_lo);
      g_lo = dot4_s8(wg1.y, al1.y, g_lo);
      g_lo = dot4_s8(wg1.z, al1.z, g_lo);
      g_lo = dot4_s8(wg1.w, al1.w, g_lo);

      int u_hi = dot4_s8(wu0.x, ah0.x, 0);
      u_hi = dot4_s8(wu0.y, ah0.y, u_hi);
      u_hi = dot4_s8(wu0.z, ah0.z, u_hi);
      u_hi = dot4_s8(wu0.w, ah0.w, u_hi);
      u_hi = dot4_s8(wu1.x, ah1.x, u_hi);
      u_hi = dot4_s8(wu1.y, ah1.y, u_hi);
      u_hi = dot4_s8(wu1.z, ah1.z, u_hi);
      u_hi = dot4_s8(wu1.w, ah1.w, u_hi);

      int u_lo = dot4_s8(wu0.x, al0.x, 0);
      u_lo = dot4_s8(wu0.y, al0.y, u_lo);
      u_lo = dot4_s8(wu0.z, al0.z, u_lo);
      u_lo = dot4_s8(wu0.w, al0.w, u_lo);
      u_lo = dot4_s8(wu1.x, al1.x, u_lo);
      u_lo = dot4_s8(wu1.y, al1.y, u_lo);
      u_lo = dot4_s8(wu1.z, al1.z, u_lo);
      u_lo = dot4_s8(wu1.w, al1.w, u_lo);

      acc_g[b] = fmaf(fmaf(static_cast<float>(g_lo), 1.0f / 256.0f, static_cast<float>(g_hi)), dg * sc, acc_g[b]);
      acc_u[b] = fmaf(fmaf(static_cast<float>(u_lo), 1.0f / 256.0f, static_cast<float>(u_hi)), du * sc, acc_u[b]);
    }
  }

#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float gv = acc_g[b], uv = acc_u[b];
#pragma unroll
    for (int off = k_lpr / 2; off > 0; off >>= 1) {
      gv += __shfl_xor(gv, off, k_lpr);
      uv += __shfl_xor(uv, off, k_lpr);
    }
    if (lir == 0) {
      y[static_cast<size_t>(b) * m + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
  }
}

// ---------------- 3B. Fallback LDS-Quantized GEMM (used for large-batch prefill `UpdateContext` when `n_rows > 8`) ----------------
template <int K_CHUNK, int NB>
__device__ __forceinline__ void quant_act_dual_plane(const float* __restrict__ x, int full_k,
                                                     int k_off, v4u* aq_hi, v4u* aq_lo,
                                                     float* asc) {
  constexpr int k_nu = K_CHUNK / 32;
  const int total_blocks = NB * k_nu;
  for (int it = threadIdx.x; it < total_blocks; it += blockDim.x) {
    const int b = it / k_nu;
    const int u = it % k_nu;
    const float4* xp =
        reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * full_k + k_off + u * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 t = xp[i];
      f[4 * i + 0] = t.x;
      f[4 * i + 1] = t.y;
      f[4 * i + 2] = t.z;
      f[4 * i + 3] = t.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const float sc = amax / 127.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const float inv_lo = inv_sc * 256.0f;
    uint32_t qh[8], ql[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v0 = f[4 * i + 0], v1 = f[4 * i + 1], v2 = f[4 * i + 2], v3 = f[4 * i + 3];
      const float h0 = rintf(v0 * inv_sc), h1 = rintf(v1 * inv_sc),
                  h2 = rintf(v2 * inv_sc), h3 = rintf(v3 * inv_sc);
      qh[i] = pack4_s8(h0, h1, h2, h3);
      ql[i] = pack4_s8((v0 - h0 * sc) * inv_lo, (v1 - h1 * sc) * inv_lo,
                       (v2 - h2 * sc) * inv_lo, (v3 - h3 * sc) * inv_lo);
    }
    asc[b * k_nu + u] = sc;
    aq_hi[(b * k_nu + u) * 2 + 0] = v4u{qh[0], qh[1], qh[2], qh[3]};
    aq_hi[(b * k_nu + u) * 2 + 1] = v4u{qh[4], qh[5], qh[6], qh[7]};
    aq_lo[(b * k_nu + u) * 2 + 0] = v4u{ql[0], ql[1], ql[2], ql[3]};
    aq_lo[(b * k_nu + u) * 2 + 1] = v4u{ql[4], ql[5], ql[6], ql[7]};
  }
  __syncthreads();
}

template <int NU, int NB, int LPR>
__device__ __forceinline__ void accum_q8_dual_sudot4(const uint8_t* __restrict__ wchunk, int lir,
                                                     const v4u* __restrict__ aq_hi,
                                                     const v4u* __restrict__ aq_lo,
                                                     const float* __restrict__ asc,
                                                     float (&acc)[NB]) {
  for (int u = lir; u < NU; u += LPR) {
    const uint8_t* p = wchunk + static_cast<size_t>(u) * 34;
    const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
    const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
    const float dw = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int idx = (b * NU + u) * 2;
      const v4u ah0 = aq_hi[idx + 0], ah1 = aq_hi[idx + 1];
      const v4u al0 = aq_lo[idx + 0], al1 = aq_lo[idx + 1];
      int shi = dot4_s8(w0.x, ah0.x, 0);
      shi = dot4_s8(w0.y, ah0.y, shi);
      shi = dot4_s8(w0.z, ah0.z, shi);
      shi = dot4_s8(w0.w, ah0.w, shi);
      shi = dot4_s8(w1.x, ah1.x, shi);
      shi = dot4_s8(w1.y, ah1.y, shi);
      shi = dot4_s8(w1.z, ah1.z, shi);
      shi = dot4_s8(w1.w, ah1.w, shi);

      int slo = dot4_s8(w0.x, al0.x, 0);
      slo = dot4_s8(w0.y, al0.y, slo);
      slo = dot4_s8(w0.z, al0.z, slo);
      slo = dot4_s8(w0.w, al0.w, slo);
      slo = dot4_s8(w1.x, al1.x, slo);
      slo = dot4_s8(w1.y, al1.y, slo);
      slo = dot4_s8(w1.z, al1.z, slo);
      slo = dot4_s8(w1.w, al1.w, slo);

      const float exact_dot =
          fmaf(static_cast<float>(slo), 1.0f / 256.0f, static_cast<float>(shi));
      acc[b] = fmaf(exact_dot, dw * asc[b * NU + u], acc[b]);
    }
  }
}

template <int K_FULL, int K_CHUNK, int NB, int WAVES, int LPR>
__global__ void __launch_bounds__(WAVES * k_warp)
    k_gemm_q8_dual_sudot4(const uint8_t* __restrict__ w_q8, const float* __restrict__ x,
                          float* __restrict__ y, int m) {
  constexpr int k_nu = K_CHUNK / 32;
  constexpr int k_nchunks = K_FULL / K_CHUNK;
  constexpr int k_rpw = k_warp / LPR;
  __shared__ v4u aq_hi[NB * k_nu * 2];
  __shared__ v4u aq_lo[NB * k_nu * 2];
  __shared__ float asc[NB * k_nu];

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = (LPR == 32) ? 0 : (lane / LPR);
  const int lir = (LPR == 32) ? lane : (lane % LPR);
  const int row = (blockIdx.x * WAVES + wave) * k_rpw + g;
  const int safe_row = (row < m) ? row : (m - 1);
  const size_t full_rb = static_cast<size_t>(K_FULL / 32) * 34;
  const uint8_t* wrow_base = w_q8 + full_rb * safe_row;

  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

  for (int kc = 0; kc < k_nchunks; ++kc) {
    quant_act_dual_plane<K_CHUNK, NB>(x, K_FULL, kc * K_CHUNK, aq_hi, aq_lo, asc);
    accum_q8_dual_sudot4<k_nu, NB, LPR>(
        wrow_base + static_cast<size_t>(kc * k_nu) * 34, lir, aq_hi, aq_lo, asc, acc);
    if (kc + 1 < k_nchunks) __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float v = acc[b];
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, LPR);
    if (row < m && lir == 0) y[static_cast<size_t>(b) * m + row] = v;
  }
}

template <int K_FULL>
void launch_gemm_q8_preq(hipStream_t stream, int m, const void* w_q8,
                         const prequant_scratch& pq, float* y, int n_rows) {
  const auto* w = static_cast<const uint8_t*>(w_q8);
  const auto* hi = static_cast<const v4u*>(pq.aq_hi);
  const auto* lo = static_cast<const v4u*>(pq.aq_lo);
  const float* sc = pq.asc;

  if (m <= 1024) {
    constexpr int k_waves = 4;
    const dim3 grid((m + k_waves - 1) / k_waves);
    switch (n_rows) {
      case 1: k_gemm_q8_preq_dual<K_FULL, 1, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 2: k_gemm_q8_preq_dual<K_FULL, 2, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 3: k_gemm_q8_preq_dual<K_FULL, 3, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 4: k_gemm_q8_preq_dual<K_FULL, 4, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 5: k_gemm_q8_preq_dual<K_FULL, 5, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 6: k_gemm_q8_preq_dual<K_FULL, 6, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      case 7: k_gemm_q8_preq_dual<K_FULL, 7, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
      default: k_gemm_q8_preq_dual<K_FULL, 8, k_waves, 32><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    }
    return;
  }

  constexpr int k_waves = 4;
  constexpr int k_rpb = k_waves * 2;  // 8 rows per block
  const dim3 grid((m + k_rpb - 1) / k_rpb);
  switch (n_rows) {
    case 1: k_gemm_q8_preq_dual<K_FULL, 1, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 2: k_gemm_q8_preq_dual<K_FULL, 2, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 3: k_gemm_q8_preq_dual<K_FULL, 3, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 4: k_gemm_q8_preq_dual<K_FULL, 4, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 5: k_gemm_q8_preq_dual<K_FULL, 5, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 6: k_gemm_q8_preq_dual<K_FULL, 6, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    case 7: k_gemm_q8_preq_dual<K_FULL, 7, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
    default: k_gemm_q8_preq_dual<K_FULL, 8, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, hi, lo, sc, y, m); break;
  }
}

template <int K_FULL, int K_CHUNK>
void launch_gemm_q8_dispatch(hipStream_t stream, int m, const void* w_q8, const float* x, float* y,
                             int n_rows) {
  const auto* w = static_cast<const uint8_t*>(w_q8);
  constexpr int k_waves = 4;
  constexpr int k_rpb = k_waves * 2;
  const dim3 grid((m + k_rpb - 1) / k_rpb);
  int done = 0;
  while (done < n_rows) {
    const int rem = n_rows - done;
    const float* xd = x + static_cast<size_t>(done) * K_FULL;
    float* yd = y + static_cast<size_t>(done) * m;
    if (rem >= 8) {
      k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 8, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m);
      done += 8;
    } else {
      switch (rem) {
        case 1: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 1, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        case 2: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 2, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        case 3: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 3, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        case 4: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 4, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        case 5: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 5, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        case 6: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 6, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
        default: k_gemm_q8_dual_sudot4<K_FULL, K_CHUNK, 7, k_waves, 16><<<grid, k_waves * k_warp, 0, stream>>>(w, xd, yd, m); break;
      }
      done += rem;
    }
  }
}

// ---------------- 4. Fused 5-Layer Context KV Norm + RoPE + FP16 Ring Write ----------------
struct ctx_kv_ring_ptrs {
  __half* k_dst[k_layers];
  __half* v_dst[k_layers];
};

__global__ void __launch_bounds__(128) k_write_all_ctx_kv(
    const float* __restrict__ all_kv_in, const float* __restrict__ all_k_norm_w,
    int pos0, int kv_cap, ctx_kv_ring_ptrs rings, float eps, float log2_rope_theta) {
  __shared__ float red[4];
  __shared__ float k_buf[128];

  const int kvh = blockIdx.x;
  const int layer = blockIdx.y;
  const int t = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const int pos = pos0 + t;
  const int dst_row = pos % kv_cap;

  const size_t row_stride = static_cast<size_t>(k_layers) * 2 * k_kv_dim;
  const float* layer_kv = all_kv_in + static_cast<size_t>(t) * row_stride +
                          static_cast<size_t>(layer) * (2 * k_kv_dim);
  const float* k_src = layer_kv + static_cast<size_t>(kvh) * k_head_dim;
  const float* v_src = layer_kv + k_kv_dim + static_cast<size_t>(kvh) * k_head_dim;
  const float* kn_w = all_k_norm_w + static_cast<size_t>(layer) * k_head_dim;

  const float kv = k_src[tid];
  const float ss = warp_sum(kv * kv);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps);
  k_buf[tid] = kv * inv * kn_w[tid];
  __syncthreads();

  const int j = (tid < 64) ? tid : (tid - 64);
  const float freq = exp2f(-log2_rope_theta * (static_cast<float>(2 * j) * (1.0f / 128.0f)));
  const float ang = static_cast<float>(pos) * freq;
  float si, c;
  __sincosf(ang, &si, &c);
  const float a = k_buf[j], b = k_buf[j + 64];
  const float k_rot = (tid < 64) ? (a * c - b * si) : (a * si + b * c);

  const size_t dst_off = (static_cast<size_t>(dst_row) * k_kv_heads + kvh) * k_head_dim + tid;
  rings.k_dst[layer][dst_off] = __float2half(k_rot);
  rings.v_dst[layer][dst_off] = __float2half(v_src[tid]);
}

// ---------------- 5. Block Init, Fused DynamicConv + Residual + RMSNorm, QK RoPE, GQA-4 Attn ----------------
__global__ void __launch_bounds__(256) k_init_draft_block(
    const float* __restrict__ mask_embd_normed, float* __restrict__ cur_block, int block_count) {
  const int b = blockIdx.x + 1;
  if (b >= block_count) return;
  float* dst = cur_block + static_cast<size_t>(b) * k_dim;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    dst[d] = mask_embd_normed[d];
  }
}

__global__ void __launch_bounds__(256) k_grouped_dynamic_conv(
    const float* __restrict__ input, const float* __restrict__ dyn_coeff,
    const float* __restrict__ base_kernel, float* __restrict__ output,
    const float* __restrict__ residual_add, int block_count, int side) {
  const int total = block_count * k_dim;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;

  const int tok = idx / k_dim;
  const int ch = idx % k_dim;
  const int grp = ch / k_conv_group;

  const size_t dyn_idx0 =
      static_cast<size_t>(tok) * k_dyn_dim + static_cast<size_t>(side * k_conv_kernel + 0) * k_conv_groups + grp;
  const size_t base_idx0 = static_cast<size_t>(side * k_conv_kernel + 0) * k_dim + ch;
  float sum = (base_kernel[base_idx0] + dyn_coeff[dyn_idx0]) * input[idx];

  if (tok >= 1) {
    const size_t dyn_idx1 =
        static_cast<size_t>(tok) * k_dyn_dim + static_cast<size_t>(side * k_conv_kernel + 1) * k_conv_groups + grp;
    const size_t base_idx1 = static_cast<size_t>(side * k_conv_kernel + 1) * k_dim + ch;
    sum += (base_kernel[base_idx1] + dyn_coeff[dyn_idx1]) * input[idx - k_dim];
  }

  if (residual_add != nullptr) {
    output[idx] = residual_add[idx] + sum;
  } else {
    output[idx] = sum;
  }
}

__global__ void __launch_bounds__(256) k_grouped_dynamic_conv_resid_rmsnorm(
    const float* __restrict__ input, const float* __restrict__ dyn_coeff,
    const float* __restrict__ base_kernel, float* __restrict__ cur_inout,
    const float* __restrict__ next_norm_w, float* __restrict__ next_norm_out,
    float eps, bool norm_skip_slot0) {
  __shared__ float shared_red[8];
  const int tok = blockIdx.x;
  const size_t tok_off = static_cast<size_t>(tok) * k_dim;
  const float* b0 = base_kernel + static_cast<size_t>(2) * k_dim;
  const float* b1 = base_kernel + static_cast<size_t>(3) * k_dim;
  const float* d0 = dyn_coeff + static_cast<size_t>(tok) * k_dyn_dim + 2 * k_conv_groups;
  const float* d1 = d0 + k_conv_groups;

  float vals[9];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int ch = threadIdx.x + i * 256;
    const int grp = ch / k_conv_group;
    float conv_v = (b0[ch] + d0[grp]) * input[tok_off + ch];
    if (tok >= 1) {
      conv_v = fmaf(b1[ch] + d1[grp], input[tok_off - k_dim + ch], conv_v);
    }
    const float updated = cur_inout[tok_off + ch] + conv_v;
    cur_inout[tok_off + ch] = updated;
    vals[i] = updated;
    sum_sq += updated * updated;
  }

  if (norm_skip_slot0 && tok == 0) return;
  const float inv_rms = rsqrtf(block_sum_256(sum_sq, shared_red) * (1.0f / 2304.0f) + eps);
  float* norm_dst = norm_skip_slot0 ? (next_norm_out + static_cast<size_t>(tok - 1) * k_dim)
                                    : (next_norm_out + tok_off);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int ch = threadIdx.x + i * 256;
    norm_dst[ch] = vals[i] * inv_rms * next_norm_w[ch];
  }
}

__global__ void __launch_bounds__(128) k_qk_norm_rope_block(
    float* __restrict__ qkv_buf, const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w, const draft_runtime_params* __restrict__ params,
    float eps, float log2_rope_theta) {
  __shared__ float red[4];
  __shared__ float buf[128];

  const int head = blockIdx.x;
  const int qi = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float* row_qkv = qkv_buf + static_cast<size_t>(qi) * k_qkv_dim;
  float* vec = (head < k_q_heads)
                   ? (row_qkv + static_cast<size_t>(head) * k_head_dim)
                   : (row_qkv + k_q_dim + static_cast<size_t>(head - k_q_heads) * k_head_dim);
  const float* nw = (head < k_q_heads) ? q_norm_w : k_norm_w;

  const float x = vec[tid];
  const float ss = warp_sum(x * x);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps);
  buf[tid] = x * inv * nw[tid];
  __syncthreads();

  const int j = (tid < 64) ? tid : (tid - 64);
  const float freq = exp2f(-log2_rope_theta * (static_cast<float>(2 * j) * (1.0f / 128.0f)));
  const float ang = static_cast<float>(params->anchor_pos + qi) * freq;
  float si, c;
  __sincosf(ang, &si, &c);
  const float a = buf[j], b = buf[j + 64];
  vec[tid] = (tid < 64) ? (a * c - b * si) : (a * si + b * c);
}

__global__ void __launch_bounds__(256) k_noncausal_swa_block_attn_gqa4(
    const float* __restrict__ qkv_buf, const draft_runtime_params* __restrict__ params,
    int layer_idx, int swa_win, int block_count, float* __restrict__ attn_out) {
  constexpr int k_nw = 8;
  constexpr int k_grp = 4;
  __shared__ float s_m[k_grp][k_nw];
  __shared__ float s_l[k_grp][k_nw];
  __shared__ float s_o[k_grp][k_nw][128];

  const int kvh = blockIdx.x;
  const int qi = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane * 4;
  const float scale = rsqrtf(128.0f);

  float4 qv[k_grp];
#pragma unroll
  for (int g = 0; g < k_grp; ++g) {
    const int qh = kvh * k_grp + g;
    const float4 raw_q = *reinterpret_cast<const float4*>(
        qkv_buf + static_cast<size_t>(qi) * k_qkv_dim + static_cast<size_t>(qh) * k_head_dim + d0);
    qv[g] = make_float4(raw_q.x * scale, raw_q.y * scale, raw_q.z * scale, raw_q.w * scale);
  }

  const int anchor_pos = params->anchor_pos;
  const int q_pos = anchor_pos + qi;
  const int kv_cap = params->kv_cap;
  const __half* ctx_k = static_cast<const __half*>(params->ctx_k[layer_idx]);
  const __half* ctx_v = static_cast<const __half*>(params->ctx_v[layer_idx]);

  int c0 = (swa_win > 0 && anchor_pos >= swa_win) ? (anchor_pos - swa_win + 1) : 0;
  if (params->valid_from_pos > c0) c0 = params->valid_from_pos;
  const int c_len = (anchor_pos > c0) ? (anchor_pos - c0) : 0;
  const int total_keys = c_len + block_count;

  float wm[k_grp], wl[k_grp];
  float4 wo[k_grp];
#pragma unroll
  for (int g = 0; g < k_grp; ++g) {
    wm[g] = -1e30f;
    wl[g] = 0.0f;
    wo[g] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (int t = wid; t < total_keys; t += k_nw) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    if (t < c_len) {
      const int pos = c0 + t;
      if (swa_win > 0 && (q_pos - pos) >= swa_win) continue;
      const int ring_row = pos % kv_cap;
      const size_t off = (static_cast<size_t>(ring_row) * k_kv_heads + kvh) * k_head_dim + d0;
      const uint2 kh = *reinterpret_cast<const uint2*>(ctx_k + off);
      const uint2 vh = *reinterpret_cast<const uint2*>(ctx_v + off);
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&kh.x);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&kh.y);
      const __half2 vh0 = *reinterpret_cast<const __half2*>(&vh.x);
      const __half2 vh1 = *reinterpret_cast<const __half2*>(&vh.y);
      k0 = __half2float(kh0.x); k1 = __half2float(kh0.y);
      k2 = __half2float(kh1.x); k3 = __half2float(kh1.y);
      v0 = __half2float(vh0.x); v1 = __half2float(vh0.y);
      v2 = __half2float(vh1.x); v3 = __half2float(vh1.y);
    } else {
      const int kb = t - c_len;
      const float* blk_row = qkv_buf + static_cast<size_t>(kb) * k_qkv_dim;
      const float4 kf = *reinterpret_cast<const float4*>(
          blk_row + k_q_dim + static_cast<size_t>(kvh) * k_head_dim + d0);
      const float4 vf = *reinterpret_cast<const float4*>(
          blk_row + k_q_dim + k_kv_dim + static_cast<size_t>(kvh) * k_head_dim + d0);
      k0 = kf.x; k1 = kf.y; k2 = kf.z; k3 = kf.w;
      v0 = vf.x; v1 = vf.y; v2 = vf.z; v3 = vf.w;
    }

#pragma unroll
    for (int g = 0; g < k_grp; ++g) {
      const float score = warp_sum(qv[g].x * k0 + qv[g].y * k1 + qv[g].z * k2 + qv[g].w * k3);
      const float new_m = fmaxf(wm[g], score);
      const float alpha = __expf(wm[g] - new_m);
      const float beta = __expf(score - new_m);
      wm[g] = new_m;
      wl[g] = wl[g] * alpha + beta;
      wo[g].x = wo[g].x * alpha + beta * v0;
      wo[g].y = wo[g].y * alpha + beta * v1;
      wo[g].z = wo[g].z * alpha + beta * v2;
      wo[g].w = wo[g].w * alpha + beta * v3;
    }
  }

#pragma unroll
  for (int g = 0; g < k_grp; ++g) {
    if (lane == 0) {
      s_m[g][wid] = wm[g];
      s_l[g][wid] = wl[g];
    }
    *reinterpret_cast<float4*>(&s_o[g][wid][d0]) = wo[g];
  }
  __syncthreads();

  if (wid < k_grp) {
    const int g = wid;
    const int qh = kvh * k_grp + g;
    float gm = -1e30f;
#pragma unroll
    for (int w = 0; w < k_nw; ++w) gm = fmaxf(gm, s_m[g][w]);
    float gl = 0.0f;
    float4 go = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < k_nw; ++w) {
      if (s_l[g][w] > 0.0f) {
        const float sw = __expf(s_m[g][w] - gm);
        gl += s_l[g][w] * sw;
        const float4 ov = *reinterpret_cast<const float4*>(&s_o[g][w][d0]);
        go.x += ov.x * sw;
        go.y += ov.y * sw;
        go.z += ov.z * sw;
        go.w += ov.w * sw;
      }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float* out_ptr =
        attn_out + static_cast<size_t>(qi) * k_q_dim + static_cast<size_t>(qh) * k_head_dim + d0;
    *reinterpret_cast<float4*>(out_ptr) =
        make_float4(go.x * inv_l, go.y * inv_l, go.z * inv_l, go.w * inv_l);
  }
}

// ---------------- 6. Target LM Head Q8->Q4, Coarse Screen + Rescore, Selector Chain & W=4 Beam Tree ----------------
__global__ void __launch_bounds__(256) k_convert_q8_to_q4(const uint8_t* __restrict__ src_q8,
                                                          uint8_t* __restrict__ dst_q4,
                                                          size_t total_blocks) {
  const size_t blk = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (blk >= total_blocks) return;
  const uint8_t* p_in = src_q8 + blk * 34;
  uint8_t* p_out = dst_q4 + blk * 18;
  const float d_q8 = __half2float(*reinterpret_cast<const __half*>(p_in));
  const int8_t* qs = reinterpret_cast<const int8_t*>(p_in + 2);
  int max_q = -128, min_q = 127;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int v = static_cast<int>(qs[i]);
    if (v > max_q) max_q = v;
    if (v < min_q) min_q = v;
  }
  const float max_v = static_cast<float>(max_q) * d_q8;
  const float min_v = static_cast<float>(min_q) * d_q8;
  const float d_q4_f = fmaxf(max_v / 7.0f, -min_v / 8.0f);
  const __half d_q4_h = __float2half(d_q4_f);
  const float eff_d = __half2float(d_q4_h);
  const float inv_d = (eff_d > 0.0f) ? (d_q8 / eff_d) : 0.0f;
  *reinterpret_cast<__half*>(p_out) = d_q4_h;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int q_lo = min(15, max(0, static_cast<int>(rintf(static_cast<float>(qs[j]) * inv_d + 8.0f))));
    const int q_hi = min(15, max(0, static_cast<int>(rintf(static_cast<float>(qs[16 + j]) * inv_d + 8.0f))));
    p_out[2 + j] = static_cast<uint8_t>((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
  }
}

__device__ __forceinline__ void insert_top_k(float score, int32_t id, float* scores, int32_t* ids,
                                             int k) {
  if (score < scores[k - 1] || (score == scores[k - 1] && id >= ids[k - 1])) return;
  int pos = k - 1;
  while (pos > 0 && (score > scores[pos - 1] || (score == scores[pos - 1] && id < ids[pos - 1]))) {
    scores[pos] = scores[pos - 1];
    ids[pos] = ids[pos - 1];
    --pos;
  }
  scores[pos] = score;
  ids[pos] = id;
}

template <int ND>
__global__ void __launch_bounds__(256) k_head_q8_top16_dual_sudot4(
    const uint8_t* __restrict__ lm_head_q8, const float* __restrict__ prop_normed,
    int vocab_unpadded, float* __restrict__ partial_scores, int32_t* __restrict__ partial_ids) {
  constexpr int k_nu = k_dim / 32;  // 72
  __shared__ v4u s_aq[ND * k_nu * 2];
  __shared__ float s_asc[ND * k_nu];
  __shared__ float s_wv[8][ND][k_top_k];
  __shared__ int32_t s_wi[8][ND][k_top_k];

  for (int it = threadIdx.x; it < ND * k_nu; it += 256) {
    const int t = it / k_nu;
    const int ub = it % k_nu;
    const float4* xp =
        reinterpret_cast<const float4*>(prop_normed + static_cast<size_t>(t) * k_dim + ub * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 p = xp[i];
      f[4 * i + 0] = p.x; f[4 * i + 1] = p.y; f[4 * i + 2] = p.z; f[4 * i + 3] = p.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
    }
    const float sc = amax / 127.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = pack4_s8(f[4 * i + 0] * inv_sc, f[4 * i + 1] * inv_sc,
                      f[4 * i + 2] * inv_sc, f[4 * i + 3] * inv_sc);
    }
    s_asc[t * k_nu + ub] = sc;
    s_aq[(t * k_nu + ub) * 2 + 0] = v4u{q[0], q[1], q[2], q[3]};
    s_aq[(t * k_nu + ub) * 2 + 1] = v4u{q[4], q[5], q[6], q[7]};
  }

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane < k_top_k) {
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      s_wv[wave][t][lane] = -INFINITY;
      s_wi[wave][t][lane] = vocab_unpadded;
    }
  }
  __syncthreads();

  constexpr size_t k_row_bytes = static_cast<size_t>(k_nu) * 34;
  const int total_waves = gridDim.x * 8;
  const int global_wave = blockIdx.x * 8 + wave;

  for (int vid = global_wave; vid < vocab_unpadded; vid += total_waves) {
    const uint8_t* wrow = lm_head_q8 + static_cast<size_t>(vid) * k_row_bytes;
    float acc[ND];
#pragma unroll
    for (int t = 0; t < ND; ++t) acc[t] = 0.0f;

    for (int ub = lane; ub < k_nu; ub += 32) {
      const uint8_t* p = wrow + static_cast<size_t>(ub) * 34;
      const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
      const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
      const float dw = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
      for (int t = 0; t < ND; ++t) {
        const int idx = (t * k_nu + ub) * 2;
        const v4u ah0 = s_aq[idx + 0], ah1 = s_aq[idx + 1];
        int shi = dot4_s8(w0.x, ah0.x, 0);
        shi = dot4_s8(w0.y, ah0.y, shi);
        shi = dot4_s8(w0.z, ah0.z, shi);
        shi = dot4_s8(w0.w, ah0.w, shi);
        shi = dot4_s8(w1.x, ah1.x, shi);
        shi = dot4_s8(w1.y, ah1.y, shi);
        shi = dot4_s8(w1.z, ah1.z, shi);
        shi = dot4_s8(w1.w, ah1.w, shi);
        acc[t] = fmaf(static_cast<float>(shi), dw * s_asc[t * k_nu + ub], acc[t]);
      }
    }

#pragma unroll
    for (int t = 0; t < ND; ++t) {
      const float val = warp_sum(acc[t]);
      if (lane == 0) {
        insert_top_k(val, vid, s_wv[wave][t], s_wi[wave][t], k_top_k);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < ND) {
    const int t = threadIdx.x;
    int ptr[8] = {};
    float out_v[k_top_k];
    int32_t out_i[k_top_k];
    for (int k = 0; k < k_top_k; ++k) {
      float best_v = -INFINITY;
      int32_t best_i = vocab_unpadded;
      int best_w = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int idx = ptr[w];
        if (idx < k_top_k) {
          const float cv = s_wv[w][t][idx];
          const int32_t ci = s_wi[w][t][idx];
          if (cv > best_v || (cv == best_v && ci < best_i)) {
            best_v = cv;
            best_i = ci;
            best_w = w;
          }
        }
      }
      out_v[k] = best_v;
      out_i[k] = best_i;
      ptr[best_w]++;
    }
    const size_t base = (static_cast<size_t>(t) * gridDim.x + blockIdx.x) * k_top_k;
    for (int k = 0; k < k_top_k; ++k) {
      partial_scores[base + k] = out_v[k];
      partial_ids[base + k] = out_i[k];
    }
  }
}

template <int ND>
__global__ void __launch_bounds__(256) k_head_q4_screen_top1024_sudot4(
    const uint8_t* __restrict__ lm_head_q4, const float* __restrict__ prop_normed,
    int vocab_unpadded, float* __restrict__ screen_scores, int32_t* __restrict__ screen_ids) {
  constexpr int k_nu = k_dim / 32;
  constexpr int k_per_blk = 4;
  __shared__ v4u s_aq[ND * k_nu * 2];
  __shared__ float s_asc[ND * k_nu];
  __shared__ int32_t s_asum8[ND * k_nu];
  __shared__ float s_wv[8][ND][k_per_blk];
  __shared__ int32_t s_wi[8][ND][k_per_blk];

  for (int it = threadIdx.x; it < ND * k_nu; it += 256) {
    const int t = it / k_nu;
    const int ub = it % k_nu;
    const float4* xp =
        reinterpret_cast<const float4*>(prop_normed + static_cast<size_t>(t) * k_dim + ub * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 p = xp[i];
      f[4 * i + 0] = p.x; f[4 * i + 1] = p.y; f[4 * i + 2] = p.z; f[4 * i + 3] = p.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
    }
    const float sc = amax / 127.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
    int s_sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = pack4_s8(f[4 * i + 0] * inv_sc, f[4 * i + 1] * inv_sc,
                      f[4 * i + 2] * inv_sc, f[4 * i + 3] * inv_sc);
      s_sum = dot4_s8(0x01010101u, q[i], s_sum);
    }
    s_asc[t * k_nu + ub] = sc;
    s_asum8[t * k_nu + ub] = 8 * s_sum;
    s_aq[(t * k_nu + ub) * 2 + 0] = v4u{q[0], q[1], q[2], q[3]};
    s_aq[(t * k_nu + ub) * 2 + 1] = v4u{q[4], q[5], q[6], q[7]};
  }

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane < k_per_blk) {
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      s_wv[wave][t][lane] = -INFINITY;
      s_wi[wave][t][lane] = vocab_unpadded;
    }
  }
  __syncthreads();

  constexpr size_t k_row_bytes = static_cast<size_t>(k_nu) * 18;
  const int total_waves = gridDim.x * 8;
  const int global_wave = blockIdx.x * 8 + wave;

  for (int vid = global_wave; vid < vocab_unpadded; vid += total_waves) {
    const uint8_t* wrow = lm_head_q4 + static_cast<size_t>(vid) * k_row_bytes;
    float acc[ND];
#pragma unroll
    for (int t = 0; t < ND; ++t) acc[t] = 0.0f;

    for (int ub = lane; ub < k_nu; ub += 32) {
      const uint8_t* p = wrow + static_cast<size_t>(ub) * 18;
      const v4u wp = *reinterpret_cast<const v4u_a2*>(p + 2);
      const float dw = __half2float(*reinterpret_cast<const __half*>(p));
      const uint32_t wl0 = wp.x & 0x0F0F0F0Fu, wl1 = wp.y & 0x0F0F0F0Fu,
                     wl2 = wp.z & 0x0F0F0F0Fu, wl3 = wp.w & 0x0F0F0F0Fu;
      const uint32_t wh0 = (wp.x >> 4) & 0x0F0F0F0Fu, wh1 = (wp.y >> 4) & 0x0F0F0F0Fu,
                     wh2 = (wp.z >> 4) & 0x0F0F0F0Fu, wh3 = (wp.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
      for (int t = 0; t < ND; ++t) {
        const v4u a0 = s_aq[(t * k_nu + ub) * 2 + 0];
        const v4u a1 = s_aq[(t * k_nu + ub) * 2 + 1];
        int s = dot4_s8(wl0, a0.x, 0);
        s = dot4_s8(wl1, a0.y, s);
        s = dot4_s8(wl2, a0.z, s);
        s = dot4_s8(wl3, a0.w, s);
        s = dot4_s8(wh0, a1.x, s);
        s = dot4_s8(wh1, a1.y, s);
        s = dot4_s8(wh2, a1.z, s);
        s = dot4_s8(wh3, a1.w, s);
        acc[t] = fmaf(static_cast<float>(s - s_asum8[t * k_nu + ub]),
                      dw * s_asc[t * k_nu + ub], acc[t]);
      }
    }

#pragma unroll
    for (int t = 0; t < ND; ++t) {
      const float val = warp_sum(acc[t]);
      if (lane == 0) {
        insert_top_k(val, vid, s_wv[wave][t], s_wi[wave][t], k_per_blk);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < ND) {
    const int t = threadIdx.x;
    int ptr[8] = {};
    const size_t base = static_cast<size_t>(t) * k_q4_cand + blockIdx.x * k_per_blk;
    for (int k = 0; k < k_per_blk; ++k) {
      float best_v = -INFINITY;
      int32_t best_i = vocab_unpadded;
      int best_w = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int idx = ptr[w];
        if (idx < k_per_blk) {
          const float cv = s_wv[w][t][idx];
          const int32_t ci = s_wi[w][t][idx];
          if (cv > best_v || (cv == best_v && ci < best_i)) {
            best_v = cv;
            best_i = ci;
            best_w = w;
          }
        }
      }
      screen_scores[base + k] = best_v;
      screen_ids[base + k] = best_i;
      ptr[best_w]++;
    }
  }
}

__global__ void __launch_bounds__(256) k_rescore_q8_top16_dual_sudot4(
    const uint8_t* __restrict__ lm_head_q8, const float* __restrict__ prop_normed,
    const int32_t* __restrict__ screen_ids, int vocab_unpadded,
    float* __restrict__ partial_scores, int32_t* __restrict__ partial_ids) {
  constexpr int k_nu = k_dim / 32;
  __shared__ v4u s_aq_hi[k_nu * 2];
  __shared__ v4u s_aq_lo[k_nu * 2];
  __shared__ float s_asc[k_nu];
  __shared__ float s_val[16];
  __shared__ int32_t s_id[16];

  const int blk = blockIdx.x;
  const int step = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  quant_act_dual_plane<k_dim, 1>(prop_normed + static_cast<size_t>(step) * k_dim, k_dim, 0,
                                 s_aq_hi, s_aq_lo, s_asc);

  constexpr size_t k_row_bytes = static_cast<size_t>(k_nu) * 34;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int c_local = wave * 2 + sub;
    const int c_idx = blk * 16 + c_local;
    const int32_t vid = screen_ids[static_cast<size_t>(step) * k_q4_cand + c_idx];
    float sum = -INFINITY;
    if (vid >= 0 && vid < vocab_unpadded) {
      const uint8_t* wrow = lm_head_q8 + static_cast<size_t>(vid) * k_row_bytes;
      float acc = 0.0f;
      for (int ub = lane; ub < k_nu; ub += 32) {
        const uint8_t* p = wrow + static_cast<size_t>(ub) * 34;
        const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
        const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
        const float dw = __half2float(*reinterpret_cast<const __half*>(p));
        const v4u ah0 = s_aq_hi[ub * 2 + 0], ah1 = s_aq_hi[ub * 2 + 1];
        const v4u al0 = s_aq_lo[ub * 2 + 0], al1 = s_aq_lo[ub * 2 + 1];
        int shi = dot4_s8(w0.x, ah0.x, 0);
        shi = dot4_s8(w0.y, ah0.y, shi);
        shi = dot4_s8(w0.z, ah0.z, shi);
        shi = dot4_s8(w0.w, ah0.w, shi);
        shi = dot4_s8(w1.x, ah1.x, shi);
        shi = dot4_s8(w1.y, ah1.y, shi);
        shi = dot4_s8(w1.z, ah1.z, shi);
        shi = dot4_s8(w1.w, ah1.w, shi);

        int slo = dot4_s8(w0.x, al0.x, 0);
        slo = dot4_s8(w0.y, al0.y, slo);
        slo = dot4_s8(w0.z, al0.z, slo);
        slo = dot4_s8(w0.w, al0.w, slo);
        slo = dot4_s8(w1.x, al1.x, slo);
        slo = dot4_s8(w1.y, al1.y, slo);
        slo = dot4_s8(w1.z, al1.z, slo);
        slo = dot4_s8(w1.w, al1.w, slo);

        const float exact_dot =
            fmaf(static_cast<float>(slo), 1.0f / 256.0f, static_cast<float>(shi));
        acc = fmaf(exact_dot, dw * s_asc[ub], acc);
      }
      sum = warp_sum(acc);
    }
    if (lane == 0) {
      s_val[c_local] = sum;
      s_id[c_local] = vid;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float out_v[k_top_k];
    int32_t out_i[k_top_k];
    for (int k = 0; k < k_top_k; ++k) {
      out_v[k] = -INFINITY;
      out_i[k] = vocab_unpadded;
    }
    for (int k = 0; k < 16; ++k) {
      insert_top_k(s_val[k], s_id[k], out_v, out_i, k_top_k);
    }
    const size_t base = (static_cast<size_t>(step) * gridDim.x + blk) * k_top_k;
    for (int k = 0; k < k_top_k; ++k) {
      partial_scores[base + k] = out_v[k];
      partial_ids[base + k] = out_i[k];
    }
  }
}

__device__ __forceinline__ void merge_step_top16(const float* __restrict__ step_ps,
                                                 const int32_t* __restrict__ step_pi,
                                                 int cand_total, float* shared_scores,
                                                 int32_t* shared_ids) {
  const int tid = threadIdx.x;
  float loc_v[k_top_k];
  int32_t loc_i[k_top_k];
#pragma unroll
  for (int k = 0; k < k_top_k; ++k) {
    loc_v[k] = -INFINITY;
    loc_i[k] = 0x7FFFFFFF;
  }
  for (int idx = tid; idx < cand_total; idx += 128) {
    insert_top_k(step_ps[idx], step_pi[idx], loc_v, loc_i, k_top_k);
  }
  const int sh_off = tid * k_top_k;
#pragma unroll
  for (int k = 0; k < k_top_k; ++k) {
    shared_scores[sh_off + k] = loc_v[k];
    shared_ids[sh_off + k] = loc_i[k];
  }
  for (int stride = 64; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
      float* my_v = shared_scores + tid * k_top_k;
      int32_t* my_i = shared_ids + tid * k_top_k;
      const float* ot_v = shared_scores + (tid + stride) * k_top_k;
      const int32_t* ot_i = shared_ids + (tid + stride) * k_top_k;
      float mg_v[k_top_k];
      int32_t mg_i[k_top_k];
      int a = 0, b = 0;
      for (int k = 0; k < k_top_k; ++k) {
        const bool take_a =
            (b >= k_top_k) ||
            (a < k_top_k && (my_v[a] > ot_v[b] || (my_v[a] == ot_v[b] && my_i[a] <= ot_i[b])));
        if (take_a) {
          mg_v[k] = my_v[a]; mg_i[k] = my_i[a]; ++a;
        } else {
          mg_v[k] = ot_v[b]; mg_i[k] = ot_i[b]; ++b;
        }
      }
#pragma unroll
      for (int k = 0; k < k_top_k; ++k) {
        my_v[k] = mg_v[k];
        my_i[k] = mg_i[k];
      }
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(128) k_selector_chain_pick(
    const float* __restrict__ partial_scores, const int32_t* __restrict__ partial_ids,
    int partial_blocks, const float* __restrict__ sel_hidden,
    const uint16_t* __restrict__ pred_cb_bf16, const uint16_t* __restrict__ succ_cb_bf16,
    const draft_runtime_params* __restrict__ params, const float* __restrict__ uniforms_dev,
    int32_t* __restrict__ tok_chain_dev, int32_t* __restrict__ out_cand_ids_dev,
    float* __restrict__ out_cand_probs_dev, int n_draft) {
  __shared__ float shared_scores[128 * k_top_k];
  __shared__ int32_t shared_ids[128 * k_top_k];
  __shared__ float shared_trans[k_top_k * 8];
  __shared__ int32_t prev_tok;

  const int tid = threadIdx.x;
  if (tid == 0) prev_tok = tok_chain_dev[0];
  __syncthreads();

  const int cand_total = partial_blocks * k_top_k;
  const float post_softcap = params->post_softcap;
  const float temp = params->temperature;
  const bool sampled = (params->sampled != 0 && temp > 0.0f && uniforms_dev != nullptr);

  for (int step = 0; step < n_draft; ++step) {
    merge_step_top16(partial_scores + static_cast<size_t>(step) * cand_total,
                     partial_ids + static_cast<size_t>(step) * cand_total,
                     cand_total, shared_scores, shared_ids);

    const int c_idx = tid >> 3;
    const int part = tid & 7;
    const uint16_t* p_row = pred_cb_bf16 + static_cast<size_t>(prev_tok) * k_rank;
    const float* h_row = sel_hidden + static_cast<size_t>(step) * k_rank;
    const int32_t cand_id = shared_ids[c_idx];
    const uint16_t* s_row = succ_cb_bf16 + static_cast<size_t>(cand_id) * k_rank;
    float tr_part = 0.0f;
    for (int r = part; r < k_rank; r += 8) {
      tr_part = fmaf(bf16_to_f32(p_row[r]) * h_row[r], bf16_to_f32(s_row[r]), tr_part);
    }
    shared_trans[c_idx * 8 + part] = tr_part;
    __syncthreads();

    if (tid == 0) {
      float path_scores[k_top_k];
      float best_s = -INFINITY;
      int best_c = 0;
      for (int c = 0; c < k_top_k; ++c) {
        float tr = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) tr += shared_trans[c * 8 + p];
        float sc = shared_scores[c] + tr;
        if (post_softcap > 0.0f) {
          sc = post_softcap * tanhf(sc / post_softcap);
        }
        path_scores[c] = sc;
        if (sc > best_s) {
          best_s = sc;
          best_c = c;
        }
      }

      int chosen_c = best_c;
      if (sampled) {
        // Store post-softcap scores in shared_scores[0..15] and sort descending by (score, -id) in LDS (0 stack spill!)
        float* sc_lds = shared_scores;
        float* pr_lds = shared_scores + k_top_k;
        for (int c = 0; c < k_top_k; ++c) sc_lds[c] = path_scores[c];
        for (int i = 0; i < k_top_k - 1; ++i) {
          int best_j = i;
          for (int j = i + 1; j < k_top_k; ++j) {
            if (sc_lds[j] > sc_lds[best_j] ||
                (sc_lds[j] == sc_lds[best_j] && shared_ids[j] < shared_ids[best_j])) {
              best_j = j;
            }
          }
          if (best_j != i) {
            const float ts = sc_lds[i]; sc_lds[i] = sc_lds[best_j]; sc_lds[best_j] = ts;
            const int32_t ti = shared_ids[i]; shared_ids[i] = shared_ids[best_j]; shared_ids[best_j] = ti;
          }
        }
        const float inv_t = 1.0f / temp;
        const float max_sc = sc_lds[0];
        float sum_p = 0.0f;
        for (int c = 0; c < k_top_k; ++c) {
          const float w = isfinite(sc_lds[c]) ? expf((sc_lds[c] - max_sc) * inv_t) : 0.0f;
          pr_lds[c] = w;
          sum_p += w;
        }
        if (sum_p > 0.0f) {
          const float top_p = params->top_p;
          const float min_p = params->min_p;
          int keep = k_top_k;
          if (top_p < 1.0f) {
            const float target_cum = top_p * sum_p;
            float cum = 0.0f;
            keep = 1;
            for (int c = 0; c < k_top_k; ++c) {
              cum += pr_lds[c];
              keep = c + 1;
              if (cum >= target_cum) break;
            }
          }
          if (min_p > 0.0f && keep > 1) {
            const float floor_w = pr_lds[0] * min_p;
            int mp_keep = 1;
            while (mp_keep < keep && pr_lds[mp_keep] >= floor_w) ++mp_keep;
            keep = mp_keep;
          }
          float kept_sum = 0.0f;
          for (int c = 0; c < k_top_k; ++c) {
            if (c >= keep) pr_lds[c] = 0.0f;
            else kept_sum += pr_lds[c];
          }
          const float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
          for (int c = 0; c < keep; ++c) pr_lds[c] *= inv_kept;
        } else {
          pr_lds[0] = 1.0f;
          for (int c = 1; c < k_top_k; ++c) pr_lds[c] = 0.0f;
        }

        // Concentrated proposal point-mass switch (depends ONLY on draft q prior to draw -> 100% exact target p!)
        if (params->point_mass_thr > 0.0f && pr_lds[0] >= params->point_mass_thr) {
          pr_lds[0] = 1.0f;
          for (int c = 1; c < k_top_k; ++c) pr_lds[c] = 0.0f;
          chosen_c = 0;
        } else {
          float u = uniforms_dev[step];
          chosen_c = 0;
          for (int c = 0; c < k_top_k; ++c) {
            if (pr_lds[c] <= 0.0f) continue;
            chosen_c = c;
            u -= pr_lds[c];
            if (u < 0.0f) break;
          }
        }
        if (out_cand_ids_dev != nullptr && out_cand_probs_dev != nullptr) {
          const size_t c_base = static_cast<size_t>(step) * k_top_k;
          for (int c = 0; c < k_top_k; ++c) {
            out_cand_ids_dev[c_base + c] = shared_ids[c];
            out_cand_probs_dev[c_base + c] = pr_lds[c];
          }
        }
      } else if (out_cand_ids_dev != nullptr && out_cand_probs_dev != nullptr) {
        const size_t c_base = static_cast<size_t>(step) * k_top_k;
        for (int c = 0; c < k_top_k; ++c) {
          out_cand_ids_dev[c_base + c] = shared_ids[c];
          out_cand_probs_dev[c_base + c] = (c == best_c) ? 1.0f : 0.0f;
        }
      }

      const int32_t picked = shared_ids[chosen_c];
      tok_chain_dev[step + 1] = picked;
      prev_tok = picked;
    }
    __syncthreads();
  }
}

// 4-Warp Parallel W=4 Selector Beam Tree Kernel!
// Evaluates up to 4 beams x 16 candidates = 64 prefix-closed tree transitions per step in ~35 us total!
__global__ void __launch_bounds__(128) k_selector_beam_tree(
    const float* __restrict__ partial_scores, const int32_t* __restrict__ partial_ids,
    int partial_blocks, const float* __restrict__ sel_hidden,
    const uint16_t* __restrict__ pred_cb_bf16, const uint16_t* __restrict__ succ_cb_bf16,
    const draft_runtime_params* __restrict__ params, int32_t* __restrict__ tok_chain_dev,
    dflash2_beam_node* __restrict__ out_pool, int n_draft) {
  __shared__ float shared_scores[128 * k_top_k];
  __shared__ int32_t shared_ids[128 * k_top_k];
  __shared__ float shared_hs[k_top_k][k_rank];  // 16 * 256 * 4 = 16 KB
  __shared__ float cand_cum_lp[k_beam_w * k_top_k];
  __shared__ float cand_lp[k_beam_w * k_top_k];
  __shared__ int32_t cand_tok[k_beam_w * k_top_k];
  __shared__ int32_t cand_par[k_beam_w * k_top_k];

  __shared__ int32_t act_node[k_beam_w];
  __shared__ int32_t act_tok[k_beam_w];
  __shared__ float act_cum_lp[k_beam_w];
  __shared__ uint8_t shared_used[k_beam_w * k_top_k];
  __shared__ int n_act;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3 (1 warp per beam!)
  const int lane = tid & 31;  // 0..31

  if (tid == 0) {
    const int32_t root_tok = tok_chain_dev[0];
    out_pool[0] = dflash2_beam_node{-1, root_tok, 0.0f, 0.0f};
    act_node[0] = 0;
    act_tok[0] = root_tok;
    act_cum_lp[0] = 0.0f;
    n_act = 1;
  }
  __syncthreads();

  const int cand_total = partial_blocks * k_top_k;
  const float post_softcap = params->post_softcap;
  const float tail_mult = params->tail_mult;

  for (int step = 0; step < n_draft; ++step) {
    merge_step_top16(partial_scores + static_cast<size_t>(step) * cand_total,
                     partial_ids + static_cast<size_t>(step) * cand_total,
                     cand_total, shared_scores, shared_ids);

    // Precompute `sel_hidden[step, r] * succ_cb[cand_id[c], r]` using 128-bit `uint4` (8 x bf16) vectorized bursts!
    // 4 warps x 32 lanes: each lane loads 8 contiguous bf16s (16 bytes -> 512 bytes/warp in 1 memory transaction!)
    const float* h_row = sel_hidden + static_cast<size_t>(step) * k_rank;
    const int d8 = lane * 8;
    const float4 hv0 = *reinterpret_cast<const float4*>(h_row + d8);
    const float4 hv1 = *reinterpret_cast<const float4*>(h_row + d8 + 4);
    const float h_loc[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int c = wid + sub * 4;
      const int32_t cid = shared_ids[c];
      const uint4 raw_s = *reinterpret_cast<const uint4*>(
          succ_cb_bf16 + static_cast<size_t>(cid) * k_rank + d8);
      float* dst_hs = &shared_hs[c][d8];
      *reinterpret_cast<float4*>(dst_hs + 0) = make_float4(
          h_loc[0] * bf16_to_f32(static_cast<uint16_t>(raw_s.x & 0xFFFFu)),
          h_loc[1] * bf16_to_f32(static_cast<uint16_t>(raw_s.x >> 16)),
          h_loc[2] * bf16_to_f32(static_cast<uint16_t>(raw_s.y & 0xFFFFu)),
          h_loc[3] * bf16_to_f32(static_cast<uint16_t>(raw_s.y >> 16)));
      *reinterpret_cast<float4*>(dst_hs + 4) = make_float4(
          h_loc[4] * bf16_to_f32(static_cast<uint16_t>(raw_s.z & 0xFFFFu)),
          h_loc[5] * bf16_to_f32(static_cast<uint16_t>(raw_s.z >> 16)),
          h_loc[6] * bf16_to_f32(static_cast<uint16_t>(raw_s.w & 0xFFFFu)),
          h_loc[7] * bf16_to_f32(static_cast<uint16_t>(raw_s.w >> 16)));
    }
    __syncthreads();

    if (wid < n_act) {
      const int32_t p_tok = act_tok[wid];
      const int32_t p_node = act_node[wid];
      const float p_cum = act_cum_lp[wid];
      const uint4 raw_p = *reinterpret_cast<const uint4*>(
          pred_cb_bf16 + static_cast<size_t>(p_tok) * k_rank + d8);

      const float pr[8] = {
          bf16_to_f32(static_cast<uint16_t>(raw_p.x & 0xFFFFu)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.x >> 16)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.y & 0xFFFFu)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.y >> 16)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.z & 0xFFFFu)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.z >> 16)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.w & 0xFFFFu)),
          bf16_to_f32(static_cast<uint16_t>(raw_p.w >> 16)),
      };

      float max_sc = -1e30f;
      float min_sc = 1e30f;
#pragma unroll
      for (int c = 0; c < k_top_k; ++c) {
        const float4 hs0 = *reinterpret_cast<const float4*>(&shared_hs[c][d8]);
        const float4 hs1 = *reinterpret_cast<const float4*>(&shared_hs[c][d8 + 4]);
        float dot = pr[0] * hs0.x + pr[1] * hs0.y + pr[2] * hs0.z + pr[3] * hs0.w +
                    pr[4] * hs1.x + pr[5] * hs1.y + pr[6] * hs1.z + pr[7] * hs1.w;
        dot = warp_sum(dot);
        float sc = shared_scores[c] + dot;
        if (post_softcap > 0.0f) {
          sc = post_softcap * tanhf(sc / post_softcap);
        }
        if (lane == 0) cand_lp[wid * k_top_k + c] = sc;
        max_sc = fmaxf(max_sc, sc);
        min_sc = fminf(min_sc, sc);
      }

      if (lane == 0) {
        float sum_e = (tail_mult > 0.0f) ? (tail_mult * __expf(min_sc - max_sc)) : 0.0f;
#pragma unroll
        for (int c = 0; c < k_top_k; ++c) {
          sum_e += __expf(cand_lp[wid * k_top_k + c] - max_sc);
        }
        const float lse = max_sc + logf(fmaxf(sum_e, 1e-20f));
#pragma unroll
        for (int c = 0; c < k_top_k; ++c) {
          const int slot = wid * k_top_k + c;
          const float lp = fminf(0.0f, cand_lp[slot] - lse);
          cand_lp[slot] = lp;
          cand_cum_lp[slot] = p_cum + lp;
          cand_tok[slot] = shared_ids[c];
          cand_par[slot] = p_node;
        }
      }
    }
    __syncthreads();

    if (tid < k_beam_w * k_top_k) shared_used[tid] = 0;
    __syncthreads();

    if (tid == 0) {
      const int total_cand = n_act * k_top_k;
      const int pool_base = 1 + step * k_beam_w;
      for (int w = 0; w < k_beam_w; ++w) {
        float best_cum = -INFINITY;
        int best_idx = -1;
        for (int idx = 0; idx < total_cand; ++idx) {
          if (shared_used[idx]) continue;
          const float cv = cand_cum_lp[idx];
          const int32_t ct = cand_tok[idx];
          if (best_idx < 0 || cv > best_cum || (cv == best_cum && ct < cand_tok[best_idx])) {
            best_cum = cv;
            best_idx = idx;
          }
        }
        if (best_idx >= 0) {
          shared_used[best_idx] = 1;
          const int out_idx = pool_base + w;
          out_pool[out_idx] = dflash2_beam_node{
              cand_par[best_idx], cand_tok[best_idx], cand_lp[best_idx], cand_cum_lp[best_idx]};
          act_node[w] = out_idx;
          act_tok[w] = cand_tok[best_idx];
          act_cum_lp[w] = cand_cum_lp[best_idx];
        } else {
          out_pool[pool_base + w] = dflash2_beam_node{0, -1, -100.0f, -100.0f};
          act_node[w] = pool_base + w;
          act_tok[w] = 0;
          act_cum_lp[w] = -100.0f;
        }
      }
      n_act = k_beam_w;
      tok_chain_dev[step + 1] = act_tok[0];
    }
    __syncthreads();
  }
}

}  // namespace

void cat_target_taps(hipStream_t stream, const float* const taps[4], int row_offset, int n_rows,
                     float* out_cat) {
  if (n_rows <= 0) return;
  const tap_ptrs p{taps[0], taps[1], taps[2], taps[3]};
  k_cat_taps<<<dim3(k_dim / 256, n_rows), 256, 0, stream>>>(p, row_offset, n_rows, out_cat);
  check_hip(hipGetLastError(), "cat_target_taps");
}

void rms_norm_rows(hipStream_t stream, const float* x, const float* w, float* y, int n_rows,
                   float eps) {
  if (n_rows <= 0) return;
  k_rms_norm_2304<<<n_rows, 256, 0, stream>>>(x, w, y, eps);
  check_hip(hipGetLastError(), "rms_norm_rows");
}

void prequant_act_dual(hipStream_t stream, const float* x, int k, int n_rows,
                       const prequant_scratch& pq) {
  if (n_rows <= 0) return;
  const int total_blocks = n_rows * (k / 32);
  k_prequant_act_dual<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
      x, k, total_blocks, static_cast<v4u*>(pq.aq_hi), static_cast<v4u*>(pq.aq_lo), pq.asc);
  check_hip(hipGetLastError(), "prequant_act_dual");
}

void gemm_q8_preq_dual(hipStream_t stream, int m, int k, const void* w_q8,
                       const prequant_scratch& pq, float* y, int n_rows) {
  if (n_rows <= 0) return;
  if (k == 2304) launch_gemm_q8_preq<2304>(stream, m, w_q8, pq, y, n_rows);
  else if (k == 4096) launch_gemm_q8_preq<4096>(stream, m, w_q8, pq, y, n_rows);
  else if (k == 6912) launch_gemm_q8_preq<6912>(stream, m, w_q8, pq, y, n_rows);
  else if (k == 9216) launch_gemm_q8_preq<9216>(stream, m, w_q8, pq, y, n_rows);
  else throw std::invalid_argument("dflash2 gemm_q8_preq_dual unsupported K");
  check_hip(hipGetLastError(), "gemm_q8_preq_dual");
}

void gemm_q8_fp32(hipStream_t stream, int m, int k, const void* w_q8, const float* x, float* y,
                  int n_rows, const prequant_scratch* pq) {
  if (n_rows <= 0) return;
  if (pq != nullptr && pq->aq_hi != nullptr && n_rows <= 8) {
    prequant_act_dual(stream, x, k, n_rows, *pq);
    gemm_q8_preq_dual(stream, m, k, w_q8, *pq, y, n_rows);
    return;
  }
  if (k == 2304) launch_gemm_q8_dispatch<2304, 1152>(stream, m, w_q8, x, y, n_rows);
  else if (k == 4096) launch_gemm_q8_dispatch<4096, 1024>(stream, m, w_q8, x, y, n_rows);
  else if (k == 6912) launch_gemm_q8_dispatch<6912, 1152>(stream, m, w_q8, x, y, n_rows);
  else if (k == 9216) launch_gemm_q8_dispatch<9216, 1152>(stream, m, w_q8, x, y, n_rows);
  else throw std::invalid_argument("dflash2 gemm_q8_fp32 unsupported K");
  check_hip(hipGetLastError(), "gemm_q8_fp32");
}

void gate_up_swiglu_q8_fp32(hipStream_t stream, int m, int k, const void* w_gate_q8,
                            const void* w_up_q8, const float* x, float* y, int n_rows,
                            const prequant_scratch* pq) {
  if (n_rows <= 0 || k != 2304 || pq == nullptr || pq->aq_hi == nullptr) {
    throw std::invalid_argument("dflash2 gate_up_swiglu expects K=2304 and prequant_scratch");
  }
  prequant_act_dual(stream, x, k, n_rows, *pq);
  constexpr int k_waves = 4;
  constexpr int k_rpb = k_waves * 2;
  const dim3 grid((m + k_rpb - 1) / k_rpb);
  const auto* wg = static_cast<const uint8_t*>(w_gate_q8);
  const auto* wu = static_cast<const uint8_t*>(w_up_q8);
  const auto* hi = static_cast<const v4u*>(pq->aq_hi);
  const auto* lo = static_cast<const v4u*>(pq->aq_lo);
  const float* sc = pq->asc;
  switch (n_rows) {
    case 1: k_gate_up_swiglu_q8_preq_dual<1, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 2: k_gate_up_swiglu_q8_preq_dual<2, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 3: k_gate_up_swiglu_q8_preq_dual<3, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 4: k_gate_up_swiglu_q8_preq_dual<4, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 5: k_gate_up_swiglu_q8_preq_dual<5, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 6: k_gate_up_swiglu_q8_preq_dual<6, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 7: k_gate_up_swiglu_q8_preq_dual<7, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    case 8: k_gate_up_swiglu_q8_preq_dual<8, k_waves><<<grid, k_waves * k_warp, 0, stream>>>(wg, wu, hi, lo, sc, y, m); break;
    default: throw std::invalid_argument("dflash2 gate_up_swiglu expects n_rows <= 8");
  }
  check_hip(hipGetLastError(), "gate_up_swiglu_q8_fp32");
}

void write_all_layers_ctx_kv(hipStream_t stream, const float* all_kv_in,
                             const float* all_k_norm_w, int pos0, int n_rows, int kv_cap,
                             void* const ctx_k_f16[k_layers], void* const ctx_v_f16[k_layers],
                             float eps, float rope_theta) {
  if (n_rows <= 0) return;
  ctx_kv_ring_ptrs rings{};
  for (int i = 0; i < k_layers; ++i) {
    rings.k_dst[i] = static_cast<__half*>(ctx_k_f16[i]);
    rings.v_dst[i] = static_cast<__half*>(ctx_v_f16[i]);
  }
  const float log2_theta = std::log2(rope_theta);
  k_write_all_ctx_kv<<<dim3(k_kv_heads, k_layers, n_rows), 128, 0, stream>>>(
      all_kv_in, all_k_norm_w, pos0, kv_cap, rings, eps, log2_theta);
  check_hip(hipGetLastError(), "write_all_layers_ctx_kv");
}

void init_draft_block(hipStream_t stream, const float* mask_embd_normed, float* cur_block,
                      int block_count) {
  if (block_count <= 1) return;
  k_init_draft_block<<<block_count - 1, 256, 0, stream>>>(mask_embd_normed, cur_block, block_count);
  check_hip(hipGetLastError(), "init_draft_block");
}

void grouped_dynamic_conv(hipStream_t stream, const float* input, const float* dyn_coeff,
                          const float* base_kernel, float* output, const float* residual_add,
                          int block_count, int side) {
  const int total = block_count * k_dim;
  k_grouped_dynamic_conv<<<(total + 255) / 256, 256, 0, stream>>>(
      input, dyn_coeff, base_kernel, output, residual_add, block_count, side);
  check_hip(hipGetLastError(), "grouped_dynamic_conv");
}

void grouped_dynamic_conv_resid_rmsnorm(hipStream_t stream, const float* input,
                                        const float* dyn_coeff, const float* base_kernel,
                                        float* cur_inout, const float* next_norm_w,
                                        float* next_norm_out, int block_count, float eps,
                                        bool norm_skip_slot0) {
  k_grouped_dynamic_conv_resid_rmsnorm<<<block_count, 256, 0, stream>>>(
      input, dyn_coeff, base_kernel, cur_inout, next_norm_w, next_norm_out, eps, norm_skip_slot0);
  check_hip(hipGetLastError(), "grouped_dynamic_conv_resid_rmsnorm");
}

void qk_norm_rope_block(hipStream_t stream, float* qkv_buf, const float* q_norm_w,
                        const float* k_norm_w, const draft_runtime_params* params, int block_count,
                        float eps, float rope_theta) {
  const float log2_theta = std::log2(rope_theta);
  k_qk_norm_rope_block<<<dim3(k_q_heads + k_kv_heads, block_count), 128, 0, stream>>>(
      qkv_buf, q_norm_w, k_norm_w, params, eps, log2_theta);
  check_hip(hipGetLastError(), "qk_norm_rope_block");
}

void noncausal_swa_block_attn(hipStream_t stream, const float* qkv_buf,
                              const draft_runtime_params* params, int layer_idx, int swa_win,
                              int block_count, float* attn_out) {
  k_noncausal_swa_block_attn_gqa4<<<dim3(k_kv_heads, block_count), 256, 0, stream>>>(
      qkv_buf, params, layer_idx, swa_win, block_count, attn_out);
  check_hip(hipGetLastError(), "noncausal_swa_block_attn_gqa4");
}

void convert_lm_head_q8_to_q4(hipStream_t stream, const void* lm_head_q8, void* lm_head_q4,
                              int vocab_rows) {
  const size_t total_blocks = static_cast<size_t>(vocab_rows) * (k_dim / 32);
  k_convert_q8_to_q4<<<static_cast<unsigned>((total_blocks + 255) / 256), 256, 0, stream>>>(
      static_cast<const uint8_t*>(lm_head_q8), static_cast<uint8_t*>(lm_head_q4), total_blocks);
  check_hip(hipGetLastError(), "convert_lm_head_q8_to_q4");
}

void head_q8_top16(hipStream_t stream, const void* lm_head_q8, const float* prop_normed,
                   int n_draft, int vocab_unpadded, float* partial_scores,
                   std::int32_t* partial_ids) {
  const auto* w = static_cast<const uint8_t*>(lm_head_q8);
  switch (n_draft) {
    case 1: k_head_q8_top16_dual_sudot4<1><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    case 2: k_head_q8_top16_dual_sudot4<2><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    case 3: k_head_q8_top16_dual_sudot4<3><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    case 4: k_head_q8_top16_dual_sudot4<4><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    case 5: k_head_q8_top16_dual_sudot4<5><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    case 6: k_head_q8_top16_dual_sudot4<6><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
    default: k_head_q8_top16_dual_sudot4<7><<<k_head_blocks, 256, 0, stream>>>(w, prop_normed, vocab_unpadded, partial_scores, partial_ids); break;
  }
  check_hip(hipGetLastError(), "head_q8_top16");
}

void head_q4_screen_and_rescore_top16(hipStream_t stream, const void* lm_head_q4,
                                      const void* lm_head_q8, const float* prop_normed,
                                      int n_draft, int vocab_unpadded, float* screen_scores,
                                      std::int32_t* screen_ids, float* partial_scores,
                                      std::int32_t* partial_ids) {
  const auto* w4 = static_cast<const uint8_t*>(lm_head_q4);
  const auto* w8 = static_cast<const uint8_t*>(lm_head_q8);
  switch (n_draft) {
    case 1: k_head_q4_screen_top1024_sudot4<1><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    case 2: k_head_q4_screen_top1024_sudot4<2><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    case 3: k_head_q4_screen_top1024_sudot4<3><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    case 4: k_head_q4_screen_top1024_sudot4<4><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    case 5: k_head_q4_screen_top1024_sudot4<5><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    case 6: k_head_q4_screen_top1024_sudot4<6><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
    default: k_head_q4_screen_top1024_sudot4<7><<<256, 256, 0, stream>>>(w4, prop_normed, vocab_unpadded, screen_scores, screen_ids); break;
  }
  k_rescore_q8_top16_dual_sudot4<<<dim3(64, n_draft), 256, 0, stream>>>(
      w8, prop_normed, screen_ids, vocab_unpadded, partial_scores, partial_ids);
  check_hip(hipGetLastError(), "head_q4_screen_and_rescore_top16");
}

void selector_chain_pick(hipStream_t stream, const float* partial_scores,
                         const std::int32_t* partial_ids, int partial_blocks,
                         const float* sel_hidden, const void* pred_codebook_bf16,
                         const void* succ_codebook_bf16, const draft_runtime_params* params,
                         const float* uniforms_dev, std::int32_t* tok_chain_dev,
                         std::int32_t* out_cand_ids_dev, float* out_cand_probs_dev, int n_draft) {
  k_selector_chain_pick<<<1, 128, 0, stream>>>(
      partial_scores, partial_ids, partial_blocks, sel_hidden,
      static_cast<const uint16_t*>(pred_codebook_bf16),
      static_cast<const uint16_t*>(succ_codebook_bf16), params, uniforms_dev, tok_chain_dev,
      out_cand_ids_dev, out_cand_probs_dev, n_draft);
  check_hip(hipGetLastError(), "selector_chain_pick");
}

void selector_beam_tree(hipStream_t stream, const float* partial_scores,
                        const std::int32_t* partial_ids, int partial_blocks,
                        const float* sel_hidden, const void* pred_codebook_bf16,
                        const void* succ_codebook_bf16, const draft_runtime_params* params,
                        std::int32_t* tok_chain_dev, dflash2_beam_node* out_beam_pool_dev,
                        int n_draft) {
  k_selector_beam_tree<<<1, 128, 0, stream>>>(
      partial_scores, partial_ids, partial_blocks, sel_hidden,
      static_cast<const uint16_t*>(pred_codebook_bf16),
      static_cast<const uint16_t*>(succ_codebook_bf16), params, tok_chain_dev, out_beam_pool_dev,
      n_draft);
  check_hip(hipGetLastError(), "selector_beam_tree");
}

}  // namespace gufo::models::inkling2::dflash2
