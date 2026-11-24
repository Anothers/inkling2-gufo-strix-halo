#include "src/hip/dspark_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::inkling2::dspark {
namespace {

constexpr int WS = 32;
constexpr int kD = 2304;
constexpr int kH = 24;
constexpr int kKV = 8;
constexpr int kHd = 128;
constexpr int kScreenBlocks = 320;  // 4 blocks/CU across 80 CUs on gfx1151
constexpr int kNumCand = 512;
constexpr int kCandTopK = 2;       // first 512 blocks or reduction over 320 blocks -> take top2 of top 256 or dynamic!
// Wait: keep kScreenBlocks = 256 so 256 * 2 = 512 candidates cleanly! 256 blocks across 80 CUs = 3.2 waves/CU.

typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v4u_a2 __attribute__((ext_vector_type(4), aligned(2)));

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark: ") + what + ": " + hipGetErrorString(e));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

__device__ __forceinline__ float bsum256(float v, float* red) {
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  v = wsum(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float s = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
  if (wid == 0) s = wsum(s);
  if (threadIdx.x == 0) red[0] = s;
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}

__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
  return ((uint32_t)(uint8_t)(int8_t)(int)rintf(a)) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(b) << 8) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(c) << 16) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(d) << 24);
}

// ---------------- 1. FuseTaps ----------------
struct FusePtrs {
  const float* fw;
  const float* nw[4];
  const float* tap[4];
  float* out_ctx[3];
  __half* frnn_ring;
  int n;
  int pos0;
  int frnn_cap;
  float eps;
  int row_off;
};

__global__ void __launch_bounds__(256) k_fuse_taps(FusePtrs p) {
  __shared__ float w[4];
  __shared__ float red[8];
  const int t = blockIdx.x;
  const int row = blockIdx.y + p.row_off;
  if (threadIdx.x == 0) {
    float mx = -1e30f;
    for (int i = 0; i < 4; ++i) mx = fmaxf(mx, p.fw[row * 4 + i]);
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
      w[i] = __expf(p.fw[row * 4 + i] - mx);
      s += w[i];
    }
    const float inv = 1.0f / s;
    for (int i = 0; i < 4; ++i) w[i] *= inv;
  }
  __syncthreads();

  float ss = 0.0f;
  float vals[9];
  const size_t toff = static_cast<size_t>(t) * kD;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    const float x = w[0] * p.tap[0][toff + d] + w[1] * p.tap[1][toff + d] +
                    w[2] * p.tap[2][toff + d] + w[3] * p.tap[3][toff + d];
    vals[i] = x;
    ss += x * x;
  }
  const float inv_r = rsqrtf(bsum256(ss, red) * (1.0f / 2304.0f) + p.eps);
  const float* nwp = p.nw[row];
  if (row < 3) {
    float* dst = p.out_ctx[row] + toff;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int d = threadIdx.x + i * 256;
      dst[d] = vals[i] * inv_r * nwp[d];
    }
  } else {
    const int pos = p.pos0 + t;
    __half* dst = p.frnn_ring + static_cast<size_t>(pos % p.frnn_cap) * kD;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int d = threadIdx.x + i * 256;
      dst[d] = __float2half(vals[i] * inv_r * nwp[d]);
    }
  }
}

// ---------------- 2. Q8_0 MatMul (K_CHUNK=1152 -> 10.125 KB LDS -> 2x CU occupancy!) ----------------
template <int K_CHUNK, int NB>
__device__ __forceinline__ void quant_chunk(const float* __restrict__ x, int full_k, int k_off,
                                            v4u* aq, float* asc) {
  constexpr int NU = K_CHUNK / 32;
  const int total_blocks = NB * NU;
  for (int it = threadIdx.x; it < total_blocks; it += blockDim.x) {
    const int b = it / NU, u = it % NU;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * full_k + k_off + u * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 t = xp[i];
      f[4 * i] = t.x; f[4 * i + 1] = t.y; f[4 * i + 2] = t.z; f[4 * i + 3] = t.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const float sc = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = pack4(f[4 * i] * id, f[4 * i + 1] * id, f[4 * i + 2] * id, f[4 * i + 3] * id);
    }
    asc[b * NU + u] = sc;
    aq[(b * NU + u) * 2 + 0] = v4u{q[0], q[1], q[2], q[3]};
    aq[(b * NU + u) * 2 + 1] = v4u{q[4], q[5], q[6], q[7]};
  }
  __syncthreads();
}

template <int NU, int NB, int LPR>
__device__ __forceinline__ void accum_q8_chunk(const uint8_t* __restrict__ wchunk, int lir,
                                               const v4u* __restrict__ aq, const float* __restrict__ asc,
                                               float (&acc)[NB]) {
  for (int u = lir; u < NU; u += LPR) {
    const uint8_t* p = wchunk + static_cast<size_t>(u) * 34;
    const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
    const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
    const float dw = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const v4u a0 = aq[(b * NU + u) * 2 + 0];
      const v4u a1 = aq[(b * NU + u) * 2 + 1];
      int s = dot4(w0.x, a0.x, 0);
      s = dot4(w0.y, a0.y, s);
      s = dot4(w0.z, a0.z, s);
      s = dot4(w0.w, a0.w, s);
      s = dot4(w1.x, a1.x, s);
      s = dot4(w1.y, a1.y, s);
      s = dot4(w1.z, a1.z, s);
      s = dot4(w1.w, a1.w, s);
      acc[b] += static_cast<float>(s) * (dw * asc[b * NU + u]);
    }
  }
}

template <int K_FULL, int K_CHUNK, int NB, int BW>
__global__ void __launch_bounds__(BW * WS)
    k_ds_gemm_q8(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                 int m) {
  constexpr int NU = K_CHUNK / 32;
  constexpr int NCHUNKS = K_FULL / K_CHUNK;
  constexpr int LPR = 16;  // 2 rows per wave
  constexpr int RPW = WS / LPR;
  __shared__ v4u aq[NB * NU * 2];
  __shared__ float asc[NB * NU];

  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  const int row = (blockIdx.x * BW + wave) * RPW + g;
  const int rr = (row < m) ? row : (m - 1);
  const size_t full_rb = static_cast<size_t>(K_FULL / 32) * 34;
  const uint8_t* wrow_base = W + full_rb * rr;

  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

  for (int kc = 0; kc < NCHUNKS; ++kc) {
    quant_chunk<K_CHUNK, NB>(x, K_FULL, kc * K_CHUNK, aq, asc);
    accum_q8_chunk<NU, NB, LPR>(wrow_base + static_cast<size_t>(kc * NU) * 34, lir, aq, asc, acc);
    if (kc + 1 < NCHUNKS) __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float v = acc[b];
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, LPR);
    if (row < m && lir == 0) y[static_cast<size_t>(b) * m + row] = v;
  }
}

// Fused Q+K+V Q8_0 matmul for B=8, K=2304 (5120 rows total: Q[3072] + K[1024] + V[1024])
template <int BW>
__global__ void __launch_bounds__(BW * WS)
    k_ds_qkv_q8(const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk,
                const uint8_t* __restrict__ wv, const float* __restrict__ x,
                float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
  constexpr int B = 8, K_FULL = 2304, K_CHUNK = 1152, NU = K_CHUNK / 32, NCHUNKS = 2;
  constexpr int LPR = 16, RPW = WS / LPR;
  __shared__ v4u aq[B * NU * 2];
  __shared__ float asc[B * NU];

  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  const int row = (blockIdx.x * BW + wave) * RPW + g;
  const uint8_t* W = wq;
  int lrow = row, ldim = 3072;
  float* Y = yq;
  if (row >= 4096) {
    W = wv; lrow = row - 4096; ldim = 1024; Y = yv;
  } else if (row >= 3072) {
    W = wk; lrow = row - 3072; ldim = 1024; Y = yk;
  }
  const int rr = (lrow < ldim) ? lrow : (ldim - 1);
  const size_t full_rb = static_cast<size_t>(K_FULL / 32) * 34;
  const uint8_t* wrow_base = W + full_rb * rr;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int kc = 0; kc < NCHUNKS; ++kc) {
    quant_chunk<K_CHUNK, B>(x, K_FULL, kc * K_CHUNK, aq, asc);
    accum_q8_chunk<NU, B, LPR>(wrow_base + static_cast<size_t>(kc * NU) * 34, lir, aq, asc, acc);
    if (kc + 1 < NCHUNKS) __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    float v = acc[b];
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, LPR);
    if (row < 5120 && lir == 0) Y[static_cast<size_t>(b) * ldim + lrow] = v;
  }
}

// Fused Gate+Up Q8_0 matmul + SwiGLU for B=8, K=2304, FF=9216
template <int BW>
__global__ void __launch_bounds__(BW * WS)
    k_ds_gate_up_swiglu_q8(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                           const float* __restrict__ x, float* __restrict__ out_mg, int FF) {
  constexpr int B = 8, K_FULL = 2304, K_CHUNK = 1152, NU = K_CHUNK / 32, NCHUNKS = 2;
  constexpr int LPR = 16, RPW = WS / LPR;
  __shared__ v4u aq[B * NU * 2];
  __shared__ float asc[B * NU];

  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR, lir = lane % LPR;
  const int row = (blockIdx.x * BW + wave) * RPW + g;
  const int rr = (row < FF) ? row : (FF - 1);
  const size_t full_rb = static_cast<size_t>(K_FULL / 32) * 34;
  const uint8_t* wg_base = w_gate + full_rb * rr;
  const uint8_t* wu_base = w_up + full_rb * rr;

  float acc_g[B], acc_u[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int kc = 0; kc < NCHUNKS; ++kc) {
    quant_chunk<K_CHUNK, B>(x, K_FULL, kc * K_CHUNK, aq, asc);
    const size_t k_off_b = static_cast<size_t>(kc * NU) * 34;
    accum_q8_chunk<NU, B, LPR>(wg_base + k_off_b, lir, aq, asc, acc_g);
    accum_q8_chunk<NU, B, LPR>(wu_base + k_off_b, lir, aq, asc, acc_u);
    if (kc + 1 < NCHUNKS) __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    float gv = acc_g[b], uv = acc_u[b];
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) {
      gv += __shfl_xor(gv, o, LPR);
      uv += __shfl_xor(uv, o, LPR);
    }
    if (row < FF && lir == 0) {
      out_mg[static_cast<size_t>(b) * FF + row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
  }
}

template <int K_FULL, int K_CHUNK>
void LaunchGemmQ8(hipStream_t s, int m, const void* w_q8, const float* x, float* y, int n) {
  constexpr int BW = 4;
  constexpr int RPB = BW * (WS / 16);
  const dim3 grid((m + RPB - 1) / RPB);
  const uint8_t* W = static_cast<const uint8_t*>(w_q8);
  int done = 0;
  while (done < n) {
    const int rem = n - done;
    const float* xd = x + static_cast<size_t>(done) * K_FULL;
    float* yd = y + static_cast<size_t>(done) * m;
    if (rem >= 8) {
      k_ds_gemm_q8<K_FULL, K_CHUNK, 8, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m);
      done += 8;
    } else {
      switch (rem) {
        case 1: k_ds_gemm_q8<K_FULL, K_CHUNK, 1, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        case 2: k_ds_gemm_q8<K_FULL, K_CHUNK, 2, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        case 3: k_ds_gemm_q8<K_FULL, K_CHUNK, 3, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        case 4: k_ds_gemm_q8<K_FULL, K_CHUNK, 4, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        case 5: k_ds_gemm_q8<K_FULL, K_CHUNK, 5, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        case 6: k_ds_gemm_q8<K_FULL, K_CHUNK, 6, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
        default: k_ds_gemm_q8<K_FULL, K_CHUNK, 7, BW><<<grid, BW * WS, 0, s>>>(W, xd, yd, m); break;
      }
      done += rem;
    }
  }
}

// ---------------- 3. WriteCtxKv ----------------
__global__ void __launch_bounds__(128) k_write_ctx_kv(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w, int pos0, int kv_cap,
    __half* __restrict__ k_dst, __half* __restrict__ v_dst, float eps, float rope_theta) {
  __shared__ float red[4];
  __shared__ float kbuf[128];
  const int kvh = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int pos = pos0 + t;
  const int dst_row = pos % kv_cap;

  const size_t src_off = (static_cast<size_t>(t) * kKV + kvh) * kHd;
  const size_t dst_off = (static_cast<size_t>(dst_row) * kKV + kvh) * kHd;

  const float kv = k_in[src_off + tid];
  const float ss = wsum(kv * kv);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps);
  kbuf[tid] = kv * inv * k_norm_w[tid];
  __syncthreads();

  const int j = (tid < 64) ? tid : (tid - 64);
  const float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * j) * (1.0f / 128.0f));
  const float ang = static_cast<float>(pos) * freq;
  const float c = cosf(ang), si = sinf(ang);
  const float a = kbuf[j], b = kbuf[j + 64];
  const float ko = (tid < 64) ? (a * c - b * si) : (a * si + b * c);

  k_dst[dst_off + tid] = __float2half(ko);
  v_dst[dst_off + tid] = __float2half(v_in[src_off + tid]);
}

// ---------------- 4. DraftInitState ----------------
__global__ void __launch_bounds__(256) k_draft_init_state(
    const float* __restrict__ mask_embd, const DraftRuntimeParams* __restrict__ params,
    float* __restrict__ cur, float* __restrict__ ctx_frnn,
    float* __restrict__ markov_state, int B, int rank) {
  const int b = blockIdx.x;
  if (b == 0) {
    const int src_row = (params->anchor_pos - 1) % params->frnn_cap;
    const __half* fr = static_cast<const __half*>(params->frnn_ring) + static_cast<size_t>(src_row) * kD;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int d = threadIdx.x + i * 256;
      ctx_frnn[d] = __half2float(fr[d]);
    }
    for (int r = threadIdx.x; r < rank; r += 256) markov_state[r] = 0.0f;
  } else if (b < B) {
    float* dst = cur + static_cast<size_t>(b) * kD;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int d = threadIdx.x + i * 256;
      dst[d] = mask_embd[d];
    }
  }
}

// ---------------- 5. Draft RmsNorm, QK RoPE, BlockAttn, SwiGLU, Add ----------------
__global__ void __launch_bounds__(256) k_draft_rms_norm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps) {
  __shared__ float red[8];
  const size_t off = static_cast<size_t>(blockIdx.x) * kD;
  float vals[9], ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    const float v = x[off + d];
    vals[i] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(bsum256(ss, red) * (1.0f / 2304.0f) + eps);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 256;
    y[off + d] = vals[i] * inv * w[d];
  }
}

__global__ void __launch_bounds__(128) k_draft_qk_norm_rope(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qn,
    const float* __restrict__ kn, const DraftRuntimeParams* __restrict__ params,
    float eps, float rope_theta) {
  __shared__ float red[4];
  __shared__ float buf[128];
  const int head = blockIdx.x;
  const int qi = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  float* vec = (head < kH) ? (q + (static_cast<size_t>(qi) * kH + head) * kHd)
                           : (k + (static_cast<size_t>(qi) * kKV + (head - kH)) * kHd);
  const float* nw = (head < kH) ? qn : kn;
  const float x = vec[tid];
  const float ss = wsum(x * x);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps);
  buf[tid] = x * inv * nw[tid];
  __syncthreads();
  const int j = (tid < 64) ? tid : (tid - 64);
  const float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * j) * (1.0f / 128.0f));
  const float ang = static_cast<float>(params->anchor_pos + qi) * freq;
  const float c = cosf(ang), si = sinf(ang);
  const float a = buf[j], b = buf[j + 64];
  vec[tid] = (tid < 64) ? (a * c - b * si) : (a * si + b * c);
}

__global__ void __launch_bounds__(256) k_draft_block_attn(
    const float* __restrict__ q, const DraftRuntimeParams* __restrict__ params, int layer_idx,
    const float* __restrict__ drf_k, const float* __restrict__ drf_v,
    int swa_win, int B, float* __restrict__ out) {
  constexpr int NW = 8;
  __shared__ float s_m[NW], s_l[NW], s_o[NW][128];
  const int hh = blockIdx.x, qi = blockIdx.y;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int kvh = hh / (kH / kKV);
  const int d0 = lane * 4;
  const float scale = rsqrtf(128.0f);
  const float4 qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(qi) * kH + hh) * kHd + d0);
  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

  const int anchor_pos = params->anchor_pos;
  const int ctx_cap = params->kv_cap[layer_idx];
  const __half* ctx_k = static_cast<const __half*>(params->ctx_k[layer_idx]);
  const __half* ctx_v = static_cast<const __half*>(params->ctx_v[layer_idx]);

  const int c0 = (swa_win > 0 && anchor_pos >= swa_win) ? (anchor_pos - swa_win + 1) : 0;
  const int c_len = anchor_pos - c0;
  const int tot = c_len + B;

  float wm = -1e30f, wl = 0.0f;
  float wo0 = 0.0f, wo1 = 0.0f, wo2 = 0.0f, wo3 = 0.0f;
  for (int t = wid; t < tot; t += NW) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    if (t < c_len) {
      const int row = (c0 + t) % ctx_cap;
      const size_t off = (static_cast<size_t>(row) * kKV + kvh) * kHd + d0;
      const uint2 kh = *reinterpret_cast<const uint2*>(ctx_k + off);
      const uint2 vh = *reinterpret_cast<const uint2*>(ctx_v + off);
      k0 = __half2float(__ushort_as_half(static_cast<uint16_t>(kh.x & 0xFFFFu)));
      k1 = __half2float(__ushort_as_half(static_cast<uint16_t>(kh.x >> 16)));
      k2 = __half2float(__ushort_as_half(static_cast<uint16_t>(kh.y & 0xFFFFu)));
      k3 = __half2float(__ushort_as_half(static_cast<uint16_t>(kh.y >> 16)));
      v0 = __half2float(__ushort_as_half(static_cast<uint16_t>(vh.x & 0xFFFFu)));
      v1 = __half2float(__ushort_as_half(static_cast<uint16_t>(vh.x >> 16)));
      v2 = __half2float(__ushort_as_half(static_cast<uint16_t>(vh.y & 0xFFFFu)));
      v3 = __half2float(__ushort_as_half(static_cast<uint16_t>(vh.y >> 16)));
    } else {
      const size_t off = (static_cast<size_t>(t - c_len) * kKV + kvh) * kHd + d0;
      const float4 kv = *reinterpret_cast<const float4*>(drf_k + off);
      const float4 vv = *reinterpret_cast<const float4*>(drf_v + off);
      k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
    }
    const float score = wsum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    const float nm = fmaxf(wm, score);
    const float ew = (wl > 0.0f) ? __expf(wm - nm) : 0.0f;
    const float ep = __expf(score - nm);
    wo0 = wo0 * ew + ep * v0;
    wo1 = wo1 * ew + ep * v1;
    wo2 = wo2 * ew + ep * v2;
    wo3 = wo3 * ew + ep * v3;
    wl = wl * ew + ep;
    wm = nm;
  }

  if (lane == 0) { s_m[wid] = wm; s_l[wid] = wl; }
  s_o[wid][d0 + 0] = wo0; s_o[wid][d0 + 1] = wo1;
  s_o[wid][d0 + 2] = wo2; s_o[wid][d0 + 3] = wo3;
  __syncthreads();

  if (wid == 0) {
    float gm = -1e30f;
#pragma unroll
    for (int w = 0; w < NW; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      if (s_l[w] > 0.0f) {
        const float fac = __expf(s_m[w] - gm);
        gl += fac * s_l[w];
        r0 += s_o[w][d0 + 0] * fac;
        r1 += s_o[w][d0 + 1] * fac;
        r2 += s_o[w][d0 + 2] * fac;
        r3 += s_o[w][d0 + 3] * fac;
      }
    }
    const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    *reinterpret_cast<float4*>(out + (static_cast<size_t>(qi) * kH + hh) * kHd + d0) =
        make_float4(r0 * inv, r1 * inv, r2 * inv, r3 * inv);
  }
}

__global__ void __launch_bounds__(256) k_draft_swiglu(float* __restrict__ mg,
                                                       const float* __restrict__ mu, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float g = mg[i];
    mg[i] = (g / (1.0f + __expf(-g))) * mu[i];
  }
}

__global__ void __launch_bounds__(256) k_draft_add(float* __restrict__ y,
                                                   const float* __restrict__ dx, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] += dx[i];
}

// ---------------- 6. Q8_0 -> Packed Q4_0 Shadow Conversion + Templated Screening ----------------
// Q4_0 block layout (18 bytes per 32 elements):
//   [0..1]  : __half d_q4
//   [2..17] : uint32_t p[4], low nibbles hold u[0..15] (= q + 8 in [1..15]), high nibbles hold u[16..31]
__global__ void __launch_bounds__(256) k_convert_q8_to_q4(
    const uint8_t* __restrict__ src_q8, uint8_t* __restrict__ dst_q4, int vocab) {
  constexpr int NU = kD / 32;  // 72
  const int blk_idx = blockIdx.x * 256 + threadIdx.x;
  const int total = vocab * NU;
  if (blk_idx >= total) return;
  const uint8_t* sp = src_q8 + static_cast<size_t>(blk_idx) * 34;
  uint8_t* dp = dst_q4 + static_cast<size_t>(blk_idx) * 18;
  const float dw_q8 = __half2float(*reinterpret_cast<const __half*>(sp));
  const int8_t* ws = reinterpret_cast<const int8_t*>(sp + 2);
  int amax = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int av = ws[i] < 0 ? -ws[i] : ws[i];
    if (av > amax) amax = av;
  }
  if (amax == 0 || dw_q8 == 0.0f) {
    *reinterpret_cast<__half*>(dp) = __float2half(0.0f);
    for (int i = 0; i < 16; ++i) dp[2 + i] = 0x88u;
    return;
  }
  const float scale = static_cast<float>(amax) / 7.0f;
  const float inv_s = 7.0f / static_cast<float>(amax);
  *reinterpret_cast<__half*>(dp) = __float2half(dw_q8 * scale);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int q0 = __float2int_rn(static_cast<float>(ws[i]) * inv_s);
    int q1 = __float2int_rn(static_cast<float>(ws[16 + i]) * inv_s);
    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
    dp[2 + i] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
  }
}

template <int ND>
__global__ void __launch_bounds__(256) k_screen_lm_head_q8_t(
    const uint8_t* __restrict__ W, const float* __restrict__ cur_steps, int V,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i) {
  constexpr int NU = kD / 32;  // 72
  constexpr int kSB = 256;
  union Lds {
    struct {
      v4u aq[ND * NU * 2];
      float asc[ND * NU];
    } q;
    struct {
      float v1[8 * ND];
      int32_t i1[8 * ND];
      float v2[8 * ND];
      int32_t i2[8 * ND];
    } red;
  };
  __shared__ alignas(16) Lds u;

  for (int it = threadIdx.x; it < ND * NU; it += 256) {
    const int t = it / NU, ub = it % NU;
    const float4* xp = reinterpret_cast<const float4*>(cur_steps + static_cast<size_t>(t) * kD + ub * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 p = xp[i];
      f[4 * i] = p.x; f[4 * i + 1] = p.y; f[4 * i + 2] = p.z; f[4 * i + 3] = p.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
    }
    const float sc = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      q[i] = pack4(f[4 * i] * id, f[4 * i + 1] * id, f[4 * i + 2] * id, f[4 * i + 3] * id);
    u.q.asc[t * NU + ub] = sc;
    u.q.aq[(t * NU + ub) * 2 + 0] = v4u{q[0], q[1], q[2], q[3]};
    u.q.aq[(t * NU + ub) * 2 + 1] = v4u{q[4], q[5], q[6], q[7]};
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float b1v[ND], b2v[ND];
  int32_t b1i[ND], b2i[ND];
#pragma unroll
  for (int t = 0; t < ND; ++t) {
    b1v[t] = -1e30f; b2v[t] = -1e30f;
    b1i[t] = V;      b2i[t] = V;
  }

  constexpr size_t kRowBytes = static_cast<size_t>(NU) * 34;
  const int stride = kSB * 8;
  for (int v = blockIdx.x * 8 + wave; v < V; v += stride) {
    const uint8_t* wrow = W + kRowBytes * v;
    float acc[ND];
#pragma unroll
    for (int t = 0; t < ND; ++t) acc[t] = 0.0f;
    for (int ub = lane; ub < NU; ub += 32) {
      const uint8_t* p = wrow + static_cast<size_t>(ub) * 34;
      const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
      const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
      const float dw = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
      for (int t = 0; t < ND; ++t) {
        const v4u a0 = u.q.aq[(t * NU + ub) * 2 + 0];
        const v4u a1 = u.q.aq[(t * NU + ub) * 2 + 1];
        int s = dot4(w0.x, a0.x, 0);
        s = dot4(w0.y, a0.y, s);
        s = dot4(w0.z, a0.z, s);
        s = dot4(w0.w, a0.w, s);
        s = dot4(w1.x, a1.x, s);
        s = dot4(w1.y, a1.y, s);
        s = dot4(w1.z, a1.z, s);
        s = dot4(w1.w, a1.w, s);
        acc[t] += static_cast<float>(s) * (dw * u.q.asc[t * NU + ub]);
      }
    }
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      const float val = wsum(acc[t]);
      if (lane == 0) {
        if (val > b1v[t] || (val == b1v[t] && v < b1i[t])) {
          b2v[t] = b1v[t]; b2i[t] = b1i[t];
          b1v[t] = val;    b1i[t] = v;
        } else if (val > b2v[t] || (val == b2v[t] && v < b2i[t])) {
          b2v[t] = val;    b2i[t] = v;
        }
      }
    }
  }
  __syncthreads();

  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      u.red.v1[wave * ND + t] = b1v[t]; u.red.i1[wave * ND + t] = b1i[t];
      u.red.v2[wave * ND + t] = b2v[t]; u.red.i2[wave * ND + t] = b2i[t];
    }
  }
  __syncthreads();

  if (threadIdx.x < ND) {
    const int t = threadIdx.x;
    float g1v = -1e30f, g2v = -1e30f;
    int32_t g1i = V, g2i = V;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float v1 = u.red.v1[w * ND + t]; const int32_t i1 = u.red.i1[w * ND + t];
      const float v2 = u.red.v2[w * ND + t]; const int32_t i2 = u.red.i2[w * ND + t];
      if (v1 > g1v || (v1 == g1v && i1 < g1i)) { g2v = g1v; g2i = g1i; g1v = v1; g1i = i1; }
      else if (v1 > g2v || (v1 == g2v && i1 < g2i)) { g2v = v1; g2i = i1; }
      if (v2 > g1v || (v2 == g1v && i2 < g1i)) { g2v = g1v; g2i = g1i; g1v = v2; g1i = i2; }
      else if (v2 > g2v || (v2 == g2v && i2 < g2i)) { g2v = v2; g2i = i2; }
    }
    const size_t out_base = static_cast<size_t>(t) * kNumCand;
    cand_v[out_base + blockIdx.x * 2 + 0] = g1v;
    cand_i[out_base + blockIdx.x * 2 + 0] = g1i;
    cand_v[out_base + blockIdx.x * 2 + 1] = g2v;
    cand_i[out_base + blockIdx.x * 2 + 1] = g2i;
  }
}

template <int ND>
__global__ void __launch_bounds__(256) k_screen_lm_head_q4_t(
    const uint8_t* __restrict__ W_q4, const float* __restrict__ cur_steps, int V,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i) {
  constexpr int NU = kD / 32;  // 72
  constexpr int kSB = 256;
  union Lds {
    struct {
      v4u aq[ND * NU * 2];
      float asc[ND * NU];
      int32_t asum8[ND * NU];
    } q;
    struct {
      float v1[8 * ND];
      int32_t i1[8 * ND];
      float v2[8 * ND];
      int32_t i2[8 * ND];
    } red;
  };
  __shared__ alignas(16) Lds u;

  for (int it = threadIdx.x; it < ND * NU; it += 256) {
    const int t = it / NU, ub = it % NU;
    const float4* xp = reinterpret_cast<const float4*>(cur_steps + static_cast<size_t>(t) * kD + ub * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 p = xp[i];
      f[4 * i] = p.x; f[4 * i + 1] = p.y; f[4 * i + 2] = p.z; f[4 * i + 3] = p.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
    }
    const float sc = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t q[8];
    int s_sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = pack4(f[4 * i] * id, f[4 * i + 1] * id, f[4 * i + 2] * id, f[4 * i + 3] * id);
      s_sum = dot4(0x01010101u, q[i], s_sum);
    }
    u.q.asc[t * NU + ub] = sc;
    u.q.asum8[t * NU + ub] = 8 * s_sum;
    u.q.aq[(t * NU + ub) * 2 + 0] = v4u{q[0], q[1], q[2], q[3]};
    u.q.aq[(t * NU + ub) * 2 + 1] = v4u{q[4], q[5], q[6], q[7]};
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float b1v[ND], b2v[ND];
  int32_t b1i[ND], b2i[ND];
#pragma unroll
  for (int t = 0; t < ND; ++t) {
    b1v[t] = -1e30f; b2v[t] = -1e30f;
    b1i[t] = V;      b2i[t] = V;
  }

  constexpr size_t kRowBytes = static_cast<size_t>(NU) * 18;
  const int stride = kSB * 8;
  for (int v = blockIdx.x * 8 + wave; v < V; v += stride) {
    const uint8_t* wrow = W_q4 + kRowBytes * v;
    float acc[ND];
#pragma unroll
    for (int t = 0; t < ND; ++t) acc[t] = 0.0f;
    for (int ub = lane; ub < NU; ub += 32) {
      const uint8_t* p = wrow + static_cast<size_t>(ub) * 18;
      const v4u wp = *reinterpret_cast<const v4u_a2*>(p + 2);
      const float dw = __half2float(*reinterpret_cast<const __half*>(p));
      const uint32_t wl0 = wp.x & 0x0F0F0F0Fu, wl1 = wp.y & 0x0F0F0F0Fu,
                     wl2 = wp.z & 0x0F0F0F0Fu, wl3 = wp.w & 0x0F0F0F0Fu;
      const uint32_t wh0 = (wp.x >> 4) & 0x0F0F0F0Fu, wh1 = (wp.y >> 4) & 0x0F0F0F0Fu,
                     wh2 = (wp.z >> 4) & 0x0F0F0F0Fu, wh3 = (wp.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
      for (int t = 0; t < ND; ++t) {
        const v4u a0 = u.q.aq[(t * NU + ub) * 2 + 0];
        const v4u a1 = u.q.aq[(t * NU + ub) * 2 + 1];
        int s = dot4(wl0, a0.x, 0);
        s = dot4(wl1, a0.y, s);
        s = dot4(wl2, a0.z, s);
        s = dot4(wl3, a0.w, s);
        s = dot4(wh0, a1.x, s);
        s = dot4(wh1, a1.y, s);
        s = dot4(wh2, a1.z, s);
        s = dot4(wh3, a1.w, s);
        acc[t] += static_cast<float>(s - u.q.asum8[t * NU + ub]) * (dw * u.q.asc[t * NU + ub]);
      }
    }
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      const float val = wsum(acc[t]);
      if (lane == 0) {
        if (val > b1v[t] || (val == b1v[t] && v < b1i[t])) {
          b2v[t] = b1v[t]; b2i[t] = b1i[t];
          b1v[t] = val;    b1i[t] = v;
        } else if (val > b2v[t] || (val == b2v[t] && v < b2i[t])) {
          b2v[t] = val;    b2i[t] = v;
        }
      }
    }
  }
  __syncthreads();

  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < ND; ++t) {
      u.red.v1[wave * ND + t] = b1v[t]; u.red.i1[wave * ND + t] = b1i[t];
      u.red.v2[wave * ND + t] = b2v[t]; u.red.i2[wave * ND + t] = b2i[t];
    }
  }
  __syncthreads();

  if (threadIdx.x < ND) {
    const int t = threadIdx.x;
    float g1v = -1e30f, g2v = -1e30f;
    int32_t g1i = V, g2i = V;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float v1 = u.red.v1[w * ND + t]; const int32_t i1 = u.red.i1[w * ND + t];
      const float v2 = u.red.v2[w * ND + t]; const int32_t i2 = u.red.i2[w * ND + t];
      if (v1 > g1v || (v1 == g1v && i1 < g1i)) { g2v = g1v; g2i = g1i; g1v = v1; g1i = i1; }
      else if (v1 > g2v || (v1 == g2v && i1 < g2i)) { g2v = v1; g2i = i1; }
      if (v2 > g1v || (v2 == g1v && i2 < g1i)) { g2v = g1v; g2i = g1i; g1v = v2; g1i = i2; }
      else if (v2 > g2v || (v2 == g2v && i2 < g2i)) { g2v = v2; g2i = i2; }
    }
    const size_t out_base = static_cast<size_t>(t) * kNumCand;
    cand_v[out_base + blockIdx.x * 2 + 0] = g1v;
    cand_i[out_base + blockIdx.x * 2 + 0] = g1i;
    cand_v[out_base + blockIdx.x * 2 + 1] = g2v;
    cand_i[out_base + blockIdx.x * 2 + 1] = g2i;
  }
}

__global__ void __launch_bounds__(256) k_markov_proj_bf16(
    const int32_t* __restrict__ prev_tok_ptr, const float* __restrict__ state_in,
    float* __restrict__ state_out, float* __restrict__ latent_out,
    const float* __restrict__ hidden, const float* __restrict__ context,
    const uint16_t* __restrict__ markov_w1_bf16, const uint16_t* __restrict__ rnn_proj_w,
    const float* __restrict__ rnn_proj_b, int rank) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + wave;
  if (r >= rank) return;
  const int prev_tok = *prev_tok_ptr;
  const int in_dim = 2 * rank + 2 * kD;
  const uint16_t* mw_row = markov_w1_bf16 + static_cast<size_t>(prev_tok) * rank;
  const uint16_t* w0 = rnn_proj_w + static_cast<size_t>(r) * in_dim;
  const uint16_t* w1 = rnn_proj_w + static_cast<size_t>(rank + r) * in_dim;
  const uint16_t* w2 = rnn_proj_w + static_cast<size_t>(2 * rank + r) * in_dim;

  auto dot4_bf = [](uint2 w4, float4 xv, float acc) -> float {
    acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), xv.x, acc);
    acc = fmaf(bf16_to_f32(w4.x >> 16),     xv.y, acc);
    acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), xv.z, acc);
    acc = fmaf(bf16_to_f32(w4.y >> 16),     xv.w, acc);
    return acc;
  };

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  for (int i = lane * 4; i < rank; i += 128) {
    const float4 sv = *reinterpret_cast<const float4*>(state_in + i);
    const uint2 mw4 = *reinterpret_cast<const uint2*>(mw_row + i);
    const float4 mv = make_float4(bf16_to_f32(mw4.x & 0xFFFFu), bf16_to_f32(mw4.x >> 16),
                                  bf16_to_f32(mw4.y & 0xFFFFu), bf16_to_f32(mw4.y >> 16));
    d0 = dot4_bf(*reinterpret_cast<const uint2*>(w0 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w0 + rank + i), mv, d0));
    d1 = dot4_bf(*reinterpret_cast<const uint2*>(w1 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w1 + rank + i), mv, d1));
    d2 = dot4_bf(*reinterpret_cast<const uint2*>(w2 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w2 + rank + i), mv, d2));
  }
  const int off_h = 2 * rank;
  const int off_c = 2 * rank + kD;
  for (int i = lane * 4; i < kD; i += 128) {
    const float4 hv = *reinterpret_cast<const float4*>(hidden + i);
    const float4 cv = *reinterpret_cast<const float4*>(context + i);
    d0 = dot4_bf(*reinterpret_cast<const uint2*>(w0 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w0 + off_c + i), cv, d0));
    d1 = dot4_bf(*reinterpret_cast<const uint2*>(w1 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w1 + off_c + i), cv, d1));
    d2 = dot4_bf(*reinterpret_cast<const uint2*>(w2 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w2 + off_c + i), cv, d2));
  }
  d0 = wsum(d0) + rnn_proj_b[r];
  d1 = wsum(d1) + rnn_proj_b[rank + r];
  d2 = wsum(d2) + rnn_proj_b[2 * rank + r];
  if (lane == 0) {
    const float gate = 1.0f / (1.0f + __expf(-d0));
    const float cand = tanhf(d1);
    state_out[r] = fmaf(gate, state_in[r] - cand, cand);
    latent_out[r] = tanhf(d2);
  }
}

__global__ void __launch_bounds__(256) k_markov_corr_bf16(
    const float* __restrict__ latent, const uint16_t* __restrict__ hidden_out_w,
    const float* __restrict__ hidden_out_b, float* __restrict__ corr_out, int rank) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d = blockIdx.x * 8 + wave;
  if (d >= kD) return;
  const uint16_t* wr = hidden_out_w + static_cast<size_t>(d) * rank;
  float acc = 0.0f;
  for (int i = lane * 4; i < rank; i += 128) {
    const float4 lv = *reinterpret_cast<const float4*>(latent + i);
    const uint2 w4 = *reinterpret_cast<const uint2*>(wr + i);
    acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), lv.x, acc);
    acc = fmaf(bf16_to_f32(w4.x >> 16),     lv.y, acc);
    acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), lv.z, acc);
    acc = fmaf(bf16_to_f32(w4.y >> 16),     lv.w, acc);
  }
  acc = wsum(acc) + hidden_out_b[d];
  if (lane == 0) corr_out[d] = acc;
}

// Multi-block 32-block x 8-wave (256 waves total = 2 candidates/wave) Q8_0 evaluator over 512 candidates!
template <bool RESCORE_FULL>
__global__ void __launch_bounds__(256) k_cand_eval_q8(
    const uint8_t* __restrict__ W, const float* __restrict__ corr,
    const float* __restrict__ cur_step, const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i, float* __restrict__ part_v, int32_t* __restrict__ part_i) {
  __shared__ float s_vec[kD];
  __shared__ float s_bv[8];
  __shared__ int32_t s_bi[8];

  for (int i = threadIdx.x; i < kD; i += 256)
    s_vec[i] = RESCORE_FULL ? (cur_step[i] + corr[i]) : corr[i];
  __syncthreads();

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr size_t kRowBytes = static_cast<size_t>(kD / 32) * 34;

  float bv = -1e30f;
  int32_t bi = 0x7fffffff;
  for (int c = blockIdx.x * 8 + wave; c < kNumCand; c += gridDim.x * 8) {
    const int32_t vid = cand_i[c];
    const uint8_t* wrow = W + kRowBytes * vid;
    float acc = 0.0f;
    for (int ub = lane; ub < (kD / 32); ub += 32) {
      const uint8_t* p = wrow + static_cast<size_t>(ub) * 34;
      const float dw = __half2float(*reinterpret_cast<const __half*>(p));
      const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
      const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
      const int8_t* c0 = reinterpret_cast<const int8_t*>(&w0);
      const int8_t* c1 = reinterpret_cast<const int8_t*>(&w1);
      const float* xp = s_vec + ub * 32;
      float loc = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) loc += static_cast<float>(c0[i]) * xp[i];
#pragma unroll
      for (int i = 0; i < 16; ++i) loc += static_cast<float>(c1[i]) * xp[16 + i];
      acc += loc * dw;
    }
    const float total = (RESCORE_FULL ? 0.0f : cand_v[c]) + wsum(acc);
    if (lane == 0 && (total > bv || (total == bv && vid < bi))) {
      bv = total;
      bi = vid;
    }
  }
  if (lane == 0) {
    s_bv[wave] = bv;
    s_bi[wave] = bi;
  }
  __syncthreads();

  if (wave == 0) {
    float wv = (lane < 8) ? s_bv[lane] : -1e30f;
    int32_t wi = (lane < 8) ? s_bi[lane] : 0x7fffffff;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor(wv, off, 32);
      const int32_t oi = __shfl_xor(wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
      part_v[blockIdx.x] = wv;
      part_i[blockIdx.x] = wi;
    }
  }
}

__global__ void __launch_bounds__(32) k_cand_reduce(
    const float* __restrict__ part_v, const int32_t* __restrict__ part_i, int32_t* __restrict__ out_tok) {
  const int lane = threadIdx.x;
  float bv = part_v[lane];
  int32_t bi = part_i[lane];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(bv, off, 32);
    const int32_t oi = __shfl_xor(bi, off, 32);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) *out_tok = bi;
}


constexpr int kBeamW = 4;

__global__ void __launch_bounds__(32) k_beam_init(
    const int32_t* __restrict__ anchor_tok_dev, BeamNode* __restrict__ pool,
    int32_t* __restrict__ act_node, int32_t* __restrict__ act_tok, float* __restrict__ act_lp) {
  if (threadIdx.x == 0) {
    const int32_t t0 = *anchor_tok_dev;
    pool[0] = BeamNode{t0, -1, 0, 0.0f};
    act_node[0] = 0;
    act_tok[0] = t0;
    act_lp[0] = 0.0f;
  }
}

__global__ void __launch_bounds__(256) k_beam_markov_proj_bf16(
    const int32_t* __restrict__ act_tok_in, const float* __restrict__ state_in,
    float* __restrict__ tmp_state, float* __restrict__ latent_out,
    const float* __restrict__ hidden, const float* __restrict__ context,
    const uint16_t* __restrict__ markov_w1_bf16, const uint16_t* __restrict__ rnn_proj_w,
    const float* __restrict__ rnn_proj_b, int rank) {
  const int b = blockIdx.y;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + wave;
  if (r >= rank) return;
  const int prev_tok = act_tok_in[b];
  const float* st_b = state_in + static_cast<size_t>(b) * rank;
  float* st_out_b = tmp_state + static_cast<size_t>(b) * rank;
  float* lat_out_b = latent_out + static_cast<size_t>(b) * rank;

  const int in_dim = 2 * rank + 2 * kD;
  const uint16_t* mw_row = markov_w1_bf16 + static_cast<size_t>(prev_tok) * rank;
  const uint16_t* w0 = rnn_proj_w + static_cast<size_t>(r) * in_dim;
  const uint16_t* w1 = rnn_proj_w + static_cast<size_t>(rank + r) * in_dim;
  const uint16_t* w2 = rnn_proj_w + static_cast<size_t>(2 * rank + r) * in_dim;

  auto dot4_bf = [](uint2 w4, float4 xv, float acc) -> float {
    acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), xv.x, acc);
    acc = fmaf(bf16_to_f32(w4.x >> 16),     xv.y, acc);
    acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), xv.z, acc);
    acc = fmaf(bf16_to_f32(w4.y >> 16),     xv.w, acc);
    return acc;
  };

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  for (int i = lane * 4; i < rank; i += 128) {
    const float4 sv = *reinterpret_cast<const float4*>(st_b + i);
    const uint2 mw4 = *reinterpret_cast<const uint2*>(mw_row + i);
    const float4 mv = make_float4(bf16_to_f32(mw4.x & 0xFFFFu), bf16_to_f32(mw4.x >> 16),
                                  bf16_to_f32(mw4.y & 0xFFFFu), bf16_to_f32(mw4.y >> 16));
    d0 = dot4_bf(*reinterpret_cast<const uint2*>(w0 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w0 + rank + i), mv, d0));
    d1 = dot4_bf(*reinterpret_cast<const uint2*>(w1 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w1 + rank + i), mv, d1));
    d2 = dot4_bf(*reinterpret_cast<const uint2*>(w2 + i), sv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w2 + rank + i), mv, d2));
  }
  const int off_h = 2 * rank;
  const int off_c = 2 * rank + kD;
  for (int i = lane * 4; i < kD; i += 128) {
    const float4 hv = *reinterpret_cast<const float4*>(hidden + i);
    const float4 cv = *reinterpret_cast<const float4*>(context + i);
    d0 = dot4_bf(*reinterpret_cast<const uint2*>(w0 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w0 + off_c + i), cv, d0));
    d1 = dot4_bf(*reinterpret_cast<const uint2*>(w1 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w1 + off_c + i), cv, d1));
    d2 = dot4_bf(*reinterpret_cast<const uint2*>(w2 + off_h + i), hv,
                 dot4_bf(*reinterpret_cast<const uint2*>(w2 + off_c + i), cv, d2));
  }
  d0 = wsum(d0) + rnn_proj_b[r];
  d1 = wsum(d1) + rnn_proj_b[rank + r];
  d2 = wsum(d2) + rnn_proj_b[2 * rank + r];
  if (lane == 0) {
    const float gate = 1.0f / (1.0f + __expf(-d0));
    const float cand = tanhf(d1);
    st_out_b[r] = fmaf(gate, st_b[r] - cand, cand);
    lat_out_b[r] = tanhf(d2);
  }
}

__global__ void __launch_bounds__(256) k_beam_markov_corr_bf16(
    const float* __restrict__ latent, const uint16_t* __restrict__ hidden_out_w,
    const float* __restrict__ hidden_out_b, float* __restrict__ corr_out, int rank) {
  const int b = blockIdx.y;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d = blockIdx.x * 8 + wave;
  if (d >= kD) return;
  const float* lat_b = latent + static_cast<size_t>(b) * rank;
  float* corr_b = corr_out + static_cast<size_t>(b) * kD;
  const uint16_t* wr = hidden_out_w + static_cast<size_t>(d) * rank;
  float acc = 0.0f;
  for (int i = lane * 4; i < rank; i += 128) {
    const float4 lv = *reinterpret_cast<const float4*>(lat_b + i);
    const uint2 w4 = *reinterpret_cast<const uint2*>(wr + i);
    acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), lv.x, acc);
    acc = fmaf(bf16_to_f32(w4.x >> 16),     lv.y, acc);
    acc = fmaf(bf16_to_f32(w4.y & 0xFFFFu), lv.z, acc);
    acc = fmaf(bf16_to_f32(w4.y >> 16),     lv.w, acc);
  }
  acc = wsum(acc) + hidden_out_b[d];
  if (lane == 0) corr_b[d] = acc;
}

template <bool RESCORE_FULL, int W_IN>
__global__ void __launch_bounds__(256) k_beam_cand_eval_q8(
    const uint8_t* __restrict__ W, const float* __restrict__ beam_corr,
    const float* __restrict__ cur_step, const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i, int vocab_unpadded, float softcap,
    float* __restrict__ beam_logits) {
  __shared__ float s_vec[W_IN * kD];
  for (int idx = threadIdx.x; idx < W_IN * kD; idx += 256) {
    const int b = idx / kD;
    const int i = idx - b * kD;
    s_vec[idx] = RESCORE_FULL ? (cur_step[i] + beam_corr[static_cast<size_t>(b) * kD + i])
                              : beam_corr[static_cast<size_t>(b) * kD + i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x * 8 + wave;
  if (c >= kNumCand) return;
  const int32_t vid = cand_i[c];
  if (vid < 0 || vid >= vocab_unpadded) {
    if (lane == 0) {
#pragma unroll
      for (int b = 0; b < W_IN; ++b) beam_logits[b * kNumCand + c] = -1e30f;
    }
    return;
  }

  constexpr size_t kRowBytes = static_cast<size_t>(kD / 32) * 34;
  const uint8_t* wrow = W + kRowBytes * vid;
  float acc[W_IN];
#pragma unroll
  for (int b = 0; b < W_IN; ++b) acc[b] = 0.0f;

  for (int ub = lane; ub < (kD / 32); ub += 32) {
    const uint8_t* p = wrow + static_cast<size_t>(ub) * 34;
    const float dw = __half2float(*reinterpret_cast<const __half*>(p));
    const v4u w0 = *reinterpret_cast<const v4u_a2*>(p + 2);
    const v4u w1 = *reinterpret_cast<const v4u_a2*>(p + 18);
    const int8_t* c0 = reinterpret_cast<const int8_t*>(&w0);
    const int8_t* c1 = reinterpret_cast<const int8_t*>(&w1);
#pragma unroll
    for (int b = 0; b < W_IN; ++b) {
      const float* xp = s_vec + b * kD + ub * 32;
      float loc = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) loc += static_cast<float>(c0[i]) * xp[i];
#pragma unroll
      for (int i = 0; i < 16; ++i) loc += static_cast<float>(c1[i]) * xp[16 + i];
      acc[b] += loc * dw;
    }
  }
  const float base_v = RESCORE_FULL ? 0.0f : cand_v[c];
#pragma unroll
  for (int b = 0; b < W_IN; ++b) {
    const float sum = wsum(acc[b]);
    if (lane == 0) {
      const float raw = base_v + sum;
      beam_logits[b * kNumCand + c] = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
    }
  }
}

__device__ __forceinline__ bool beam_cand_better(
    float av, int32_t atok, int32_t aidx, float bv, int32_t btok, int32_t bidx) {
  if (av != bv) return av > bv;
  const int ab = aidx >> 9;
  const int bb = bidx >> 9;
  if (ab != bb) return ab < bb;
  if (atok != btok) return atok < btok;
  return aidx < bidx;
}

template <int W_IN>
__global__ void __launch_bounds__(256) k_beam_select_step(
    int step, const int32_t* __restrict__ act_node_in, const float* __restrict__ act_lp_in,
    const float* __restrict__ beam_logits, const int32_t* __restrict__ cand_i,
    const float* __restrict__ tmp_state, float* __restrict__ state_out,
    BeamNode* __restrict__ pool, int32_t* __restrict__ act_node_out,
    int32_t* __restrict__ act_tok_out, float* __restrict__ act_lp_out, int rank) {
  __shared__ float s_scores[W_IN * kNumCand];
  __shared__ float s_red[8];
  __shared__ int32_t s_red_i[8];
  __shared__ int32_t s_red_idx[8];
  __shared__ int32_t s_win_b[kBeamW];

  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  for (int b = 0; b < W_IN; ++b) {
    const float v0 = beam_logits[b * kNumCand + tid];
    const float v1 = beam_logits[b * kNumCand + 256 + tid];
    float lm = fmaxf(v0, v1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor(lm, off, 32));
    if (lane == 0) s_red[wid] = lm;
    __syncthreads();
    if (tid == 0) {
      float gm = s_red[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_red[w]);
      s_red[0] = gm;
    }
    __syncthreads();
    const float mb = s_red[0];
    float ls = ((v0 > -1e29f) ? __expf(v0 - mb) : 0.0f) +
               ((v1 > -1e29f) ? __expf(v1 - mb) : 0.0f);
    ls = bsum256(ls, s_red);
    const float lse = (mb > -1e29f && ls > 0.0f) ? (mb + logf(ls)) : 0.0f;
    const float base_lp = act_lp_in[b];
    s_scores[b * kNumCand + tid]       = (v0 > -1e29f) ? (base_lp + fminf(0.0f, v0 - lse)) : -1e30f;
    s_scores[b * kNumCand + 256 + tid] = (v1 > -1e29f) ? (base_lp + fminf(0.0f, v1 - lse)) : -1e30f;
  }
  __syncthreads();

  for (int w = 0; w < kBeamW; ++w) {
    float bv = -1e30f;
    int32_t btok = 0x7fffffff;
    int32_t bidx = 0x7fffffff;
    for (int idx = tid; idx < W_IN * kNumCand; idx += 256) {
      const float sv = s_scores[idx];
      const int32_t tok = cand_i[idx & (kNumCand - 1)];
      if (sv > -1e29f && tok >= 0 && beam_cand_better(sv, tok, idx, bv, btok, bidx)) {
        bv = sv; btok = tok; bidx = idx;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t otok = __shfl_xor(btok, off, 32);
      const int32_t oidx = __shfl_xor(bidx, off, 32);
      if (beam_cand_better(ov, otok, oidx, bv, btok, bidx)) {
        bv = ov; btok = otok; bidx = oidx;
      }
    }
    if (lane == 0) {
      s_red[wid] = bv;
      s_red_i[wid] = btok;
      s_red_idx[wid] = bidx;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = -1e30f;
      int32_t gtok = 0x7fffffff;
      int32_t gidx = 0x7fffffff;
      for (int ww = 0; ww < 8; ++ww) {
        if (beam_cand_better(s_red[ww], s_red_i[ww], s_red_idx[ww], gv, gtok, gidx)) {
          gv = s_red[ww]; gtok = s_red_i[ww]; gidx = s_red_idx[ww];
        }
      }
      const int win_b = (gidx < W_IN * kNumCand) ? (gidx >> 9) : 0;
      const int out_slot = 1 + (step - 1) * kBeamW + w;
      const int32_t par = act_node_in[win_b];
      pool[out_slot] = BeamNode{gtok, par, step, gv};
      act_node_out[w] = out_slot;
      act_tok_out[w] = gtok;
      act_lp_out[w] = gv;
      s_win_b[w] = win_b;
      if (gidx < W_IN * kNumCand) s_scores[gidx] = -1e30f;
    }
    __syncthreads();
  }

  for (int i = tid; i < rank; i += 256) {
#pragma unroll
    for (int w = 0; w < kBeamW; ++w) {
      state_out[static_cast<size_t>(w) * rank + i] =
          tmp_state[static_cast<size_t>(s_win_b[w]) * rank + i];
    }
  }
}

}  // namespace

void FuseTaps(hipStream_t s, const float* fuse_weight, const float* const dflare_norms[4],
              const float* const taps[4], int n, int pos0, int frnn_cap, float* out_ctx[3],
              void* frnn_ring, float eps, bool global_only) {
  if (n <= 0) return;
  FusePtrs p{};
  p.fw = fuse_weight;
  for (int i = 0; i < 4; ++i) {
    p.nw[i] = dflare_norms[i];
    p.tap[i] = taps[i];
  }
  for (int i = 0; i < 3; ++i) p.out_ctx[i] = out_ctx[i];
  p.frnn_ring = static_cast<__half*>(frnn_ring);
  p.n = n;
  p.pos0 = pos0;
  p.frnn_cap = frnn_cap;
  p.eps = eps;
  p.row_off = global_only ? 1 : 0;
  k_fuse_taps<<<dim3(n, global_only ? 1 : 4), 256, 0, s>>>(p);
  Check(hipGetLastError(), "fuse_taps");
}

void GemmQ8(hipStream_t s, int m, int k, const void* w_q8, const float* x, float* y, int n) {
  if (n <= 0) return;
  if (k == 2304) LaunchGemmQ8<2304, 1152>(s, m, w_q8, x, y, n);
  else if (k == 3072) LaunchGemmQ8<3072, 1536>(s, m, w_q8, x, y, n);
  else if (k == 9216) LaunchGemmQ8<9216, 1536>(s, m, w_q8, x, y, n);
  else throw std::invalid_argument("dspark GemmQ8 unsupported K");
  Check(hipGetLastError(), "gemm_q8");
}

void GemmQkvQ8(hipStream_t s, const void* wq, const void* wk, const void* wv,
               const float* x, float* yq, float* yk, float* yv, int B) {
  if (B != 8) throw std::invalid_argument("dspark GemmQkvQ8 expects B=8");
  constexpr int BW = 4;
  constexpr int RPB = BW * (WS / 16);
  const dim3 grid((5120 + RPB - 1) / RPB);
  k_ds_qkv_q8<BW><<<grid, BW * WS, 0, s>>>(static_cast<const uint8_t*>(wq),
                                           static_cast<const uint8_t*>(wk),
                                           static_cast<const uint8_t*>(wv), x, yq, yk, yv);
  Check(hipGetLastError(), "gemm_qkv_q8");
}

void GateUpSwiGluQ8(hipStream_t s, const void* w_gate, const void* w_up,
                    const float* x, float* out_mg, int FF, int B) {
  if (B != 8) throw std::invalid_argument("dspark GateUpSwiGluQ8 expects B=8");
  constexpr int BW = 4;
  constexpr int RPB = BW * (WS / 16);
  const dim3 grid((FF + RPB - 1) / RPB);
  k_ds_gate_up_swiglu_q8<BW><<<grid, BW * WS, 0, s>>>(static_cast<const uint8_t*>(w_gate),
                                                      static_cast<const uint8_t*>(w_up), x, out_mg, FF);
  Check(hipGetLastError(), "gate_up_swiglu_q8");
}

void WriteCtxKv(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w,
                int pos0, int n, int kv_cap, void* k_dst_f16, void* v_dst_f16, float eps,
                float rope_theta) {
  if (n <= 0) return;
  k_write_ctx_kv<<<dim3(kKV, n), 128, 0, s>>>(
      k_in, v_in, k_norm_w, pos0, kv_cap, static_cast<__half*>(k_dst_f16),
      static_cast<__half*>(v_dst_f16), eps, rope_theta);
  Check(hipGetLastError(), "write_ctx_kv");
}

void DraftInitState(hipStream_t s, const float* mask_embd, const DraftRuntimeParams* params,
                    float* cur, float* ctx_frnn, float* markov_state, int B, int rank) {
  k_draft_init_state<<<B, 256, 0, s>>>(mask_embd, params, cur, ctx_frnn, markov_state, B, rank);
  Check(hipGetLastError(), "draft_init_state");
}

void DraftRmsNorm(hipStream_t s, const float* x, const float* w, float* y, int rows, float eps) {
  if (rows <= 0) return;
  k_draft_rms_norm<<<rows, 256, 0, s>>>(x, w, y, eps);
  Check(hipGetLastError(), "draft_rms_norm");
}

void DraftQkNormRope(hipStream_t s, float* q, float* k, const float* q_norm_w,
                     const float* k_norm_w, const DraftRuntimeParams* params, int B, float eps,
                     float rope_theta) {
  k_draft_qk_norm_rope<<<dim3(kH + kKV, B), 128, 0, s>>>(q, k, q_norm_w, k_norm_w, params, eps,
                                                         rope_theta);
  Check(hipGetLastError(), "draft_qk_norm_rope");
}

void DraftBlockAttn(hipStream_t s, const float* q, const DraftRuntimeParams* params, int layer_idx,
                    const float* drf_k, const float* drf_v, int swa_win, int B, float* out) {
  k_draft_block_attn<<<dim3(kH, B), 256, 0, s>>>(q, params, layer_idx, drf_k, drf_v, swa_win, B, out);
  Check(hipGetLastError(), "draft_block_attn");
}

void DraftSwiGLU(hipStream_t s, float* mg, const float* mu, int n) {
  if (n <= 0) return;
  k_draft_swiglu<<<(n + 255) / 256, 256, 0, s>>>(mg, mu, n);
  Check(hipGetLastError(), "draft_swiglu");
}

void DraftAdd(hipStream_t s, float* y, const float* dx, int n) {
  if (n <= 0) return;
  k_draft_add<<<(n + 255) / 256, 256, 0, s>>>(y, dx, n);
  Check(hipGetLastError(), "draft_add");
}

void ConvertLmHeadQ8ToQ4(hipStream_t s, const void* lm_head_q8, void* lm_head_q4, int vocab) {
  const int total = vocab * (kD / 32);
  k_convert_q8_to_q4<<<(total + 255) / 256, 256, 0, s>>>(
      static_cast<const uint8_t*>(lm_head_q8), static_cast<uint8_t*>(lm_head_q4), vocab);
  Check(hipGetLastError(), "convert_q8_to_q4");
}

void ScreenLmHeadQ8(hipStream_t s, const void* lm_head_q8, const float* cur_steps, int n_draft,
                    int vocab_unpadded, float* cand_v, int32_t* cand_i) {
  const uint8_t* W = static_cast<const uint8_t*>(lm_head_q8);
  switch (n_draft) {
    case 1: k_screen_lm_head_q8_t<1><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 2: k_screen_lm_head_q8_t<2><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 3: k_screen_lm_head_q8_t<3><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 4: k_screen_lm_head_q8_t<4><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 5: k_screen_lm_head_q8_t<5><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 6: k_screen_lm_head_q8_t<6><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    default: k_screen_lm_head_q8_t<7><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
  }
  Check(hipGetLastError(), "screen_lm_head_q8");
}

void ScreenLmHeadQ4(hipStream_t s, const void* lm_head_q4, const float* cur_steps, int n_draft,
                    int vocab_unpadded, float* cand_v, int32_t* cand_i) {
  const uint8_t* W = static_cast<const uint8_t*>(lm_head_q4);
  switch (n_draft) {
    case 1: k_screen_lm_head_q4_t<1><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 2: k_screen_lm_head_q4_t<2><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 3: k_screen_lm_head_q4_t<3><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 4: k_screen_lm_head_q4_t<4><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 5: k_screen_lm_head_q4_t<5><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    case 6: k_screen_lm_head_q4_t<6><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
    default: k_screen_lm_head_q4_t<7><<<256, 256, 0, s>>>(W, cur_steps, vocab_unpadded, cand_v, cand_i); break;
  }
  Check(hipGetLastError(), "screen_lm_head_q4");
}

void MarkovStepAndPick(hipStream_t s, const int32_t* prev_tok_dev, float* state_in,
                       float* state_out, float* latent_ws, float* corr_ws,
                       const float* cur_step, const float* ctx_frnn,
                       const void* markov_w1_bf16, const void* joint_proj_w_bf16,
                       const float* joint_proj_b, const void* hidden_out_w_bf16,
                       const float* hidden_out_b, const void* lm_head_q8,
                       const float* cand_v, const int32_t* cand_i,
                       float* cand_tmp_v, int32_t* cand_tmp_i,
                       int32_t* out_tok_dev, int D, int rank, bool rescore_full) {
  (void)D;
  k_markov_proj_bf16<<<(rank + 7) / 8, 256, 0, s>>>(
      prev_tok_dev, state_in, state_out, latent_ws, cur_step, ctx_frnn,
      static_cast<const uint16_t*>(markov_w1_bf16),
      static_cast<const uint16_t*>(joint_proj_w_bf16), joint_proj_b, rank);
  k_markov_corr_bf16<<<(kD + 7) / 8, 256, 0, s>>>(
      latent_ws, static_cast<const uint16_t*>(hidden_out_w_bf16), hidden_out_b, corr_ws, rank);
  if (rescore_full) {
    k_cand_eval_q8<true><<<32, 256, 0, s>>>(
        static_cast<const uint8_t*>(lm_head_q8), corr_ws, cur_step, cand_v, cand_i, cand_tmp_v,
        cand_tmp_i);
  } else {
    k_cand_eval_q8<false><<<32, 256, 0, s>>>(
        static_cast<const uint8_t*>(lm_head_q8), corr_ws, cur_step, cand_v, cand_i, cand_tmp_v,
        cand_tmp_i);
  }
  k_cand_reduce<<<1, 32, 0, s>>>(cand_tmp_v, cand_tmp_i, out_tok_dev);
  Check(hipGetLastError(), "markov_step");
}


void BeamInit(hipStream_t s, const int32_t* anchor_tok_dev, BeamNode* pool, int32_t* act_node,
              int32_t* act_tok, float* act_lp) {
  k_beam_init<<<1, 32, 0, s>>>(anchor_tok_dev, pool, act_node, act_tok, act_lp);
  Check(hipGetLastError(), "beam_init");
}

void BeamMarkovStep(hipStream_t s, int step, int w_in, const int32_t* act_node_in,
                    const int32_t* act_tok_in, const float* act_lp_in, const float* state_in,
                    float* tmp_state, float* beam_lat, float* beam_corr, float* beam_logits,
                    float* state_out, BeamNode* pool, int32_t* act_node_out,
                    int32_t* act_tok_out, float* act_lp_out, const float* cur_step,
                    const float* ctx_frnn, const void* markov_w1_bf16,
                    const void* joint_proj_w_bf16, const float* joint_proj_b,
                    const void* hidden_out_w_bf16, const float* hidden_out_b,
                    const void* lm_head_q8, const float* cand_v, const int32_t* cand_i,
                    int vocab_unpadded, int rank, float softcap, bool rescore_full) {
  if (w_in != 1 && w_in != 4) throw std::invalid_argument("BeamMarkovStep expects w_in 1 or 4");
  k_beam_markov_proj_bf16<<<dim3((rank + 7) / 8, w_in), 256, 0, s>>>(
      act_tok_in, state_in, tmp_state, beam_lat, cur_step, ctx_frnn,
      static_cast<const uint16_t*>(markov_w1_bf16),
      static_cast<const uint16_t*>(joint_proj_w_bf16), joint_proj_b, rank);
  k_beam_markov_corr_bf16<<<dim3((kD + 7) / 8, w_in), 256, 0, s>>>(
      beam_lat, static_cast<const uint16_t*>(hidden_out_w_bf16), hidden_out_b, beam_corr, rank);
  const auto* W = static_cast<const uint8_t*>(lm_head_q8);
  if (w_in == 1) {
    if (rescore_full)
      k_beam_cand_eval_q8<true, 1><<<64, 256, 0, s>>>(W, beam_corr, cur_step, cand_v, cand_i, vocab_unpadded, softcap, beam_logits);
    else
      k_beam_cand_eval_q8<false, 1><<<64, 256, 0, s>>>(W, beam_corr, cur_step, cand_v, cand_i, vocab_unpadded, softcap, beam_logits);
    k_beam_select_step<1><<<1, 256, 0, s>>>(step, act_node_in, act_lp_in, beam_logits, cand_i, tmp_state, state_out, pool, act_node_out, act_tok_out, act_lp_out, rank);
  } else {
    if (rescore_full)
      k_beam_cand_eval_q8<true, 4><<<64, 256, 0, s>>>(W, beam_corr, cur_step, cand_v, cand_i, vocab_unpadded, softcap, beam_logits);
    else
      k_beam_cand_eval_q8<false, 4><<<64, 256, 0, s>>>(W, beam_corr, cur_step, cand_v, cand_i, vocab_unpadded, softcap, beam_logits);
    k_beam_select_step<4><<<1, 256, 0, s>>>(step, act_node_in, act_lp_in, beam_logits, cand_i, tmp_state, state_out, pool, act_node_out, act_tok_out, act_lp_out, rank);
  }
  Check(hipGetLastError(), "beam_markov_step");
}

}  // namespace gufo::models::inkling2::dspark
