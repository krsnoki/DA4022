"""DELTA4 sparse format and SpMV kernel (b_val = 16 bit bf16, b_delta = 4 bit), reimplemented
from "DELTA4: Sparse matrix-vector multiplication for low sparsity" for Blackwell (sm_120).

Format, per row of M (R x C), row-major:
  values  : nonzeros of the row, plus explicit 0s wherever the gap between two consecutive
            column indices would exceed 16 (padding), bf16
  deltas  : col[i] - col[i-1] (col[-1] = -1), always in [1, 16], stored as delta-1 in 4 bits,
            8 deltas packed per 32-bit word (element k of a word in bits 4k..4k+3)
  rowptr  : R+1 int32 offsets into values/deltas
Rows are not padded: like the paper's reverse offset memory alignment, each warp starts at
the row offset rounded down to a multiple of 8 elements and masks what belongs to other rows.

Kernel: one warp per row (SplitK GEMV), several variants (see VARIANTS). Per step a warp loads 256 elements: each lane one
16-byte vector of 8 values and one 32-bit word of 8 deltas. Column indices are rebuilt with
a warp-shuffle exclusive prefix sum (Algorithm 1), then each lane multiplies with x[col].
"""
import os

import torch

VEC = 8            # elements per lane per step (8 x bf16 = 16 bytes, 8 x 4 bit = 4 bytes)
STEP = 32 * VEC    # elements per warp per step
TAIL = 8 * STEP    # zero tail so unrolled warp steps never read past the arrays (>= 32-aligned TMA reads)
MAXD = 16          # 2 ** b_delta

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>

// Weights are streamed once: optionally load them without allocating in L1, so x stays cached.
template <bool STREAM>
__device__ __forceinline__ uint4 ld_vals(const uint4* p) {
    if constexpr (STREAM) {
        uint4 r;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
        return r;
    } else {
        return __ldg(p);
    }
}
template <bool STREAM>
__device__ __forceinline__ uint32_t ld_delta(const uint32_t* p) {
    if constexpr (STREAM) {
        uint32_t r;
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
        return r;
    } else {
        return __ldg(p);
    }
}

// One warp per row. Each step a warp covers 256 elements: lane l holds elements 8l..8l+7
// (one 16-byte vector of values, one 32-bit word of deltas). UNROLL steps are loaded
// before any of them is processed, to keep more memory requests in flight.
template <int WARPS, int UNROLL, bool STREAM>
__global__ void __launch_bounds__(WARPS * 32)
delta4_spmv_kernel(const uint4* __restrict__ vals,      // 8 bf16 per uint4
                   const uint32_t* __restrict__ deltas, // 8 nibbles per word
                   const int* __restrict__ rowptr,
                   const __nv_bfloat16* __restrict__ x,
                   __nv_bfloat16* __restrict__ y,
                   int R) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= R) return;
    const int start = rowptr[row];
    const int end = rowptr[row + 1];
    float acc = 0.f;
    int colbase = -1;  // column of the element before the current step

    for (int base = start & ~7; base < end; base += 256 * UNROLL) {
        uint4 v[UNROLL];
        uint32_t d[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int w = (base + u * 256 + lane * 8) >> 3;
            v[u] = ld_vals<STREAM>(vals + w);
            d[u] = ld_delta<STREAM>(deltas + w);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int e0 = base + u * 256 + lane * 8;
            // deltas of this lane's 8 elements; elements of other rows count as 0
            int dl[8];
            int local = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = e0 + k;
                dl[k] = (e >= start && e < end) ? (int)((d[u] >> (4 * k)) & 15u) + 1 : 0;
                local += dl[k];
            }
            // exclusive prefix sum of "local" across the warp (paper Algorithm 1)
            int incl = local;
            #pragma unroll
            for (int i = 1; i < 32; i <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, incl, i);
                if (lane >= i) incl += t;
            }
            int col = colbase + incl - local;
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v[u]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                col += dl[k];
                if (dl[k]) {
                    const float wv = (k & 1) ? __high2float(v2[k >> 1]) : __low2float(v2[k >> 1]);
                    acc += wv * __bfloat162float(__ldg(x + col));
                }
            }
            colbase += __shfl_sync(0xffffffffu, incl, 31);  // total delta of the step
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = __float2bfloat16(acc);
}

template <int WARPS, int UNROLL, bool STREAM>
static void launch(torch::Tensor& vals, torch::Tensor& deltas, torch::Tensor& rowptr,
                   torch::Tensor& x, torch::Tensor& y, int R) {
    const dim3 grid((R + WARPS - 1) / WARPS), block(WARPS * 32);
    delta4_spmv_kernel<WARPS, UNROLL, STREAM><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(vals.data_ptr()),
        reinterpret_cast<const uint32_t*>(deltas.data_ptr()),
        rowptr.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), R);
}

// ---------------------------------------------------------------------------------------------
// v2: TMA-pipelined persistent kernel (Hopper/Blackwell async copy engine, sm_90+ incl. sm_120)
//   * persistent blocks; x is copied once per block into shared memory with a bulk async copy
//   * each warp owns a contiguous range of whole rows (balanced by element count) and streams
//     its contiguous slice of values/deltas through a STAGES-deep shared-memory ring with
//     cp.async.bulk + mbarrier (one lane issues, no registers held by in-flight data)
//   * L2 policy: weights evict_first (read once), x evict_last
//   * rows may start/end anywhere inside a 256-element step: each step is consumed row by row
//     with the same masked warp prefix sum as the paper
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done;
    do {
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(b)), "r"(parity) : "memory");
    } while (!done);
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ int lower_bound(const int* a, int n, long long v) {
    int lo = 0, hi = n;
    while (lo < hi) { const int m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; }
    return lo;
}

template <int WARPS, int STAGES, int CH>
struct TmaCfg {
    static constexpr int CHE = CH * 256;                 // elements per chunk
    static constexpr int STAGE_BYTES = CHE * 2 + CHE / 2; // bf16 values + 4-bit deltas
    static constexpr int NBARS = WARPS * STAGES + 1;
    static constexpr int XOFF = ((NBARS * 8 + 127) / 128) * 128;
    static int smem(int C) { return XOFF + ((C * 2 + 127) / 128) * 128 + WARPS * STAGES * STAGE_BYTES; }
};

// MODE: 0 = DELTA4; 1 = dense GEMV on the same pipeline (vals = dense rows, no deltas);
//       2 = ablation: DELTA4 bytes read but no index decode; 3 = ablation: decode but no x gather
template <int WARPS, int STAGES, int CH, int MODE>
__global__ void __launch_bounds__(WARPS * 32)
delta4_tma_kernel(const __nv_bfloat16* __restrict__ vals, const uint8_t* __restrict__ deltas,
                  const int* __restrict__ rowptr, const __nv_bfloat16* __restrict__ x,
                  __nv_bfloat16* __restrict__ y, int R, int C) {
    using Cfg = TmaCfg<WARPS, STAGES, CH>;
    constexpr int CHE = Cfg::CHE, SB = Cfg::STAGE_BYTES;
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + Cfg::XOFF);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* ring = smem + Cfg::XOFF + ((C * 2 + 127) / 128) * 128 + warp * STAGES * SB;
    uint64_t* wbar = bars + warp * STAGES;
    uint64_t* xbar = bars + WARPS * STAGES;
    const bool x_tma = ((C * 2) & 15) == 0;

    if (threadIdx.x == 0) {
        for (int i = 0; i < Cfg::NBARS; ++i) mbar_init(bars + i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (x_tma) {
        if (threadIdx.x == 0) {
            const uint64_t pl = pol_evict_last();
            const uint32_t xb = C * 2;
            mbar_expect_tx(xbar, xb);
            for (uint32_t o = 0; o < xb; o += 16384)
                tma_load(reinterpret_cast<uint8_t*>(xs) + o, reinterpret_cast<const uint8_t*>(x) + o,
                         min(16384u, xb - o), xbar, pl);
        }
    } else {
        for (int i = threadIdx.x; i < C; i += WARPS * 32) xs[i] = x[i];
        __syncthreads();
    }

    // this warp's rows [rlo, rhi), balanced by element count
    const long long E = rowptr[R];
    const int TW = gridDim.x * WARPS, gw = blockIdx.x * WARPS + warp;
    const int rlo = lower_bound(rowptr, R + 1, E * gw / TW);
    const int rhi = (gw == TW - 1) ? R : lower_bound(rowptr, R + 1, E * (gw + 1) / TW);
    if (x_tma) mbar_wait(xbar, 0);
    if (rlo >= rhi) return;

    const int Elo = rowptr[rlo], Ehi = rowptr[rhi];
    const int S0 = Elo & ~31, Send = (Ehi + 31) & ~31;  // 32-element alignment = 16 B of deltas
    const int nc = (Send - S0 + CHE - 1) / CHE;
    const uint64_t pf = pol_evict_first();

    auto issue = [&](int c) {
        const int cs = S0 + c * CHE, n = min(CHE, Send - cs);
        uint8_t* st = ring + (c % STAGES) * SB;
        uint64_t* b = wbar + (c % STAGES);
        mbar_expect_tx(b, MODE == 1 ? n * 2 : n * 2 + n / 2);
        tma_load(st, vals + cs, n * 2, b, pf);
        if (MODE != 1) tma_load(st + CHE * 2, deltas + cs / 2, n / 2, b, pf);
    };
    if (lane == 0)
        for (int i = 0; i < STAGES && i < nc; ++i) issue(i);

    int r = rlo, rs = Elo, re = rowptr[rlo + 1];
    float acc = 0.f;
    int colbase = -1;
    unsigned keep = 0;  // keeps ablated work alive
    for (int c = 0; c < nc; ++c) {
        mbar_wait(wbar + (c % STAGES), (c / STAGES) & 1);
        const int cs = S0 + c * CHE, ce = min(cs + CHE, Send);
        const uint8_t* st = ring + (c % STAGES) * SB;
        #pragma unroll
        for (int t = 0; t < CH; ++t) {
            const int sb = cs + t * 256;
            if (sb >= ce) break;
            const uint4 v = *reinterpret_cast<const uint4*>(st + (t * 256 + lane * 8) * 2);
            const uint32_t d = MODE == 1 ? 0u : *reinterpret_cast<const uint32_t*>(st + CHE * 2 + (t * 256 + lane * 8) / 2);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const int e0 = sb + lane * 8;
            // consume this step row by row (usually exactly one row)
            while (r < rhi && rs < sb + 256) {
                if constexpr (MODE == 1 || MODE == 2) {
                    // dense rows (MODE 1) or no decode (MODE 2): column = position in the row
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int e = e0 + k;
                        if (e >= rs && e < re) {
                            const int col = MODE == 1 ? e - rs : min(e - rs, C - 1);
                            const float wv = (k & 1) ? __high2float(v2[k >> 1]) : __low2float(v2[k >> 1]);
                            acc += wv * __bfloat162float(xs[col]);
                        }
                    }
                    if (MODE == 2) keep ^= d;
                } else {
                int dl[8];
                int local = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int e = e0 + k;
                    dl[k] = (e >= rs && e < re) ? (int)((d >> (4 * k)) & 15u) + 1 : 0;
                    local += dl[k];
                }
                int incl = local;
                #pragma unroll
                for (int i = 1; i < 32; i <<= 1) {
                    const int s = __shfl_up_sync(0xffffffffu, incl, i);
                    if (lane >= i) incl += s;
                }
                int col = colbase + incl - local;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    col += dl[k];
                    if (dl[k]) {
                        const float wv = (k & 1) ? __high2float(v2[k >> 1]) : __low2float(v2[k >> 1]);
                        if (MODE == 3) { acc += wv * __bfloat162float(xs[lane * 8 + k]); keep += col; }
                        else acc += wv * __bfloat162float(xs[col]);
                    }
                }
                colbase += __shfl_sync(0xffffffffu, incl, 31);
                }
                if (re <= sb + 256) {  // row r ends in this step
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                    if (lane == 0) y[r] = __float2bfloat16(acc);
                    if (MODE >= 2 && keep == 0x9e3779b9u) y[r] = __float2bfloat16(1.f);
                    acc = 0.f;
                    colbase = -1;
                    ++r;
                    rs = re;
                    if (r < rhi) re = rowptr[r + 1];
                } else {
                    break;
                }
            }
        }
        __syncwarp();
        if (lane == 0 && c + STAGES < nc) issue(c + STAGES);
    }
    for (; r < rhi; ++r)  // trailing empty rows
        if (lane == 0) y[r] = __float2bfloat16(0.f);
}


// Bandwidth ceiling: stream-read n uint4 (16 B) with L1 bypass, grid-stride, 4 loads in flight.
__global__ void __launch_bounds__(256) stream_read_kernel(const uint4* __restrict__ p, long long n, unsigned* out) {
    unsigned acc = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = ld_vals<true>(p + i), b = ld_vals<true>(p + i + stride);
        const uint4 c = ld_vals<true>(p + i + 2 * stride), d = ld_vals<true>(p + i + 3 * stride);
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n; i += stride) { const uint4 a = ld_vals<true>(p + i); acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x12345678u) *out = acc;  // keeps the loads alive
}

void stream_read(torch::Tensor buf, torch::Tensor out) {
    static int nsm = 0;
    if (!nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
    const long long n = buf.numel() * buf.element_size() / 16;
    stream_read_kernel<<<nsm * 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(buf.data_ptr()), n, reinterpret_cast<unsigned*>(out.data_ptr()));
}

#include <unordered_map>
template <int WARPS, int STAGES, int CH, int MODE = 0>
static void launch_tma(torch::Tensor& vals, torch::Tensor& deltas, torch::Tensor& rowptr,
                       torch::Tensor& x, torch::Tensor& y, int R, int C) {
    using Cfg = TmaCfg<WARPS, STAGES, CH>;
    auto kern = delta4_tma_kernel<WARPS, STAGES, CH, MODE>;
    static int nsm = 0, maxsmem = 0;
    static std::unordered_map<int, int> occ;
    if (!nsm) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&maxsmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, maxsmem);
    }
    const int sm = Cfg::smem(C);
    TORCH_CHECK(sm <= maxsmem, "DELTA4 TMA kernel: x does not fit in shared memory");
    auto it = occ.find(sm);
    if (it == occ.end()) {
        int b = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, WARPS * 32, sm);
        it = occ.emplace(sm, b > 0 ? b : 1).first;
    }
    const int blocks = std::max(1, std::min(nsm * it->second, (R + WARPS - 1) / WARPS));
    kern<<<blocks, WARPS * 32, sm, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(vals.data_ptr()),
        reinterpret_cast<const uint8_t*>(deltas.data_ptr()),
        rowptr.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), R, C);
}

// variant 0 = paper-faithful (8 warps, no unrolling, normal loads); 1-6 = direct-load tuned;
// 10-16 = TMA-pipelined persistent kernel; 20-26 / 30-36 / 40-46 = same configs in
// MODE 1 (dense GEMV), 2 (no decode), 3 (no gather) for the decoupling ablations
torch::Tensor delta4_spmv(torch::Tensor vals, torch::Tensor deltas, torch::Tensor rowptr,
                          torch::Tensor x, int64_t R, int64_t variant) {
    TORCH_CHECK(vals.is_cuda() && vals.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(deltas.scalar_type() == torch::kInt32 && rowptr.scalar_type() == torch::kInt32);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
    auto y = torch::empty({R}, x.options());
    const int r = (int)R, C = (int)x.numel();
    if (variant >= 20 && variant < 30) TORCH_CHECK(vals.numel() >= R * C, "dense mode needs dense vals");
    switch (variant) {
        case 0: launch<8, 1, false>(vals, deltas, rowptr, x, y, r); break;
        case 1: launch<8, 1, true>(vals, deltas, rowptr, x, y, r); break;
        case 2: launch<8, 2, true>(vals, deltas, rowptr, x, y, r); break;
        case 3: launch<8, 4, true>(vals, deltas, rowptr, x, y, r); break;
        case 4: launch<4, 2, true>(vals, deltas, rowptr, x, y, r); break;
        case 5: launch<16, 2, true>(vals, deltas, rowptr, x, y, r); break;
        case 6: launch<4, 4, true>(vals, deltas, rowptr, x, y, r); break;
        case 10: launch_tma<8, 4, 2, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 11: launch_tma<16, 4, 1, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 12: launch_tma<8, 8, 1, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 13: launch_tma<4, 4, 2, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 14: launch_tma<16, 2, 2, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 15: launch_tma<32, 2, 1, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 16: launch_tma<4, 8, 2, 0>(vals, deltas, rowptr, x, y, r, C); break;
        case 20: launch_tma<8, 4, 2, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 21: launch_tma<16, 4, 1, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 22: launch_tma<8, 8, 1, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 23: launch_tma<4, 4, 2, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 24: launch_tma<16, 2, 2, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 25: launch_tma<32, 2, 1, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 26: launch_tma<4, 8, 2, 1>(vals, deltas, rowptr, x, y, r, C); break;
        case 30: launch_tma<8, 4, 2, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 31: launch_tma<16, 4, 1, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 32: launch_tma<8, 8, 1, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 33: launch_tma<4, 4, 2, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 34: launch_tma<16, 2, 2, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 35: launch_tma<32, 2, 1, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 36: launch_tma<4, 8, 2, 2>(vals, deltas, rowptr, x, y, r, C); break;
        case 40: launch_tma<8, 4, 2, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 41: launch_tma<16, 4, 1, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 42: launch_tma<8, 8, 1, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 43: launch_tma<4, 4, 2, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 44: launch_tma<16, 2, 2, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 45: launch_tma<32, 2, 1, 3>(vals, deltas, rowptr, x, y, r, C); break;
        case 46: launch_tma<4, 8, 2, 3>(vals, deltas, rowptr, x, y, r, C); break;
        default: TORCH_CHECK(false, "unknown variant");
    }
    return y;
}
"""

VARIANTS = {0: "paper (8w,u1)", 1: "8w,u1,stream", 2: "8w,u2,stream", 3: "8w,u4,stream",
            4: "4w,u2,stream", 5: "16w,u2,stream", 6: "4w,u4,stream",
            10: "tma 8w,4st,2ch", 11: "tma 16w,4st,1ch", 12: "tma 8w,8st,1ch", 13: "tma 4w,4st,2ch",
            14: "tma 16w,2st,2ch", 15: "tma 32w,2st,1ch", 16: "tma 4w,8st,2ch"}
DEFAULT_VARIANT = None  # None = pick by size (from bench_spmv results on the RTX PRO 6000 1g.24gb slice)


def pick_variant(R, C):
    """Best variant measured on Blackwell: the paper kernel for small matrices, the same kernel
    with L1-bypassing weight loads for large ones. The TMA kernels never won (setup cost)."""
    return 1 if R * C >= 32 * 2 ** 20 else 0

CPP_SRC = ("torch::Tensor delta4_spmv(torch::Tensor vals, torch::Tensor deltas, torch::Tensor rowptr, torch::Tensor x, int64_t R, int64_t variant);\n"
           "void stream_read(torch::Tensor buf, torch::Tensor out);")

_ext = None


def ext():
    """Compile (once, cached in /scratch) and return the CUDA extension."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        build = "/data/tmp/torch_ext/delta4"
        os.makedirs(build, exist_ok=True)
        _ext = load_inline("delta4_ext", CPP_SRC, cuda_sources=CUDA_SRC, functions=["delta4_spmv", "stream_read"],
                           extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                           build_directory=build, verbose=False)
    return _ext


class Delta4Matrix:
    """A sparse R x C bf16 matrix in DELTA4 format, on the GPU."""

    def __init__(self, W):
        W = W.to("cuda", torch.bfloat16)
        R, C = W.shape
        self.shape = (R, C)
        rows, cols = (W != 0).nonzero(as_tuple=True)  # row-major order
        nnz = rows.numel()

        prev = torch.empty_like(cols)
        prev[0:1] = -1
        prev[1:] = cols[:-1]
        if nnz:
            newrow = torch.ones_like(rows, dtype=torch.bool)
            newrow[1:] = rows[1:] != rows[:-1]
            prev[newrow] = -1
        gap = cols - prev                       # >= 1
        pads = (gap - 1) // MAXD                # zeros inserted before this nonzero
        cnt = pads + 1
        ends = torch.cumsum(cnt, 0)
        n = int(ends[-1]) if nnz else 0

        L = (n + 31) // 32 * 32 + TAIL         # 32-element aligned (TMA) + zero tail
        vals = torch.zeros(L, dtype=torch.bfloat16, device="cuda")
        dl = torch.full((L,), MAXD, dtype=torch.int64, device="cuda")
        vals[ends - 1] = W[rows, cols]
        dl[ends - 1] = gap - MAXD * pads
        dl[n:] = 1

        per_row = torch.zeros(R, dtype=torch.int64, device="cuda").scatter_add_(0, rows, cnt)
        rowptr = torch.zeros(R + 1, dtype=torch.int64, device="cuda")
        rowptr[1:] = torch.cumsum(per_row, 0)

        nib = (dl - 1).view(-1, 8)
        word = (nib << (4 * torch.arange(8, device="cuda"))).sum(1)
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)

        self.vals, self.deltas, self.rowptr = vals, word, rowptr.to(torch.int32)
        self.nnz, self.padded = nnz, n
        self.pad_values = n - nnz

    def storage_bytes(self):
        """Bytes the format needs: values + 4-bit deltas + row pointers (zero tail excluded)."""
        return self.padded * 2 + self.padded / 2 + 4 * (self.shape[0] + 1)

    def effd(self):
        R, C = self.shape
        return self.storage_bytes() / (R * C * 2)

    def matvec(self, x, variant=None):
        v = variant if variant is not None else (DEFAULT_VARIANT if DEFAULT_VARIANT is not None
                                                  else pick_variant(*self.shape))
        return ext().delta4_spmv(self.vals, self.deltas, self.rowptr, x.contiguous(), self.shape[0], v)

    def __matmul__(self, x):
        return self.matvec(x)


class DenseTma:
    """Dense bf16 GEMV on the same TMA pipeline as DELTA4 (MODE 1), to hold engineering constant."""

    def __init__(self, W):
        self.W = W.contiguous()
        R, C = W.shape
        self.shape = (R, C)
        self.rowptr = (torch.arange(R + 1, device=W.device, dtype=torch.int64) * C).to(torch.int32)
        self.dummy = torch.zeros(1, dtype=torch.int32, device=W.device)

    def matvec(self, x, cfg=0):
        return ext().delta4_spmv(self.W.view(-1), self.dummy, self.rowptr, x.contiguous(), self.shape[0], 20 + cfg)


def expected_effd(d, bval=16, bdelta=4):
    """Paper eq. 11: expected effective density for i.i.d. nonzeros with density d."""
    z = (1 - d) ** (2 ** bdelta)
    return d * (1 + z / (1 - z)) * (bval + bdelta) / bval


class Delta4Linear(torch.nn.Module):
    """Drop-in for a bias-free nn.Linear whose weight is stored only in DELTA4."""

    def __init__(self, linear):
        super().__init__()
        assert linear.bias is None
        self.out_features, self.in_features = linear.weight.shape
        self.m = Delta4Matrix(linear.weight.data)

    def forward(self, x):
        shp = x.shape
        flat = x.reshape(-1, shp[-1])
        if flat.shape[0] == 1:  # decode: one token
            return (self.m @ flat[0]).view(*shp[:-1], self.out_features)
        y = torch.stack([self.m @ flat[i] for i in range(flat.shape[0])])
        return y.view(*shp[:-1], self.out_features)


class Delta4Fused:
    """Several linears that read the same input (q/k/v, gate/up) stored as ONE DELTA4 matrix
    (rows concatenated), so one larger kernel launch replaces several small ones. The first part
    (q_proj / gate_proj, which the model calls first) computes all outputs; the others reuse them."""

    def __init__(self, linears):
        self.sizes = [l.weight.shape[0] for l in linears]
        self.m = Delta4Matrix(torch.cat([l.weight.data for l in linears], 0))
        self._out = None

    def run(self, x):
        flat = x.reshape(-1, x.shape[-1])
        y = (self.m @ flat[0]).unsqueeze(0) if flat.shape[0] == 1 else \
            torch.stack([self.m @ flat[i] for i in range(flat.shape[0])])
        self._out = [t.reshape(*x.shape[:-1], n) for t, n in zip(y.split(self.sizes, -1), self.sizes)]
        return self._out


class Delta4FusedPart(torch.nn.Module):
    """One output slice of a Delta4Fused group."""

    def __init__(self, group, i):
        super().__init__()
        self.group, self.i = group, i

    def forward(self, x):
        return (self.group.run(x) if self.i == 0 else self.group._out)[self.i]
