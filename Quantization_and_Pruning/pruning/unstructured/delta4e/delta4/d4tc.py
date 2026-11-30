"""Tiled DELTA4 + tensor cores: batched sparse x dense matmul  Y[B, R] = X[B, C] @ W[R, C]^T.

Idea: weights travel DRAM -> shared memory in compressed (DELTA4) form, CUDA cores expand
each tile into a dense bf16 tile in shared memory, tensor cores (mma.sync m16n8k16) multiply it.
DRAM traffic shrinks by the format's effective density; the expansion runs on on-chip memory
and CUDA cores, which a dense tensor-core GEMM leaves mostly idle.

Tiled format (tiles of 64 rows x 64 columns, tile-major, row block outer, k chunk inner):
  inside a tile the nonzeros are linearised as pos = row * 64 + col and stored exactly like
  DELTA4: deltas pos[i] - pos[i-1] (pos[-1] = -1) in 4 bits, gaps > 16 padded with explicit 0s.
  per tile, one contiguous 16-byte aligned blob:
    [16 x int16 checkpoints][npad x bf16 values][npad x 4-bit deltas]
  checkpoint s = position just before element 256*s, so every 256-element step decodes
  independently (one warp, one 5-step prefix sum). npad = elements rounded up to 32; the tail
  has value 0 and delta 1, so it only writes zeros onto zeros (or lands past 4095 and is skipped).
  toff[t] = blob offset of tile t in 16-byte units (T + 1 entries).
"""
import os

import torch

BM = BK = 64

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>

#define FULL 0xffffffffu
constexpr int BM = 64, BK = 64, XS = 72;   // smem row stride in bf16 (144 B: ldmatrix conflict-free)

__device__ __forceinline__ uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s32(dst)), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(s32(p)));
}
__device__ __forceinline__ void ldsm4a(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm2(uint32_t& a, uint32_t& b, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(s32(p)));
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One CTA: 64 weight rows x BN tokens, k chunks [kc0, kc1). All warps decode (one 256-element
// step each, round robin), then each warp multiplies 16 rows x (all or half of) the tokens.
template <int NF, int S, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
d4tc_kernel(const uint8_t* __restrict__ blob, const int* __restrict__ toff,
            const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
            int R, int C, int B, int KC, int kps, int maxt, int atomic, int abl) {
    constexpr int NT = WARPS * 32;
    constexpr int BN = NF * 8;
    constexpr bool SPLITN = WARPS == 8 && NF >= 2;        // 8 warps: 4 row groups x 2 token halves
    constexpr int WN = SPLITN ? NF / 2 : NF;               // n fragments per warp
    extern __shared__ __align__(128) uint8_t sm[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(sm);
    const int SB = maxt + BN * XS * 2;
    uint8_t* st0 = sm + 2 * BM * XS * 2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN, rb = blockIdx.y;
    const int kc0 = blockIdx.z * kps, kc1 = min(KC, kc0 + kps), nk = kc1 - kc0;
    if (nk <= 0) return;
    const int tbase = rb * KC + kc0;
    const int mrow = (warp & 3) * 16;                        // this warp's 16 rows
    const int nf0 = SPLITN ? (warp >> 2) * WN : 0;            // and first n fragment
    const bool domma = WARPS == 4 || SPLITN || warp < 4;      // 8 warps, NF == 1: warps 4-7 only decode

    auto load = [&](int i) {
        uint8_t* st = st0 + (i % S) * SB;
        const int o = toff[tbase + i], n16 = toff[tbase + i + 1] - o;
        const uint8_t* g = blob + (size_t)o * 16;
        for (int j = tid; j < n16; j += NT) cp16(st + j * 16, g + j * 16, 16);
        __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + maxt);
        const int k0 = (kc0 + i) * BK;
        if (!(abl & 4)) for (int j = tid; j < BN * 8; j += NT) {
            const int n = j >> 3, c = j & 7, tok = n0 + n;
            const bool ok = tok < B;
            cp16(xs + n * XS + c * 8, x + (size_t)(ok ? tok : 0) * C + k0 + c * 8, ok ? 16 : 0);
        }
    };

    float acc[WN][4];
    #pragma unroll
    for (int j = 0; j < WN; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    // zero both dense tiles once; afterwards each tile buffer is re-zeroed right after use
    for (int j = tid; j < 2 * BM * 8; j += NT)
        *reinterpret_cast<uint4*>(As + (j >> 3) * XS + (j & 7) * 8) = make_uint4(0, 0, 0, 0);

    #pragma unroll
    for (int i = 0; i < S - 1; ++i) { if (i < nk) load(i); cp_commit(); }

    for (int i = 0; i < nk; ++i) {
        cp_wait<S - 2>();
        __syncthreads();
        if (i + S - 1 < nk) load(i + S - 1);
        cp_commit();
        const uint8_t* st = st0 + (i % S) * SB;
        __nv_bfloat16* A = As + (i & 1) * BM * XS;

        // ---- expand the DELTA4 tile into the dense 64 x 64 tile (CUDA cores, shared memory) ----
        {
            const int sz = (toff[tbase + i + 1] - toff[tbase + i]) * 16;
            const int npad = (sz - 32) * 2 / 5;
            const short* ck = reinterpret_cast<const short*>(st);
            const uint4* vs = reinterpret_cast<const uint4*>(st + 32);
            const uint32_t* ds = reinterpret_cast<const uint32_t*>(st + 32 + npad * 2);
            if (!(abl & 1)) for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) {
                const int e0 = s0 + lane * 8;
                const bool in = e0 < npad;
                uint4 v = make_uint4(0, 0, 0, 0);
                uint32_t d = 0;
                if (in) { v = vs[e0 >> 3]; d = ds[e0 >> 3]; }
                // sum of the 8 deltas = 8 + sum of the nibbles
                int nsum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) nsum += (d >> (4 * k)) & 15u;
                const int loc = in ? 8 + nsum : 0;
                int sc = loc;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
                int pos = ck[s0 >> 8] + sc - loc;
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
                if (in) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        pos += ((d >> (4 * k)) & 15u) + 1;
                        const uint16_t bits = (k & 1) ? (w[k >> 1] >> 16) : (w[k >> 1] & 0xffffu);
                        if (bits && pos < BM * BK)
                            reinterpret_cast<uint16_t*>(A)[(pos >> 6) * XS + (pos & 63)] = bits;
                    }
                }
            }
        }
        __syncthreads();

        // ---- tensor cores: 16 rows x WN*8 tokens per warp, 4 k16 steps ----
        const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + maxt);
        if (domma && !(abl & 2)) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                ldsm4(a0, a1, a2, a3, A + (mrow + (lane & 15)) * XS + ks * 16 + (lane >> 4) * 8);
                if constexpr (WN == 1) {
                    uint32_t b0, b1;
                    ldsm2(b0, b1, xs + (nf0 * 8 + (lane & 7)) * XS + ks * 16 + ((lane >> 3) & 1) * 8);
                    mma(acc[0], a0, a1, a2, a3, b0, b1);
                } else {
                    #pragma unroll
                    for (int j = 0; j < WN; j += 2) {
                        uint32_t b0, b1, b2, b3;
                        ldsm4(b0, b1, b2, b3, xs + ((nf0 + j + (lane >> 4)) * 8 + (lane & 7)) * XS + ks * 16 + ((lane >> 3) & 1) * 8);
                        mma(acc[j], a0, a1, a2, a3, b0, b1);
                        mma(acc[j + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        }
        // re-zero the other dense tile (used by the previous step, which every warp has finished)
        {
            __nv_bfloat16* Z = As + ((i + 1) & 1) * BM * XS;
            for (int j = tid; j < BM * 8; j += NT)
                *reinterpret_cast<uint4*>(Z + (j >> 3) * XS + (j & 7) * 8) = make_uint4(0, 0, 0, 0);
        }
    }

    // ---- epilogue: C fragment (row = weight row, col = token) -> y[token, row] fp32 ----
    const int g = lane >> 2, tq = lane & 3;
    const int r0 = rb * BM + mrow + g;
    if (!domma) return;
    #pragma unroll
    for (int j = 0; j < WN; ++j) {
        const int n = n0 + (nf0 + j) * 8 + tq * 2;
        const float v[4] = {acc[j][0], acc[j][1], acc[j][2], acc[j][3]};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
            if (tok < B && row < R) {
                float* p = y + (size_t)tok * R + row;
                if (atomic) atomicAdd(p, v[q]); else *p = v[q];
            }
        }
    }
}

// =============================================================================================
// Warp-specialized version: 128 weight rows per CTA, 12 warps.
//   warps 0-3  (producers, CUDA cores): cp.async compressed tiles + X into an S-stage ring,
//              expand the two 64x64 DELTA4 tiles of k chunk i into dense tile A[i & 1]
//   warps 4-11 (consumers, tensor cores): mma.sync on A[i & 1] while producers expand i + 1
// Hand-off with named barriers (bar.arrive by the signalling side, bar.sync by the waiting side):
//   FULL[b]  : producers -> consumers, A[b] (and its X stage) ready
//   AEMPTY[b]: consumers -> producers, A[b] free again
//   SEMPTY[s]: consumers -> producers, stage s (compressed tiles + X) free again
//   PROD     : producers only
// =============================================================================================
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// dense 64x64 tile address of linear position pos: padded rows (XS) or 128-byte swizzled rows
template <bool SW> __device__ __forceinline__ int apos(int pos) {
    if constexpr (SW) { const int r = pos >> 6, c = pos & 63; return r * 64 + ((((c >> 3) ^ r) & 7) << 3) + (c & 7); }
    else return (pos >> 6) * XS + (pos & 63);
}
template <bool SW = false>
__device__ __forceinline__ void expand_step(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* vs = reinterpret_cast<const uint4*>(st + 32);
    const uint32_t* ds = reinterpret_cast<const uint32_t*>(st + 32 + npad * 2);
    const int e0 = s0 + lane * 8;
    const bool in = e0 < npad;
    uint4 v = make_uint4(0, 0, 0, 0);
    uint32_t d = 0;
    if (in) { v = vs[e0 >> 3]; d = ds[e0 >> 3]; }
    int nsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) nsum += (d >> (4 * k)) & 15u;
    const int loc = in ? 8 + nsum : 0;
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    if (in) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pos += ((d >> (4 * k)) & 15u) + 1;
            const uint16_t bits = (k & 1) ? (w[k >> 1] >> 16) : (w[k >> 1] & 0xffffu);
            if (bits && pos < BM * BK) reinterpret_cast<uint16_t*>(A)[apos<SW>(pos)] = bits;
        }
    }
}

// DELTA4-E: one 16-bit word per element = [delta-1 : 4][sign : 1][exponent index : 4][mantissa : 7];
// cbx[i] = exponent of codebook entry i, pre-shifted to bits 14..7; index 15 = no value at this
// position (padding, tail, or a nonzero stored as an exact patch after the words).
template <bool SW = false>
__device__ __forceinline__ void expand_step_e(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A,
                                              const uint16_t* cbx) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* ws = reinterpret_cast<const uint4*>(st + 48);
    const int e0 = s0 + lane * 8;
    const bool in = e0 < npad;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (in) v = ws[e0 >> 3];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    int nsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) nsum += (w[k >> 1] >> ((k & 1) * 16 + 12)) & 15u;
    const int loc = in ? 8 + nsum : 0;
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    if (in) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t e = (w[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
            pos += (e >> 12) + 1;
            const uint32_t ix = (e >> 7) & 15u;
            const uint16_t bits = (uint16_t)(((e & 0x800u) << 4) | cbx[ix] | (e & 0x7fu));
            if (ix != 15u && pos < BM * BK) reinterpret_cast<uint16_t*>(A)[apos<SW>(pos)] = bits;
        }
    }
}

// DELTA4-E2: one warp decodes 512 two-bit codes (16 per lane) of one tile into the dense tile.
// Codes 0-2: next nonzero c+1 positions ahead (takes the next value); code 3: skip 3, no value.
template <bool SW = false>
__device__ __forceinline__ void expand_step_e2(const uint8_t* st, int s, int lane, __nv_bfloat16* A,
                                               const uint16_t* cbx, int ncpad, int nvpad) {
    const short* h = reinterpret_cast<const short*>(st);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(st + 48);
    const uint8_t* vb = st + 48 + (ncpad >> 2);
    const uint8_t* vn = vb + nvpad;
    const int c0 = s * 512 + lane * 16;
    const bool in = c0 < ncpad;
    const uint32_t u = in ? cw[c0 >> 4] : 0xffffffffu;
    int psum = 0, cnt = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint32_t c = (u >> (2 * k)) & 3u;
        psum += c == 3u ? 3 : (int)c + 1;
        cnt += c != 3u;
    }
    if (!in) { psum = 0; cnt = 0; }
    const int mine = (cnt << 16) | psum;
    int inc = mine;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, inc, o); if (lane >= o) inc += t; }
    const int ex = inc - mine;                         // exclusive (values << 16 | positions)
    int pos = h[s] + (ex & 0xffff);
    int rank = h[10 + s] + (ex >> 16);
    if (in) {
        // scalar byte + nibble load per value (measured faster than streaming register windows)
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t c = (u >> (2 * k)) & 3u;
            if (c == 3u) { pos += 3; continue; }
            pos += (int)c + 1;
            const uint32_t b = vb[rank];
            const uint32_t n = (vn[rank >> 1] >> ((rank & 1) * 4)) & 15u;
            ++rank;
            if (n != 15u && pos < BM * BK)
                reinterpret_cast<uint16_t*>(A)[apos<SW>(pos)] = (uint16_t)(((b & 0x80u) << 8) | cbx[n] | (b & 0x7fu));
        }
    }
}

// 16 elements per lane (two 8-element groups, one prefix sum per 512 elements): used when a
// tile needs more than one round of 256-element steps, so a tile decodes in a single round.
template <bool SW = false>
__device__ __forceinline__ void expand_step16(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* vs = reinterpret_cast<const uint4*>(st + 32);
    const uint32_t* ds = reinterpret_cast<const uint32_t*>(st + 32 + npad * 2);
    const int e0 = s0 + lane * 16;
    const bool in = e0 < npad;                        // npad % 32 == 0: both groups valid together
    uint4 v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    uint32_t d[2] = {0u, 0u};
    if (in) { v[0] = vs[e0 >> 3]; v[1] = vs[(e0 >> 3) + 1]; d[0] = ds[e0 >> 3]; d[1] = ds[(e0 >> 3) + 1]; }
    int nsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) nsum += ((d[0] >> (4 * k)) & 15u) + ((d[1] >> (4 * k)) & 15u);
    const int loc = in ? 16 + nsum : 0;
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    if (in) {
        #pragma unroll
        for (int hgrp = 0; hgrp < 2; ++hgrp) {
            const uint32_t w[4] = {v[hgrp].x, v[hgrp].y, v[hgrp].z, v[hgrp].w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                pos += ((d[hgrp] >> (4 * k)) & 15u) + 1;
                const uint16_t bits = (k & 1) ? (w[k >> 1] >> 16) : (w[k >> 1] & 0xffffu);
                if (bits && pos < BM * BK) reinterpret_cast<uint16_t*>(A)[apos<SW>(pos)] = bits;
            }
        }
    }
}

template <bool SW = false>
__device__ __forceinline__ void expand_step_e16(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A,
                                                const uint16_t* cbx) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* ws = reinterpret_cast<const uint4*>(st + 48);
    const int e0 = s0 + lane * 16;
    const bool in0 = e0 < npad, in1 = e0 + 8 < npad;  // npad % 8 == 0
    uint4 v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (in0) v[0] = ws[e0 >> 3];
    if (in1) v[1] = ws[(e0 >> 3) + 1];
    int nsum = 0;
    #pragma unroll
    for (int hgrp = 0; hgrp < 2; ++hgrp) {
        const uint32_t w[4] = {v[hgrp].x, v[hgrp].y, v[hgrp].z, v[hgrp].w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) nsum += (w[k >> 1] >> ((k & 1) * 16 + 12)) & 15u;
    }
    const int loc = (in0 ? 8 : 0) + (in1 ? 8 : 0) + nsum;
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    #pragma unroll
    for (int hgrp = 0; hgrp < 2; ++hgrp) {
        if (hgrp == 0 ? !in0 : !in1) break;
        const uint32_t w[4] = {v[hgrp].x, v[hgrp].y, v[hgrp].z, v[hgrp].w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t e = (w[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
            pos += (e >> 12) + 1;
            const uint32_t ix = (e >> 7) & 15u;
            const uint16_t bits = (uint16_t)(((e & 0x800u) << 4) | cbx[ix] | (e & 0x7fu));
            if (ix != 15u && pos < BM * BK) reinterpret_cast<uint16_t*>(A)[apos<SW>(pos)] = bits;
        }
    }
}

// DELTA4-E fast (FMT 4): same 16-bit words as DELTA4-E, but positions are dense-tile (swizzled)
// shared-memory indices, so A[pos] is written directly, and exponent = base + index (contiguous window).
__device__ __forceinline__ uint32_t decf(uint32_t e, uint32_t base7) {
    return ((e & 0x800u) << 4) | ((e & 0x780u) + base7) | (e & 0x7fu);
}
template <int EPL>
__device__ __forceinline__ void expand_step_f(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A,
                                              uint32_t base7) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* ws = reinterpret_cast<const uint4*>(st + 48);
    const int e0 = s0 + lane * EPL;
    uint4 v[EPL / 8];
    bool in[EPL / 8];
    int nsum = 0, cntv = 0;
    #pragma unroll
    for (int hg = 0; hg < EPL / 8; ++hg) {
        in[hg] = e0 + 8 * hg < npad;
        v[hg] = in[hg] ? ws[(e0 >> 3) + hg] : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = {v[hg].x, v[hg].y, v[hg].z, v[hg].w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) nsum += (w[k >> 1] >> ((k & 1) * 16 + 12)) & 15u;
        cntv += in[hg] ? 8 : 0;
    }
    const int loc = cntv + nsum;
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    uint16_t* A16 = reinterpret_cast<uint16_t*>(A);
    #pragma unroll
    for (int hg = 0; hg < EPL / 8; ++hg) {
        if (!in[hg]) break;
        const uint32_t w[4] = {v[hg].x, v[hg].y, v[hg].z, v[hg].w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t e = (w[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
            pos += (e >> 12) + 1;
            if (((e >> 7) & 15u) != 15u && pos < BM * BK) A16[pos] = (uint16_t)decf(e, base7);
        }
    }
}

// DELTA4-E fast2 (FMT 5): word = [sign:1 | delta-1:4 | index:4 | mantissa:7] (bits 15..0), positions
// are swizzled dense-tile indices, exponent = base + index. Decode per element:
//   delta = ((w >> 11) & 15) + 1,  skip if (w & 0x780) == 0x780,  bf16 = (w & 0x87ff) + (base << 7)
// Delta sums use 2-lanes-per-32-bit-word SIMD: ((w >> 11) & 0x000f000f).
template <int EPL>
__device__ __forceinline__ void expand_step_f2(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A,
                                               uint32_t base7) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* ws = reinterpret_cast<const uint4*>(st + 48);
    const int e0 = s0 + lane * EPL;
    uint4 v[EPL / 8];
    bool in[EPL / 8];
    uint32_t sacc = 0u;
    int cntv = 0;
    #pragma unroll
    for (int hg = 0; hg < EPL / 8; ++hg) {
        in[hg] = e0 + 8 * hg < npad;
        v[hg] = in[hg] ? ws[(e0 >> 3) + hg] : make_uint4(0, 0, 0, 0);
        sacc += ((v[hg].x >> 11) & 0x000f000fu) + ((v[hg].y >> 11) & 0x000f000fu)
              + ((v[hg].z >> 11) & 0x000f000fu) + ((v[hg].w >> 11) & 0x000f000fu);
        cntv += in[hg] ? 8 : 0;
    }
    const int loc = cntv + (int)((sacc & 0xffffu) + (sacc >> 16));
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int pos = ck[s0 >> 8] + sc - loc;
    uint16_t* A16 = reinterpret_cast<uint16_t*>(A);
    #pragma unroll
    for (int hg = 0; hg < EPL / 8; ++hg) {
        if (!in[hg]) break;
        const uint32_t w4[4] = {v[hg].x, v[hg].y, v[hg].z, v[hg].w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t e = (k & 1) ? (w4[k >> 1] >> 16) : (w4[k >> 1] & 0xffffu);
            pos += ((e >> 11) & 15u) + 1;
            if ((e & 0x780u) != 0x780u) A16[pos] = (uint16_t)((e & 0x87ffu) + base7);
        }
    }
}

// DELTA4-E v3 decode step (FMT 6 / 7; DELTA4E.md 5.16: correct, not faster), from the Nsight profile (8.12):
//  - split dependency chains: each 32-bit word holds two elements; its pair delta sum is computed off the
//    chain, so the running position advances once per word (8 adds per 16 elements instead of 16), and the
//    second group of 8 elements starts from its own block sum (two independent chains per lane);
//  - XQ (FMT 6): the delta-coded index q is an XOR-permuted position, pos = q ^ ((q >> 5) & 0x3e): bits 1..5
//    (the bank) are XORed with the 64-element row index, so the 32 lanes' simultaneous stores (2 lanes per
//    row, half a row apart) fall into 32 different banks. FMT 7 = same decoder on the fast2 (un-permuted) order.
template <int EPL, bool XQ>
__device__ __forceinline__ void expand_step_f3(const uint8_t* st, int npad, int s0, int lane, __nv_bfloat16* A,
                                               uint32_t base7) {
    const short* ck = reinterpret_cast<const short*>(st);
    const uint4* ws = reinterpret_cast<const uint4*>(st + 48);
    const int e0 = s0 + lane * EPL;
    constexpr int NG = EPL / 8;
    uint4 v[NG];
    bool in[NG];
    int bs[NG];
    int loc = 0;
    #pragma unroll
    for (int hg = 0; hg < NG; ++hg) {
        in[hg] = e0 + 8 * hg < npad;
        v[hg] = in[hg] ? ws[(e0 >> 3) + hg] : make_uint4(0, 0, 0, 0);
        const uint32_t sacc = ((v[hg].x >> 11) & 0x000f000fu) + ((v[hg].y >> 11) & 0x000f000fu)
                            + ((v[hg].z >> 11) & 0x000f000fu) + ((v[hg].w >> 11) & 0x000f000fu);
        bs[hg] = in[hg] ? 8 + (int)((sacc & 0xffffu) + (sacc >> 16)) : 0;
        loc += bs[hg];
    }
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    const int q0 = ck[s0 >> 8] + sc - loc;
    uint16_t* A16 = reinterpret_cast<uint16_t*>(A);
    auto put = [&](int q, uint32_t e) {
        const int pos = XQ ? (q ^ ((q >> 5) & 0x3e)) : q;
        if ((e & 0x780u) != 0x780u) A16[pos] = (uint16_t)((e & 0x87ffu) + base7);
    };
    int start = q0;
    #pragma unroll
    for (int hg = 0; hg < NG; ++hg) {
        if (in[hg]) {
            int P = start;                                   // independent chain per group of 8
            const uint32_t w4[4] = {v[hg].x, v[hg].y, v[hg].z, v[hg].w};
            #pragma unroll
            for (int kw = 0; kw < 4; ++kw) {
                const uint32_t dd = ((w4[kw] >> 11) & 0x000f000fu) + 0x00010001u;   // two deltas
                const int lo = (int)(dd & 0xffffu), hi = (int)(dd >> 16);
                const int qb = P + (lo + hi);                // one dependent add per word (lo + hi off-chain)
                put(qb - hi, w4[kw] & 0xffffu);
                put(qb, w4[kw] >> 16);
                P = qb;
            }
        }
        start += bs[hg];
    }
}

// DELTA4-E v4 decode (FMT 8, DELTA4E.md 5.17; correct, not faster): balanced per-tile partition. The encoder stores a per-tile
// run length e (even, hdr[18]) with 8 * 32 * e >= npad and the 8 warp checkpoints ck[w] = position before
// element 32*e*w, so each of the 8 decoding warps decodes exactly one run of e elements per lane (about 10
// at 50 % sparsity instead of 16 with 5 of 8 warps busy). Word format = fast2; chains as in expand_step_f3.
// v4b: one instantiation per run length E (even, 2..16), so the trip count is exact and loads use the widest
// aligned vector: 16 B when E % 8 == 0, 8 B when E % 4 == 0, else 4 B (stride E/2 words is then odd: conflict-free).
template <int E>
__device__ __forceinline__ void expand_bal_t(const uint8_t* st, int npad, int warp, int lane,
                                             __nv_bfloat16* A, uint32_t base7) {
    constexpr int NWD = E / 2;                               // 32-bit words per lane
    const short* ck = reinterpret_cast<const short*>(st);
    const int e0 = (warp * 32 + lane) * E;
    if (warp * 32 * E >= npad) return;                       // warp-uniform: nothing for this warp
    const int nw = max(0, min(E, npad - e0)) >> 1;
    uint32_t w[NWD];
    const uint8_t* src = st + 48 + e0 * 2;
    if constexpr (E % 8 == 0) {
        #pragma unroll
        for (int q = 0; q < NWD / 4; ++q) {
            const uint4 v = 4 * q < nw ? reinterpret_cast<const uint4*>(src)[q] : make_uint4(0, 0, 0, 0);
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
    } else if constexpr (E % 4 == 0) {
        #pragma unroll
        for (int q = 0; q < NWD / 2; ++q) {
            const uint2 v = 2 * q < nw ? reinterpret_cast<const uint2*>(src)[q] : make_uint2(0, 0);
            w[2 * q] = v.x; w[2 * q + 1] = v.y;
        }
    } else {
        #pragma unroll
        for (int q = 0; q < NWD; ++q) w[q] = q < nw ? reinterpret_cast<const uint32_t*>(src)[q] : 0u;
    }
    int loc = 0;
    #pragma unroll
    for (int j = 0; j < NWD; ++j) {                          // invalid words are 0: count only valid ones
        const uint32_t dd = ((w[j] >> 11) & 0x000f000fu) + (j < nw ? 0x00010001u : 0u);
        loc += (int)((dd & 0xffffu) + (dd >> 16));
    }
    int sc = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
    int P = ck[warp] + sc - loc;
    uint16_t* A16 = reinterpret_cast<uint16_t*>(A);
    #pragma unroll
    for (int j = 0; j < NWD; ++j) {
        if (j < nw) {
            const uint32_t dd = ((w[j] >> 11) & 0x000f000fu) + 0x00010001u;
            const int lo = (int)(dd & 0xffffu), hi = (int)(dd >> 16);
            const int qb = P + (lo + hi);
            const uint32_t e_lo = w[j] & 0xffffu, e_hi = w[j] >> 16;
            if ((e_lo & 0x780u) != 0x780u) A16[qb - hi] = (uint16_t)((e_lo & 0x87ffu) + base7);
            if ((e_hi & 0x780u) != 0x780u) A16[qb] = (uint16_t)((e_hi & 0x87ffu) + base7);
            P = qb;
        }
    }
}

__device__ __forceinline__ void expand_bal(const uint8_t* st, int npad, int e, int warp, int lane,
                                           __nv_bfloat16* A, uint32_t base7) {
    switch (e) {                                             // tile-uniform branch (no divergence)
        case 2:  expand_bal_t<2>(st, npad, warp, lane, A, base7); break;
        case 4:  expand_bal_t<4>(st, npad, warp, lane, A, base7); break;
        case 6:  expand_bal_t<6>(st, npad, warp, lane, A, base7); break;
        case 8:  expand_bal_t<8>(st, npad, warp, lane, A, base7); break;
        case 10: expand_bal_t<10>(st, npad, warp, lane, A, base7); break;
        case 12: expand_bal_t<12>(st, npad, warp, lane, A, base7); break;
        case 14: expand_bal_t<14>(st, npad, warp, lane, A, base7); break;
        default: expand_bal_t<16>(st, npad, warp, lane, A, base7); break;
    }
}

template <int NF, int S, int WMF>
__global__ void __launch_bounds__(384, 1)
d4ws_kernel(const uint8_t* __restrict__ blob, const int* __restrict__ toff,
            const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
            int R, int C, int B, int KC, int kps, int maxt, int atomic, int abl) {
    constexpr int MB = 128, NT = 384, NP = 128;
    constexpr int BN = NF * 8;
    constexpr int WN = WMF == 2 ? NF / 2 : NF;      // n fragments per consumer warp
    constexpr int ID_FULL = 1, ID_AE = 3, ID_SE = 5, ID_PROD = 5 + S;
    extern __shared__ __align__(128) uint8_t sm[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(sm);
    const int SB = 2 * maxt + BN * XS * 2;
    uint8_t* st0 = sm + 2 * MB * XS * 2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN, rb = blockIdx.y;
    const int kc0 = blockIdx.z * kps, kc1 = min(KC, kc0 + kps), nk = kc1 - kc0;
    if (nk <= 0) return;
    const int tb0 = (2 * rb) * KC + kc0, tb1 = (2 * rb + 1) * KC + kc0;

    if (warp < 4) {
        // ------------------------------- producers -------------------------------
        auto load = [&](int i) {
            uint8_t* st = st0 + (i % S) * SB;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = (h ? tb1 : tb0) + i;
                const int o = toff[t], n16 = toff[t + 1] - o;
                const uint8_t* g = blob + (size_t)o * 16;
                for (int j = tid; j < n16; j += NP) cp16(st + h * maxt + j * 16, g + j * 16, 16);
            }
            __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + 2 * maxt);
            const int k0 = (kc0 + i) * BK;
            if (!(abl & 4)) for (int j = tid; j < BN * 8; j += NP) {
                const int n = j >> 3, c = j & 7, tok = n0 + n;
                const bool ok = tok < B;
                cp16(xs + n * XS + c * 8, x + (size_t)(ok ? tok : 0) * C + k0 + c * 8, ok ? 16 : 0);
            }
        };
        #pragma unroll
        for (int i = 0; i < S; ++i) { if (i < nk) load(i); cp_commit(); }
        for (int i = 0; i < nk; ++i) {
            cp_wait<S - 2>();
            bar_sync(ID_PROD, NP);
            if (i >= 2) bar_sync(ID_AE + (i & 1), NT);
            __nv_bfloat16* A = As + (i & 1) * MB * XS;
            for (int j = tid; j < MB * 8; j += NP)
                *reinterpret_cast<uint4*>(A + (j >> 3) * XS + (j & 7) * 8) = make_uint4(0, 0, 0, 0);
            bar_sync(ID_PROD, NP);
            const uint8_t* st = st0 + (i % S) * SB;
            const int np0 = ((toff[tb0 + i + 1] - toff[tb0 + i]) * 16 - 32) * 2 / 5;
            const int np1 = ((toff[tb1 + i + 1] - toff[tb1 + i]) * 16 - 32) * 2 / 5;
            const int st0n = (np0 + 255) >> 8, stn = st0n + ((np1 + 255) >> 8);
            if (!(abl & 1)) for (int s = warp; s < stn; s += 4) {
                if (s < st0n) expand_step(st, np0, s * 256, lane, A);
                else expand_step(st + maxt, np1, (s - st0n) * 256, lane, A + 64 * XS);
            }
            bar_arrive(ID_FULL + (i & 1), NT);
            if (i >= 1) {   // refill the stage of tile i-1 with tile i-1+S once consumers are done with it
                const int j = i - 1 + S;
                if (j < nk) { bar_sync(ID_SE + (i - 1) % S, NT); load(j); }
                cp_commit();
            }
        }
        return;
    }

    // ------------------------------- consumers -------------------------------
    const int cw = warp - 4;
    const int mrow = WMF == 2 ? (cw & 3) * 32 : cw * 16;
    const int nf0 = WMF == 2 ? (cw >> 2) * WN : 0;
    float acc[WMF][WN][4];
    #pragma unroll
    for (int a = 0; a < WMF; ++a)
        #pragma unroll
        for (int j = 0; j < WN; ++j) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;

    for (int i = 0; i < nk; ++i) {
        bar_sync(ID_FULL + (i & 1), NT);
        const __nv_bfloat16* A = As + (i & 1) * MB * XS;
        const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st0 + (i % S) * SB + 2 * maxt);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (abl & 2) break;
            uint32_t a[WMF][4];
            #pragma unroll
            for (int m = 0; m < WMF; ++m)
                ldsm4(a[m][0], a[m][1], a[m][2], a[m][3], A + (mrow + m * 16 + (lane & 15)) * XS + ks * 16 + (lane >> 4) * 8);
            if constexpr (WN == 1) {
                uint32_t b0, b1;
                ldsm2(b0, b1, xs + (nf0 * 8 + (lane & 7)) * XS + ks * 16 + ((lane >> 3) & 1) * 8);
                #pragma unroll
                for (int m = 0; m < WMF; ++m) mma(acc[m][0], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
            } else {
                #pragma unroll
                for (int j = 0; j < WN; j += 2) {
                    uint32_t b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3, xs + ((nf0 + j + (lane >> 4)) * 8 + (lane & 7)) * XS + ks * 16 + ((lane >> 3) & 1) * 8);
                    #pragma unroll
                    for (int m = 0; m < WMF; ++m) {
                        mma(acc[m][j], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
                        mma(acc[m][j + 1], a[m][0], a[m][1], a[m][2], a[m][3], b2, b3);
                    }
                }
            }
        }
        if (i + 2 < nk) bar_arrive(ID_AE + (i & 1), NT);
        if (i + S < nk) bar_arrive(ID_SE + i % S, NT);
    }

    const int g = lane >> 2, tq = lane & 3;
    #pragma unroll
    for (int m = 0; m < WMF; ++m) {
        const int r0 = rb * MB + mrow + m * 16 + g;
        #pragma unroll
        for (int j = 0; j < WN; ++j) {
            const int n = n0 + (nf0 + j) * 8 + tq * 2;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
                if (tok < B && row < R) {
                    float* p = y + (size_t)tok * R + row;
                    if (atomic) atomicAdd(p, acc[m][j][q]); else *p = acc[m][j][q];
                }
            }
        }
    }
}

// =============================================================================================
// Persistent stream kernel (batch <= 64, memory-bound): TMA bulk copies + mbarriers.
//   The global tile sequence (row block major, k chunk minor) is cut into P equal contiguous
//   ranges, one per persistent CTA, so every CTA streams one long contiguous run of compressed
//   bytes. One bulk copy per compressed tile, BN per X tile (128 B rows), all completing on the
//   stage's mbarrier. When the run crosses a row block, the accumulators are flushed (atomicAdd).
// =============================================================================================
__device__ __forceinline__ void mb_init(uint64_t* b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s32(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
    uint32_t done;
    do {
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(s32(b)), "r"(parity) : "memory");
    } while (!done);
}
__device__ __forceinline__ void bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(s32(dst)), "l"(src), "r"(bytes), "r"(s32(bar)), "l"(pol) : "memory");
}

// Direct bf16 output (no zero-fill, no atomics on y, no cast kernel), deterministic:
//   row block owned by one CTA -> store bf16;
//   row block split across CTAs cA..cB (consecutive runs) -> each writes fp32 partials to its own slot
//   (side 0 = first row block of its run, 1 = last), bumps a per-(row block, n-block) counter; the last
//   arriver sums the slots in CTA order, stores bf16 and resets the counter to 0 for the next launch.
struct DirectOut { __nv_bfloat16* y16; float* ws; int* cnt; int on; };

// Generalised to tile groups: group grp = tiles [grp*GT, (grp+1)*GT) (GT = KC, or PH*KC for grouped row
// blocks); sub = row block within the group (0..NSUB-1); output row block rb.
template <int WN, int BN, typename Bar>
__device__ __forceinline__ void flush_direct(const DirectOut& d, float (&acc)[WN][4], bool part, int lane, int mrow, int nf0,
                                             int rb, int c, int P, long long T, int GT, int R, int B, int n0, int by, int nb,
                                             Bar bar, int* sflag, bool leader, int grp = -1, int sub = 0, int NSUB = 1) {
    if (grp < 0) grp = rb;
    auto owner = [&](long long g) { return (int)(((g + 1) * P - 1) / T); };
    const int cA = owner((long long)grp * GT), cB = owner((long long)(grp + 1) * GT - 1);
    const int gq = lane >> 2, tq = lane & 3;
    if (cA == cB) {
        if (part) {
            #pragma unroll
            for (int j = 0; j < WN; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = rb * BM + mrow + gq + (q >> 1) * 8, tok = n0 + (nf0 + j) * 8 + tq * 2 + (q & 1);
                    if (tok < B && row < R) d.y16[(size_t)tok * R + row] = __float2bfloat16(acc[j][q]);
                }
        }
    } else {
        const long long g0c = T * c / P;
        const int side = (grp == (int)(g0c / GT)) ? 0 : 1;
        float* slot = d.ws + (((size_t)(c * nb + by) * 2 + side) * NSUB + sub) * (BM * BN);
        if (part) {
            #pragma unroll
            for (int j = 0; j < WN; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    slot[(mrow + gq + (q >> 1) * 8) * BN + (nf0 + j) * 8 + tq * 2 + (q & 1)] = acc[j][q];
        }
        __threadfence();
        bar();
        if (leader) {
            const int old = atomicAdd(d.cnt + rb * nb + by, 1);
            const int last = old == cB - cA;
            if (last) d.cnt[rb * nb + by] = 0;
            *sflag = last;
        }
        bar();
        if (*sflag && part) {
            __threadfence();
            #pragma unroll
            for (int j = 0; j < WN; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int rr = mrow + gq + (q >> 1) * 8, tl = (nf0 + j) * 8 + tq * 2 + (q & 1);
                    float sum = 0.f;
                    for (int cc = cA; cc <= cB; ++cc) {
                        const int sd = (grp == (int)((T * cc / P) / GT)) ? 0 : 1;
                        sum += d.ws[(((size_t)(cc * nb + by) * 2 + sd) * NSUB + sub) * (BM * BN) + rr * BN + tl];
                    }
                    const int row = rb * BM + rr, tok = n0 + tl;
                    if (tok < B && row < R) d.y16[(size_t)tok * R + row] = __float2bfloat16(sum);
                }
        }
        bar();
    }
    #pragma unroll
    for (int j = 0; j < WN; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
}

template <int NF, int S, int FMT, int PH = 1>
__global__ void __launch_bounds__(256)
d4ps_kernel(const uint8_t* __restrict__ blob, const int* __restrict__ toff,
            const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
            int R, int C, int B, int KC, int T, int maxt, int abl, const uint8_t* __restrict__ cb,
            DirectOut dout = DirectOut{nullptr, nullptr, nullptr, 0}) {
    constexpr int WARPS = 8, NT = 256;
    __shared__ int sflag;
    constexpr int BN = NF * 8;
    constexpr bool SPLITN = NF >= 2;
    constexpr int WN = SPLITN ? NF / 2 : NF;
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ uint16_t cbx[16];
    uint64_t* mb = reinterpret_cast<uint64_t*>(sm);
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(sm + 128);
    constexpr int AT = BM * 64;                     // dense tile: 64 rows x 128 B, XOR-swizzled 16-byte chunks
    const int SB = maxt + BN * 128;
    uint8_t* st0 = sm + 128 + 2 * AT * 2;
    int* tsm = reinterpret_cast<int*>(st0 + S * SB);   // this CTA's slice of toff
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.y * BN;
    const int P = gridDim.x, c = blockIdx.x;
    const int g0 = (int)((long long)T * c / P), g1 = (int)((long long)T * (c + 1) / P), nt = g1 - g0;
    if (nt <= 0) return;
    const int mrow = (warp & 3) * 16;
    const int nf0 = SPLITN ? (warp >> 2) * WN : 0;
    const bool domma = SPLITN || warp < 4;

    if (FMT >= 1 && tid < 16) cbx[tid] = (uint16_t)cb[tid] << 7;
    for (int j = tid; j <= nt; j += NT) tsm[j] = toff[g0 + j];
    if (tid == 0) {
        for (int s = 0; s < S; ++s) mb_init(mb + s);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    for (int j = tid; j < 2 * AT / 8; j += NT) reinterpret_cast<uint4*>(As)[j] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    uint64_t pw;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    // all threads: compressed tile by one TMA bulk copy (thread 0), X tile by cp.async (everyone)
    auto issue = [&](int i) {
        if (i < nt) {
            const int g = g0 + i, kc = (g / PH) % KC;          // PH > 1: tiles ordered (group, kc, row block in group)
            uint8_t* st = st0 + (i % S) * SB;
            if (tid == 0) {
                const int o = tsm[i], wb = (tsm[i + 1] - o) * 16;
                mb_expect(mb + (i % S), wb);
                bulk(st, blob + (size_t)o * 16, wb, mb + (i % S), pw);
            }
            if (!(abl & 4)) {
                __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + maxt);
                for (int j = tid; j < BN * 8; j += NT) {
                    const int n = j >> 3, cc = j & 7, tok = n0 + n;
                    const bool ok = tok < B;
                    cp16(xs + n * 64 + ((cc ^ n) & 7) * 8, x + (size_t)(ok ? tok : 0) * C + kc * BK + cc * 8, ok ? 16 : 0);
                }
            }
        }
        cp_commit();
    };
    for (int i = 0; i < S; ++i) issue(i);

    float acc[PH][WN][4];
    #pragma unroll
    for (int h = 0; h < PH; ++h)
        #pragma unroll
        for (int j = 0; j < WN; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;

    // expand tile i into dense buffer A[i & 1] (CUDA cores)
    auto expand = [&](int i) {
        if (abl & 1) return;
        const uint8_t* st = st0 + (i % S) * SB;
        __nv_bfloat16* A = As + (i & 1) * AT;
        const int sz = (tsm[i + 1] - tsm[i]) * 16 - 32;
        if constexpr (FMT == 8) {
            static_assert(WARPS == 8, "balanced partition assumes 8 decoding warps");
            const short* hdr = reinterpret_cast<const short*>(st);
            const int npad = hdr[16], nexc = hdr[17], e = hdr[18];
            expand_bal(st, npad, e, warp, lane, A, (uint32_t)cbx[0]);   // cbx[0] = cb[0] << 7 (shared)
            const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
            for (int j = tid; j < nexc; j += NT)
                reinterpret_cast<uint16_t*>(A)[ex[j] >> 16] = (uint16_t)(ex[j] & 0xffffu);
        } else if constexpr (FMT >= 4 && FMT <= 7) {
            const short* hdr = reinterpret_cast<const short*>(st);
            const int npad = hdr[16], nexc = hdr[17];
            const uint32_t base7 = (uint32_t)cb[0] << 7;
            if (npad > WARPS * 256) {
                for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) {
                    if constexpr (FMT >= 6) expand_step_f3<16, FMT == 6>(st, npad, s0, lane, A, base7);
                    else if constexpr (FMT == 5) expand_step_f2<16>(st, npad, s0, lane, A, base7);
                    else expand_step_f<16>(st, npad, s0, lane, A, base7);
                }
            } else {
                for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) {
                    if constexpr (FMT >= 6) expand_step_f3<8, FMT == 6>(st, npad, s0, lane, A, base7);
                    else if constexpr (FMT == 5) expand_step_f2<8>(st, npad, s0, lane, A, base7);
                    else expand_step_f<8>(st, npad, s0, lane, A, base7);
                }
            }
            const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
            for (int j = tid; j < nexc; j += NT)
                reinterpret_cast<uint16_t*>(A)[ex[j] >> 16] = (uint16_t)(ex[j] & 0xffffu);
        } else if constexpr (FMT == 2) {
            const short* hdr = reinterpret_cast<const short*>(st);
            const int ncpad = hdr[20], nvpad = hdr[21], nexc = hdr[22];
            for (int s = warp; s * 512 < ncpad; s += WARPS) expand_step_e2<true>(st, s, lane, A, cbx, ncpad, nvpad);
            const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + (ncpad >> 2) + nvpad + (nvpad >> 1));
            for (int j = tid; j < nexc; j += NT)
                reinterpret_cast<uint16_t*>(A)[apos<true>(ex[j] >> 16)] = (uint16_t)(ex[j] & 0xffffu);
        } else if constexpr (FMT == 1) {
            const short* hdr = reinterpret_cast<const short*>(st);
            const int npad = hdr[16], nexc = hdr[17];
            if (npad > WARPS * 256)   // more than one round of 256-element steps: 512 per step instead
                for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) expand_step_e16<true>(st, npad, s0, lane, A, cbx);
            else
                for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) expand_step_e<true>(st, npad, s0, lane, A, cbx);
            // values whose exponent is not in the codebook: exact (position, bf16) patches
            const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
            for (int j = tid; j < nexc; j += NT)
                reinterpret_cast<uint16_t*>(A)[apos<true>(ex[j] >> 16)] = (uint16_t)(ex[j] & 0xffffu);
        } else {
            const int npad = sz * 2 / 5;
            if (npad > WARPS * 256)
                for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) expand_step16<true>(st, npad, s0, lane, A);
            else
                for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) expand_step<true>(st, npad, s0, lane, A);
        }
    };

    // software pipeline: iteration i = expand(i + 1) on CUDA cores  ||  mma(i) on tensor cores
    mb_wait(mb, 0);
    expand(0);
    cp_wait<S - 1>();            // X of tile 0
    __syncthreads();
    for (int i = 0; i < nt; ++i) {
        const int g = g0 + i, rb = g / KC, h = g % PH;
        if (i + 1 < nt) {
            mb_wait(mb + ((i + 1) % S), ((i + 1) / S) & 1);
            expand(i + 1);
        }
        const __nv_bfloat16* A = As + (i & 1) * AT;
        const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st0 + (i % S) * SB + maxt);
        #pragma unroll
        for (int hh = 0; hh < PH; ++hh)
        if (hh == h && domma && !(abl & 2)) {
            float (&acc_)[WN][4] = acc[hh];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                { const int r = mrow + (lane & 15), ch = ks * 2 + (lane >> 4);
                  ldsm4(a0, a1, a2, a3, A + r * 64 + ((ch ^ r) & 7) * 8); }
                if constexpr (WN == 1) {
                    uint32_t b0, b1;
                    { const int n = nf0 * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                      ldsm2(b0, b1, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                    mma(acc_[0], a0, a1, a2, a3, b0, b1);
                } else {
                    #pragma unroll
                    for (int j = 0; j < WN; j += 2) {
                        uint32_t b0, b1, b2, b3;
                        { const int n = (nf0 + j + (lane >> 4)) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                          ldsm4(b0, b1, b2, b3, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                        mma(acc_[j], a0, a1, a2, a3, b0, b1);
                        mma(acc_[j + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        }
        if constexpr (PH > 1) {
            const int pr = (g / PH) / KC;
            if (domma && (i == nt - 1 || ((g + 1) / PH) / KC != pr)) {
                const int gq = lane >> 2, tq = lane & 3;
                #pragma unroll
                for (int hh = 0; hh < PH; ++hh) {
                    const int r0 = (PH * pr + hh) * BM + mrow + gq;
                    #pragma unroll
                    for (int j = 0; j < WN; ++j) {
                        const int n = n0 + (nf0 + j) * 8 + tq * 2;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
                            if (tok < B && row < R && acc[hh][j][q] != 0.f) atomicAdd(y + (size_t)tok * R + row, acc[hh][j][q]);
                            acc[hh][j][q] = 0.f;
                        }
                    }
                }
            }
        } else if (i == nt - 1 || (g + 1) / KC != rb) {
            if (dout.on) {
                flush_direct<WN, BN>(dout, acc[0], domma, lane, mrow, nf0, rb, c, P, (long long)T, KC, R, B, n0, blockIdx.y,
                                     gridDim.y, [] { __syncthreads(); }, &sflag, tid == 0);
            } else if (domma) {
                const int gq = lane >> 2, tq = lane & 3;
                const int r0 = rb * BM + mrow + gq;
                #pragma unroll
                for (int j = 0; j < WN; ++j) {
                    const int n = n0 + (nf0 + j) * 8 + tq * 2;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
                        if (tok < B && row < R) atomicAdd(y + (size_t)tok * R + row, acc[0][j][q]);
                        acc[0][j][q] = 0.f;
                    }
                }
            }
        }
        __syncthreads();       // everyone done reading A[i & 1] and stage i; expand(i + 1) visible
        {   // zero A[i & 1] for tile i + 2 (its next writer runs after the next barrier)
            uint4* Z = reinterpret_cast<uint4*>(As + (i & 1) * AT);
            for (int j = tid; j < AT / 8; j += NT) Z[j] = make_uint4(0, 0, 0, 0);
        }
        if (tid == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        issue(i + S);
        cp_wait<S - 1>();      // X of tile i + 1 (issued >= S - 1 groups ago)
        __syncthreads();       // zeroing + X(i + 1) visible before mma(i + 1) / expand(i + 2)
    }
}

// =============================================================================================
// Warp-specialized persistent kernel (cfg 70000 + FMT*1000 + NF*100 + S*10 + O), FMT 0 / 1.
//   warps 0-7  producers: TMA W stream (S stages) -> expand tile i into dense ring buffer A[i % 3]
//   warps 8-11 consumers: cp.async x tiles (double buffer) -> mma on A[i % 3], 16 rows x all tokens each
//   FULL[b] : producers bar.arrive, consumers bar.sync   (A[b] holds tile i)
//   EMPTY[b]: consumers bar.arrive, producers bar.sync   (A[b] free for tile i + 3)
//   PROD / CONS: barriers inside each group.  No block-wide barrier in the main loop.
// =============================================================================================
template <int NF, int S, int FMT, int NPW, int NCW, int NA = 3, int PH = 1, int MB = 1, int CL = 0, int RG = 0, int RC = 0, bool DUAL = false>
__global__ void __launch_bounds__((NPW + NCW) * 32, MB)
d4wp_kernel(const uint8_t* __restrict__ blob, const int* __restrict__ toff,
            const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
            int R, int C, int B, int KC, int T, int maxt, int abl, const uint8_t* __restrict__ cb,
            DirectOut dout = DirectOut{nullptr, nullptr, nullptr, 0}) {
    __shared__ int sflag;
    constexpr int NP = NPW * 32, NC = NCW * 32, NT = NP + NC, WARPS = NPW;
    constexpr bool CSPLIT = NCW == 8;                    // 8 consumers: 4 row groups x 2 token halves
    constexpr int WN = CSPLIT ? NF / 2 : NF;
    static_assert(NCW == 4 || (NCW == 8 && NF >= 2), "consumer layout");
    constexpr int BN = NF * 8, AT = BM * 64;
    constexpr int ID_FULL = 1, ID_EMPTY = 1 + NA, ID_PROD = 1 + 2 * NA, ID_CONS = 2 + 2 * NA;
    // CL = 1 (NCW = 4, NF >= 4): warp tile 32 rows x BN/2 tokens (2 row fragments share each x fragment)
    constexpr bool L2 = CL == 1;
    static_assert(!DUAL || (PH == 2 && CL == 1), "dual-tile consumer needs paired row blocks and the 32x32 tile");
    static_assert(!L2 || (NCW == 4 && NF >= 4), "CL 1 layout");
    constexpr int WN2 = NF / 2;                         // token fragments per warp in L2 (acc index = rf * WN2 + jj)
    // consumers zero the 16 rows they alone read after their mma (only when consumers have slack: NF <= 4)
    constexpr bool CZ = NCW == 4 && !L2 && NF <= 4;
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ uint16_t cbx[16];
    uint64_t* mb = reinterpret_cast<uint64_t*>(sm);
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(sm + 128);
    uint8_t* st0 = sm + 128 + NA * AT * 2;                          // S W stages of maxt bytes
    __nv_bfloat16* Xs = reinterpret_cast<__nv_bfloat16*>(st0 + S * maxt);   // 2 x tiles, BN x 64
    int* tsm = reinterpret_cast<int*>(st0 + S * maxt + 2 * BN * 128);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.y * BN;
    const int P = gridDim.x, c = blockIdx.x;
    const int g0 = (int)((long long)T * c / P), g1 = (int)((long long)T * (c + 1) / P), nt = g1 - g0;
    if (nt <= 0) return;

    if (FMT >= 1 && tid < 16) cbx[tid] = (uint16_t)cb[tid] << 7;
    for (int j = tid; j <= nt; j += NT) tsm[j] = toff[g0 + j];
    if (tid == 0) {
        for (int s = 0; s < S; ++s) mb_init(mb + s);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    for (int j = tid; j < NA * AT / 8; j += NT) reinterpret_cast<uint4*>(As)[j] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    if (warp < WARPS) {
        // ------------------------------ producers ------------------------------
        if constexpr (RG > 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(RG));   // give registers to consumers
        uint64_t pw;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
        auto issueW = [&](int i) {
            const int o = tsm[i], wb = (tsm[i + 1] - o) * 16;
            mb_expect(mb + (i % S), wb);
            bulk(st0 + (i % S) * maxt, blob + (size_t)o * 16, wb, mb + (i % S), pw);
        };
        if (tid == 0)
            for (int i = 0; i < S && i < nt; ++i) issueW(i);
        for (int i = 0; i < nt; ++i) {
            __nv_bfloat16* A = As + (i % NA) * AT;
            if (i >= NA) {
                bar_sync(ID_EMPTY + i % NA, NT);                 // consumers finished (and, if CZ, zeroed) tile i - NA
                if constexpr (!CZ) {
                    for (int j = tid; j < AT / 8; j += NP) reinterpret_cast<uint4*>(A)[j] = make_uint4(0, 0, 0, 0);
                    bar_sync(ID_PROD, NP);
                }
            }
            mb_wait(mb + (i % S), (i / S) & 1);
            const uint8_t* st = st0 + (i % S) * maxt;
            if (!(abl & 1)) {
                if constexpr (FMT == 8) {
                    static_assert(NPW == 8, "balanced partition assumes 8 producer warps");
                    const short* hdr = reinterpret_cast<const short*>(st);
                    const int npad = hdr[16], nexc = hdr[17], e = hdr[18];
                    expand_bal(st, npad, e, warp, lane, A, (uint32_t)cbx[0]);   // cbx[0] = cb[0] << 7 (shared)
                    const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
                    for (int j = tid; j < nexc; j += NP)
                        reinterpret_cast<uint16_t*>(A)[ex[j] >> 16] = (uint16_t)(ex[j] & 0xffffu);
                } else if constexpr (FMT >= 4 && FMT <= 7) {
                    const short* hdr = reinterpret_cast<const short*>(st);
                    const int npad = hdr[16], nexc = hdr[17];
                    const uint32_t base7 = (uint32_t)cb[0] << 7;
                    if (npad > WARPS * 256) {
                        for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) {
                            if constexpr (FMT >= 6) expand_step_f3<16, FMT == 6>(st, npad, s0, lane, A, base7);
                            else if constexpr (FMT == 5) expand_step_f2<16>(st, npad, s0, lane, A, base7);
                            else expand_step_f<16>(st, npad, s0, lane, A, base7);
                        }
                    } else {
                        for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) {
                            if constexpr (FMT >= 6) expand_step_f3<8, FMT == 6>(st, npad, s0, lane, A, base7);
                            else if constexpr (FMT == 5) expand_step_f2<8>(st, npad, s0, lane, A, base7);
                            else expand_step_f<8>(st, npad, s0, lane, A, base7);
                        }
                    }
                    const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
                    for (int j = tid; j < nexc; j += NP)
                        reinterpret_cast<uint16_t*>(A)[ex[j] >> 16] = (uint16_t)(ex[j] & 0xffffu);
                } else if constexpr (FMT == 1) {
                    const short* hdr = reinterpret_cast<const short*>(st);
                    const int npad = hdr[16], nexc = hdr[17];
                    if (npad > WARPS * 256)
                        for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) expand_step_e16<true>(st, npad, s0, lane, A, cbx);
                    else
                        for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) expand_step_e<true>(st, npad, s0, lane, A, cbx);
                    const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
                    for (int j = tid; j < nexc; j += NP)
                        reinterpret_cast<uint16_t*>(A)[apos<true>(ex[j] >> 16)] = (uint16_t)(ex[j] & 0xffffu);
                } else {
                    const int npad = ((tsm[i + 1] - tsm[i]) * 16 - 32) * 2 / 5;
                    if (npad > WARPS * 256)
                        for (int s0 = warp * 512; s0 < npad; s0 += WARPS * 512) expand_step16<true>(st, npad, s0, lane, A);
                    else
                        for (int s0 = warp * 256; s0 < npad; s0 += WARPS * 256) expand_step<true>(st, npad, s0, lane, A);
                }
            }
            bar_sync(ID_PROD, NP);                               // stage i % S read, A written by all producers
            if (tid == 0 && i + S < nt) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                issueW(i + S);
            }
            bar_arrive(ID_FULL + i % NA, NT);
        }
        return;
    }

    // ------------------------------ consumers ------------------------------
    if constexpr (RC > 0) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RC));
    // PR (paired row blocks): tiles are ordered (pair, kc, half) with rb = 2 * pair + half, so one x tile
    // (one kc) serves two consecutive weight tiles; two accumulator sets, x loaded once per kc step.
    const int ct = tid - NP, cw = warp - WARPS;
    const int mrow = L2 ? (cw & 1) * 32 : (CSPLIT ? (cw & 3) : cw) * 16;
    const int nf0 = L2 ? (cw >> 1) * WN2 : (CSPLIT ? (cw >> 2) * WN : 0);
    const int xs0 = g0 / PH;                                     // x step of tile i: (g0 + i) / PH - xs0
    const int nxs = (g1 - 1) / PH - xs0 + 1;
    auto issueX = [&](int s) {
        if (s < nxs && !(abl & 4)) {
            const int kc = (xs0 + s) % KC;
            __nv_bfloat16* xs = Xs + (s & 1) * BN * 64;
            for (int j = ct; j < BN * 8; j += NC) {
                const int n = j >> 3, cc = j & 7, tok = n0 + n;
                const bool ok = tok < B;
                cp16(xs + n * 64 + ((cc ^ n) & 7) * 8, x + (size_t)(ok ? tok : 0) * C + kc * BK + cc * 8, ok ? 16 : 0);
            }
        }
        cp_commit();
    };
    issueX(0);
    issueX(1);
    constexpr int NH = PH;
    float acc[NH][WN][4];
    #pragma unroll
    for (int h = 0; h < NH; ++h)
        #pragma unroll
        for (int j = 0; j < WN; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;
    // ldmatrix byte offsets, fixed per lane for the whole kernel (CL = 1 path): hoisted out of the tile loop
    uint32_t aoffL[2][4], boffL[WN2 >= 2 ? WN2 / 2 : 1][4];
    if constexpr (L2) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            #pragma unroll
            for (int rf = 0; rf < 2; ++rf) {
                const int r = mrow + rf * 16 + (lane & 15), ch = ks * 2 + (lane >> 4);
                aoffL[rf][ks] = (uint32_t)(r * 64 + ((ch ^ r) & 7) * 8) * 2u;
            }
            #pragma unroll
            for (int jj = 0; jj < WN2; jj += 2) {
                const int n = (nf0 + jj + (lane >> 4)) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                boffL[jj / 2][ks] = (uint32_t)(n * 64 + ((ch ^ n) & 7) * 8) * 2u;
            }
        }
    }
    auto domma = [&](float (&ac)[WN][4], const __nv_bfloat16* A, const __nv_bfloat16* xs) {
        if constexpr (L2) {
            const uint32_t aB = s32(A), xB = s32(xs);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[2][4];
                #pragma unroll
                for (int rf = 0; rf < 2; ++rf) ldsm4a(a[rf][0], a[rf][1], a[rf][2], a[rf][3], aB + aoffL[rf][ks]);
                #pragma unroll
                for (int jj = 0; jj < WN2; jj += 2) {
                    uint32_t b0, b1, b2, b3;
                    ldsm4a(b0, b1, b2, b3, xB + boffL[jj / 2][ks]);
                    #pragma unroll
                    for (int rf = 0; rf < 2; ++rf) {
                        mma(ac[rf * WN2 + jj], a[rf][0], a[rf][1], a[rf][2], a[rf][3], b0, b1);
                        mma(ac[rf * WN2 + jj + 1], a[rf][0], a[rf][1], a[rf][2], a[rf][3], b2, b3);
                    }
                }
            }
            return;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            { const int r = mrow + (lane & 15), ch = ks * 2 + (lane >> 4);
              ldsm4(a0, a1, a2, a3, A + r * 64 + ((ch ^ r) & 7) * 8); }
            if constexpr (WN == 1) {
                uint32_t b0, b1;
                { const int n = nf0 * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                  ldsm2(b0, b1, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                mma(ac[0], a0, a1, a2, a3, b0, b1);
            } else {
                #pragma unroll
                for (int j = 0; j < WN; j += 2) {
                    uint32_t b0, b1, b2, b3;
                    { const int n = (nf0 + j + (lane >> 4)) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                      ldsm4(b0, b1, b2, b3, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                    mma(ac[j], a0, a1, a2, a3, b0, b1);
                    mma(ac[j + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
    };
    // v5 dual-tile consumer (DELTA4E.md 5.18): both tiles of a pair (same x tile) in one k loop: every B
    // ldmatrix feeds both tiles and 16 independent accumulators per k step hide the HMMA latency.
    auto domma2 = [&](float (&c0)[WN][4], float (&c1)[WN][4], const __nv_bfloat16* A0, const __nv_bfloat16* A1,
                      const __nv_bfloat16* xs) {
        if constexpr (L2) {
            const uint32_t a0B = s32(A0), a1B = s32(A1), xB = s32(xs);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t p[2][4], q[2][4];
                #pragma unroll
                for (int rf = 0; rf < 2; ++rf) {
                    ldsm4a(p[rf][0], p[rf][1], p[rf][2], p[rf][3], a0B + aoffL[rf][ks]);
                    ldsm4a(q[rf][0], q[rf][1], q[rf][2], q[rf][3], a1B + aoffL[rf][ks]);
                }
                #pragma unroll
                for (int jj = 0; jj < WN2; jj += 2) {
                    uint32_t b0, b1, b2, b3;
                    ldsm4a(b0, b1, b2, b3, xB + boffL[jj / 2][ks]);
                    #pragma unroll
                    for (int rf = 0; rf < 2; ++rf) {
                        mma(c0[rf * WN2 + jj], p[rf][0], p[rf][1], p[rf][2], p[rf][3], b0, b1);
                        mma(c1[rf * WN2 + jj], q[rf][0], q[rf][1], q[rf][2], q[rf][3], b0, b1);
                        mma(c0[rf * WN2 + jj + 1], p[rf][0], p[rf][1], p[rf][2], p[rf][3], b2, b3);
                        mma(c1[rf * WN2 + jj + 1], q[rf][0], q[rf][1], q[rf][2], q[rf][3], b2, b3);
                    }
                }
            }
        }
    };
    constexpr bool BREG = false;   // register-resident x fragments: spills, slower (DELTA4E.md 5.15)
    uint32_t bf[BREG ? 4 : 1][BREG ? WN : 1][2];
    auto loadB = [&](const __nv_bfloat16* xs) {
        if constexpr (BREG) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                #pragma unroll
                for (int j = 0; j < WN; j += 2) {
                    const int n = (nf0 + j + (lane >> 4)) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                    ldsm4(bf[ks][j][0], bf[ks][j][1], bf[ks][j + 1][0], bf[ks][j + 1][1], xs + n * 64 + ((ch ^ n) & 7) * 8);
                }
        }
    };
    auto dommaR = [&](float (&ac)[WN][4], const __nv_bfloat16* A) {
        if constexpr (BREG) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                { const int r = mrow + (lane & 15), ch = ks * 2 + (lane >> 4);
                  ldsm4(a0, a1, a2, a3, A + r * 64 + ((ch ^ r) & 7) * 8); }
                #pragma unroll
                for (int j = 0; j < WN; ++j) mma(ac[j], a0, a1, a2, a3, bf[ks][j][0], bf[ks][j][1]);
            }
        }
    };
    auto flush = [&](float (&ac)[WN][4], int rb) {
        const int gq = lane >> 2, tq = lane & 3;
        #pragma unroll
        for (int j = 0; j < WN; ++j) {
            const int r0 = rb * BM + mrow + gq + (L2 ? (j / WN2) * 16 : 0);
            const int n = n0 + (nf0 + (L2 ? j % WN2 : j)) * 8 + tq * 2;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
                if (tok < B && row < R && ac[j][q] != 0.f) atomicAdd(y + (size_t)tok * R + row, ac[j][q]);
                ac[j][q] = 0.f;
            }
        }
    };
    for (int i = 0; i < nt; ++i) {
        if constexpr (DUAL) {
            const int g = g0 + i;
            if (!(g & 1) && i + 1 < nt) {                         // a complete pair (g, g + 1): same x step
                const int s = g / 2 - xs0;
                cp_wait<1>();
                bar_sync(ID_CONS, NC);                           // x(s) visible
                bar_sync(ID_FULL + i % NA, NT);                  // A holds tile g
                bar_sync(ID_FULL + (i + 1) % NA, NT);            // A holds tile g + 1
                if (!(abl & 2)) domma2(acc[0], acc[NH - 1], As + (i % NA) * AT, As + ((i + 1) % NA) * AT,
                                       Xs + (s & 1) * BN * 64);
                if (i + NA < nt) bar_arrive(ID_EMPTY + i % NA, NT);
                if (i + 1 + NA < nt) bar_arrive(ID_EMPTY + (i + 1) % NA, NT);
                const int pr = (g / 2) / KC;
                if (i + 1 == nt - 1 || ((g + 2) / 2) / KC != pr) {
                    flush(acc[0], 2 * pr);
                    flush(acc[NH - 1], 2 * pr + 1);
                }
                bar_sync(ID_CONS, NC);                           // x buffer (s & 1) free
                issueX(s + 2);
                ++i;
                continue;
            }
        }
        const int g = g0 + i;
        const int s = g / PH - xs0, h = g % PH;
        const bool xnew = i == 0 || h == 0;                      // first tile of this x step
        const bool xend = i == nt - 1 || h == PH - 1;            // last tile of this x step
        if (xnew) {
            cp_wait<1>();
            bar_sync(ID_CONS, NC);                               // x(s) visible to all consumers
            if (!(abl & 2)) loadB(Xs + (s & 1) * BN * 64);
        }
        bar_sync(ID_FULL + i % NA, NT);                          // A[i % NA] holds tile i
        const __nv_bfloat16* A = As + (i % NA) * AT;
        const __nv_bfloat16* xs = Xs + (s & 1) * BN * 64;
        if (!(abl & 2)) {
            #pragma unroll
            for (int hh = 0; hh < NH; ++hh)
                if (hh == h) {
                    if constexpr (BREG) dommaR(acc[hh], A);
                    else domma(acc[hh], A, xs);
                }
        }
        if (CZ && i + NA < nt) {
            __syncwarp();
            uint4* Az = reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(A) + mrow * 64);   // 16 rows x 128 B
            #pragma unroll
            for (int j = 0; j < 4; ++j) Az[lane + 32 * j] = make_uint4(0, 0, 0, 0);
        }
        if (i + NA < nt) bar_arrive(ID_EMPTY + i % NA, NT);
        if constexpr (PH > 1) {
            const int pr = (g / PH) / KC;
            if (i == nt - 1 || ((g + 1) / PH) / KC != pr) {
                #pragma unroll
                for (int hh = 0; hh < NH; ++hh) {
                    if (!L2 && dout.on)
                        flush_direct<WN, BN>(dout, acc[hh], true, lane, mrow, nf0, PH * pr + hh, c, P, (long long)T, PH * KC, R, B,
                                             n0, blockIdx.y, gridDim.y, [] { bar_sync(ID_CONS, NC); }, &sflag, ct == 0, pr, hh, PH);
                    else
                        flush(acc[hh], PH * pr + hh);
                }
            }
        } else {
            const int rb = g / KC;
            if (i == nt - 1 || (g + 1) / KC != rb) {
                if (!L2 && dout.on) {
                    flush_direct<WN, BN>(dout, acc[0], true, lane, mrow, nf0, rb, c, P, (long long)T, KC, R, B, n0, blockIdx.y,
                                         gridDim.y, [] { bar_sync(ID_CONS, NC); }, &sflag, ct == 0);
                } else {
                    flush(acc[0], rb);
                }
            }
        }
        if (xend) {
            bar_sync(ID_CONS, NC);                               // x buffer (s & 1) free
            issueX(s + 2);
        }
    }
}

// direct-output buffers: per-call bf16 y and fp32 slots, persistent self-resetting counters
static torch::Tensor direct_cnt(int n, const torch::Tensor& like) {
    static torch::Tensor cnt;
    if (!cnt.defined() || cnt.numel() < n || cnt.device() != like.device())
        cnt = torch::zeros({std::max(n, 1 << 16)}, like.options().dtype(torch::kInt32));
    return cnt;
}

template <int NF, int S, int FMT, int NPW = 8, int NCW = 4, int NA = 3, int PH = 1, int MB = 1, int CL = 0, int RG = 0, int RC = 0, bool DUAL = false>
static void launch_wp(torch::Tensor& blob, torch::Tensor& toff, torch::Tensor& x, torch::Tensor& y,
                      torch::Tensor* y16out,
                      int R, int C, int B, int KC, int ctas_per_sm, int maxt, int abl, const uint8_t* cb) {
    auto kern = d4wp_kernel<NF, S, FMT, NPW, NCW, NA, PH, MB, CL, RG, RC, DUAL>;
    constexpr int NTH = (NPW + NCW) * 32;
    constexpr int BN = NF * 8;
    static int maxsm = 0, nsm = 0;
    if (!maxsm) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncAttributes fa;
        cudaFuncGetAttributes(&fa, kern);
        maxsm -= (int)fa.sharedSizeBytes;
        const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, maxsm);
        if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "d4tc: cudaFuncSetAttribute failed: ", cudaGetErrorString(e), " ", maxsm); }
    }
    const int T = (R / BM) * KC;
    const int nb = (B + BN - 1) / BN;
    const int pmin = std::max(1, nsm / nb);
    const int run = (T + pmin - 1) / pmin + 2;
    const int smem = 128 + NA * BM * 64 * 2 + S * maxt + 2 * BN * 128 + 4 * (run + 1);
    TORCH_CHECK(smem <= maxsm, "d4tc: shared memory request too large: ", smem, " > ", maxsm);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NTH, smem);
    occ = std::max(1, std::min(occ, ctas_per_sm));
    const int P = std::min(T, std::max(pmin, nsm * occ / nb));
    const dim3 grid(P, nb);
    DirectOut d{nullptr, nullptr, nullptr, 0};
    torch::Tensor ws;
    if (y16out) {
        *y16out = torch::empty({B, R}, x.options());
        ws = torch::empty({(long long)P * nb * 2 * PH * BM * BN}, x.options().dtype(torch::kFloat32));
        torch::Tensor cnt = direct_cnt((R / BM) * nb, x);
        d = DirectOut{reinterpret_cast<__nv_bfloat16*>(y16out->data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>(), 1};
    }
    kern<<<grid, NTH, smem, at::cuda::getCurrentCUDAStream()>>>(
        blob.data_ptr<uint8_t>(), toff.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), y.data_ptr<float>(),
        R, C, B, KC, T, maxt, abl, cb, d);
}

template <int NF, int S, int FMT, int PH = 1>
static void launch_ps(torch::Tensor& blob, torch::Tensor& toff, torch::Tensor& x, torch::Tensor& y,
                      torch::Tensor* y16out,
                      int R, int C, int B, int KC, int ctas_per_sm, int maxt, int abl, const uint8_t* cb) {
    auto kern = d4ps_kernel<NF, S, FMT, PH>;
    constexpr int BN = NF * 8;
    static int maxsm = 0, nsm = 0;
    if (!maxsm) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncAttributes fa;
        cudaFuncGetAttributes(&fa, kern);
        maxsm -= (int)fa.sharedSizeBytes;                               // static shared memory (codebook)
        const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, maxsm);
        if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "d4tc: cudaFuncSetAttribute failed: ", cudaGetErrorString(e), " ", maxsm); }
    }
    const int T = (R / BM) * KC;
    const int nb = (B + BN - 1) / BN;
    const int pmin = std::max(1, nsm / nb);
    const int run = (T + pmin - 1) / pmin + 2;                       // longest run any CTA can get
    const int smem = 128 + 2 * BM * 64 * 2 + S * (maxt + BN * 128) + 4 * (run + 1);
    TORCH_CHECK(smem <= maxsm, "d4tc: shared memory request too large: ", smem, " > ", maxsm);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    occ = std::max(1, std::min(occ, ctas_per_sm));
    const int P = std::min(T, std::max(pmin, nsm * occ / nb));
    const dim3 grid(P, nb);
    DirectOut d{nullptr, nullptr, nullptr, 0};
    torch::Tensor ws;
    if (y16out) {
        *y16out = torch::empty({B, R}, x.options());
        ws = torch::empty({(long long)P * nb * 2 * BM * BN}, x.options().dtype(torch::kFloat32));
        torch::Tensor cnt = direct_cnt((R / BM) * nb, x);
        d = DirectOut{reinterpret_cast<__nv_bfloat16*>(y16out->data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>(), 1};
    }
    kern<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        blob.data_ptr<uint8_t>(), toff.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), y.data_ptr<float>(),
        R, C, B, KC, T, maxt, abl, cb, d);
}

// =============================================================================================
// Register-decode kernel (banded DELTA4-E, Delta4EBanded): no dense tile in shared memory.
// Per tile, warp w owns band w&3 (16 rows = its MMA rows):
//   1. decode the band's delta positions (8 elements / lane, one shuffle prefix sum per 256)
//      and set one bit per element in a private 1024-bit band bitmap (shared, 128 B / warp)
//   2. exclusive prefix popcount over the 32 bitmap words
//   3. each lane gathers the 32 values it owns in the m16n8k16 A-fragment layout:
//        rank = prefix[word] + popc(word & below), value = words[band start + rank]
//   4. mma straight from registers; exact patches (exponents outside the codebook) are applied
//      by the owning lane.
// Streaming, x tiles, persistent runs and atomics as in d4ps_kernel; one block barrier per tile.
// =============================================================================================
__device__ __forceinline__ uint32_t dec_e16(uint32_t w, const uint16_t* cbx) {
    const uint32_t ix = (w >> 7) & 15u;
    return ix == 15u ? 0u : (((w & 0x800u) << 4) | cbx[ix] | (w & 0x7fu));
}

__device__ __forceinline__ void band_frags(const uint8_t* st, int band, int lane, uint32_t* bm, int* wp,
                                           const uint16_t* cbx, uint32_t (&a)[4][4], bool skip_gather = false) {
    const short* hdr = reinterpret_cast<const short*>(st);
    const int b0 = band ? hdr[16 + band - 1] : 0, b1 = hdr[16 + band];
    const uint16_t* words = reinterpret_cast<const uint16_t*>(st + 48);
    const int bbase = band * 1024;
    bm[lane] = 0u;
    __syncwarp();
    for (int j = 0; b0 + 256 * j < b1; ++j) {
        const int e0 = b0 + 256 * j + lane * 8;
        const bool in = e0 < b1;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (in) v = *reinterpret_cast<const uint4*>(words + e0);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int nsum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) nsum += (w[k >> 1] >> ((k & 1) * 16 + 12)) & 15u;
        const int loc = in ? 8 + nsum : 0;
        int sc = loc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += t; }
        int pos = hdr[4 * band + j] + sc - loc;
        if (in) {
            // merge this lane's 8 bits per bitmap word locally; one atomicOr per word touched
            int cw = -1;
            uint32_t cm = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                pos += ((w[k >> 1] >> ((k & 1) * 16 + 12)) & 15u) + 1;
                const int bp = pos - bbase;
                if (bp < 1024) {
                    const int wi = bp >> 5;
                    if (wi != cw) { if (cw >= 0) atomicOr(bm + cw, cm); cw = wi; cm = 0u; }
                    cm |= 1u << (bp & 31);
                }
            }
            if (cw >= 0) atomicOr(bm + cw, cm);
        }
    }
    __syncwarp();
    {
        const int c = __popc(bm[lane]);
        int inc = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL, inc, o); if (lane >= o) inc += t; }
        wp[lane] = inc - c;
    }
    __syncwarp();
    if (skip_gather) {
        #pragma unroll
        for (int q = 0; q < 16; ++q) a[q >> 2][q & 3] = wp[q] + bm[q];
        return;
    }
    const int g = lane >> 2, tq = lane & 3;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int bp = (g + 8 * h) * 64 + ks * 16 + c2 * 8 + 2 * tq;
                const uint32_t word = bm[bp >> 5];
                const int bit = bp & 31;
                int r = wp[bp >> 5] + __popc(word & ((1u << bit) - 1u));
                uint32_t lo = 0u, hi = 0u;
                if ((word >> bit) & 1u) { lo = dec_e16(words[b0 + r], cbx); ++r; }
                if ((word >> (bit + 1)) & 1u) hi = dec_e16(words[b0 + r], cbx);
                a[ks][h + 2 * c2] = lo | (hi << 16);
            }
    // exact patches: nonzeros whose exponent is not in the codebook (rare)
    const int npad = hdr[20], nexc = hdr[21];
    if (nexc) {
        const uint32_t* ex = reinterpret_cast<const uint32_t*>(st + 48 + npad * 2);
        for (int jx = 0; jx < nexc; ++jx) {
            const uint32_t p = ex[jx];
            const int bp = (int)(p >> 16) - bbase;
            if (bp < 0 || bp >= 1024) continue;
            const int rr = bp >> 6, col = bp & 63;
            if ((((rr & 7) << 2) | ((col & 7) >> 1)) != lane) continue;
            const int q = (col >> 4) * 4 + (rr >> 3) + 2 * ((col >> 3) & 1);
            const uint32_t val = p & 0xffffu, sh = (col & 1) * 16;
            #pragma unroll
            for (int qq = 0; qq < 16; ++qq)
                if (qq == q) a[qq >> 2][qq & 3] = (a[qq >> 2][qq & 3] & ~(0xffffu << sh)) | (val << sh);
        }
    }
}

template <int NF, int S, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
d4rg_kernel(const uint8_t* __restrict__ blob, const int* __restrict__ toff,
            const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
            int R, int C, int B, int KC, int T, int maxt, int abl, const uint8_t* __restrict__ cb) {
    constexpr int NT = WARPS * 32;
    constexpr int BN = NF * 8;
    constexpr bool SPLITN = WARPS == 8;                  // 8 warps: 4 bands x 2 token halves
    constexpr int WN = SPLITN ? NF / 2 : NF;
    static_assert(!SPLITN || NF >= 2, "8 warps need >= 16 tokens");
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ uint16_t cbx[16];
    uint64_t* mb = reinterpret_cast<uint64_t*>(sm);
    const int SB = maxt + BN * 128;
    uint8_t* st0 = sm + 128;
    uint8_t* scratch = st0 + S * SB;                     // per warp: 32 bitmap words + 32 prefix ints
    int* tsm = reinterpret_cast<int*>(scratch + WARPS * 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t* bm = reinterpret_cast<uint32_t*>(scratch + warp * 256);
    int* wp = reinterpret_cast<int*>(scratch + warp * 256 + 128);
    const int n0 = blockIdx.y * BN;
    const int P = gridDim.x, c = blockIdx.x;
    const int g0 = (int)((long long)T * c / P), g1 = (int)((long long)T * (c + 1) / P), nt = g1 - g0;
    if (nt <= 0) return;
    const int band = warp & 3;
    const int nf0 = SPLITN ? (warp >> 2) * WN : 0;

    if (tid < 16) cbx[tid] = (uint16_t)cb[tid] << 7;
    for (int j = tid; j <= nt; j += NT) tsm[j] = toff[g0 + j];
    if (tid == 0) {
        for (int s = 0; s < S; ++s) mb_init(mb + s);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    uint64_t pw;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    auto issue = [&](int i) {
        if (i < nt) {
            const int g = g0 + i, kc = g % KC;
            uint8_t* st = st0 + (i % S) * SB;
            if (tid == 0) {
                const int o = tsm[i], wb = (tsm[i + 1] - o) * 16;
                mb_expect(mb + (i % S), wb);
                bulk(st, blob + (size_t)o * 16, wb, mb + (i % S), pw);
            }
            if (!(abl & 4)) {
                __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(st + maxt);
                for (int j = tid; j < BN * 8; j += NT) {
                    const int n = j >> 3, cc = j & 7, tok = n0 + n;
                    const bool ok = tok < B;
                    cp16(xs + n * 64 + ((cc ^ n) & 7) * 8, x + (size_t)(ok ? tok : 0) * C + kc * BK + cc * 8, ok ? 16 : 0);
                }
            }
        }
        cp_commit();
    };
    for (int i = 0; i < S; ++i) issue(i);

    float acc[WN][4];
    #pragma unroll
    for (int j = 0; j < WN; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    cp_wait<S - 1>();                                    // x of tile 0
    __syncthreads();

    for (int i = 0; i < nt; ++i) {
        const int g = g0 + i, rb = g / KC;
        mb_wait(mb + (i % S), (i / S) & 1);
        const uint8_t* st = st0 + (i % S) * SB;
        uint32_t a[4][4];
        if (!(abl & 1)) band_frags(st, band, lane, bm, wp, cbx, a, abl & 8);
        else {
            #pragma unroll
            for (int q = 0; q < 16; ++q) a[q >> 2][q & 3] = 0u;
        }
        const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(st + maxt);
        if (!(abl & 2)) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if constexpr (WN == 1) {
                    uint32_t b0, b1;
                    { const int n = nf0 * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                      ldsm2(b0, b1, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                    mma(acc[0], a[ks][0], a[ks][1], a[ks][2], a[ks][3], b0, b1);
                } else {
                    #pragma unroll
                    for (int j = 0; j < WN; j += 2) {
                        uint32_t b0, b1, b2, b3;
                        { const int n = (nf0 + j + (lane >> 4)) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                          ldsm4(b0, b1, b2, b3, xs + n * 64 + ((ch ^ n) & 7) * 8); }
                        mma(acc[j], a[ks][0], a[ks][1], a[ks][2], a[ks][3], b0, b1);
                        mma(acc[j + 1], a[ks][0], a[ks][1], a[ks][2], a[ks][3], b2, b3);
                    }
                }
            }
        }
        if (i == nt - 1 || (g + 1) / KC != rb) {
            const int gq = lane >> 2, tq = lane & 3;
            const int r0 = rb * BM + band * 16 + gq;
            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int n = n0 + (nf0 + j) * 8 + tq * 2;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = r0 + (q >> 1) * 8, tok = n + (q & 1);
                    if (tok < B && row < R) atomicAdd(y + (size_t)tok * R + row, acc[j][q]);
                    acc[j][q] = 0.f;
                }
            }
        }
        cp_wait<S - 2>();                                // x of tile i + 1 (this thread's copies)
        __syncthreads();                                 // stage i consumed by all; x(i + 1) visible
        if (tid == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        issue(i + S);
    }
}

template <int NF, int S, int WARPS>
static void launch_rg(torch::Tensor& blob, torch::Tensor& toff, torch::Tensor& x, torch::Tensor& y,
                      int R, int C, int B, int KC, int ctas_per_sm, int maxt, int abl, const uint8_t* cb) {
    auto kern = d4rg_kernel<NF, S, WARPS>;
    constexpr int BN = NF * 8;
    static int maxsm = 0, nsm = 0;
    if (!maxsm) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncAttributes fa;
        cudaFuncGetAttributes(&fa, kern);
        maxsm -= (int)fa.sharedSizeBytes;
        const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, maxsm);
        if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "d4tc: cudaFuncSetAttribute failed: ", cudaGetErrorString(e), " ", maxsm); }
    }
    const int T = (R / BM) * KC;
    const int nb = (B + BN - 1) / BN;
    const int pmin = std::max(1, nsm / nb);
    const int run = (T + pmin - 1) / pmin + 2;
    const int smem = 128 + S * (maxt + BN * 128) + WARPS * 256 + 4 * (run + 1);
    TORCH_CHECK(smem <= maxsm, "d4tc: shared memory request too large: ", smem, " > ", maxsm);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, WARPS * 32, smem);
    occ = std::max(1, std::min(occ, ctas_per_sm));
    const int P = std::max(pmin, std::min(T, nsm * occ / nb));
    const dim3 grid(P, nb);
    kern<<<grid, WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        blob.data_ptr<uint8_t>(), toff.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), y.data_ptr<float>(),
        R, C, B, KC, T, maxt, abl, cb);
}

template <int NF, int S, int WMF>
static void launch_ws(torch::Tensor& blob, torch::Tensor& toff, torch::Tensor& x, torch::Tensor& y,
                      int R, int C, int B, int KC, int kps, int ks, int maxt, int abl) {
    auto kern = d4ws_kernel<NF, S, WMF>;
    constexpr int BN = NF * 8;
    TORCH_CHECK(R % 128 == 0, "d4tc warp-specialized: R must be a multiple of 128");
    const int smem = 2 * 128 * XS * 2 + S * (2 * maxt + BN * XS * 2);
    static int set = 0, maxsm = 0;
    if (!maxsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev); }
    TORCH_CHECK(smem <= maxsm, "d4tc: shared memory request too large: ", smem, " > ", maxsm);
    if (smem > set) {
        TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "d4tc: cudaFuncSetAttribute failed");
        set = smem;
    }
    const dim3 grid((B + BN - 1) / BN, R / 128, ks);
    kern<<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(
        blob.data_ptr<uint8_t>(), toff.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), y.data_ptr<float>(),
        R, C, B, KC, kps, maxt, ks > 1, abl);
}

template <int NF, int S, int WARPS>
static void launch(torch::Tensor& blob, torch::Tensor& toff, torch::Tensor& x, torch::Tensor& y,
                   int R, int C, int B, int KC, int kps, int ks, int maxt, int abl) {
    auto kern = d4tc_kernel<NF, S, WARPS>;
    constexpr int BN = NF * 8;
    const int smem = 2 * BM * XS * 2 + S * (maxt + BN * XS * 2);
    static int set = 0, maxsm = 0;
    if (!maxsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev); }
    TORCH_CHECK(smem <= maxsm, "d4tc: shared memory request too large: ", smem, " > ", maxsm);
    if (smem > set) {
        TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "d4tc: cudaFuncSetAttribute failed");
        set = smem;
    }
    const dim3 grid((B + BN - 1) / BN, R / BM, ks);
    kern<<<grid, WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        blob.data_ptr<uint8_t>(), toff.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), y.data_ptr<float>(),
        R, C, B, KC, kps, maxt, ks > 1, abl);
}

// cfg = NF * 100 + S * 10 + (WARPS == 8)
torch::Tensor d4tc_mm(torch::Tensor blob, torch::Tensor toff, torch::Tensor x, int64_t R, int64_t maxt,
                      int64_t ksplit, int64_t cfg, int64_t abl, torch::Tensor cb) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous());
    const int B = x.size(0), C = x.size(1);
    TORCH_CHECK(C % 64 == 0 && R % 64 == 0, "d4tc: R and C must be multiples of 64");
    const int KC = C / 64;
    const int kps = (KC + ksplit - 1) / ksplit;
    const int ks = (KC + kps - 1) / kps;
    const bool direct = (cfg >= 75000 && cfg < 76000) || (cfg >= 85000 && cfg < 86000);
    auto y = direct ? torch::empty({0}, x.options().dtype(torch::kFloat32))
           : ks > 1 ? torch::zeros({B, R}, x.options().dtype(torch::kFloat32))
                    : torch::empty({B, R}, x.options().dtype(torch::kFloat32));
    const int r = (int)R, mt = (int)maxt;
    switch (cfg) {
#define L(NF, S, W8) case NF * 100 + S * 10 + W8: launch<NF, S, W8 ? 8 : 4>(blob, toff, x, y, r, C, B, KC, kps, ks, mt, (int)abl); break;
        L(1, 3, 0) L(1, 4, 1) L(2, 3, 0) L(2, 4, 1) L(4, 3, 0) L(4, 3, 1) L(8, 3, 0) L(8, 3, 1)
        L(16, 2, 1) L(16, 3, 1) L(32, 2, 1) L(4, 2, 1) L(8, 2, 1)
#undef L
// warp-specialized: cfg = 10000 + NF * 100 + S * 10 + WMF
#define W(NF, S, M) case 10000 + NF * 100 + S * 10 + M: launch_ws<NF, S, M>(blob, toff, x, y, r, C, B, KC, kps, ks, mt, (int)abl); break;
#ifdef D4TC_ALL   // dead-end kernels (DELTA4E.md 5.12, 5.13, 5.14): compile with -DD4TC_ALL
        W(1, 3, 1) W(2, 3, 1) W(4, 3, 2) W(8, 3, 2) W(8, 2, 2) W(16, 2, 2) W(16, 2, 1)
#endif
#undef W
// persistent TMA stream: cfg = 20000 + NF * 100 + S * 10 + max CTAs per SM; y must start at zero
#define P(NF, S, O) case 20000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 0>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, nullptr); break;
        P(1, 4, 2) P(1, 3, 3) P(2, 4, 2) P(2, 3, 3) P(4, 3, 2) P(4, 2, 2) P(8, 2, 2) P(8, 3, 1)
#undef P
// same kernel, DELTA4-E format (cb = 16-entry exponent codebook): cfg = 30000 + ...
#define Q(NF, S, O) case 30000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 1>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        Q(1, 4, 2) Q(1, 3, 3) Q(2, 4, 2) Q(2, 3, 3) Q(4, 3, 2) Q(4, 2, 2) Q(8, 2, 2) Q(8, 3, 1)
#undef Q
// same kernel, DELTA4-E2 (2-bit codes + 12-bit values): cfg = 50000 + ...
#define E2(NF, S, O) case 50000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // dead-end kernels (DELTA4E.md 5.12, 5.13, 5.14): compile with -DD4TC_ALL
        E2(1, 4, 2) E2(1, 3, 3) E2(2, 4, 2) E2(2, 3, 3) E2(4, 3, 2) E2(4, 2, 2) E2(8, 2, 2) E2(8, 3, 1)
#endif
#undef E2
// warp-specialized persistent: cfg = 70000 + FMT * 1000 + NF * 100 + S * 10 + max CTAs per SM
#define WP(F, NF, S, O) case 70000 + F * 1000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, F>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        WP(0, 1, 4, 2) WP(0, 2, 4, 2) WP(0, 4, 4, 2) WP(0, 8, 4, 1) WP(0, 8, 3, 2)
        WP(1, 1, 4, 2) WP(1, 2, 4, 2) WP(1, 4, 4, 2) WP(1, 8, 4, 1) WP(1, 8, 3, 2)
        WP(4, 1, 4, 2) WP(4, 2, 4, 2) WP(4, 4, 4, 2) WP(4, 8, 4, 1) WP(4, 8, 3, 2)
#undef WP
// warp-specialized, fast format, tunable groups: cfg = 90000 + NF*100 + S*10 + (12 producers ? 1 : 0) + (8 consumers ? 2 : 0)
#define WQ(NF, S, NPW, NCW) case 90000 + NF * 100 + S * 10 + (NPW == 12) + 2 * (NCW == 8): y.zero_(); launch_wp<NF, S, 4, NPW, NCW>(blob, toff, x, y, nullptr, r, C, B, KC, 1, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // tunable groups: never better than 8P/4C (DELTA4E.md 5.15)
        WQ(2, 4, 12, 4) WQ(4, 4, 12, 4) WQ(4, 4, 8, 8) WQ(4, 4, 12, 8) WQ(8, 4, 12, 4) WQ(8, 4, 8, 8) WQ(8, 3, 8, 8) WQ(8, 4, 12, 8)
#endif
#undef WQ
// warp-specialized, fast format, ring of 2 dense tiles (smaller shared memory -> 2 CTAs / SM): cfg 76000 + ...
#define W2(NF, S, O) case 76000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 4, 8, 4, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL
        W2(1, 4, 2) W2(2, 4, 2) W2(4, 3, 2) W2(4, 4, 2) W2(8, 2, 2) W2(8, 3, 2) W2(8, 3, 1)
#endif
#undef W2
// fast2 word layout (FMT 5): persistent 81000 + ..., warp-specialized (8P/4C, 3 buffers) 77000 + ...
#define P5(NF, S, O) case 81000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 5>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        P5(1, 4, 2) P5(1, 3, 3) P5(2, 4, 2) P5(2, 3, 3) P5(4, 3, 2) P5(8, 2, 2)
#undef P5
#define W5(NF, S, O) case 77000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 5>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        W5(1, 4, 2) W5(2, 4, 2) W5(4, 4, 2) W5(8, 4, 1) W5(8, 3, 2)
#undef W5
// fast2, warp-specialized, paired row blocks (Delta4EFast2(W, pair=True)): 78000 + NF*100 + S*10 + O
#define WR(NF, S, O) case 78000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 5, 8, 4, 3, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#define WR8(NF, S, O) case 79000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 5, 8, 8, 3, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        WR(2, 4, 2) WR(4, 4, 2) WR(4, 3, 2) WR(8, 4, 1) WR(8, 3, 2) WR(8, 3, 1) WR8(4, 4, 2) WR8(8, 4, 1) WR8(8, 3, 1)
        WR(4, 6, 1) WR(4, 8, 1) WR(8, 6, 1) WR(8, 8, 1) WR(4, 6, 2) WR(8, 6, 2) WR8(8, 6, 1) WR8(8, 8, 1)
#undef WR
#undef WR8
// fast2, paired row blocks, direct bf16 output (no zero-fill / atomics on y / cast): 200000 + (8 consumers)*1000 + NF*100 + S*10 + O
#define WRD(NCW, NF, S, O) case 200000 + (NCW == 8) * 1000 + NF * 100 + S * 10 + O: { torch::Tensor o16; \
    launch_wp<NF, S, 5, 8, NCW, 3, 2>(blob, toff, x, y, &o16, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); return o16; }
#ifdef D4TC_ALL   // direct output, grouped: much slower
        WRD(4, 2, 4, 2) WRD(4, 4, 4, 2) WRD(4, 8, 4, 1) WRD(8, 8, 4, 1) WRD(4, 8, 3, 2)
#endif
#undef WRD
// fast2 warp-specialized, consumer layout CL = 1 (32 x BN/2 warp tile): 220000 + PH*10000(-1) ... = 220000 + (PH==2)*10000 + NF*100 + S*10 + O
#define WL(PH, NF, S, O) case 220000 + (PH == 2) * 10000 + NF * 100 + S * 10 + O: y.zero_(); \
    launch_wp<NF, S, 5, 8, 4, 3, PH, 1, 1>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        WL(1, 8, 4, 1) WL(1, 8, 3, 1) WL(2, 8, 4, 1) WL(2, 8, 3, 1) WL(2, 8, 6, 1) WL(1, 4, 4, 2) WL(2, 4, 4, 2)
#undef WL
// same, PH = 2, CL = 1, ring of NA dense tiles: 240000 + NA*1000 + NF*100 + S*10 + O
#define WLA(NA, NF, S, O) case 240000 + NA * 1000 + NF * 100 + S * 10 + O: y.zero_(); \
    launch_wp<NF, S, 5, 8, 4, NA, 2, 1, 1>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        WLA(4, 8, 4, 1) WLA(4, 8, 6, 1) WLA(5, 8, 4, 1) WLA(5, 8, 6, 1) WLA(6, 8, 6, 1) WLA(4, 4, 4, 2) WLA(4, 4, 4, 1)
#undef WLA
// PH = 2, CL = 1, NPW producers, optional setmaxnreg (RG producer / RC consumer registers; needs sm_120a):
//   250000 + (NPW / 4) * 1000 + (RG ? 500 : 0) + NF * 100 ... encoded as 250000 + NPW*1000 + R*100 + S*10 + NF/8 (NF = 8 only)
#define WLP(NPW, R, RG, RC, S) case 250000 + NPW * 1000 + R * 100 + S * 10 + 1: y.zero_(); \
    launch_wp<8, S, 5, NPW, 4, 3, 2, 1, 1, RG, RC>(blob, toff, x, y, nullptr, r, C, B, KC, 1, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        WLP(12, 0, 0, 0, 4) WLP(16, 0, 0, 0, 4) WLP(12, 1, 72, 232, 4) WLP(16, 1, 56, 216, 4) WLP(16, 2, 64, 200, 4) WLP(12, 2, 80, 200, 4)
#undef WLP
// fast2 persistent kernel on paired row blocks (Delta4EFast2(W, pair=2)): 271000 + NF*100 + S*10 + O
#define P52(NF, S, O) case 271000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 5, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        P52(1, 4, 2) P52(1, 3, 3) P52(2, 4, 2) P52(2, 3, 3) P52(4, 3, 2)
#undef P52
// v3 decoder (DELTA4E.md 5.16, rejected): FMT 6 = XOR coding order + split chains (Delta4EFast3(W)), FMT 7 = split chains only on the
// fast2 encoding (Delta4EFast2(W, pair=2)). Paired row blocks throughout. F = 3 (FMT 6) or 4 (FMT 7):
//   persistent  F*100000 + 71000 + NF*100 + S*10 + O;  warp-spec. 8P/4C  F*100000 + 78000 + ...;
//   warp-spec. 32x32 consumer tile  F*100000 + 30000 + ...
#define V3P(F, FM, NF, S, O) case F * 100000 + 71000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, FM, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#define V3W(F, FM, NF, S, O) case F * 100000 + 78000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, FM, 8, 4, 3, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#define V3L(F, FM, NF, S, O) case F * 100000 + 30000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, FM, 8, 4, 3, 2, 1, 1>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // v3 decoder: correct but not faster (DELTA4E.md 5.16)
        V3P(3, 6, 1, 4, 2) V3P(3, 6, 1, 3, 3) V3P(3, 6, 2, 4, 2) V3P(3, 6, 2, 3, 3) V3P(3, 6, 4, 3, 2)
        V3W(3, 6, 2, 4, 2) V3W(3, 6, 4, 4, 2) V3W(3, 6, 4, 3, 2) V3W(3, 6, 8, 4, 1)
        V3L(3, 6, 8, 4, 1) V3L(3, 6, 8, 3, 1) V3L(3, 6, 8, 6, 1)
        V3P(4, 7, 1, 4, 2) V3P(4, 7, 1, 3, 3) V3P(4, 7, 2, 4, 2) V3P(4, 7, 4, 3, 2)
        V3W(4, 7, 2, 4, 2) V3W(4, 7, 4, 4, 2) V3L(4, 7, 8, 4, 1) V3L(4, 7, 8, 6, 1)
#endif
#undef V3P
#undef V3W
#undef V3L
// v4 balanced partition (FMT 8, Delta4EFast2(W, pair=2, bal=True)), DELTA4E.md 5.17:
//   571000 + NF*100 + S*10 + O persistent;  578000 + ... 8P/4C;  530000 + ... CL = 1 (32x32 consumer tile)
#define V4P(NF, S, O) case 571000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 8, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#define V4W(NF, S, O) case 578000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 8, 8, 4, 3, 2>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#define V4L(NF, S, O) case 530000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 8, 8, 4, 3, 2, 1, 1>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // v4 balanced partition: correct, not faster (DELTA4E.md 5.17)
        V4P(1, 4, 2) V4P(1, 3, 3) V4P(2, 4, 2) V4P(2, 3, 3) V4P(4, 3, 2)
        V4W(2, 4, 2) V4W(4, 4, 2) V4W(4, 3, 2) V4W(8, 4, 1)
        V4L(8, 4, 1) V4L(8, 3, 1) V4L(8, 6, 1) V4L(4, 4, 2)
#endif
#undef V4P
#undef V4W
#undef V4L
// v5 dual-tile consumer on the v2 paired encoding (Delta4EFast2(W, pair=2)), DELTA4E.md 5.18:
//   6A0000-style cfg = 630000 + NA*1000 + NF*100 + S*10 + O  (CL = 1, PH = 2, ring of NA dense tiles)
#define V5D(NA, NF, S, O) case 630000 + NA * 1000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 5, 8, 4, NA, 2, 1, 1, 0, 0, true>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        V5D(3, 8, 4, 1) V5D(4, 8, 4, 1) V5D(4, 8, 6, 1) V5D(3, 8, 3, 1) V5D(4, 4, 4, 2) V5D(3, 4, 4, 2)
#undef V5D
// v4b + v5: balanced decode partition (FMT 8, Delta4EBal(W)) with the dual-tile consumer:
//   730000 + NA*1000 + NF*100 + S*10 + O
#define V45(NA, NF, S, O) case 730000 + NA * 1000 + NF * 100 + S * 10 + O: y.zero_(); launch_wp<NF, S, 8, 8, 4, NA, 2, 1, 1, 0, 0, true>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // v4 + v5: slower than v5 alone (DELTA4E.md 5.17)
        V45(3, 8, 4, 1) V45(4, 8, 4, 1) V45(4, 8, 6, 1) V45(4, 4, 4, 2) V45(3, 4, 4, 2)
#endif
#undef V45
// fast2 persistent, direct bf16 output: 210000 + NF*100 + S*10 + O
#define PD5(NF, S, O) case 210000 + NF * 100 + S * 10 + O: { torch::Tensor o16; launch_ps<NF, S, 5>(blob, toff, x, y, &o16, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); return o16; }
#ifdef D4TC_ALL
        PD5(1, 4, 2) PD5(1, 3, 3) PD5(2, 4, 2) PD5(2, 3, 3) PD5(4, 3, 2)
#endif
#undef PD5
// generic family: 100000 + PH*10000 + G*1000 + NF*100 + S*10 + MB
//   PH = row blocks per x tile (1, 2, 4; encoder Delta4EFast2(W, pair=PH)), G: 1 = 8P/4C, 2 = 4P/4C, 3 = 8P/8C,
//   MB = min CTAs per SM (register cap via __launch_bounds__) and launch target
#define GP(G) (G == 2 ? 4 : 8)
#define GC(G) (G == 3 ? 8 : 4)
#define WM(PH, G, NF, S, MB) case 100000 + PH * 10000 + G * 1000 + NF * 100 + S * 10 + MB: y.zero_(); \
    launch_wp<NF, S, 5, GP(G), GC(G), 3, PH, MB>(blob, toff, x, y, nullptr, r, C, B, KC, MB, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // register caps (MB > 1) and groups of 4 row blocks: slower (DELTA4E.md 5.15)
        WM(1, 1, 4, 4, 2) WM(1, 1, 8, 3, 2) WM(1, 2, 4, 4, 3) WM(1, 2, 8, 3, 2) WM(1, 2, 8, 3, 3)
        WM(2, 1, 4, 4, 2) WM(2, 1, 8, 3, 2) WM(2, 2, 4, 4, 3) WM(2, 2, 8, 3, 2) WM(2, 2, 8, 3, 3) WM(2, 3, 8, 3, 2) WM(2, 3, 4, 3, 2)
        WM(4, 1, 4, 4, 1) WM(4, 1, 8, 3, 1) WM(4, 3, 8, 3, 1) WM(4, 3, 4, 4, 1) WM(4, 2, 4, 4, 2) WM(4, 3, 8, 3, 2)
#endif
#undef WM
#undef GP
#undef GC
// persistent kernel, DELTA4-E fast (FMT 4): cfg = 80000 + NF * 100 + S * 10 + O
// direct bf16 output variants (fast format): persistent 85000 + ..., warp-specialized 75000 + ...
#define PD(NF, S, O) case 85000 + NF * 100 + S * 10 + O: { torch::Tensor o16; launch_ps<NF, S, 4>(blob, toff, x, y, &o16, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); return o16; }
#ifdef D4TC_ALL   // direct bf16 output: correct but slower (DELTA4E.md 5.15)
        PD(1, 4, 2) PD(1, 3, 3) PD(2, 4, 2) PD(2, 3, 3) PD(4, 3, 2) PD(4, 2, 2) PD(8, 2, 2) PD(8, 3, 1)
#endif
#undef PD
#define WD(NF, S, O) case 75000 + NF * 100 + S * 10 + O: { torch::Tensor o16; launch_wp<NF, S, 4>(blob, toff, x, y, &o16, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); return o16; }
#ifdef D4TC_ALL
        WD(1, 4, 2) WD(2, 4, 2) WD(4, 4, 2) WD(8, 4, 1) WD(8, 3, 2)
#endif
#undef WD
#define PF(NF, S, O) case 80000 + NF * 100 + S * 10 + O: y.zero_(); launch_ps<NF, S, 4>(blob, toff, x, y, nullptr, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
        PF(1, 4, 2) PF(1, 3, 3) PF(2, 4, 2) PF(2, 3, 3) PF(4, 3, 2) PF(4, 2, 2) PF(8, 2, 2) PF(8, 3, 1)
#undef PF
// register decode (banded DELTA4-E): cfg = 40000 + W8 * 1000 + NF * 100 + S * 10 + max CTAs per SM
#define G(NF, S, W8, O) case 40000 + W8 * 1000 + NF * 100 + S * 10 + O: y.zero_(); launch_rg<NF, S, W8 ? 8 : 4>(blob, toff, x, y, r, C, B, KC, O, mt, (int)abl, cb.data_ptr<uint8_t>()); break;
#ifdef D4TC_ALL   // dead-end kernels (DELTA4E.md 5.12, 5.13, 5.14): compile with -DD4TC_ALL
        G(1, 4, 0, 3) G(1, 3, 0, 4) G(2, 4, 0, 3) G(2, 3, 1, 2) G(4, 3, 0, 2) G(4, 3, 1, 2) G(8, 2, 0, 2) G(8, 3, 0, 2) G(8, 2, 1, 2)
#endif
#undef G
        default: TORCH_CHECK(false, "d4tc: unknown cfg ", cfg);
    }
    return y;
}
"""

CPP_SRC = ("torch::Tensor d4tc_mm(torch::Tensor blob, torch::Tensor toff, torch::Tensor x, int64_t R, int64_t maxt,"
           " int64_t ksplit, int64_t cfg, int64_t abl, torch::Tensor cb);")

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"   # setmaxnreg needs sm_120a
        full = os.environ.get("D4TC_ALL") == "1"     # also compile the rejected kernels (DELTA4E.md 5.9, ALL)
        build = "/data/tmp/torch_ext/d4tc" + ("_all" if full else "")
        os.makedirs(build, exist_ok=True)
        _ext = load_inline("d4tc_ext", CPP_SRC, cuda_sources=CUDA_SRC, functions=["d4tc_mm"],
                           extra_cuda_cflags=["-O3", "-lineinfo"] + (["-DD4TC_ALL"] if full else []),
                           build_directory=build, verbose=False)
    return _ext


class Delta4Tiled:
    """R x C bf16 matrix in tiled DELTA4 form, on the GPU."""

    def __init__(self, W):
        W = W.to("cuda", torch.bfloat16).contiguous()
        R, C = W.shape
        assert R % BM == 0 and C % BK == 0, "R and C must be multiples of 64"
        RB, KC = R // BM, C // BK
        T = RB * KC
        self.shape, self.RB, self.KC = (R, C), RB, KC
        V = W.view(RB, BM, KC, BK).permute(0, 2, 1, 3)           # (tile row block, k chunk, row, col)
        rb, kc, lr, lc = (V != 0).nonzero(as_tuple=True)          # tile-major, row, col order
        vals = V[rb, kc, lr, lc]
        dev = W.device
        t = rb * KC + kc
        lin = lr * BK + lc                                        # linear position inside the tile
        nnz = t.numel()
        prev = torch.full_like(lin, -1)
        if nnz:
            prev[1:] = lin[:-1]
            newt = torch.ones(nnz, dtype=torch.bool, device=dev)
            newt[1:] = t[1:] != t[:-1]
            prev[newt] = -1
        gap = lin - prev
        pads = (gap - 1) // 16
        cnt = pads + 1
        tile_n = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, cnt)
        tile_np = (tile_n + 31) // 32 * 32
        tile_bytes = 32 + tile_np * 5 // 2
        toff = torch.zeros(T + 1, dtype=torch.int64, device=dev)
        toff[1:] = torch.cumsum(tile_bytes // 16, 0)
        total = int(toff[-1]) * 16
        assert int(toff[-1]) < 2 ** 31
        buf = torch.zeros(total + 16, dtype=torch.uint8, device=dev)
        buf16 = buf.view(torch.int16)
        tb = toff[:-1] * 16                                       # byte base of each tile

        # element index (incl. padding) of each nonzero inside its tile
        e = torch.cumsum(cnt, 0) - 1
        tstart = torch.zeros(T, dtype=torch.int64, device=dev)
        tstart[1:] = torch.cumsum(tile_n, 0)[:-1]
        p = e - tstart[t]
        buf16[(tb[t] + 32) // 2 + p] = vals.view(torch.int16)

        # deltas over all padded elements: padding = 16, tail (past tile_n) = 1, nonzeros = remainder
        pstart = torch.zeros(T, dtype=torch.int64, device=dev)
        pstart[1:] = torch.cumsum(tile_np, 0)[:-1]
        nall = int(tile_np.sum())
        tj = torch.repeat_interleave(torch.arange(T, device=dev), tile_np, output_size=nall)
        local = torch.arange(nall, device=dev) - pstart[tj]
        dl = torch.where(local < tile_n[tj], 16, 1)
        dl[pstart[t] + p] = gap - 16 * pads
        nib = (dl - 1).to(torch.uint8)
        packed = nib[0::2] | (nib[1::2] << 4)
        j = torch.arange(nall // 2, device=dev)
        tj2 = tj[0::2]
        buf[tb[tj2] + 32 + tile_np[tj2] * 2 + (j - pstart[tj2] // 2)] = packed

        # checkpoints: position just before element 256*s, for s < ceil(npad / 256)
        cs = torch.cumsum(dl, 0) - dl                             # exclusive running sum of deltas
        s = torch.arange(16, device=dev)
        idx = pstart.view(T, 1) + 256 * s.view(1, 16)
        ok = 256 * s.view(1, 16) < tile_np.view(T, 1)
        ck = torch.where(ok, cs[idx.clamp(max=max(nall - 1, 0))] - cs[pstart.clamp(max=max(nall - 1, 0))].view(T, 1) - 1, -1) if nall else \
            torch.full((T, 16), -1, dtype=torch.int64, device=dev)
        buf16[(tb.view(T, 1) // 2 + s.view(1, 16)).reshape(-1)] = ck.reshape(-1).to(torch.int16)

        self.blob, self.toff = buf, toff.to(torch.int32)
        self.cb = torch.zeros(16, dtype=torch.uint8, device=dev)
        self.maxt = int(tile_bytes.max())
        self.nnz, self.padded = nnz, int(tile_n.sum())
        self.bytes = total + 4 * (T + 1)

    def effd(self):
        R, C = self.shape
        return self.bytes / (R * C * 2)

    def mm(self, x, cfg=None, ksplit=None, out_dtype=torch.bfloat16, abl=0):
        """x [B, C] bf16 -> [B, R] (= x @ W^T)."""
        x = x.contiguous()
        B = x.shape[0]
        if cfg is None or ksplit is None:
            c, k = pick(self.RB, self.KC, B)
            cfg = c if cfg is None else cfg
            ksplit = k if ksplit is None else ksplit
        y = ext().d4tc_mm(self.blob, self.toff, x, self.shape[0], self.maxt, ksplit, cfg, abl, self.cb)
        return y if y.dtype == out_dtype else y.to(out_dtype)


class Delta4ETiled(Delta4Tiled):
    """DELTA4-E: tiled DELTA4 with a lossless exponent codebook. Every element (nonzero or padding)
    is one 16-bit word [delta-1 : 4][sign : 1][exponent index : 4][mantissa : 7]. The matrix keeps
    the 15 most frequent bf16 exponents (indices 0-14); index 15 = "no value here" (padding, tail,
    or a nonzero whose exponent is not in the table: those are stored exactly per tile as
    (position << 16 | bf16 bits) patches). Exact for every matrix.
    Tile blob: [16 x int16 checkpoints, int16 npad, int16 nexc, pad -> 48 B][npad x uint16][nexc x uint32].
    Run with the persistent kernel's FMT=1 configs (cfg 30000 + ...)."""

    def __init__(self, W):
        W = W.to("cuda", torch.bfloat16).contiguous()
        R, C = W.shape
        assert R % BM == 0 and C % BK == 0, "R and C must be multiples of 64"
        RB, KC = R // BM, C // BK
        T = RB * KC
        self.shape, self.RB, self.KC = (R, C), RB, KC
        dev = W.device
        V = W.view(RB, BM, KC, BK).permute(0, 2, 1, 3)
        rb, kc, lr, lc = (V != 0).nonzero(as_tuple=True)
        bits = V[rb, kc, lr, lc].view(torch.int16).to(torch.int32) & 0xFFFF
        sign, expo, mant = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
        hist = torch.bincount(expo, minlength=256)
        order = torch.argsort(hist, descending=True)
        k = int(min(15, int((hist > 0).sum())))
        cb = torch.zeros(16, dtype=torch.int64, device=dev)
        cb[:k] = order[:k]
        lut = torch.full((256,), 15, dtype=torch.int64, device=dev)
        lut[order[:k]] = torch.arange(k, device=dev)
        idx = lut[expo]
        isexc = idx == 15

        t = rb * KC + kc
        lin = lr * BK + lc
        nnz = t.numel()
        prev = torch.full_like(lin, -1)
        if nnz:
            prev[1:] = lin[:-1]
            newt = torch.ones(nnz, dtype=torch.bool, device=dev)
            newt[1:] = t[1:] != t[:-1]
            prev[newt] = -1
        gap = lin - prev
        pads = (gap - 1) // 16
        cnt = pads + 1
        tile_n = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, cnt)
        tile_np = (tile_n + 7) // 8 * 8
        tile_x = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, isexc.long())
        assert int(tile_np.max()) < 2 ** 15 and int(tile_x.max()) < 2 ** 15
        tile_bytes = (48 + tile_np * 2 + tile_x * 4 + 15) // 16 * 16
        toff = torch.zeros(T + 1, dtype=torch.int64, device=dev)
        toff[1:] = torch.cumsum(tile_bytes // 16, 0)
        total = int(toff[-1]) * 16
        assert int(toff[-1]) < 2 ** 31
        buf = torch.zeros(total + 16, dtype=torch.uint8, device=dev)
        buf16 = buf.view(torch.int16)
        buf32 = buf.view(torch.int32)
        tb = toff[:-1] * 16

        e = torch.cumsum(cnt, 0) - 1
        tstart = torch.zeros(T, dtype=torch.int64, device=dev)
        tstart[1:] = torch.cumsum(tile_n, 0)[:-1]
        p = e - tstart[t]

        pstart = torch.zeros(T, dtype=torch.int64, device=dev)
        pstart[1:] = torch.cumsum(tile_np, 0)[:-1]
        nall = int(tile_np.sum())
        tj = torch.repeat_interleave(torch.arange(T, device=dev), tile_np, output_size=nall)
        local = torch.arange(nall, device=dev) - pstart[tj]
        dl = torch.where(local < tile_n[tj], 16, 1)
        dl[pstart[t] + p] = gap - 16 * pads
        word = ((dl - 1) << 12) | (15 << 7)                         # padding / tail / patched: no value
        word[pstart[t] + p] = ((gap - 16 * pads - 1) << 12) | (sign << 11) | (idx << 7) | mant
        word = torch.where(word >= 2 ** 15, word - 2 ** 16, word).to(torch.int16)
        buf16[(tb[tj] + 48) // 2 + local] = word

        # header: checkpoints, npad, nexc
        cs = torch.cumsum(dl, 0) - dl
        s = torch.arange(16, device=dev)
        idx2 = pstart.view(T, 1) + 256 * s.view(1, 16)
        ok = 256 * s.view(1, 16) < tile_np.view(T, 1)
        hi = max(nall - 1, 0)
        ck = torch.where(ok, cs[idx2.clamp(max=hi)] - cs[pstart.clamp(max=hi)].view(T, 1) - 1, -1) if nall else \
            torch.full((T, 16), -1, dtype=torch.int64, device=dev)
        buf16[(tb.view(T, 1) // 2 + s.view(1, 16)).reshape(-1)] = ck.reshape(-1).to(torch.int16)
        buf16[tb // 2 + 16] = tile_np.to(torch.int16)
        buf16[tb // 2 + 17] = tile_x.to(torch.int16)

        # exceptions, in tile order (nonzeros are tile-major already)
        xi = isexc.nonzero(as_tuple=True)[0]
        if xi.numel():
            xt = t[xi]
            xstart = torch.zeros(T, dtype=torch.int64, device=dev)
            xstart[1:] = torch.cumsum(tile_x, 0)[:-1]
            rank = torch.arange(xi.numel(), device=dev) - xstart[xt]
            val = (lin[xi] << 16) | bits[xi]
            val = torch.where(val >= 2 ** 31, val - 2 ** 32, val).to(torch.int32)
            buf32[(tb[xt] + 48 + tile_np[xt] * 2) // 4 + rank] = val

        self.blob, self.toff = buf, toff.to(torch.int32)
        self.cb = cb.to(torch.uint8)
        self.maxt = int(tile_bytes.max())
        self.nnz, self.padded = nnz, int(tile_n.sum())
        self.bytes = total + 4 * (T + 1) + 16
        self.nexp = int((hist > 0).sum())
        self.nexc = int(xi.numel())


class Delta4EBanded(Delta4Tiled):
    """DELTA4-E banded (for the register-decode kernel, cfg 40000 + ...). As DELTA4-E (16-bit words
    [delta-1 : 4][sign : 1][exp index : 4][mantissa : 7], 15-entry exponent codebook, index 15 = no
    value, exact patches), but each 64x64 tile is split into 4 bands of 16 rows (one per MMA warp):
      - deltas restart at every band: pos[-1] = band*1024 - 1 (pos = row*64 + col within the tile)
      - each band's element count (nonzeros + padding) is rounded up to a multiple of 8; the extra
        elements have delta 1 and no value
      - checkpoint ck[4*band + j] = position before element (band start + 256*j), -1 if unused
    Tile blob: [16 x int16 ck | int16 eb1, eb2, eb3, eb4 (band end offsets) | int16 npad | int16 nexc | 2 x int16 0]
               (48 B) [npad x uint16 words][nexc x uint32 patches (pos << 16 | bf16)]."""

    def __init__(self, W):
        W = W.to("cuda", torch.bfloat16).contiguous()
        R, C = W.shape
        assert R % BM == 0 and C % BK == 0, "R and C must be multiples of 64"
        RB, KC = R // BM, C // BK
        T = RB * KC
        self.shape, self.RB, self.KC = (R, C), RB, KC
        dev = W.device
        V = W.view(RB, BM, KC, BK).permute(0, 2, 1, 3)
        rb, kc, lr, lc = (V != 0).nonzero(as_tuple=True)
        bits = V[rb, kc, lr, lc].view(torch.int16).to(torch.int32) & 0xFFFF
        sign, expo, mant = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
        hist = torch.bincount(expo, minlength=256)
        order = torch.argsort(hist, descending=True)
        k = int(min(15, int((hist > 0).sum())))
        cb = torch.zeros(16, dtype=torch.int64, device=dev)
        cb[:k] = order[:k]
        lut = torch.full((256,), 15, dtype=torch.int64, device=dev)
        lut[order[:k]] = torch.arange(k, device=dev)
        idx = lut[expo]
        isexc = idx == 15

        t = rb * KC + kc
        band = lr // 16
        g = t * 4 + band                                         # (tile, band) group, in stream order
        lin = lr * BK + lc
        nnz = t.numel()
        prev = lin - 1
        if nnz:
            prev[1:] = lin[:-1]
            newg = torch.ones(nnz, dtype=torch.bool, device=dev)
            newg[1:] = g[1:] != g[:-1]
            prev[newg] = band[newg] * 1024 - 1
        gap = lin - prev
        pads = (gap - 1) // 16
        cnt = pads + 1
        G = T * 4
        band_n = torch.zeros(G, dtype=torch.int64, device=dev).scatter_add_(0, g, cnt)
        band_np = (band_n + 7) // 8 * 8
        assert int(band_np.max()) <= 1024
        bnp = band_np.view(T, 4)
        tile_np = bnp.sum(1)
        eb = torch.cumsum(bnp, 1)                                # band end offsets in the tile
        bstart_t = eb - bnp                                      # band start offsets in the tile
        tile_x = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, isexc.long())
        assert int(tile_np.max()) < 2 ** 15 and int(tile_x.max()) < 2 ** 15
        tile_bytes = (48 + tile_np * 2 + tile_x * 4 + 15) // 16 * 16
        toff = torch.zeros(T + 1, dtype=torch.int64, device=dev)
        toff[1:] = torch.cumsum(tile_bytes // 16, 0)
        total = int(toff[-1]) * 16
        assert int(toff[-1]) < 2 ** 31
        buf = torch.zeros(total + 16, dtype=torch.uint8, device=dev)
        buf16, buf32 = buf.view(torch.int16), buf.view(torch.int32)
        tb = toff[:-1] * 16

        # element index of each nonzero inside its band, then inside its tile
        e = torch.cumsum(cnt, 0) - 1
        gstart = torch.zeros(G, dtype=torch.int64, device=dev)
        gstart[1:] = torch.cumsum(band_n, 0)[:-1]
        pin_band = e - gstart[g]
        pin_tile = bstart_t.view(-1)[g] + pin_band

        # all padded elements: per (tile, band) region of band_np elements
        pstart = torch.zeros(T, dtype=torch.int64, device=dev)
        pstart[1:] = torch.cumsum(tile_np, 0)[:-1]
        nall = int(tile_np.sum())
        gj = torch.repeat_interleave(torch.arange(G, device=dev), band_np, output_size=nall)  # group of each element
        tj = gj // 4
        local_t = torch.arange(nall, device=dev) - pstart[tj]                                  # index in tile
        local_b = local_t - bstart_t.view(-1)[gj]                                              # index in band
        dl = torch.where(local_b < band_n[gj], 16, 1)
        gi = pstart[t] + pin_tile
        dl[gi] = gap - 16 * pads
        word = ((dl - 1) << 12) | (15 << 7)
        word[gi] = ((gap - 16 * pads - 1) << 12) | (sign << 11) | (idx << 7) | mant
        word = torch.where(word >= 2 ** 15, word - 2 ** 16, word).to(torch.int16)
        buf16[(tb[tj] + 48) // 2 + local_t] = word

        # checkpoints per band: position before element 256*j of the band
        cs = torch.cumsum(dl, 0) - dl
        hi = max(nall - 1, 0)
        gbase = (pstart.view(T, 1) + bstart_t).view(-1)                                        # global index of band start
        j = torch.arange(4, device=dev)
        idx2 = gbase.view(G, 1) + 256 * j.view(1, 4)
        ok = 256 * j.view(1, 4) < band_np.view(G, 1)
        bpos0 = (torch.arange(G, device=dev) % 4) * 1024 - 1
        ck = torch.where(ok, bpos0.view(G, 1) + cs[idx2.clamp(max=hi)] - cs[gbase.clamp(max=hi)].view(G, 1), -1) \
            if nall else torch.full((G, 4), -1, dtype=torch.int64, device=dev)
        s16 = torch.arange(16, device=dev)
        buf16[(tb.view(T, 1) // 2 + s16.view(1, 16)).reshape(-1)] = ck.view(T, 16).reshape(-1).to(torch.int16)
        for q in range(4):
            buf16[tb // 2 + 16 + q] = eb[:, q].to(torch.int16)
        buf16[tb // 2 + 20] = tile_np.to(torch.int16)
        buf16[tb // 2 + 21] = tile_x.to(torch.int16)

        xi = isexc.nonzero(as_tuple=True)[0]
        if xi.numel():
            xt = t[xi]
            xstart = torch.zeros(T, dtype=torch.int64, device=dev)
            xstart[1:] = torch.cumsum(tile_x, 0)[:-1]
            rank = torch.arange(xi.numel(), device=dev) - xstart[xt]
            val = (lin[xi] << 16) | bits[xi]
            val = torch.where(val >= 2 ** 31, val - 2 ** 32, val).to(torch.int32)
            buf32[(tb[xt] + 48 + tile_np[xt] * 2) // 4 + rank] = val

        self.blob, self.toff = buf, toff.to(torch.int32)
        self.cb = cb.to(torch.uint8)
        self.maxt = int(tile_bytes.max())
        self.nnz, self.padded = nnz, int(band_n.sum())
        self.bytes = total + 4 * (T + 1) + 16
        self.nexp = int((hist > 0).sum())
        self.nexc = int(xi.numel())


class Delta4E2Tiled(Delta4Tiled):
    """DELTA4-E2: 2-bit position codes + 12-bit values (persistent kernel FMT=2, cfg 50000 + ...).
    Positions (pos = row*64 + col in a 64x64 tile, pos[-1] = -1) are a stream of 2-bit codes:
      code c in {0,1,2}: next nonzero is c+1 positions ahead (it owns the next value slot)
      code 3          : skip 3 positions, no value (escape); also used for tail padding
      a gap g is coded as (g-1)//3 escapes followed by code (g-1)%3
    Values exist only for nonzeros, in position order: byte = sign << 7 | mantissa (7 bits),
    nibble = exponent index into the matrix codebook (15 most frequent bf16 exponents);
    index 15 = no value: the nonzero is stored as an exact patch (pos << 16 | bf16).
    Checkpoints every 512 codes s: ckpos[s] = position before code 512s, ckcnt[s] = values before it.
    Tile blob (16-byte aligned regions):
      [int16 ckpos[10], ckcnt[10], ncpad, nvpad, nexc, 0  (48 B)]
      [ncpad/4 B codes, 16 per uint32, code k in bits 2k..2k+1]   ncpad = round_up(codes, 64)
      [nvpad B value bytes][nvpad/2 B nibbles, low nibble = even] nvpad = round_up(nnz, 32)
      [nexc x uint32 patches]"""

    def __init__(self, W):
        W = W.to("cuda", torch.bfloat16).contiguous()
        R, C = W.shape
        assert R % BM == 0 and C % BK == 0, "R and C must be multiples of 64"
        RB, KC = R // BM, C // BK
        T = RB * KC
        self.shape, self.RB, self.KC = (R, C), RB, KC
        dev = W.device
        V = W.view(RB, BM, KC, BK).permute(0, 2, 1, 3)
        rb, kc, lr, lc = (V != 0).nonzero(as_tuple=True)
        bits = V[rb, kc, lr, lc].view(torch.int16).to(torch.int32) & 0xFFFF
        sign, expo, mant = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
        hist = torch.bincount(expo, minlength=256)
        order = torch.argsort(hist, descending=True)
        k = int(min(15, int((hist > 0).sum())))
        cb = torch.zeros(16, dtype=torch.int64, device=dev)
        cb[:k] = order[:k]
        lut = torch.full((256,), 15, dtype=torch.int64, device=dev)
        lut[order[:k]] = torch.arange(k, device=dev)
        idx = lut[expo]
        isexc = idx == 15

        t = rb * KC + kc
        lin = lr * BK + lc
        nnz = t.numel()
        prev = torch.full_like(lin, -1)
        if nnz:
            prev[1:] = lin[:-1]
            newt = torch.ones(nnz, dtype=torch.bool, device=dev)
            newt[1:] = t[1:] != t[:-1]
            prev[newt] = -1
        gap = lin - prev
        nesc = (gap - 1) // 3
        fcode = (gap - 1) % 3
        ncode = nesc + 1
        tile_c = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, ncode)
        tile_v = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, torch.ones_like(t))
        tile_x = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, isexc.long())
        ncpad = (tile_c + 63) // 64 * 64
        nvpad = (tile_v + 31) // 32 * 32
        assert int(ncpad.max()) <= 5120 and int(tile_x.max()) < 2 ** 15
        tile_bytes = (48 + ncpad // 4 + nvpad + nvpad // 2 + tile_x * 4 + 15) // 16 * 16
        toff = torch.zeros(T + 1, dtype=torch.int64, device=dev)
        toff[1:] = torch.cumsum(tile_bytes // 16, 0)
        total = int(toff[-1]) * 16
        assert int(toff[-1]) < 2 ** 31
        buf = torch.zeros(total + 16, dtype=torch.uint8, device=dev)
        buf16, buf32 = buf.view(torch.int16), buf.view(torch.int32)
        tb = toff[:-1] * 16

        # code stream: default 3 (escape / tail), each nonzero's final code at its own index
        cstart = torch.zeros(T, dtype=torch.int64, device=dev)       # global padded code index of tile start
        cstart[1:] = torch.cumsum(ncpad, 0)[:-1]
        tcs = torch.zeros(T, dtype=torch.int64, device=dev)          # unpadded running code index of tile start
        tcs[1:] = torch.cumsum(tile_c, 0)[:-1]
        call = int(ncpad.sum())
        code = torch.full((call,), 3, dtype=torch.int64, device=dev)
        cfin = torch.cumsum(ncode, 0) - 1 - tcs[t]                   # code index in the tile
        code[cstart[t] + cfin] = fcode
        packed = (code.view(-1, 16) << (2 * torch.arange(16, device=dev))).sum(1)
        packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32)
        tjc = torch.repeat_interleave(torch.arange(T, device=dev), ncpad // 16, output_size=call // 16)
        wl = torch.arange(call // 16, device=dev) - cstart[tjc] // 16
        buf32[(tb[tjc] + 48) // 4 + wl] = packed

        # values: rank of each nonzero inside its tile
        vs = torch.zeros(T, dtype=torch.int64, device=dev)
        vs[1:] = torch.cumsum(tile_v, 0)[:-1]
        vr = torch.arange(nnz, device=dev) - vs[t]
        vbase = tb[t] + 48 + ncpad[t] // 4
        buf[vbase + vr] = ((sign << 7) | mant).to(torch.uint8)
        nib = torch.zeros(total + 16, dtype=torch.int64, device=dev)
        nb_addr = vbase + nvpad[t] + vr // 2
        nib.scatter_add_(0, nb_addr, idx << (4 * (vr % 2)))
        sel = torch.unique(nb_addr)
        buf[sel] = nib[sel].to(torch.uint8)

        # checkpoints every 512 codes: position before, values before
        adv = torch.where(code == 3, 3, code + 1)
        isreal = (code != 3).long()
        cpos = torch.cumsum(adv, 0) - adv
        ccnt = torch.cumsum(isreal, 0) - isreal
        s = torch.arange(10, device=dev)
        i2 = cstart.view(T, 1) + 512 * s.view(1, 10)
        ok = 512 * s.view(1, 10) < ncpad.view(T, 1)
        if call:
            hi = call - 1
            i2c, c0 = i2.clamp(max=hi), cstart.clamp(max=hi)
            ckp = torch.where(ok, cpos[i2c] - cpos[c0].view(T, 1) - 1, -1)
            ckc = torch.where(ok, ccnt[i2c] - ccnt[c0].view(T, 1), 0)
        else:                                                         # all-zero matrix
            ckp = torch.full((T, 10), -1, dtype=torch.int64, device=dev)
            ckc = torch.zeros((T, 10), dtype=torch.int64, device=dev)
        s10 = torch.arange(10, device=dev).view(1, 10)
        buf16[(tb.view(T, 1) // 2 + s10).reshape(-1)] = ckp.reshape(-1).to(torch.int16)
        buf16[(tb.view(T, 1) // 2 + 10 + s10).reshape(-1)] = ckc.reshape(-1).to(torch.int16)
        buf16[tb // 2 + 20] = ncpad.to(torch.int16)
        buf16[tb // 2 + 21] = nvpad.to(torch.int16)
        buf16[tb // 2 + 22] = tile_x.to(torch.int16)

        xi = isexc.nonzero(as_tuple=True)[0]
        if xi.numel():
            xt = t[xi]
            xstart = torch.zeros(T, dtype=torch.int64, device=dev)
            xstart[1:] = torch.cumsum(tile_x, 0)[:-1]
            rank = torch.arange(xi.numel(), device=dev) - xstart[xt]
            val = (lin[xi] << 16) | bits[xi]
            val = torch.where(val >= 2 ** 31, val - 2 ** 32, val).to(torch.int32)
            buf32[(tb[xt] + 48 + ncpad[xt] // 4 + nvpad[xt] + nvpad[xt] // 2) // 4 + rank] = val

        self.blob, self.toff = buf, toff.to(torch.int32)
        self.cb = cb.to(torch.uint8)
        self.maxt = int(tile_bytes.max())
        self.nnz, self.padded = nnz, int(tile_c.sum())
        self.bytes = total + 4 * (T + 1) + 16
        self.nexp = int((hist > 0).sum())
        self.nexc = int(xi.numel())


class Delta4EFast(Delta4ETiled):
    """DELTA4-E fast (FMT 4, cfg 80000+ persistent / 74000+ warp-specialized). Identical blob layout and
    word format to DELTA4-E, two changes that make decoding cheaper:
      - positions are dense-tile shared-memory indices: pos = r*64 + (((c >> 3) ^ (r & 7)) << 3) + (c & 7)
        (the kernel's XOR-swizzled layout); nonzeros are ordered and delta-coded by this pos, so the
        decoder writes A[pos] with no address arithmetic
      - exponent codebook = contiguous window [base, base + 14] maximising coverage; index = exp - base,
        15 = patched (exact). cb[0] = base. Decode: bf16 = sign | (index + base) << 7 | mantissa."""

    def __init__(self, W, pair=False, xq=False, bal=False, device="cuda"):
        # device: where the encoder runs (default GPU). device="cpu" encodes without a GPU (tests, offline
        # encoding); the blob is identical, move it to the GPU before calling mm().
        W = W.to(device, torch.bfloat16).contiguous()
        R, C = W.shape
        assert R % BM == 0 and C % BK == 0, "R and C must be multiples of 64"
        RB, KC = R // BM, C // BK
        T = RB * KC
        self.shape, self.RB, self.KC = (R, C), RB, KC
        self.xq, self.bal = xq, bal
        PH = int(pair) + 1 if isinstance(pair, bool) else int(pair)   # row blocks per x tile
        assert PH in (1, 2, 4) and RB % PH == 0, "row-block grouping needs RB divisible by the group size"
        self.pair = PH
        dev = W.device
        V = W.view(RB, BM, KC, BK).permute(0, 2, 1, 3)
        rb, kc, lr, lc = (V != 0).nonzero(as_tuple=True)
        # tile order: (rb, kc), or with pair=True (rb // 2, kc, rb % 2) so one x tile serves two tiles
        t = (rb // PH) * (PH * KC) + kc * PH + rb % PH
        lin = lr * BK + ((((lc >> 3) ^ (lr & 7)) & 7) << 3) + (lc & 7)       # swizzled dense-tile index
        # xq (v3): delta-code the XOR-permuted index q = lin ^ ((lin >> 5) & 0x3e) (an involution; the decoder
        # stores at pos = q ^ ((q >> 5) & 0x3e)), so simultaneous stores of a warp fall in different banks
        code = lin ^ ((lin >> 5) & 0x3E) if xq else lin
        order = torch.argsort(t * 4096 + code)
        rb, kc, lr, lc, t, lin, code = rb[order], kc[order], lr[order], lc[order], t[order], lin[order], code[order]
        bits = V[rb, kc, lr, lc].view(torch.int16).to(torch.int32) & 0xFFFF
        sign, expo, mant = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
        hist = torch.bincount(expo, minlength=256)
        win = torch.stack([hist[b:b + 15].sum() if b + 15 <= 256 else hist[b:].sum() for b in range(256)])
        base = int(torch.argmax(win))
        idx = expo - base
        isexc = (idx < 0) | (idx > 14)
        idx = torch.where(isexc, 15, idx)
        cb = torch.zeros(16, dtype=torch.int64, device=dev)
        cb[0] = base

        nnz = t.numel()
        prev = torch.full_like(code, -1)
        if nnz:
            prev[1:] = code[:-1]
            newt = torch.ones(nnz, dtype=torch.bool, device=dev)
            newt[1:] = t[1:] != t[:-1]
            prev[newt] = -1
        gap = code - prev
        pads = (gap - 1) // 16
        cnt = pads + 1
        tile_n = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, cnt)
        tile_np = (tile_n + 7) // 8 * 8
        tile_x = torch.zeros(T, dtype=torch.int64, device=dev).scatter_add_(0, t, isexc.long())
        assert int(tile_np.max()) < 2 ** 15 and int(tile_x.max()) < 2 ** 15
        tile_bytes = (48 + tile_np * 2 + tile_x * 4 + 15) // 16 * 16
        toff = torch.zeros(T + 1, dtype=torch.int64, device=dev)
        toff[1:] = torch.cumsum(tile_bytes // 16, 0)
        total = int(toff[-1]) * 16
        assert int(toff[-1]) < 2 ** 31
        buf = torch.zeros(total + 16, dtype=torch.uint8, device=dev)
        buf16, buf32 = buf.view(torch.int16), buf.view(torch.int32)
        tb = toff[:-1] * 16
        e = torch.cumsum(cnt, 0) - 1
        tstart = torch.zeros(T, dtype=torch.int64, device=dev)
        tstart[1:] = torch.cumsum(tile_n, 0)[:-1]
        p = e - tstart[t]
        pstart = torch.zeros(T, dtype=torch.int64, device=dev)
        pstart[1:] = torch.cumsum(tile_np, 0)[:-1]
        nall = int(tile_np.sum())
        tj = torch.repeat_interleave(torch.arange(T, device=dev), tile_np, output_size=nall)
        local = torch.arange(nall, device=dev) - pstart[tj]
        dl = torch.where(local < tile_n[tj], 16, 1)
        dl[pstart[t] + p] = gap - 16 * pads
        word = ((dl - 1) << 12) | (15 << 7)
        word[pstart[t] + p] = ((gap - 16 * pads - 1) << 12) | (sign << 11) | (idx << 7) | mant
        word = torch.where(word >= 2 ** 15, word - 2 ** 16, word).to(torch.int16)
        buf16[(tb[tj] + 48) // 2 + local] = word
        cs = torch.cumsum(dl, 0) - dl
        s16 = torch.arange(16, device=dev)
        if bal:   # v4: run length e per tile (even, 8 warps x 32 lanes x e >= npad); checkpoints at 32*e*w, w < 8
            ebal = torch.clamp(2 * ((tile_np + 511) // 512), min=2)
            stp = (32 * ebal).view(T, 1) * s16.view(1, 16)
            idx2 = pstart.view(T, 1) + stp
            ok = (stp < tile_np.view(T, 1)) & (s16.view(1, 16) < 8)
        else:
            idx2 = pstart.view(T, 1) + 256 * s16.view(1, 16)
            ok = 256 * s16.view(1, 16) < tile_np.view(T, 1)
        hi = max(nall - 1, 0)
        ck = torch.where(ok, cs[idx2.clamp(max=hi)] - cs[pstart.clamp(max=hi)].view(T, 1) - 1, -1) if nall else \
            torch.full((T, 16), -1, dtype=torch.int64, device=dev)
        buf16[(tb.view(T, 1) // 2 + s16.view(1, 16)).reshape(-1)] = ck.reshape(-1).to(torch.int16)
        buf16[tb // 2 + 16] = tile_np.to(torch.int16)
        buf16[tb // 2 + 17] = tile_x.to(torch.int16)
        if bal:
            buf16[tb // 2 + 18] = ebal.to(torch.int16)
        xi = isexc.nonzero(as_tuple=True)[0]
        if xi.numel():
            xt = t[xi]
            xstart = torch.zeros(T, dtype=torch.int64, device=dev)
            xstart[1:] = torch.cumsum(tile_x, 0)[:-1]
            rank = torch.arange(xi.numel(), device=dev) - xstart[xt]
            val = (lin[xi] << 16) | bits[xi]
            val = torch.where(val >= 2 ** 31, val - 2 ** 32, val).to(torch.int32)
            buf32[(tb[xt] + 48 + tile_np[xt] * 2) // 4 + rank] = val
        self.blob, self.toff = buf, toff.to(torch.int32)
        self.cb = cb.to(torch.uint8)
        self.maxt = int(tile_bytes.max())
        self.nnz, self.padded = nnz, int(tile_n.sum())
        self.bytes = total + 4 * (T + 1) + 16
        self.nexp = int((hist > 0).sum())
        self.nexc = int(xi.numel())


class Delta4EFast2(Delta4EFast):
    """DELTA4-E fast2 (FMT 5, cfg 81000+ persistent / 77000+ warp-specialized): Delta4EFast with the
    16-bit word re-packed as [sign:1 | delta-1:4 | index:4 | mantissa:7] so that the decoder needs
    bf16 = (w & 0x87ff) + (base << 7) and delta = ((w >> 11) & 15) + 1. Header, checkpoints,
    patches and bytes are identical to Delta4EFast."""

    def __init__(self, W, pair=False, xq=False, bal=False, device="cuda"):
        super().__init__(W, pair, xq, bal, device=device)
        T = self.RB * self.KC
        tb = self.toff[:-1].long() * 16
        hdr = self.blob.view(torch.int16)
        npad = hdr[tb // 2 + 16].long()
        dev = self.blob.device
        tj = torch.repeat_interleave(torch.arange(T, device=dev), npad, output_size=int(npad.sum()))
        st = torch.zeros(T, dtype=torch.int64, device=dev)
        st[1:] = torch.cumsum(npad, 0)[:-1]
        local = torch.arange(int(npad.sum()), device=dev) - st[tj]
        addr = (tb[tj] + 48) // 2 + local
        w = hdr[addr].to(torch.int32) & 0xFFFF
        delta, sign, rest = (w >> 12) & 15, (w >> 11) & 1, w & 0x7FF   # rest = index:4 | mantissa:7
        w2 = (sign << 15) | (delta << 11) | rest
        hdr[addr] = torch.where(w2 >= 2 ** 15, w2 - 2 ** 16, w2).to(torch.int16)

    def mm(self, x, cfg=None, ksplit=None, out_dtype=torch.bfloat16, abl=0):
        v3 = cfg >= 300000
        ph = 2 if 78000 <= cfg < 80000 or 200000 <= cfg < 210000 or 230000 <= cfg < 280000 or v3 else \
             (cfg // 10000) % 10 if 100000 <= cfg < 200000 else 1
        assert ph == self.pair, f"cfg {cfg} needs pair={ph}, this matrix has pair={self.pair}"
        assert (300000 <= cfg < 400000) == self.xq, f"cfg {cfg}: 3xxxxx cfgs need Delta4EFast3 (xq), others not"
        assert (500000 <= cfg < 600000 or 700000 <= cfg < 800000) == self.bal, \
            f"cfg {cfg}: 5xxxxx / 7xxxxx cfgs need bal=True (Delta4EBal), others not"
        return super().mm(x, cfg=cfg, ksplit=ksplit, out_dtype=out_dtype, abl=abl)


class Delta4EFast3(Delta4EFast2):
    """DELTA4-E v3 encoding (FMT 6, cfg 3xxxxx): fast2 word and bytes, delta-coded in the XOR-permuted order
    q = pos ^ ((pos >> 5) & 0x3e) (conflict-free decode stores). Paired row blocks."""

    def __init__(self, W, pair=2):
        super().__init__(W, pair, xq=True)


class Delta4EBal(Delta4EFast2):
    """DELTA4-E v4 (FMT 8, cfg 5xxxxx): fast2 words and bytes, paired row blocks, balanced per-tile decode
    partition (run length e in hdr[18], 8 warp checkpoints). DELTA4E.md 5.17."""

    def __init__(self, W, pair=2):
        super().__init__(W, pair, bal=True)


NSM = None


def pick(RB, KC, B):
    """Default launch config: smallest token tile covering B (max 128), split K until the grid
    has about 4 CTAs per SM."""
    global NSM
    if NSM is None:
        NSM = torch.cuda.get_device_properties(0).multi_processor_count
    for nf, cfg in ((1, 141), (2, 241), (4, 431), (8, 831), (16, 1621)):
        if nf * 8 >= B:
            break
    nb = (B + nf * 8 - 1) // (nf * 8)
    ks = max(1, min(KC, round(4 * NSM / (RB * nb))))
    return cfg, ks
