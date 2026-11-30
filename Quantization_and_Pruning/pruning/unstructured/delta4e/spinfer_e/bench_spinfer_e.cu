// SpInfer vs SpInfer-E (lossless exponent codebook) vs cuBLAS on one real weight matrix.
// L2 flushed before every timed call, median of 200. Checks SpInfer-E output == SpInfer output (bytes).
//   ./bench_spinfer_e A.fp16 M K "8,16,32,64" "1,2,3,4,5,6,7"
#include "spmm_test_utils.h"
#include "SpMM_API.cu"
#include "SpMM_E.cuh"
#include <cstring>
#include <map>
#include <sstream>
#include <cmath>

static char* g_flush = nullptr;
template <class F> static float flushed_us(F f, int iters = 200) {
    const size_t FB = (size_t)512 << 20;
    if (!g_flush) cudaMalloc(&g_flush, FB);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 5; i++) f();
    std::vector<float> t;
    for (int i = 0; i < iters; i++) {
        cudaMemsetAsync(g_flush, 0, FB);
        cudaEventRecord(a); f(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms * 1000.f);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <typename TC>
static void launchE(cudaStream_t s, const uint8_t* blob, const int* offB, const int* med, const uint64_t* bm,
                    const uint16_t* fx, const half* B, half* out, int M, int N, int K, int SK) {
    static int SHMEM_SZ = max((TC::TILE_N * TILE_K) * sizeof(half) * 2 + 2304 * sizeof(half) + (TC::TILE_BITMAP_M_V3 * TC::TILE_BITMAP_K_V3) * sizeof(uint64_t) + 3456 + 64,
                              (TC::TILE_M + PADDING_SHARED_MEM_FOR_C) * TC::TILE_N * sizeof(float));
    cudaFuncSetAttribute(SpMM_Kernel_bitmap_v3E<TC>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_SZ);
    dim3 grid(max(N / TC::TILE_N, 1), M * SK / TC::TILE_M, 1), block(WARP_SIZE * TC::BLOCK_WARPS, 1, 1);
    SpMM_Kernel_bitmap_v3E<TC><<<grid, block, SHMEM_SZ, s>>>(blob, offB, med, bm, fx, B, out, M, N, K, SK);
}

static cudaError_t SpMM_API_E(cudaStream_t s, const uint8_t* blob, const int* offB, const int* med, const uint64_t* bm,
                              const uint16_t* fx, const half* B, half* C, int M, int N, int K, half* ws, int SK) {
    half* out = SK == 1 ? C : ws;
    switch (N) {
        case 8:  launchE<TilingConfigBitmapV3<4, 1, 1, 1>>(s, blob, offB, med, bm, fx, B, out, M, N, K, SK); break;
        case 16: launchE<TilingConfigBitmapV3<4, 1, 1>>(s, blob, offB, med, bm, fx, B, out, M, N, K, SK); break;
        case 32: launchE<TilingConfigBitmapV3<4, 1, 2>>(s, blob, offB, med, bm, fx, B, out, M, N, K, SK); break;
        case 64: launchE<TilingConfigBitmapV3<4, 1, 4>>(s, blob, offB, med, bm, fx, B, out, M, N, K, SK); break;
        default: printf("unsupported N %d\n", N); return cudaErrorUnknown;
    }
    if (SK == 1) return cudaGetLastError();
    SplitK_Reduction<<<dim3((M * N) / 256), dim3(WARP_SIZE), 0, s>>>(C, ws, M, N, SK);
    return cudaGetLastError();
}

static std::vector<int> ints(const char* s) { std::vector<int> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) v.push_back(atoi(t.c_str())); return v; }

int main(int argc, char** argv) {
    if (argc != 6) { printf("usage: %s A.fp16 M K Ns SKs\n", argv[0]); return 1; }
    const int M = atoi(argv[2]), K = atoi(argv[3]);
    auto Ns = ints(argv[4]), SKs = ints(argv[5]);
    std::vector<half> A_h((size_t)M * K);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(A_h.data(), 2, A_h.size(), f) != A_h.size()) { printf("read error\n"); return 1; }
    fclose(f);

    // ---- SpInfer encoding (their code) ----
    half* val = nullptr; int *toff_small = nullptr, *med = nullptr, *glob = nullptr; uint64_t* bm = nullptr; int maxnnz = 0;
    int ng = InitSparseMatrixA_bitmap_v6(A_h.data(), M, K, 8, 16, 64, 8, 64, 64, &val, &toff_small, &med, &glob, &bm, maxnnz);
    const int nval = glob[ng];
    const int nsmall = (M / 8) * (K / 8);
    if (maxnnz > 2304) { printf("SKIP: a tile has %d values > SpInfer's 2304 limit\n", maxnnz); return 0; }

    // ---- SpInfer-E encoding: values -> [sign|mant7] bytes + 4-bit exponent index ----
    std::map<int, long> hist; long badlow = 0;
    for (int i = 0; i < nval; i++) {
        uint16_t b; memcpy(&b, &val[i], 2);
        if (b == 0) continue;                                   // SpInfer's tile padding
        hist[(b >> 10) & 31]++;
        if (b & 7) badlow++;
    }
    const int emin = hist.empty() ? 0 : hist.begin()->first, emax = hist.empty() ? 0 : hist.rbegin()->first;
    bool okE = (emax - emin) < 16 && badlow == 0;
    std::vector<uint16_t> fexp(16, 0); int lut[32];
    for (int i = 0; i < 32; i++) lut[i] = (i - emin) & 15;
    fexp[0] = (uint16_t)(emin << 10);
    std::vector<int> offB(ng + 3, 0); std::vector<uint8_t> blob;
    for (int t = 0; t < ng; t++) {
        const int c = glob[t + 1] - glob[t], npad = (c + 31) / 32 * 32;
        offB[t] = (int)blob.size();
        size_t base = blob.size();
        blob.resize(base + npad + npad / 2, 0);
        for (int i = 0; i < c; i++) {
            uint16_t b; memcpy(&b, &val[glob[t] + i], 2);
            blob[base + i] = (uint8_t)(((b >> 15) << 7) | ((b >> 3) & 0x7f));
            blob[base + npad + i / 2] |= (uint8_t)(lut[(b >> 10) & 31] << ((i & 1) * 4));
        }
    }
    offB[ng] = offB[ng + 1] = offB[ng + 2] = (int)blob.size();
    const double dense_b = 2.0 * M * K;
    const double spi_b = 2.0 * nval + 8.0 * nsmall + 4.0 * (ng + 1) + 4.0 * ng * 4;
    const double e_b = (double)blob.size() + 8.0 * nsmall + 4.0 * (ng + 1) + 4.0 * ng * 4 + 32;
    printf("M=%d K=%d exp_span=[%d,%d] nnz_padded=%d exps=%zu low3bits_nonzero=%ld E_supported=%d | bytes/dense: SpInfer %.4f SpInfer-E %.4f\n",
           M, K, emin, emax, nval, hist.size(), badlow, (int)okE, spi_b / dense_b, e_b / dense_b);

    // ---- device data ----
    half *A, *Bd, *Cc, *Cs, *Ce, *ws, *vald; int *globd, *medd, *maxd, *offBd; uint64_t* bmd; uint8_t* blobd; uint16_t* fxd;
    const int NMAX = *std::max_element(Ns.begin(), Ns.end()), SKMAX = *std::max_element(SKs.begin(), SKs.end());
    cudaMalloc(&A, 2ull * M * K); cudaMemcpy(A, A_h.data(), 2ull * M * K, cudaMemcpyHostToDevice);
    std::vector<half> B_h((size_t)NMAX * K);
    for (auto& v : B_h) v = __float2half((rand() % 2001 - 1000) / 1000.f);
    cudaMalloc(&Bd, 2ull * NMAX * K); cudaMemcpy(Bd, B_h.data(), 2ull * NMAX * K, cudaMemcpyHostToDevice);
    cudaMalloc(&Cc, 2ull * M * NMAX); cudaMalloc(&Cs, 2ull * M * NMAX); cudaMalloc(&Ce, 2ull * M * NMAX);
    cudaMalloc(&ws, 2ull * M * NMAX * SKMAX);
    cudaMalloc(&vald, 2ull * nval + 64); cudaMemcpy(vald, val, 2ull * nval, cudaMemcpyHostToDevice);
    cudaMalloc(&globd, 4ull * (ng + 3)); cudaMemset(globd, 0, 4ull * (ng + 3));
    { std::vector<int> g(glob, glob + ng + 1); g.push_back(glob[ng]); g.push_back(glob[ng]); cudaMemcpy(globd, g.data(), 4ull * (ng + 3), cudaMemcpyHostToDevice); }
    cudaMalloc(&medd, 4ull * ng * 4 + 64); cudaMemcpy(medd, med, 4ull * ng * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&maxd, 4); { int mz = getenv("MAX2304") ? 2304 : maxnnz; cudaMemcpy(maxd, &mz, 4, cudaMemcpyHostToDevice); }
    cudaMalloc(&bmd, 8ull * nsmall); cudaMemcpy(bmd, bm, 8ull * nsmall, cudaMemcpyHostToDevice);
    cudaMalloc(&offBd, 4ull * (ng + 3)); cudaMemcpy(offBd, offB.data(), 4ull * (ng + 3), cudaMemcpyHostToDevice);
    cudaMalloc(&blobd, blob.size() + 64); cudaMemcpy(blobd, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&fxd, 32); cudaMemcpy(fxd, fexp.data(), 32, cudaMemcpyHostToDevice);

    cublasHandle_t h; cublasCreate(&h); cublasSetStream(h, 0);
    const float alpha = 1.f, beta = 0.f;
    std::vector<half> hs((size_t)M * NMAX), he((size_t)M * NMAX), hc((size_t)M * NMAX);
    for (int N : Ns) {
        auto cub = [&]() { cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, A, CUDA_R_16F, K, Bd, CUDA_R_16F, K,
                                        &beta, Cc, CUDA_R_16F, M, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP); };
        const float tc = flushed_us(cub);
        float ts = 1e9, te = 1e9; int sks = 0, ske = 0; int exact = -1; double err = 0;
        for (int SK : SKs) {
            if ((K / 64) < SK) continue;
            auto spi = [&]() { SpMM_SplitK_API_bitmap_v3(0, A, vald, globd, medd, bmd, maxd, Bd, Cs, M, N, K, ws, SK); };
            const float t1 = flushed_us(spi);
            if (t1 < ts) { ts = t1; sks = SK; }
            if (okE) {
                auto spe = [&]() { SpMM_API_E(0, blobd, offBd, medd, bmd, fxd, Bd, Ce, M, N, K, ws, SK); };
                const float t2 = flushed_us(spe);
                if (t2 < te) { te = t2; ske = SK; }
                // exactness at this split-K: same split-K for both
                spi(); cudaMemcpy(hs.data(), Cs, 2ull * M * N, cudaMemcpyDeviceToHost);
                spe(); cudaMemcpy(he.data(), Ce, 2ull * M * N, cudaMemcpyDeviceToHost);
                const int same = memcmp(hs.data(), he.data(), 2ull * M * N) == 0;
                exact = exact == -1 ? same : (exact & same);
            }
        }
        cub(); cudaMemcpy(hc.data(), Cc, 2ull * M * N, cudaMemcpyDeviceToHost);
        SpMM_SplitK_API_bitmap_v3(0, A, vald, globd, medd, bmd, maxd, Bd, Cs, M, N, K, ws, sks);
        cudaMemcpy(hs.data(), Cs, 2ull * M * N, cudaMemcpyDeviceToHost);
        double num = 0, den = 0;
        for (size_t i = 0; i < (size_t)M * N; i++) { double d = __half2float(hs[i]) - __half2float(hc[i]); num += d * d; den += (double)__half2float(hc[i]) * __half2float(hc[i]); }
        err = sqrt(num / (den + 1e-30));
        if (getenv("DBG")) {
            SpMM_API_E(0, blobd, offBd, medd, bmd, fxd, Bd, Ce, M, N, K, ws, sks);
            cudaMemcpy(he.data(), Ce, 2ull * M * N, cudaMemcpyDeviceToHost);
            long nan_c = 0, nan_s = 0, nan_e = 0, diff_se = 0; double mx = 0, maxd_sc = 0;
            for (size_t i = 0; i < (size_t)M * N; i++) {
                float c = __half2float(hc[i]), s_ = __half2float(hs[i]), e = __half2float(he[i]);
                nan_c += !std::isfinite(c); nan_s += !std::isfinite(s_); nan_e += !std::isfinite(e);
                if (memcmp(&hs[i], &he[i], 2)) { diff_se++; mx = std::max(mx, (double)fabsf(s_ - e)); }
                if (std::isfinite(c) && std::isfinite(s_)) maxd_sc = std::max(maxd_sc, (double)fabsf(s_ - c));
            }
            double maxd_ec = 0, maxd_ss = 0; long nd_ec = 0, nd_ss = 0;
            std::vector<half> hs2((size_t)M * N);
            SpMM_SplitK_API_bitmap_v3(0, A, vald, globd, medd, bmd, maxd, Bd, Cs, M, N, K, ws, sks);
            cudaMemcpy(hs2.data(), Cs, 2ull * M * N, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < (size_t)M * N; i++) {
                float c = __half2float(hc[i]), e = __half2float(he[i]);
                if (std::isfinite(e)) { double d = fabs(e - c); maxd_ec = std::max(maxd_ec, d); nd_ec += d > 0.05; }
                if (memcmp(&hs[i], &hs2[i], 2)) { nd_ss++; maxd_ss = std::max(maxd_ss, (double)fabsf(__half2float(hs[i]) - __half2float(hs2[i]))); }
            }
            printf("DBG E vs cuBLAS: max|d| %.3g, %ld outputs off by > 0.05 | SpInfer run-to-run: %ld outputs differ (max %.3g)\n", maxd_ec, nd_ec, nd_ss, maxd_ss);
            printf("DBG N=%d sk=%d nonfinite: cublas %ld spinfer %ld spinferE %ld | spinfer!=E %ld (max|d| %.3g) | max|spinfer-cublas| %.3g\n",
                   N, sks, nan_c, nan_s, nan_e, diff_se, mx, maxd_sc);
            for (int i = 0; i < 4; i++) printf("  C[%d]: cublas %.4f spinfer %.4f E %.4f\n", i, __half2float(hc[i]), __half2float(hs[i]), __half2float(he[i]));
        }
        printf("RESULT M=%d K=%d N=%d cublas_us=%.1f spinfer_us=%.1f(sk%d) spinferE_us=%.1f(sk%d) spinfer_x=%.3f spinferE_x=%.3f E_vs_spinfer=%.3f exact=%d spinfer_relerr=%.1e\n",
               M, K, N, tc, ts, sks, okE ? te : 0.f, ske, tc / ts, okE ? tc / te : 0.0, okE ? ts / te : 0.0, exact, err);
        fflush(stdout);
    }
    return 0;
}
