/***************************************************************************
 * SpInfer-E: SpInfer's TCA-BME kernel (EuroSys'25, Apache-2.0, see LICENSE) with lossless
 * exponent-codebook value compression. Everything (bitmaps, tile offsets, pipeline, MMA,
 * split-K) is SpInfer's; only the storage and decode of the nonzero values change:
 *
 *   SpInfer : value = 16-bit fp16
 *   SpInfer-E: value = 8-bit [sign | 7 mantissa bits] + 4-bit exponent offset from the matrix's
 *              smallest fp16 exponent field (span <= 16 binades)  (12 bits, exact for weights that come
 *              from bf16 and use <= 16 distinct exponents: Wanda-pruned Qwen3-8B uses 8-21,
 *              matrices over 16 are reported by the encoder and not run here)
 *
 * Per 64x64 global tile, one 16-byte-aligned blob: [npad bytes][npad/2 bytes of nibbles],
 * npad = tile value count rounded up to 32. TileOffsetsB = blob byte offsets.
 * TileOffsets_Median (element offsets inside a tile) and the bitmaps are SpInfer's, unchanged.
 ***************************************************************************/
#pragma once
#include "MatMulUtilities.cuh"

// value = [sign | 7 mantissa bits] byte + 4-bit exponent offset; fp16 exponent field = emin + offset
__device__ __forceinline__ uint32_t decE(uint32_t byte, uint32_t nib, uint32_t emin)
{
    return ((byte & 0x80u) << 8) | (((emin + (nib & 15u)) & 31u) << 10) | ((byte & 0x7fu) << 3);
}

// same lane mapping as SpInfer's maskloadingv1 (lane holds elements 2*lane, 2*lane+1 of the 8x8 tile);
// the (up to) two consecutive values are fetched with aligned 32-bit loads + funnel shifts
__device__ __forceinline__ uint32_t maskloadingE(uint64_t bitmap, const uint8_t* __restrict__ sb,
                                                 const uint8_t* __restrict__ sn, int base, int lane_id,
                                                 uint32_t emin)
{
    const int lid_offset = lane_id << 1;
    const bool p1 = bitmap & (1ULL << lid_offset), p2 = bitmap & (2ULL << lid_offset);
    if (!(p1 | p2)) return 0u;
    const int idx = base + __popcll(bitmap & ((1ULL << lid_offset) - 1));
    const uint32_t* b32 = reinterpret_cast<const uint32_t*>(sb);
    const uint32_t* n32 = reinterpret_cast<const uint32_t*>(sn);
    const uint32_t by = __funnelshift_r(b32[idx >> 2], b32[(idx >> 2) + 1], (idx & 3) * 8);
    const uint32_t nb = __funnelshift_r(n32[idx >> 3], n32[(idx >> 3) + 1], (idx & 7) * 4);
    const uint32_t h1 = p1 ? decE(by, nb, emin) : 0u;
    const uint32_t h2 = p2 ? (p1 ? decE(by >> 8, nb >> 4, emin) : decE(by, nb, emin)) : 0u;
    return h1 | (h2 << 16);
}

__device__ __forceinline__ void SpMM_LoadFragAwithBitmapFromShemE(uint32_t __restrict__ a[][4],
                                                                   const uint8_t* __restrict__ sb,
                                                                   const uint8_t* __restrict__ sn,
                                                                   int base,
                                                                   const uint64_t* __restrict__ SharedBitmap,
                                                                   uint32_t emin,
                                                                   bool Pred = true)
{
    int lane_id = threadIdx.x % 32;
    int start_pos = base;
    if (Pred == true) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint64_t bitmap = SharedBitmap[i * 4 + j];
                a[i][j] = maskloadingE(bitmap, sb, sn, start_pos, lane_id, emin);
                start_pos += __popcll(bitmap);
            }
        }
    }
}

__device__ __forceinline__ void CopyBlobToShared(uint8_t* __restrict__ SharedPTR, const uint8_t* GlobalPTR,
                                                 const int Bytes, bool Pred = true)
{
    if (Pred) {
        for (int i = threadIdx.x; i < (Bytes >> 4); i += blockDim.x)
            cp_async<16>(reinterpret_cast<half*>(SharedPTR + i * 16), reinterpret_cast<const half*>(GlobalPTR + i * 16), Pred);
    }
}

// All threads: blob [npad bytes][npad/2 nibble bytes] -> npad fp16 values, 8 per thread per step.
__device__ __forceinline__ void ExpandBlobToHalf(const uint8_t* __restrict__ sc, int npad, half* __restrict__ sa, uint32_t emin)
{
    const uint8_t* sn = sc + npad;
    for (int g = threadIdx.x; g < (npad >> 3); g += blockDim.x) {
        const uint2    bb = *reinterpret_cast<const uint2*>(sc + g * 8);
        const uint32_t nn = *reinterpret_cast<const uint32_t*>(sn + g * 4);
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t w  = k < 2 ? bb.x : bb.y;
            const int      s0 = (k & 1) * 16;
            const uint32_t lo = decE(w >> s0, nn >> (k * 8), emin);
            const uint32_t hi = decE(w >> (s0 + 8), nn >> (k * 8 + 4), emin);
            o[k] = (lo & 0xffffu) | (hi << 16);
        }
        *reinterpret_cast<uint4*>(sa + g * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

template<typename TilingConfig>
__global__ void SpMM_Kernel_bitmap_v3E(const uint8_t*  BlobA,
                                       const int*      TileOffsetsB,
                                       const int*      TileOffsets_Median,
                                       const uint64_t* bitmap,
                                       const uint16_t* fexp,
                                       const half*     B,
                                       half*           Reduction_Workspace,
                                       const int       M_Global,
                                       const int       N_Global,
                                       const int       K_Global,
                                       int             Split_K)
{
    const uint32_t emin = fexp[0] >> 10;                         // smallest fp16 exponent field used
    const int BatchID     = blockIdx.y / (M_Global / TilingConfig::TILE_M);
    const int IsLastBatch = (BatchID == (Split_K - 1));
    const int x           = blockIdx.x;
    const int y           = blockIdx.y % (M_Global / TilingConfig::TILE_M);
    const int NumKBlock        = K_Global / TILE_K;
    const int AverageNumKBlock = (NumKBlock - 1) / Split_K + 1;
    const int RoundedKBlock    = AverageNumKBlock * Split_K;
    const int PaddingKBlock    = RoundedKBlock - NumKBlock;
    int       NumIter          = IsLastBatch ? AverageNumKBlock - PaddingKBlock : AverageNumKBlock;
    const int BlockOffset = K_Global / TILE_K * y + BatchID * AverageNumKBlock;
    const int* TileOffsets_ThisBlock = TileOffsetsB + BlockOffset;
    int Bytes_ThisTile = TileOffsets_ThisBlock[1] - TileOffsets_ThisBlock[0];

    extern __shared__ __align__(128) half smem[];
    const int AH          = 2304;                                   // halves reserved for A values (SpInfer: 2304)
    half*     smemAh      = smem;                                   // expanded fp16 values (SpInfer's A region)
    uint64_t* smem_Bitmap = reinterpret_cast<uint64_t*>(&smem[AH + (TILE_K * TilingConfig::TILE_N) * 2]);
    half*     smem_B      = &smem[AH];
    uint8_t*  smemA       = reinterpret_cast<uint8_t*>(smem_Bitmap + TilingConfig::TILE_BITMAP_M_V3 * TilingConfig::TILE_BITMAP_K_V3);  // compressed blob (3456 B)
    const unsigned int warpId       = threadIdx.x / WARP_SIZE;
    const int          Tile_Start_M = y * TilingConfig::TILE_M;
    const int          Tile_Start_Bitmap = y * TilingConfig::TILE_BITMAP_M_V3;
    const int          Tile_Start_N = x * TilingConfig::TILE_N;
    int Warp_i         = warpId / TilingConfig::BLOCK_COL_WARPS;
    int Warp_j         = warpId % TilingConfig::BLOCK_COL_WARPS;
    int warp_start_row = WARP_ROW_TENSORS_BITMAP_V3 * MMA_M * Warp_i;
    int warp_start_col = TilingConfig::WARP_COL_TENSORS * MMA_N * Warp_j;
    uint32_t __restrict__ a[WARP_ROW_TENSORS_BITMAP_V3 * BLOCK_K_TENSORS][4];
    uint32_t __restrict__ b[TilingConfig::WARP_COL_TENSORS * 2][4];
    uint64_t* smem_BitmapWarp = smem_Bitmap + Warp_i * 16;
    const int* TileOffsets_ThisWarp = TileOffsets_Median + BlockOffset * 4 + Warp_i;
    const half* BTileGlobalPTR = B + Tile_Start_N * K_Global + BatchID * AverageNumKBlock * TILE_K;
    const uint64_t* BitmapTileGlobalPTR =
        bitmap + Tile_Start_Bitmap * K_Global + BatchID * AverageNumKBlock * TilingConfig::TILE_BITMAP_K_V3;

    CopyTileFromGlobalToShared_Bitmap_1_64<TilingConfig::TILE_BITMAP_M_V3, TilingConfig>(smem_Bitmap, BitmapTileGlobalPTR);
    CopyBlobToShared(smemA, BlobA + TileOffsets_ThisBlock[0], Bytes_ThisTile);
    cp_async_group_commit();
    CopyTileFromGlobalToShared_X_64<TilingConfig::TILE_N2, TilingConfig>(smem_B, BTileGlobalPTR, K_Global);
    cp_async_group_commit();

    float c[WARP_ROW_TENSORS_BITMAP_V3 * TilingConfig::WARP_COL_TENSORS][REG_PER_C_TENSOR_16_16];
    for (int i = 0; i < WARP_ROW_TENSORS_BITMAP_V3 * TilingConfig::WARP_COL_TENSORS; i++)
        for (int j = 0; j < REG_PER_C_TENSOR_16_16; j++)
            c[i][j] = 0.0f;
    cp_async_wait_group<1>();
    __syncthreads();
    ExpandBlobToHalf(smemA, Bytes_ThisTile * 2 / 3, smemAh, emin);
    __syncthreads();
    SpMM_LoadFragAwithBitmapFromShem(a, smemAh + TileOffsets_ThisWarp[0], smem_BitmapWarp);
    cp_async_wait_group<0>();
    __syncthreads();
    int StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[0 + 1];
    int Bytes_ThisTile_Prefetch         = TileOffsets_ThisBlock[0 + 2] - TileOffsets_ThisBlock[0 + 1];

#pragma unroll(1)
    for (int tile_id_k = 0; tile_id_k < NumIter; tile_id_k++) {
        int StartIndex_SparseTiles = StartIndex_SparseTiles_Prefetch;
        int Bytes_Tile             = Bytes_ThisTile_Prefetch;
        StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[tile_id_k + 1 + 1];
        Bytes_ThisTile_Prefetch = TileOffsets_ThisBlock[tile_id_k + 1 + 2] - TileOffsets_ThisBlock[tile_id_k + 1 + 1];
        BTileGlobalPTR      = BTileGlobalPTR + TILE_K;
        BitmapTileGlobalPTR = BitmapTileGlobalPTR + TilingConfig::TILE_BITMAP_K_V3;
        half* __restrict__ smem_write_B_PTR = smem_B + ((tile_id_k + 1) % 2) * (TILE_K * TilingConfig::TILE_N);
        half* __restrict__ smem_read_B_PTR  = smem_B + ((tile_id_k) % 2) * (TILE_K * TilingConfig::TILE_N);
        bool GlobalCopy = (tile_id_k + 1) < NumIter;

        CopyTileFromGlobalToShared_Bitmap_1_64<TilingConfig::TILE_BITMAP_M_V3, TilingConfig>(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy);
        CopyBlobToShared(smemA, BlobA + StartIndex_SparseTiles, Bytes_Tile, GlobalCopy);
        cp_async_group_commit();
        CopyTileFromGlobalToShared_X_64<TilingConfig::TILE_N2, TilingConfig>(smem_write_B_PTR, BTileGlobalPTR, K_Global, GlobalCopy);
        cp_async_group_commit();

        PipelinedCoreComputationsBitmap<TilingConfig>(c, a, b, smem_read_B_PTR, warp_start_row, warp_start_col);

        cp_async_wait_group<1>();
        __syncthreads();
        if (GlobalCopy) ExpandBlobToHalf(smemA, Bytes_Tile * 2 / 3, smemAh, emin);
        __syncthreads();
        SpMM_LoadFragAwithBitmapFromShem(a, smemAh + TileOffsets_ThisWarp[(tile_id_k + 1) * 4], smem_BitmapWarp, GlobalCopy);
        cp_async_wait_group<0>();
        __syncthreads();
    }

    float(*smem_CFrag)[TilingConfig::TILE_M + PADDING_SHARED_MEM_FOR_C] =
        reinterpret_cast<float(*)[TilingConfig::TILE_M + PADDING_SHARED_MEM_FOR_C]>(smem);
    StoreToSharedMemoryFromRegisterBitmapV3<TilingConfig>(smem_CFrag, c);
    __syncthreads();
    half* BlockGlobalPTR =
        Reduction_Workspace + BatchID * (M_Global * N_Global) + Tile_Start_M + Tile_Start_N * M_Global;
#pragma unroll
    for (int i = warpId; i < TilingConfig::TILE_N2; i += TilingConfig::BLOCK_WARPS)
#pragma unroll
        for (int j = threadIdx.x % WARP_SIZE; j < TilingConfig::TILE_M; j += WARP_SIZE)
            BlockGlobalPTR[j + i * M_Global] = __float2half_rn((*(smem_CFrag + i))[j]);
}
