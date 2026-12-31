#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int TILE_N = 256;
constexpr int WARPS = 4;

__device__ __forceinline__ uint32_t ld_u32_stream(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_u8_cached(const uint8_t* p) {
    return __ldg(p);
}

// Faster: decode 2 nibbles into __half2 (exact * 2^14)
__device__ __forceinline__ float2 decode_e2m1_pair(uint32_t byte_val) {
    const uint32_t lo = byte_val & 0xFu;
    const uint32_t hi = (byte_val >> 4) & 0xFu;
    const uint32_t h2_bits =
        (((lo & 8u) << 12) | ((lo & 7u) << 9)) |
        ((((hi & 8u) << 12) | ((hi & 7u) << 9)) << 16);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
}

__device__ __forceinline__ float decode_e4m3(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(hr));
}

// Pack row-major NVFP4 weights (N, K) -> column-major tiles:
//   w_col: [N/256, K, 128] uint8 (each 128B = 256 rows of 4-bit E2M1 for column k)
//   w_sc:  [N/256, K, 16]  uint8 (16 E4M3FN scales, 1 per 16 rows for column k)
// Input: fp32/bf16 weight (N, K) -> quantizes per-column 16-row blocks directly!
// Grid: (N/16, K/32), Block: (16, 16) -- simple 1-time load-time pack kernel.
__global__ void pack_w2_colmajor_kernel(
    const __nv_bfloat16* __restrict__ W,  // [N, K] row-major
    uint8_t* __restrict__ W_col,          // [N/256, K, 128]
    uint8_t* __restrict__ W_sc,           // [N/256, K, 16]
    int N, int K,
    float global_scale                    // = 2688.0f / amax(W) = 1.0f / w_scale
) {
    const int n_blk = blockIdx.x;  // 0 .. N/16 - 1 (each covers 16 rows)
    const int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int n0 = n_blk * 16;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __bfloat162float(W[(int64_t)(n0 + i) * K + k]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    // Block scale in E4M3FN: (amax / 6.0) * global_scale
    float s_raw = (amax * (1.0f / 6.0f)) * global_scale;
    if (s_raw > 448.0f) s_raw = 448.0f;
    const __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
    const float s_dec = decode_e4m3(s_fp8);
    const float inv_s = (s_dec > 0.0f) ? (global_scale / s_dec) : 0.0f;

    const int n_tile = n_blk >> 4;    // / 16 (since 256 / 16 = 16)
    const int sc_in_tile = n_blk & 15;
    W_sc[((int64_t)n_tile * K + k) * 16 + sc_in_tile] = s_fp8;

    uint8_t* dst = W_col + ((int64_t)n_tile * K + k) * 128 + sc_in_tile * 8;
    // Quantize 16 values to E2M1 (nearest among {0, 0.5, 1, 1.5, 2, 3, 4, 6})
    auto quant_e2m1 = [](float v) -> uint8_t {
        uint8_t sign = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t mag;
        if (a < 0.25f) mag = 0;
        else if (a < 0.75f) mag = 1;
        else if (a < 1.25f) mag = 2;
        else if (a < 1.75f) mag = 3;
        else if (a < 2.50f) mag = 4;
        else if (a < 3.50f) mag = 5;
        else if (a < 5.00f) mag = 6;
        else mag = 7;
        return sign | mag;
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = quant_e2m1(vals[2 * i] * inv_s);
        uint8_t hi = quant_e2m1(vals[2 * i + 1] * inv_s);
        dst[i] = lo | (hi << 4);
    }
}

// Sparse column-major NVFP4 GEMV/GEMM for M = 1..8.
// Grid: (N / 256, SPLIT_K), Block: 128 threads (4 warps).
// Each warp owns all 256 rows (32 lanes x 8 rows/lane = 128B coalesced read per active column),
// and the 4 warps stride across the K-chunk in groups of 32 columns using __ballot_sync.
template <int M, int SPLIT_K>
__global__ __launch_bounds__(128, 2) void sparse_w2_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const uint8_t* __restrict__ W_col,     // [N/256, K, 128]
    const uint8_t* __restrict__ W_sc,      // [N/256, K, 16]
    float* __restrict__ Part,              // [SPLIT_K, M, N] (used when SPLIT_K > 1)
    __nv_bfloat16* __restrict__ Out,       // [M, N] (used directly when SPLIT_K == 1)
    int N, int K,
    float w_scale,                         // 1.0f / global_scale
    float cut_rel                          // e.g. 0.0f (exact) or 1e-3f
) {
    const int n_tile = blockIdx.x;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k_per_sk = ((K / SPLIT_K) + 31) & ~31;
    const int k_begin = sk * k_per_sk;
    const int k_end = min(K, k_begin + k_per_sk);

    // Optional per-row threshold (only compute max if cut_rel > 0)
    float cut[M];
    if (cut_rel > 0.0f) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float mx = 0.0f;
            const __nv_bfloat16* xm = X + (int64_t)m * K;
            for (int k = k_begin + lane; k < k_end; k += 32) {
                mx = fmaxf(mx, __bfloat162float(xm[k]));
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
            cut[m] = mx * cut_rel;
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M; ++m) cut[m] = 0.0f;
    }

    // 8 FP32 accumulators per M (rows lane*8 .. lane*8+7)
    float acc[M][8];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.0f;
    }

    const uint8_t* w_tile = W_col + (int64_t)n_tile * K * 128;
    const uint8_t* s_tile = W_sc + (int64_t)n_tile * K * 16;
    const int sc_off = lane >> 1;

    for (int k0 = k_begin + warp * 32; k0 < k_end; k0 += WARPS * 32) {
        const int k_lane = k0 + lane;
        float xv[M];
        bool active = false;
        if (k_lane < k_end) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = __bfloat162float(X[(int64_t)m * K + k_lane]);
                xv[m] = v;
                if (v > cut[m]) active = true;
            }
        } else {
            #pragma unroll
            for (int m = 0; m < M; ++m) xv[m] = 0.0f;
        }

        uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
        while (mask) {
            constexpr int BATCH = 4;
            int bits[BATCH];
            uint32_t w32[BATCH];
            uint8_t sb[BATCH];
            int nb = 0;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                if (mask) {
                    const int bit = __ffs(mask) - 1;
                    mask &= mask - 1;
                    bits[b] = bit;
                    const int kc = k0 + bit;
                    w32[b] = ld_u32_stream(reinterpret_cast<const uint32_t*>(w_tile + (int64_t)kc * 128) + lane);
                    sb[b] = ld_u8_cached(s_tile + (int64_t)kc * 16 + sc_off);
                    ++nb;
                } else {
                    bits[b] = -1;
                }
            }
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                if (b >= nb) break;
                const float sc = decode_e4m3(sb[b]);
                const float2 f0 = decode_e2m1_pair(w32[b] & 0xFFu);
                const float2 f1 = decode_e2m1_pair((w32[b] >> 8) & 0xFFu);
                const float2 f2 = decode_e2m1_pair((w32[b] >> 16) & 0xFFu);
                const float2 f3 = decode_e2m1_pair((w32[b] >> 24) & 0xFFu);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float x_m = __shfl_sync(0xFFFFFFFFu, xv[m], bits[b]) * sc;
                    acc[m][0] = fmaf(f0.x, x_m, acc[m][0]);
                    acc[m][1] = fmaf(f0.y, x_m, acc[m][1]);
                    acc[m][2] = fmaf(f1.x, x_m, acc[m][2]);
                    acc[m][3] = fmaf(f1.y, x_m, acc[m][3]);
                    acc[m][4] = fmaf(f2.x, x_m, acc[m][4]);
                    acc[m][5] = fmaf(f2.y, x_m, acc[m][5]);
                    acc[m][6] = fmaf(f3.x, x_m, acc[m][6]);
                    acc[m][7] = fmaf(f3.y, x_m, acc[m][7]);
                }
            }
        }
    }

    // Reduce across the 4 warps in shared memory: [WARPS][256] per m
    __shared__ float smem[WARPS][TILE_N];
    const float final_scale = w_scale * 16384.0f;  // undo decode_e2m1's 2^-14

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            smem[warp][lane * 8 + r] = acc[m][r];
        }
        __syncthreads();
        // 128 threads reduce 256 elements (2 elements per thread)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = tid + i * 128;
            const float sum = (smem[0][col] + smem[1][col] + smem[2][col] + smem[3][col]) * final_scale;
            const int n = n_tile * TILE_N + col;
            if constexpr (SPLIT_K == 1) {
                Out[(int64_t)m * N + n] = __float2bfloat16_rn(sum);
            } else {
                Part[((int64_t)sk * M + m) * N + n] = sum;
            }
        }
        __syncthreads();
    }
}

template <int SPLIT_K>
__global__ void reduce_part_kernel(
    const float* __restrict__ Part,  // [SPLIT_K, M, N]
    __nv_bfloat16* __restrict__ Out, // [M, N]
    int M, int N
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;
    float s = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        s += Part[((int64_t)sk * M + m) * N + n];
    }
    Out[(int64_t)m * N + n] = __float2bfloat16_rn(s);
}

}  // namespace

extern "C" int sparse_w2_pack(
    const void* W_bf16, void* W_col, void* W_sc,
    int N, int K, float global_scale, void* stream
) {
    dim3 grid(N / 16, (K + 127) / 128);
    pack_w2_colmajor_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)W_bf16, (uint8_t*)W_col, (uint8_t*)W_sc, N, K, global_scale
    );
    return (int)cudaGetLastError();
}

extern "C" int sparse_w2_run(
    const void* X, const void* W_col, const void* W_sc,
    void* Part, void* Out,
    int M, int N, int K,
    float w_scale, float cut_rel, int split_k, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    #define DISPATCH_M(SK) do { \
        dim3 grid(N / TILE_N, SK); \
        switch (M) { \
            case 1: sparse_w2_kernel<1, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 2: sparse_w2_kernel<2, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 3: sparse_w2_kernel<3, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 4: sparse_w2_kernel<4, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 5: sparse_w2_kernel<5, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 6: sparse_w2_kernel<6, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 7: sparse_w2_kernel<7, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            case 8: sparse_w2_kernel<8, SK><<<grid, 128, 0, st>>>((const __nv_bfloat16*)X, (const uint8_t*)W_col, (const uint8_t*)W_sc, (float*)Part, (__nv_bfloat16*)Out, N, K, w_scale, cut_rel); break; \
            default: return -1; \
        } \
        if constexpr (SK > 1) { \
            reduce_part_kernel<SK><<<dim3((N + 255) / 256, M), 256, 0, st>>>((const float*)Part, (__nv_bfloat16*)Out, M, N); \
        } \
    } while (0)

    if (split_k == 0) split_k = (M == 1 || (K > 4096 && M <= 3)) ? 24 : 16;
    if (split_k == 4) { DISPATCH_M(4); }
    else if (split_k == 8) { DISPATCH_M(8); }
    else if (split_k == 16) { DISPATCH_M(16); }
    else if (split_k == 24) { DISPATCH_M(24); }
    else return -2;
    #undef DISPATCH_M
    return (int)cudaGetLastError();
}
