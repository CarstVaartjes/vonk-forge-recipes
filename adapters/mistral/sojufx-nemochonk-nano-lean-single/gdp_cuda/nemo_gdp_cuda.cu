#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    }
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 ld_state_cs_v4(const float4* p) {
    float4 v;
    asm volatile(
        "ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void st_state_cs_v4(float4* p, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ float load_scalar(const void* base, int64_t idx, int is_fp32) {
    if (is_fp32) return reinterpret_cast<const float*>(base)[idx];
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base)[idx]);
}

// Warp-per-row (32 threads x float4 = 128 key_dim) 3-Householder GDP decode recurrence.
// W=4 warps/block, R=4 rows/warp (16 rows/block -> 4*H*B blocks; 96 blocks at B=1, H=24).
// Uses streaming ld.global.cs / st.global.cs on FP32 state tiles to avoid L2 thrashing.
// Zero shared memory, zero barriers, zero register spills on sm_121a.
__global__ __launch_bounds__(128, 2) void gdp_rec_w4r4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const void* __restrict__ G,
    const void* __restrict__ Beta,
    const float* __restrict__ A_log,
    const float* __restrict__ Dt_bias,
    float* __restrict__ State,
    const int32_t* __restrict__ Slots,
    const int32_t* __restrict__ Offsets,
    const int32_t* __restrict__ Accepted,
    __nv_bfloat16* __restrict__ Out,
    int num_slots,
    int num_tokens,
    int H,
    int window,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t g_s0, int64_t g_s1,
    int64_t b_s0, int64_t b_s1, int64_t b_s2,
    int64_t slot_s0, int64_t slot_s1,
    int64_t state_s0,
    float decay_lb,
    int has_lb,
    int g_is_fp32,
    int b_is_fp32
) {
    constexpr int WARPS = 4;
    constexpr int ROWS_PER_WARP = 4;

    const int tile_v = blockIdx.x;
    const int head = blockIdx.y;
    const int seq = blockIdx.z;

    const int start = Offsets[seq];
    const int end = Offsets[seq + 1];
    if (start < 0 || end > num_tokens || end <= start || (end - start) > window) return;

    const int64_t slot_row = (int64_t)seq * slot_s0;
    int src_col = 0;
    if (Accepted != nullptr) {
        src_col = Accepted[seq] - 1;
        if (src_col < 0 || src_col >= window) return;
    }
    const int64_t src_slot = (int64_t)Slots[slot_row + (int64_t)src_col * slot_s1];
    if (src_slot <= 0 || src_slot >= num_slots) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_base = (tile_v * WARPS + warp_id) * ROWS_PER_WARP;
    if (v_base >= 64) return;

    const int64_t head_off = (int64_t)head * (64 * 128);
    const int64_t src_base = src_slot * state_s0 + head_off + (int64_t)v_base * 128 + lane * 4;
    float4 s[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        s[r] = ld_state_cs_v4(reinterpret_cast<const float4*>(State + src_base + (int64_t)r * 128));
    }

    const float neg_exp_a = -expf(A_log[head]);
    const float dt_b = Dt_bias[head];
    constexpr float Q_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

    for (int tok = start; tok < end; ++tok) {
        const float g_raw = load_scalar(G, (int64_t)tok * g_s0 + (int64_t)head * g_s1, g_is_fp32);
        const float gx = g_raw + dt_b;
        const float sp = (gx <= 20.0f) ? log1pf(expf(gx)) : gx;
        float dec = neg_exp_a * sp;
        if (has_lb && dec < decay_lb) dec = decay_lb;
        const float dec_mul = expf(dec);

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            s[r].x *= dec_mul;
            s[r].y *= dec_mul;
            s[r].z *= dec_mul;
            s[r].w *= dec_mul;
        }

        const int64_t k_tok = (int64_t)tok * k_s0 + (int64_t)head * k_s1 + lane * 4;
        const int64_t v_tok = (int64_t)tok * v_s0 + (int64_t)head * v_s1 + v_base;
        const int64_t b_tok = (int64_t)tok * b_s0 + (int64_t)head * b_s1;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float4 kv = load_bf16x4(K + k_tok + (int64_t)u * k_s2);
            float k_sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
            const float inv_k = rsqrtf(warp_sum(k_sq) + 1e-6f);
            kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;

            const float b_raw = load_scalar(Beta, b_tok + (int64_t)u * b_s2, b_is_fp32);
            const float beta = 1.0f / (1.0f + expf(-b_raw));
            const __nv_bfloat16* v_ptr = V + v_tok + (int64_t)u * v_s2;

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float dot = s[r].x * kv.x + s[r].y * kv.y + s[r].z * kv.z + s[r].w * kv.w;
                dot = warp_sum(dot);
                const float v_val = __bfloat162float(v_ptr[r]);
                const float dv = (v_val - dot) * beta;
                s[r].x = fmaf(dv, kv.x, s[r].x);
                s[r].y = fmaf(dv, kv.y, s[r].y);
                s[r].z = fmaf(dv, kv.z, s[r].z);
                s[r].w = fmaf(dv, kv.w, s[r].w);
            }
        }

        float4 qv = load_bf16x4(Q + (int64_t)tok * q_s0 + (int64_t)head * q_s1 + lane * 4);
        float q_sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        const float inv_q = rsqrtf(warp_sum(q_sq) + 1e-6f) * Q_SCALE;
        qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;

        __nv_bfloat16* out_ptr = Out + ((int64_t)tok * H + head) * 64 + v_base;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float res = s[r].x * qv.x + s[r].y * qv.y + s[r].z * qv.z + s[r].w * qv.w;
            res = warp_sum(res);
            if (lane == 0) {
                out_ptr[r] = __float2bfloat16_rn(res);
            }
        }

        const int64_t dst_slot = (int64_t)Slots[slot_row + (int64_t)(tok - start) * slot_s1];
        if (dst_slot > 0 && dst_slot < num_slots) {
            const int64_t dst_base = dst_slot * state_s0 + head_off + (int64_t)v_base * 128 + lane * 4;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                st_state_cs_v4(
                    reinterpret_cast<float4*>(State + dst_base + (int64_t)r * 128), s[r]
                );
            }
        }
    }
}

// Fast per-head (group_size=64) RMSNormGated (norm_before_gate=False, activation=silu).
// Grid: (num_tokens, num_heads), Block: 64 threads (19 regs, 8B smem, 0 spills).
__global__ __launch_bounds__(64, 8) void rmsnorm_gated_64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t stride_x_tok,
    int64_t stride_z_tok,
    int64_t stride_out_tok,
    float eps,
    int w_is_fp32
) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;  // 0..63
    const int col = head * 64 + tid;

    const float xv = __bfloat162float(x[tok * stride_x_tok + col]);
    const float zv = __bfloat162float(z[tok * stride_z_tok + col]);
    const float xz = xv * silu_f(zv);

    float sq = xz * xz;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    __shared__ float warp_sum_s[2];
    if ((tid & 31) == 0) warp_sum_s[tid >> 5] = sq;
    __syncthreads();

    const float inv_rms = rsqrtf((warp_sum_s[0] + warp_sum_s[1]) * (1.0f / 64.0f) + eps);
    const float wv = w_is_fp32
        ? reinterpret_cast<const float*>(w)[col]
        : __bfloat162float(w[col]);
    out[tok * stride_out_tok + col] = __float2bfloat16_rn(xz * inv_rms * wv);
}

}  // namespace

extern "C" int gdp_rec_w4r4_run(
    const void* Q, const void* K, const void* V,
    const void* G, const void* Beta,
    const void* A_log, const void* Dt_bias,
    void* State, const void* Slots, const void* Offsets, const void* Accepted,
    void* Out,
    int num_seqs, int num_slots, int num_tokens, int H, int window,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t g_s0, int64_t g_s1,
    int64_t b_s0, int64_t b_s1, int64_t b_s2,
    int64_t slot_s0, int64_t slot_s1,
    int64_t state_s0,
    float decay_lb, int has_lb, int g_is_fp32, int b_is_fp32,
    void* stream
) {
    if (num_seqs <= 0 || H <= 0) return 0;
    gdp_rec_w4r4_kernel<<<dim3(4, H, num_seqs), 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        G, Beta, (const float*)A_log, (const float*)Dt_bias,
        (float*)State, (const int32_t*)Slots, (const int32_t*)Offsets, (const int32_t*)Accepted,
        (__nv_bfloat16*)Out, num_slots, num_tokens, H, window,
        q_s0, q_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, g_s0, g_s1, b_s0, b_s1, b_s2,
        slot_s0, slot_s1, state_s0, decay_lb, has_lb, g_is_fp32, b_is_fp32
    );
    return (int)cudaGetLastError();
}

extern "C" int rmsnorm_gated_64_run(
    const void* x, const void* z, const void* w, void* out,
    int num_tokens, int num_heads,
    int64_t stride_x_tok, int64_t stride_z_tok, int64_t stride_out_tok,
    float eps, int w_is_fp32, void* stream
) {
    if (num_tokens <= 0 || num_heads <= 0) return 0;
    rmsnorm_gated_64_kernel<<<dim3(num_tokens, num_heads), 64, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
        (__nv_bfloat16*)out, stride_x_tok, stride_z_tok, stride_out_tok, eps, w_is_fp32
    );
    return (int)cudaGetLastError();
}
