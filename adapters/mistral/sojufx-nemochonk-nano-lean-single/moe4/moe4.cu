// Sparse 4-bit routed experts v2 for decode steps of 1..16 tokens (GB10 sm_121a).
// Optimizations over v1:
//   1. Fused plan_and_prepare<<<1 + T, 192>>> (eliminates 1 grid barrier per layer).
//   2. Direct accumulation into shared-memory `sum` per active 32-col W2 group,
//      eliminating `float out[P][32]` and cutting stack frame from 512..896 B -> 128 B
//      (and 0 B / 64 regs for P=1). Bit-exact (cos=1.000000) vs v1.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef NP
#define NP 512
#endif
namespace {
constexpr int LAT = 768, MID = 4096, TOPK = 10, MAX_T = 16, SLOTS = MAX_T * TOPK, P_MAX = 4;
constexpr int PART = NP, PARTS = MID / PART, GROUP = 32;
constexpr int COL = LAT / 2, GROUP_BYTES = (1 + GROUP) * COL;
constexpr float H_SCALE = 128.0f;
constexpr float CUT = 1e-3f;
#ifndef NB
#define NB 6
#endif
constexpr int BATCH = NB;

struct Job { int expert, n, slot[P_MAX]; };
struct Scratch {
    Job jobs[SLOTS];
    int count;
    float inv[MAX_T];
    alignas(256) __half x[MAX_T][LAT];
    alignas(256) float part[SLOTS][PARTS][LAT];
};

__device__ __forceinline__ int paired(int i) { return (i & ~7) | ((i & 3) << 1) | ((i >> 2) & 1); }

__device__ __forceinline__ __half2 decode(uint32_t w, int k) {
    const uint32_t s = k <= 3 ? w << (12 - 4 * k) : w;
    const uint32_t m = k <= 2 ? w << (9 - 4 * k) : w >> 3;
    __half2 v;
    reinterpret_cast<uint32_t&>(v) = (s & 0x80008000u) | (m & 0x0E000E00u);
    return v;
}

__device__ __forceinline__ float down(uint32_t nibbles, int k) {
    return __uint_as_float((127u - ((nibbles >> (4 * k)) & 15u)) << 23);
}

__device__ __forceinline__ uint4 stream(const void* p) { return *reinterpret_cast<const uint4*>(p); }
struct Wide { uint64_t v[4]; };
#ifndef HINT
#define HINT ".L1::no_allocate.L2::evict_first.L2::256B"
#endif
__device__ __forceinline__ Wide wide(const void* p) {
    Wide w;
    asm volatile("ld.global" HINT ".v4.b64 {%0,%1,%2,%3}, [%4];" : "=l"(w.v[0]), "=l"(w.v[1]), "=l"(w.v[2]), "=l"(w.v[3]) : "l"(p));
    return w;
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Fused plan (block 0) + prepare (blocks 1..T), both using 192 threads.
__global__ void plan_and_prepare(const int32_t* ids, const float* w, const __nv_bfloat16* x, Scratch* s, int slots) {
    const int i = threadIdx.x;
    if (blockIdx.x == 0) {
        __shared__ int id[SLOTS], rank[SLOTS], lead[SLOTS];
        if (i < slots) id[i] = w[i] != 0.0f ? ids[i] : -1;
        __syncthreads();
        int r = 0;
        if (i < slots) {
            for (int j = 0; j < i; ++j) r += id[j] == id[i];
            rank[i] = r;
            lead[i] = id[i] >= 0 && r % P_MAX == 0;
        }
        __syncthreads();
        if (i < slots) {
            int first = i, job = 0, members = 0;
            if (id[i] >= 0) {
                for (int j = 0; j < slots; ++j)
                    if (id[j] == id[i] && rank[j] / P_MAX == r / P_MAX) {
                        ++members;
                        if (rank[j] % P_MAX == 0) first = j;
                    }
                for (int j = 0; j < first; ++j) job += lead[j];
                s->jobs[job].slot[r % P_MAX] = i;
                if (first == i) { s->jobs[job].expert = id[i]; s->jobs[job].n = members; }
            }
        }
        if (i == 0) {
            int n = 0;
            for (int j = 0; j < slots; ++j) n += lead[j];
            s->count = n;
        }
    } else {
        __shared__ float peak[LAT / 4];
        const int t = blockIdx.x - 1;
        float v[4], m = 0;
        for (int k = 0; k < 4; ++k) { v[k] = __bfloat162float(x[t * LAT + i * 4 + k]); m = fmaxf(m, fabsf(v[k])); }
        peak[i] = m;
        for (int span = LAT / 8; span >= 3; span /= 2) {
            __syncthreads();
            if (i < span) peak[i] = fmaxf(peak[i], peak[i + span]);
        }
        __syncthreads();
        m = fmaxf(fmaxf(peak[0], peak[1]), peak[2]);
        const float up = m > 0 ? exp2f(14 - ilogbf(m)) : 1.0f;
        for (int k = 0; k < 4; ++k) s->x[t][paired(i * 4 + k)] = __float2half(v[k] * up);
        if (i == 0) s->inv[t] = 0x1p14f / up;
    }
}

template <int P>
__device__ __forceinline__ void expert(const uint8_t* w1, const uint4* m1, const uint8_t* w2, const float* r2, const float* rw,
                                       const Job& job, Scratch* s, int part, char* shm) {
    auto x = (__half2*)shm;
    auto h = (__half*)(shm + P * LAT * 2);
    auto sum = (float*)(shm + P * (LAT + PART) * 2);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int i = tid; i < P * LAT / 8; i += blockDim.x)
        ((uint4*)x)[i] = reinterpret_cast<const uint4*>(s->x[job.slot[i / (LAT / 8)] / TOPK])[i % (LAT / 8)];
    for (int i = tid; i < 4 * P * LAT; i += blockDim.x)
        sum[i] = 0.0f;
    float inv[P];
    for (int p = 0; p < P; ++p) inv[p] = s->inv[job.slot[p] / TOPK] * 0.0625f;
    __syncthreads();

    for (int it = 0; it < PART / 32; ++it) {
        const int local = it * 32 + warp * 8 + lane / 4, row = part * PART + local, c = lane % 4;
        const uint8_t* line = w1 + size_t(row) * (LAT / 2) + c * 32;
        const Wide q[3] = {wide(line), wide(line + 128), wide(line + 256)};
        const uint4 meta = m1[row];
        float acc[P];
        for (int p = 0; p < P; ++p) acc[p] = 0;
        for (int k = 0; k < 3; ++k)
            for (int half = 0; half < 2; ++half) {
                const int block = k * 8 + c * 2 + half;
                __half2 a[P];
                for (int p = 0; p < P; ++p) a[p] = __float2half2_rn(0.0f);
                for (int g = 0; g < 4; ++g) {
                    const uint64_t pair = q[k].v[half * 2 + g / 2];
                    const uint32_t w = g & 1 ? uint32_t(pair >> 32) : uint32_t(pair);
                    __half2 v[4];
                    for (int n = 0; n < 4; ++n) v[n] = decode(w, n);
                    for (int p = 0; p < P; ++p) {
                        const uint4 xs = ((const uint4*)x)[p * (LAT / 8) + block * 4 + g];
                        for (int n = 0; n < 4; ++n) {
                            const uint32_t bits = word(xs, n);
                            a[p] = __hfma2(v[n], reinterpret_cast<const __half2&>(bits), a[p]);
                        }
                    }
                }
                const float f = down(word(meta, k), c * 2 + half);
                for (int p = 0; p < P; ++p) acc[p] += (__low2float(a[p]) + __high2float(a[p])) * f;
            }
        const float scale = __uint_as_float(meta.w);
        for (int p = 0; p < P; ++p) {
            float z = acc[p];
            for (int d = 2; d; d >>= 1) z += __shfl_xor_sync(~0u, z, d);
            if (c == 0) {
                z = fmaxf(16.0f * tanhf(z * scale * inv[p]), 0.0f);
                h[p * PART + local] = __float2half(z * z * H_SCALE);
            }
        }
    }
    __syncthreads();

    float cut[P];
    for (int p = 0; p < P; ++p) {
        float top = 0;
        for (int i = lane; i < PART; i += 32) top = fmaxf(top, __half2float(h[p * PART + i]));
        for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, d));
        cut[p] = top * CUT;
    }
    const int l16 = lane < COL / 16 ? lane : 0;
    for (int g = warp; g < PART / GROUP; g += 4) {
        bool on = false;
        for (int p = 0; p < P; ++p) on |= __half2float(h[p * PART + g * GROUP + lane]) > cut[p];
        uint32_t live = __ballot_sync(~0u, on);
        if (!live) continue;
        const uint8_t* base = w2 + size_t(part * (PART / GROUP) + g) * GROUP_BYTES + l16 * 16;
        const uint4 sc = stream(base);
        __half2 a[P][16];
        for (int p = 0; p < P; ++p) for (int r = 0; r < 16; ++r) a[p][r] = __float2half2_rn(0.0f);
        while (live) {
            uint4 q[BATCH];
            int col[BATCH];
            for (int b = 0; b < BATCH; ++b) {
                col[b] = -1;
                if (live) {
                    col[b] = __ffs(live) - 1;
                    live &= live - 1;
                    q[b] = stream(base + (1 + col[b]) * COL);
                }
            }
            for (int b = 0; b < BATCH; ++b) {
                if (col[b] < 0) break;
                __half2 v[P];
                for (int p = 0; p < P; ++p) { const __half e = h[p * PART + g * GROUP + col[b]]; v[p] = __halves2half2(e, e); }
                for (int i = 0; i < 4; ++i) {
                    const uint32_t w = word(q[b], i);
                    for (int k = 0; k < 4; ++k) {
                        const __half2 c = decode(w, k);
                        for (int p = 0; p < P; ++p) a[p][i * 4 + k] = __hfma2(c, v[p], a[p][i * 4 + k]);
                    }
                }
            }
        }
        if (lane < COL / 16) {
            for (int p = 0; p < P; ++p) {
                float* dst = sum + (warp * P + p) * LAT + lane * 32;
                for (int i = 0; i < 4; ++i) {
                    const uint32_t w = word(sc, i);
                    for (int k = 0; k < 4; ++k) {
                        const float lo = down(w, k), hi = down(w, k + 4);
                        dst[i * 8 + k] += __low2float(a[p][i * 4 + k]) * lo;
                        dst[i * 8 + k + 4] += __high2float(a[p][i * 4 + k]) * hi;
                    }
                }
            }
        }
    }
    __syncthreads();
    float gain[P];
    for (int p = 0; p < P; ++p) gain[p] = rw[job.slot[p]] * (0x1p14f / H_SCALE);
    for (int d = tid; d < LAT; d += blockDim.x)
        for (int p = 0; p < P; ++p) {
            float v = 0;
            for (int k = 0; k < 4; ++k) v += sum[(k * P + p) * LAT + d];
            s->part[job.slot[p]][part][d] = v * r2[d] * gain[p];
        }
}

template <int LIMIT>
__global__ void experts_kernel(const uint8_t* w1, const uint4* m1, const uint8_t* w2, const float* r2, const float* rw, Scratch* s) {
    extern __shared__ __align__(16) char shm[];
    const int j = blockIdx.x / PARTS, part = blockIdx.x % PARTS;
    if (j >= s->count) return;
    const Job job = s->jobs[j];
    w1 += size_t(job.expert) * MID * LAT / 2;
    m1 += size_t(job.expert) * MID;
    w2 += size_t(job.expert) * (MID / GROUP) * GROUP_BYTES;
    r2 += size_t(job.expert) * LAT;
    if (job.n == 1) expert<1>(w1, m1, w2, r2, rw, job, s, part, shm);
    if constexpr (LIMIT >= 2) if (job.n == 2) expert<2>(w1, m1, w2, r2, rw, job, s, part, shm);
    if constexpr (LIMIT >= 3) if (job.n == 3) expert<3>(w1, m1, w2, r2, rw, job, s, part, shm);
    if constexpr (LIMIT >= 4) if (job.n == 4) expert<4>(w1, m1, w2, r2, rw, job, s, part, shm);
}

__global__ void finish(const int32_t* ids, const float* rw, const Scratch* s, __nv_bfloat16* out) {
    const int t = blockIdx.x, d = threadIdx.x;
    float sum = 0;
    for (int r = 0; r < TOPK; ++r) {
        const int slot = t * TOPK + r;
        if (ids[slot] >= 0 && rw[slot] != 0.0f)
            for (int g = 0; g < PARTS; ++g) sum += s->part[slot][g][d];
    }
    out[t * LAT + d] = __float2bfloat16_rn(sum);
}

__global__ void mark(const int32_t* ids, uint8_t* used, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0 && ids[i] < 512) used[ids[i]] = 1;
}

__global__ void expand(const uint8_t* cols, const uint8_t* used, uint8_t* rows) {
    __shared__ __align__(16) uint32_t tile[256][32];
    const int e = blockIdx.y, r0 = blockIdx.x / (MID / 256), c0 = blockIdx.x % (MID / 256), tid = threadIdx.x;
    if (!used[e]) return;
    cols += (size_t(e) * (MID / GROUP) + c0 * (256 / GROUP)) * GROUP_BYTES;
    const int lane = tid % 32;
    for (int cw = tid / 32; cw < 32; cw += blockDim.x / 32) {
        uint32_t v[8];
        for (int k = 0; k < 8; ++k)
            v[k] = reinterpret_cast<const uint32_t*>(cols + size_t(cw / 4) * GROUP_BYTES + (1 + cw % 4 * 8 + k) * COL + r0 * 128)[lane];
        for (int k = 0; k < 4; ++k) {
            const uint32_t a = v[k], b = v[k + 4];
            v[k] = (a & 0xFFFFu) | (b << 16); v[k + 4] = (a >> 16) | (b & 0xFFFF0000u);
        }
        for (int k = 0; k < 8; k += (k & 1) ? 3 : 1) {
            const uint32_t a = v[k], b = v[k + 2];
            v[k] = (a & 0x00FF00FFu) | ((b & 0x00FF00FFu) << 8); v[k + 2] = ((a >> 8) & 0x00FF00FFu) | (b & 0xFF00FF00u);
        }
        for (int k = 0; k < 8; k += 2) {
            const uint32_t a = v[k], b = v[k + 1];
            v[k] = (a & 0x0F0F0F0Fu) | ((b & 0x0F0F0F0Fu) << 4); v[k + 1] = ((a >> 4) & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
        }
        for (int k = 0; k < 8; ++k) tile[lane * 8 + k][cw] = v[k];
    }
    __syncthreads();
    rows += size_t(e) * LAT * (MID / 2) + c0 * 128;
    for (int i = tid; i < 256 * 8; i += blockDim.x)
        reinterpret_cast<uint4*>(rows + size_t(r0 * 256 + i / 8) * (MID / 2))[i % 8] = reinterpret_cast<const uint4*>(tile[i / 8])[i % 8];
}

template <int LIMIT>
void launch(const void* w1, const void* m1, const void* w2, const void* r2, const void* rw, Scratch* s, int slots, cudaStream_t q) {
    constexpr int bytes = LIMIT * ((LAT + PART) * 2 + 4 * LAT * 4);
    static const auto ready = cudaFuncSetAttribute(experts_kernel<LIMIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)ready;
    experts_kernel<LIMIT><<<slots * PARTS, 128, bytes, q>>>(
        (const uint8_t*)w1, (const uint4*)m1, (const uint8_t*)w2, (const float*)r2, (const float*)rw, s);
}
}  // namespace

extern "C" long nemo_moe4_scratch_bytes() { return sizeof(Scratch); }

extern "C" int nemo_moe4_run(const void* w1, const void* m1, const void* w2, const void* r2, const void* x, const void* ids,
                             const void* rw, void* out, void* scratch, int T, void* stream) {
    if (T < 1 || T > MAX_T) return -1;
    auto q = (cudaStream_t)stream;
    auto s = (Scratch*)scratch;
    const int slots = T * TOPK;
    static_assert(SLOTS <= 192 && LAT / 4 == 192, "plan_and_prepare uses 192 threads");
    plan_and_prepare<<<1 + T, 192, 0, q>>>((const int32_t*)ids, (const float*)rw, (const __nv_bfloat16*)x, s, slots);
    if (T == 1) launch<1>(w1, m1, w2, r2, rw, s, slots, q);
    else if (T == 2) launch<2>(w1, m1, w2, r2, rw, s, slots, q);
    else if (T == 3) launch<3>(w1, m1, w2, r2, rw, s, slots, q);
    else launch<4>(w1, m1, w2, r2, rw, s, slots, q);
    finish<<<T, LAT, 0, q>>>((const int32_t*)ids, (const float*)rw, s, (__nv_bfloat16*)out);
    return (int)cudaGetLastError();
}

extern "C" int nemo_moe4_expand(const void* cols, const void* ids, void* used, void* rows, int n, void* stream) {
    auto q = (cudaStream_t)stream;
    cudaMemsetAsync(used, 0, 512, q);
    mark<<<(n + 255) / 256, 256, 0, q>>>((const int32_t*)ids, (uint8_t*)used, n);
    expand<<<dim3(LAT / 256 * (MID / 256), 512), 128, 0, q>>>((const uint8_t*)cols, (const uint8_t*)used, (uint8_t*)rows);
    return (int)cudaGetLastError();
}
