#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);                          // larger value wins; on equal values the lower index wins
}

__device__ __forceinline__ void warp_reduce(float &v, int &i) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, off);
        int oi = __shfl_down_sync(0xffffffffu, i, off);
        if (better(ov, oi, v, i)) { v = ov; i = oi; }
    }
}

__device__ __forceinline__ void block_reduce(float &v, int &i) {   // result is valid in thread 0; blockDim.x is a multiple of 32
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    warp_reduce(v, i);
    if (lane == 0) { sv[warp] = v; si[warp] = i; }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sv[threadIdx.x] : -INFINITY;
    i = (threadIdx.x < nw) ? si[threadIdx.x] : INT_MAX;
    if (warp == 0) warp_reduce(v, i);
}

__global__ void argmax_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    float best = -INFINITY;
    int bidx = INT_MAX;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int n4 = N >> 2;
    bool aligned = (((uintptr_t)input) & 15) == 0;
    if (aligned) {
        const float4* in4 = reinterpret_cast<const float4*>(input);
        for (int j = tid; j < n4; j += stride) {                   // one 16-byte load per iteration
            float4 v = in4[j];
            int base = j << 2;
            if (better(v.x, base,     best, bidx)) { best = v.x; bidx = base; }
            if (better(v.y, base + 1, best, bidx)) { best = v.y; bidx = base + 1; }
            if (better(v.z, base + 2, best, bidx)) { best = v.z; bidx = base + 2; }
            if (better(v.w, base + 3, best, bidx)) { best = v.w; bidx = base + 3; }
        }
        for (int i = (n4 << 2) + tid; i < N; i += stride) {        // 0..3 leftover elements
            float x = input[i];
            if (better(x, i, best, bidx)) { best = x; bidx = i; }
        }
    } else {
        for (int i = tid; i < N; i += stride) {                    // scalar fallback for unaligned pointers
            float x = input[i];
            if (better(x, i, best, bidx)) { best = x; bidx = i; }
        }
    }
    block_reduce(best, bidx);
    if (threadIdx.x == 0) {
        block_vals[blockIdx.x] = best;
        block_idxs[blockIdx.x] = bidx;
    }
}

__global__ void argmax_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    float best = -INFINITY;
    int bidx = INT_MAX;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {   // each thread folds several block results
        float v = block_vals[b];
        int i = block_idxs[b];
        if (better(v, i, best, bidx)) { best = v; bidx = i; }
    }
    block_reduce(best, bidx);
    if (threadIdx.x == 0) result[0] = bidx;
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int work = (N + 3) / 4;                                        // one thread handles 4 elements per iteration
    int blocks = (work + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;                              // the grid-stride loop covers the rest

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}