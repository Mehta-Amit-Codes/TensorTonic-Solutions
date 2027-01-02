#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ double warp_sum(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double block_sum(double v) {            // result valid in thread 0
    __shared__ double sh[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0;
    if (warp == 0) v = warp_sum(v);
    return v;
}

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* x = input + (size_t)row * N;
    float* y = output + (size_t)row * N;
    __shared__ double s_inv;

    bool vec = ((N & 3) == 0) &&
               ((((uintptr_t)input) | ((uintptr_t)gamma) | ((uintptr_t)output)) & 15) == 0;   // rows stay 16-byte aligned

    double ss = 0.0;                                                 // double: squares of large floats overflow float32
    if (vec) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int n4 = N >> 2;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            float4 v = x4[j];
            double a = v.x, b = v.y, c = v.z, d = v.w;
            ss += a * a + b * b + c * c + d * d;
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            double v = x[j];
            ss += v * v;
        }
    }
    ss = block_sum(ss);
    if (threadIdx.x == 0) s_inv = 1.0 / sqrt(ss / (double)N + (double)eps);   // 1 / rms, correctly rounded
    __syncthreads();
    double inv = s_inv;

    if (vec) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* y4 = reinterpret_cast<float4*>(y);
        int n4 = N >> 2;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            float4 v = x4[j];
            float4 g = g4[j];
            float4 o;
            o.x = (float)((double)v.x * inv * (double)g.x);          // single rounding to float32
            o.y = (float)((double)v.y * inv * (double)g.y);
            o.z = (float)((double)v.z * inv * (double)g.z);
            o.w = (float)((double)v.w * inv * (double)g.w);
            y4[j] = o;
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x)
            y[j] = (float)((double)x[j] * inv * (double)gamma[j]);
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = ((N + 3) / 4 + 31) / 32 * 32;                      // about one thread per float4, whole warps only
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}