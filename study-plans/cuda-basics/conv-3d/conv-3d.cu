#include <cuda_runtime.h>

#define MAX_SMEM_K 1024   // filters up to 1024 floats (4 KB) are staged in shared memory

__device__ __forceinline__ float window_sum(const float* __restrict__ p, const float* w,
                                            int W, int HW, int kD, int kH, int kW) {
    float acc = 0.0f;
    if (kD == 3 && kH == 3 && kW == 3) {
        // Fast path for the benchmark filter: weights live in registers, loops fully unrolled.
        float wr[27];
        #pragma unroll
        for (int t = 0; t < 27; t++) wr[t] = w[t];
        #pragma unroll
        for (int a = 0; a < 3; a++)
            #pragma unroll
            for (int b = 0; b < 3; b++)
                #pragma unroll
                for (int c = 0; c < 3; c++)
                    acc = fmaf(__ldg(p + a * HW + b * W + c), wr[a * 9 + b * 3 + c], acc);
        return acc;
    }
    // General case: same accumulation order (a, then b, then c).
    for (int a = 0; a < kD; a++)
        for (int b = 0; b < kH; b++) {
            const float* row = p + a * HW + b * W;
            const float* wrow = w + (a * kH + b) * kW;
            for (int c = 0; c < kW; c++)
                acc = fmaf(__ldg(row + c), wrow[c], acc);
        }
    return acc;
}

__global__ void conv3d_kernel(const float* __restrict__ input, const float* __restrict__ kernel,
                              float* __restrict__ output, int D, int H, int W, int kD, int kH, int kW) {
    __shared__ float ks[MAX_SMEM_K];

    const int outD = D - kD + 1;
    const int outH = H - kH + 1;
    const int outW = W - kW + 1;
    const int kVol = kD * kH * kW;
    const bool useSmem = (kVol <= MAX_SMEM_K);       // uniform across the whole grid

    // Cooperative filter load. Every thread takes part, so this must come before
    // the bounds check, otherwise __syncthreads() would be reached by only some threads.
    if (useSmem) {
        const int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
        const int nthreads = blockDim.x * blockDim.y * blockDim.z;
        for (int t = tid; t < kVol; t += nthreads) ks[t] = kernel[t];
        __syncthreads();
    }

    const int j = blockIdx.x * blockDim.x + threadIdx.x;   // column: fastest, so writes coalesce
    const int i = blockIdx.y * blockDim.y + threadIdx.y;   // row
    const int d = blockIdx.z * blockDim.z + threadIdx.z;   // depth
    if (d >= outD || i >= outH || j >= outW) return;

    const int HW = H * W;
    const float* p = input + d * HW + i * W + j;           // top-left-front corner of the window

    float result;
    if (useSmem) result = window_sum(p, ks, W, HW, kD, kH, kW);
    else         result = window_sum(p, kernel, W, HW, kD, kH, kW);

    output[(d * outH + i) * outW + j] = result;
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}