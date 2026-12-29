#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float swish_val(float x) {
    return x / (1.0f + expf(-x));                                   // x * sigmoid(x); overflow of expf gives x/inf = -0, correct limit
}

__global__ void swish_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    bool aligned = ((((uintptr_t)input) | ((uintptr_t)output)) & 15) == 0;   // both buffers 16-byte aligned?
    if (aligned) {
        int n4 = N >> 2;                                            // number of full float4 groups
        const float4* in4 = reinterpret_cast<const float4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
        for (int i = tid; i < n4; i += stride) {                    // one 16-byte load/store per iteration
            float4 v = in4[i];
            v.x = swish_val(v.x);
            v.y = swish_val(v.y);
            v.z = swish_val(v.z);
            v.w = swish_val(v.w);
            out4[i] = v;
        }
        for (int i = (n4 << 2) + tid; i < N; i += stride) {         // the 0..3 leftover elements
            output[i] = swish_val(input[i]);
        }
    } else {
        for (int i = tid; i < N; i += stride) {                     // scalar fallback for unaligned buffers
            output[i] = swish_val(input[i]);
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int work = (N >> 2) > 0 ? (N >> 2) : N;                         // one thread handles 4 elements on the vector path
    int blocks = (work + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;                             // the grid-stride loop covers the rest
    swish_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}