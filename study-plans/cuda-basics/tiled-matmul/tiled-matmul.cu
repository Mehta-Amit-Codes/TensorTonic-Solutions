#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE_DIM + ty;   // row of C this thread owns
    const int col = blockIdx.x * TILE_DIM + tx;   // column of C this thread owns

    float acc = 0.0f;                             // accumulator lives in a register
    const int numTiles = (K + TILE_DIM - 1) / TILE_DIM;

    for (int t = 0; t < numTiles; ++t) {
        const int aCol = t * TILE_DIM + tx;
        const int bRow = t * TILE_DIM + ty;

        // Each thread loads one element of each tile. Reads are coalesced
        // (consecutive tx -> consecutive addresses). Out-of-range elements
        // load 0, so partial tiles add nothing to the dot product.
        As[ty][tx] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_DIM; ++k)
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        __syncthreads();                          // tiles are overwritten next iteration
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    tiled_matmul_kernel<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}