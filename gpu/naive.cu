#include "blur.cuh"

__global__ void naive_blur(const Pixel* input, Pixel* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= side || y >= side) return;
    unsigned total = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int row = clamp(y + dy, side - 1) * side;
        for (int dx = -radius; dx <= radius; ++dx) {
            total += input[row + clamp(x + dx, side - 1)];
        }
    }
    output[y * side + x] = static_cast<Pixel>(total / 25);
}

void launch_naive(const Pixel* input, Pixel* output, cudaStream_t stream) {
    const dim3 block(block_width, block_height);
    const dim3 grid(side / block_width, side / block_height);
    naive_blur<<<grid, block, 0, stream>>>(input, output);
    CUDA(cudaGetLastError());
}
