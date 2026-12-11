#include "blur.cuh"

__global__ void tiled_blur(const Pixel* input, Pixel* output, int rows, int top_pad) {
    __shared__ unsigned horizontal[tile_height][block_width];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x = blockIdx.x * block_width + tx;
    const int y = blockIdx.y * block_height;
    const int last_source_row = rows + 2 * top_pad - 1;

    for (int sy = ty; sy < tile_height; sy += block_height) {
        const int row = clamp(y + sy - radius + top_pad, last_source_row) * side;
        unsigned total = 0;
        // Each warp loads adjacent columns. Store the unrounded horizontal sums
        // so vertically adjacent output threads can share them.
        #pragma unroll
        for (int dx = -radius; dx <= radius; ++dx) {
            total += input[row + clamp(x + dx, side - 1)];
        }
        horizontal[sy][tx] = total;
    }
    __syncthreads();

    unsigned total = 0;
    #pragma unroll
    for (int dy = 0; dy < 2 * radius + 1; ++dy) {
        total += horizontal[ty + dy][tx];
    }
    output[(y + ty) * side + x] = static_cast<Pixel>(total / 25);
}

void launch_tiled(const Pixel* input, Pixel* output, int rows, int top_pad, cudaStream_t stream) {
    const dim3 block(block_width, block_height);
    const dim3 grid(side / block_width, rows / block_height);
    tiled_blur<<<grid, block, 0, stream>>>(input, output, rows, top_pad);
    CUDA(cudaGetLastError());
}
