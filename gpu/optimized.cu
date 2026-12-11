#include "blur.cuh"

__global__ void tiled_blur(const Pixel* input, Pixel* output, int rows, int top_pad) {
    __shared__ Pixel tile[tile_height][tile_width];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int block_x = blockIdx.x * block_width;
    const int block_y = blockIdx.y * block_height;
    const int last_source_row = rows + 2 * top_pad - 1;

    for (int sy = ty; sy < tile_height; sy += block_height) {
        const int y = clamp(block_y + sy - radius + top_pad, last_source_row);
        tile[sy][tx + radius] = input[y * side + block_x + tx];
        if (tx < radius) {
            const int left = clamp(block_x + tx - radius, side - 1);
            const int right = clamp(block_x + block_width + tx, side - 1);
            tile[sy][tx] = input[y * side + left];
            tile[sy][tx + radius + block_width] = input[y * side + right];
        }
    }
    __syncthreads();

    unsigned total = 0;
    for (int dy = 0; dy < 2 * radius + 1; ++dy) {
        for (int dx = 0; dx < 2 * radius + 1; ++dx) {
            total += tile[ty + dy][tx + dx];
        }
    }
    output[(block_y + ty) * side + block_x + tx] = static_cast<Pixel>(total / 25);
}

void launch_tiled(const Pixel* input, Pixel* output, int rows, int top_pad, cudaStream_t stream) {
    const dim3 block(block_width, block_height);
    const dim3 grid(side / block_width, rows / block_height);
    tiled_blur<<<grid, block, 0, stream>>>(input, output, rows, top_pad);
    CUDA(cudaGetLastError());
}
