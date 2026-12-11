#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

constexpr int side = 4096;
constexpr int radius = 2;
constexpr int block_width = 32;
constexpr int block_height = 8;
constexpr int tile_width = block_width + 2 * radius;
constexpr int tile_height = block_height + 2 * radius;
constexpr int bands = 4;
constexpr int band_height = side / bands;
constexpr size_t image_bytes = static_cast<size_t>(side) * side;
constexpr size_t band_bytes = static_cast<size_t>(band_height) * side;
constexpr size_t padded_band_bytes = static_cast<size_t>(band_height + 2 * radius) * side;
using Pixel = std::uint8_t;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA(call) check(call, #call)

__host__ __device__ inline int clamp(int value, int last) {
    return value < 0 ? 0 : (value > last ? last : value);
}

void launch_naive(const Pixel* input, Pixel* output, cudaStream_t stream = nullptr);
void launch_tiled(const Pixel* input, Pixel* output, int rows, int top_pad,
                  cudaStream_t stream = nullptr);

class AsyncBlur {
public:
    AsyncBlur();
    ~AsyncBlur();
    AsyncBlur(const AsyncBlur&) = delete;
    AsyncBlur& operator=(const AsyncBlur&) = delete;
    void prepare(const Pixel* input);
    float run();
    const Pixel* output() const { return host_output; }

private:
    Pixel* staging{};
    Pixel* host_output{};
    Pixel* device_output{};
    Pixel* device_input[bands]{};
    cudaStream_t streams[bands]{};
    cudaEvent_t starts[bands]{};
    cudaEvent_t stops[bands]{};
};
