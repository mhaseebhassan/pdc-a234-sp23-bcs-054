#include "blur.cuh"
#include <cstring>

AsyncBlur::AsyncBlur() {
    CUDA(cudaMallocHost(&staging, bands * padded_band_bytes));
    CUDA(cudaMallocHost(&host_output, image_bytes));
    CUDA(cudaMalloc(&device_output, image_bytes));
    for (int band = 0; band < bands; ++band) {
        CUDA(cudaMalloc(&device_input[band], padded_band_bytes));
        CUDA(cudaStreamCreateWithFlags(&streams[band], cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&starts[band]));
        CUDA(cudaEventCreate(&stops[band]));
    }
}

AsyncBlur::~AsyncBlur() {
    for (int band = 0; band < bands; ++band) {
        cudaEventDestroy(starts[band]);
        cudaEventDestroy(stops[band]);
        cudaStreamDestroy(streams[band]);
        cudaFree(device_input[band]);
    }
    cudaFree(device_output);
    cudaFreeHost(host_output);
    cudaFreeHost(staging);
}

void AsyncBlur::prepare(const Pixel* input) {
    for (int band = 0; band < bands; ++band) {
        Pixel* padded = staging + band * padded_band_bytes;
        for (int y = -radius; y < band_height + radius; ++y) {
            const int row = clamp(band * band_height + y, side - 1);
            std::memcpy(padded + (y + radius) * side, input + row * side, side);
        }
    }
}

float AsyncBlur::run() {
    for (int band = 0; band < bands; ++band) {
        CUDA(cudaMemcpyAsync(device_input[band], staging + band * padded_band_bytes,
                             padded_band_bytes, cudaMemcpyHostToDevice, streams[band]));
        CUDA(cudaEventRecord(starts[band], streams[band]));
        launch_tiled(device_input[band], device_output + band * band_bytes,
                     band_height, radius, streams[band]);
        CUDA(cudaEventRecord(stops[band], streams[band]));
    }
    for (int band = 0; band < bands; ++band) {
        CUDA(cudaMemcpyAsync(host_output + band * band_bytes, device_output + band * band_bytes,
                             band_bytes, cudaMemcpyDeviceToHost, streams[band]));
    }
    float kernel_sum = 0;
    for (int band = 0; band < bands; ++band) {
        CUDA(cudaStreamSynchronize(streams[band]));
        float kernel_ms = 0;
        CUDA(cudaEventElapsedTime(&kernel_ms, starts[band], stops[band]));
        kernel_sum += kernel_ms;
    }
    return kernel_sum;
}
