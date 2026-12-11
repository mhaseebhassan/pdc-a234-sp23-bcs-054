#include "blur.cuh"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

float median(std::vector<float> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void save_metrics(const std::filesystem::path& folder, const std::string& roll,
                  const std::string& version, const std::string& gpu, float kernel,
                  float baseline, float total = 0) {
    std::filesystem::create_directories(folder / version);
    std::ofstream out(folder / version / "kernel_metrics.json");
    if (!out) throw std::runtime_error("Cannot open GPU metrics file");
    out << std::fixed << std::setprecision(6)
        << "{\n  \"roll\": \"" << roll << "\",\n  \"version\": \"" << version
        << "\",\n  \"image_size\": \"4096x4096\",\n  \"gpu\": \"" << gpu
        << "\",\n  \"kernel_ms\": " << kernel
        << ",\n  \"speedup_vs_naive\": " << baseline / kernel;
    if (version == "async") out << ",\n  \"async_ms\": " << total;
    out << "\n}\n";
    std::cout << version << " kernel_ms=" << kernel << " speedup=" << baseline / kernel;
    if (version == "async") std::cout << " async_ms=" << total;
    std::cout << "\n";
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: blur roll image.raw output-folder\n";
        return 2;
    }
    try {
        std::vector<Pixel> input(image_bytes), naive(image_bytes), tiled(image_bytes);
        std::ifstream file(argv[2], std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(input.data()), input.size()) ||
            file.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("Expected exactly 4096x4096 raw bytes");
        }
        cudaDeviceProp properties{};
        CUDA(cudaGetDeviceProperties(&properties, 0));
        const std::string name(properties.name);
        const std::string gpu = name.find("T4") != std::string::npos ? "T4" : name;
        Pixel *device_input, *device_output;
        CUDA(cudaMalloc(&device_input, image_bytes));
        CUDA(cudaMalloc(&device_output, image_bytes));
        CUDA(cudaMemcpy(device_input, input.data(), image_bytes, cudaMemcpyHostToDevice));
        cudaEvent_t start, stop;
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));

        AsyncBlur async;
        async.prepare(input.data());
        std::vector<float> naive_ms, tiled_ms, async_ms, async_total;
        auto time_kernel = [&](auto launch) {
            CUDA(cudaEventRecord(start));
            launch();
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            float time = 0;
            CUDA(cudaEventElapsedTime(&time, start, stop));
            return time;
        };
        for (int trial = -3; trial < 31; ++trial) {
            const auto n = time_kernel([&] { launch_naive(device_input, device_output); });
            const auto t = time_kernel([&] { launch_tiled(device_input, device_output, side, 0); });
            const auto from = Clock::now();
            const auto a = async.run();
            const auto elapsed = std::chrono::duration<float, std::milli>(Clock::now() - from).count();
            if (trial >= 0) {
                naive_ms.push_back(n);
                tiled_ms.push_back(t);
                async_ms.push_back(a);
                async_total.push_back(elapsed);
            }
        }
        CUDA(cudaMemcpy(tiled.data(), device_output, image_bytes, cudaMemcpyDeviceToHost));
        launch_naive(device_input, device_output);
        CUDA(cudaMemcpy(naive.data(), device_output, image_bytes, cudaMemcpyDeviceToHost));
        if (naive != tiled || std::memcmp(naive.data(), async.output(), image_bytes)) {
            throw std::runtime_error("Blur variants disagree");
        }
        std::uint64_t checksum = 0;
        for (auto pixel : naive) checksum += pixel;
        const auto baseline = median(naive_ms);
        std::cout << "Device: " << name << "\nMatching outputs. checksum=" << checksum << "\n";
        save_metrics(argv[3], argv[1], "naive", gpu, baseline, baseline);
        save_metrics(argv[3], argv[1], "optimized", gpu, median(tiled_ms), baseline);
        save_metrics(argv[3], argv[1], "async", gpu, median(async_ms), baseline, median(async_total));
        CUDA(cudaEventDestroy(start));
        CUDA(cudaEventDestroy(stop));
        CUDA(cudaFree(device_input));
        CUDA(cudaFree(device_output));
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
