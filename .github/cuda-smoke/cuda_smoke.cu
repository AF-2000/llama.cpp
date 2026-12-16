#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA_ERROR: %s failed: %s (%d)\\n", #call, cudaGetErrorString(err__), (int)err__); \
        return 1; \
    } \
} while (0)

__global__ void smoke_kernel(const int *in, int *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = in[i] * 3 + 7;
}

int main() {
    int count = 1 << 20;
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 1) {
        std::fprintf(stderr, "CUDA_ERROR: no CUDA-capable device detected\\n");
        return 2;
    }

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("Device %d: %s, compute capability %d.%d, %.0f MiB VRAM\\n",
        device, prop.name, prop.major, prop.minor,
        (double)prop.totalGlobalMem / (1024.0 * 1024.0));

    std::vector<int> host_in(count), host_out(count, 0);
    for (int i = 0; i < count; ++i) host_in[i] = i;

    int *device_in = nullptr, *device_out = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&device_out, count * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in.data(), count * sizeof(int), cudaMemcpyHostToDevice));

    smoke_kernel<<<(count + 255) / 256, 256>>>(device_in, device_out, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_out.data(), device_out, count * sizeof(int), cudaMemcpyDeviceToHost));

    for (int i = 0; i < count; ++i) {
        if (host_out[i] != host_in[i] * 3 + 7) {
            std::fprintf(stderr, "CUDA_ERROR: validation failed at index %d\\n", i);
            cudaFree(device_in);
            cudaFree(device_out);
            return 3;
        }
    }

    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
    CUDA_CHECK(cudaDeviceReset());
    std::puts("CUDA_SMOKE_PASS");
    return 0;
}
