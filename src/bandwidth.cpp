#include "utils.h"
#include <hip/hip_runtime.h>

// 全局内存读取 kernel
__global__ void global_memory_read_kernel(const float* data, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = 0.0f;
        // 顺序读取
        for (int i = 0; i < 32; i++) {
            int offset = (idx * 32 + i) % size;
            sum += data[offset];
        }
        result[idx] = sum;
    }
}

// 全局内存写入 kernel
__global__ void global_memory_write_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // 顺序写入
        for (int i = 0; i < 32; i++) {
            int offset = (idx * 32 + i) % size;
            data[offset] = static_cast<float>(idx);
        }
    }
}

// 全局内存拷贝 kernel
__global__ void global_memory_copy_kernel(const float* src, float* dst, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

// 拷贝性能测试 (使用 hipMemcpy)
void test_memcpy_bandwidth(int size, const std::string& name) {
    print_test_header(name);

    size_t bytes = size * sizeof(float);

    // 分配内存
    float *h_src, *h_dst;
    float *d_src, *d_dst;

    HIP_CHECK(hipHostMalloc(&h_src, bytes));
    HIP_CHECK(hipHostMalloc(&h_dst, bytes));
    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));

    // 初始化数据
    for (int i = 0; i < size; i++) {
        h_src[i] = static_cast<float>(i);
    }

    int iterations = 10;

    // Host to Device 拷贝
    Timer timer;
    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIP_CHECK(hipMemcpy(d_src, h_src, bytes, hipMemcpyHostToDevice));
    }
    double time_h2d = timer.stop();

    double bandwidth_h2d = calculate_bandwidth(bytes * iterations, time_h2d);
    print_result("Host -> Device 带宽", bandwidth_h2d, "GB/s");
    print_result("Host -> Device 时间", time_h2d / iterations * 1000, "ms");

    // Device to Host 拷贝
    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIP_CHECK(hipMemcpy(h_dst, d_dst, bytes, hipMemcpyDeviceToHost));
    }
    double time_d2h = timer.stop();

    double bandwidth_d2h = calculate_bandwidth(bytes * iterations, time_d2h);
    print_result("Device -> Host 带宽", bandwidth_d2h, "GB/s");
    print_result("Device -> Host 时间", time_d2h / iterations * 1000, "ms");

    // Device to Device 拷贝
    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIP_CHECK(hipMemcpy(d_dst, d_src, bytes, hipMemcpyDeviceToDevice));
    }
    double time_d2d = timer.stop();

    double bandwidth_d2d = calculate_bandwidth(bytes * iterations, time_d2d);
    print_result("Device -> Device 带宽", bandwidth_d2d, "GB/s");
    print_result("Device -> Device 时间", time_d2d / iterations * 1000, "ms");

    // 双向总带宽
    double total_bandwidth = bandwidth_h2d + bandwidth_d2h;
    print_result("双向总带宽", total_bandwidth, "GB/s");

    // 清理
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipHostFree(h_src));
    HIP_CHECK(hipHostFree(h_dst));
}

// Kernel 内存带宽测试
void test_kernel_bandwidth(int size, const std::string& name) {
    print_test_header(name);

    size_t bytes = size * sizeof(float);

    // 分配内存
    float *d_data, *d_result;

    HIP_CHECK(hipMalloc(&d_data, bytes));
    HIP_CHECK(hipMalloc(&d_result, bytes));

    int threads_per_block = 256;
    int blocks = (size + threads_per_block - 1) / threads_per_block;

    int iterations = 100;
    Timer timer;

    // 简单的拷贝测试（kernel）
    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(global_memory_copy_kernel,
                          dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_data, d_result, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(global_memory_copy_kernel,
                          dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_data, d_result, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time_copy = timer.stop();

    // 每次拷贝读取 size 个 float，写入 size 个 float
    int64_t bytes_copied = int64_t(size) * sizeof(float) * 2 * iterations;
    double bandwidth_copy = calculate_bandwidth(bytes_copied, time_copy);

    print_result("Kernel 拷贝带宽", bandwidth_copy, "GB/s");
    print_result("Kernel 拷贝时间", time_copy / iterations * 1000, "ms");

    // 清理
    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_result));
}

int main() {
    print_gpu_info();

    // 测试不同数据大小的带宽
    test_memcpy_bandwidth(64 * 1024 * 1024, "内存拷贝带宽测试 (256MB)");
    test_memcpy_bandwidth(128 * 1024 * 1024, "内存拷贝带宽测试 (512MB)");

    test_kernel_bandwidth(64 * 1024 * 1024, "Kernel 内存带宽测试 (256MB)");

    return 0;
}
