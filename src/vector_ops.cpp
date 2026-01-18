#include "utils.h"
#include <hip/hip_runtime.h>

// 向量加法 kernel
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// 向量点积 kernel
__global__ void vector_dot_kernel(const float* a, const float* b, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float sdata[256];

    if (idx < n) {
        sdata[threadIdx.x] = a[idx] * b[idx];
    } else {
        sdata[threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // 归约
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, sdata[0]);
    }
}

// SAXPY kernel: y = a*x + y
__global__ void saxpy_kernel(float a, const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}

// 向量归约 kernel
__global__ void vector_reduce_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float sdata[256];

    sdata[threadIdx.x] = (idx < n) ? input[idx] : 0.0f;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// 测试向量加法
void test_vector_add(int size) {
    print_test_header("向量加法测试");

    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;

    HIP_CHECK(hipHostMalloc(&h_a, size * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_b, size * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_c, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_a, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_c, size * sizeof(float)));

    // 初始化数据
    for (int i = 0; i < size; i++) {
        h_a[i] = static_cast<float>(rand() % 100);
        h_b[i] = static_cast<float>(rand() % 100);
    }

    HIP_CHECK(hipMemcpy(d_a, h_a, size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b, size * sizeof(float), hipMemcpyHostToDevice));

    int threads_per_block = 256;
    int blocks = (size + threads_per_block - 1) / threads_per_block;

    int iterations = 100;
    Timer timer;

    // Warmup
    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(vector_add_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_a, d_b, d_c, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(vector_add_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_a, d_b, d_c, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    HIP_CHECK(hipMemcpy(h_c, d_c, size * sizeof(float), hipMemcpyDeviceToHost));

    // 验证
    bool correct = true;
    for (int i = 0; i < std::min(100, size); i++) {
        if (std::abs(h_c[i] - (h_a[i] + h_b[i])) > 1e-5) {
            correct = false;
            break;
        }
    }

    int64_t operations = size * iterations;
    double gflops = calculate_gflops(operations, time);
    double throughput = size * 3 * sizeof(float) * iterations / time / 1e9;

    print_result("向量大小", (double)size / 1e6, "M elements");
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", throughput, "GB/s");
    print_result("GFLOPS", gflops, "");
    print_result("结果验证", correct ? "通过" : "失败", "");

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_b));
    HIP_CHECK(hipHostFree(h_c));
}

// 测试 SAXPY
void test_saxpy(int size) {
    print_test_header("SAXPY 测试 (y = a*x + y)");

    float a = 2.5f;
    float *h_x, *h_y;
    float *d_x, *d_y;

    HIP_CHECK(hipHostMalloc(&h_x, size * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_y, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, size * sizeof(float)));

    for (int i = 0; i < size; i++) {
        h_x[i] = static_cast<float>(rand() % 100);
        h_y[i] = static_cast<float>(rand() % 100);
    }

    HIP_CHECK(hipMemcpy(d_x, h_x, size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y, size * sizeof(float), hipMemcpyHostToDevice));

    int threads_per_block = 256;
    int blocks = (size + threads_per_block - 1) / threads_per_block;

    int iterations = 100;
    Timer timer;

    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(saxpy_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          a, d_x, d_y, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(saxpy_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          a, d_x, d_y, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    HIP_CHECK(hipMemcpy(h_y, d_y, size * sizeof(float), hipMemcpyDeviceToHost));

    int64_t operations = size * 2 * iterations;
    double gflops = calculate_gflops(operations, time);
    double throughput = size * 3 * sizeof(float) * iterations / time / 1e9;

    print_result("向量大小", (double)size / 1e6, "M elements");
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", throughput, "GB/s");
    print_result("GFLOPS", gflops, "");

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipHostFree(h_x));
    HIP_CHECK(hipHostFree(h_y));
}

// 测试向量点积
void test_vector_dot(int size) {
    print_test_header("向量点积测试");

    float *h_a, *h_b, *h_result;
    float *d_a, *d_b, *d_result;

    HIP_CHECK(hipHostMalloc(&h_a, size * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_b, size * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_result, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_a, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(float)));

    for (int i = 0; i < size; i++) {
        h_a[i] = static_cast<float>(rand() % 100);
        h_b[i] = static_cast<float>(rand() % 100);
    }

    HIP_CHECK(hipMemcpy(d_a, h_a, size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b, size * sizeof(float), hipMemcpyHostToDevice));

    int threads_per_block = 256;
    int blocks = (size + threads_per_block - 1) / threads_per_block;

    int iterations = 100;
    Timer timer;

    HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));

    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(vector_dot_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_a, d_b, d_result, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));

    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));
        hipLaunchKernelGGL(vector_dot_kernel, dim3(blocks), dim3(threads_per_block), 0, 0,
                          d_a, d_b, d_result, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    HIP_CHECK(hipMemcpy(h_result, d_result, sizeof(float), hipMemcpyDeviceToHost));

    int64_t operations = size * 2 * iterations;
    double gflops = calculate_gflops(operations, time);

    print_result("向量大小", (double)size / 1e6, "M elements");
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("GFLOPS", gflops, "");
    print_result("点积结果", h_result[0], "");

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_result));
    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_b));
    HIP_CHECK(hipHostFree(h_result));
}

int main() {
    print_gpu_info();

    int size = 64 * 1024 * 1024; // 64M elements

    test_vector_add(size);
    test_saxpy(size);
    test_vector_dot(size);

    return 0;
}
