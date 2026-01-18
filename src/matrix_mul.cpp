#include "utils.h"
#include <hip/hip_runtime.h>
#include <cmath>

// 简单的矩阵乘法 kernel
__global__ void matrix_mul_kernel_simple(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 优化的矩阵乘法 kernel (使用共享内存)
__global__ void matrix_mul_kernel_optimized(const float* A, const float* B, float* C, int M, int N, int K) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int row = by * blockDim.y + ty;
    int col = bx * blockDim.x + tx;

    const int TILE_SIZE = 16;
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // 加载到共享内存
        if (row < M && t * TILE_SIZE + tx < K) {
            As[ty][tx] = A[row * K + t * TILE_SIZE + tx];
        } else {
            As[ty][tx] = 0.0f;
        }

        if (col < N && t * TILE_SIZE + ty < K) {
            Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

        // 计算部分和
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// 初始化矩阵
void init_matrix(float* matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = static_cast<float>(rand() % 100) / 100.0f;
    }
}

// 测试矩阵乘法
void test_matrix_mul(int M, int N, int K, const std::string& name) {
    print_test_header(name);

    // 分配主机内存
    float *h_A, *h_B, *h_C, *h_C_ref;
    HIP_CHECK(hipHostMalloc(&h_A, M * K * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_B, K * N * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_C, M * N * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_C_ref, M * N * sizeof(float)));

    // 初始化矩阵
    init_matrix(h_A, M, K);
    init_matrix(h_B, K, N);

    // 分配设备内存
    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, K * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, M * N * sizeof(float)));

    // 拷贝数据到设备
    HIP_CHECK(hipMemcpy(d_A, h_A, M * K * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B, K * N * sizeof(float), hipMemcpyHostToDevice));

    // 设置 kernel 参数
    dim3 blockSize(16, 16);
    dim3 gridSize((N + blockSize.x - 1) / blockSize.x, (M + blockSize.y - 1) / blockSize.y);

    Timer timer;

    // 简单版本
    std::cout << "测试简单矩阵乘法版本..." << std::endl;
    int warmup = 5;
    int iterations = 10;

    for (int i = 0; i < warmup; i++) {
        hipLaunchKernelGGL(matrix_mul_kernel_simple,
                          gridSize, blockSize, 0, 0,
                          d_A, d_B, d_C, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(matrix_mul_kernel_simple,
                          gridSize, blockSize, 0, 0,
                          d_A, d_B, d_C, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time_simple = timer.stop();

    // 拷贝结果回主机
    HIP_CHECK(hipMemcpy(h_C, d_C, M * N * sizeof(float), hipMemcpyDeviceToHost));

    // 计算性能
    int64_t operations = 2LL * M * N * K * iterations;
    double gflops_simple = calculate_gflops(operations, time_simple);

    print_result("矩阵大小", (double)M * N * K / 1e6, "M elements");
    print_result("平均执行时间", time_simple / iterations * 1000, "ms");
    print_result("吞吐量", gflops_simple, "GFLOPS");

    // 优化版本
    std::cout << "\n测试优化矩阵乘法版本..." << std::endl;

    for (int i = 0; i < warmup; i++) {
        hipLaunchKernelGGL(matrix_mul_kernel_optimized,
                          gridSize, blockSize, 0, 0,
                          d_A, d_B, d_C, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(matrix_mul_kernel_optimized,
                          gridSize, blockSize, 0, 0,
                          d_A, d_B, d_C, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time_optimized = timer.stop();

    // 拷贝结果回主机
    HIP_CHECK(hipMemcpy(h_C_ref, d_C, M * N * sizeof(float), hipMemcpyDeviceToHost));

    // 计算性能
    double gflops_optimized = calculate_gflops(operations, time_optimized);
    double speedup = time_simple / time_optimized;

    print_result("平均执行时间", time_optimized / iterations * 1000, "ms");
    print_result("吞吐量", gflops_optimized, "GFLOPS");
    print_result("加速比", speedup, "x");

    // 验证结果
    bool correct = verify_matrix(h_C, h_C_ref, M * N);
    print_result("结果验证", correct ? "通过" : "失败", "");

    // 清理
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    HIP_CHECK(hipHostFree(h_A));
    HIP_CHECK(hipHostFree(h_B));
    HIP_CHECK(hipHostFree(h_C));
    HIP_CHECK(hipHostFree(h_C_ref));
}

int main() {
    print_gpu_info();

    // 测试不同规模的矩阵乘法
    test_matrix_mul(1024, 1024, 1024, "矩阵乘法测试 (1024x1024x1024)");
    test_matrix_mul(2048, 2048, 2048, "矩阵乘法测试 (2048x2048x2048)");
    test_matrix_mul(4096, 4096, 4096, "矩阵乘法测试 (4096x4096x4096)");

    return 0;
}
