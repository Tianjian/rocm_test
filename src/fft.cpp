#include "utils.h"
#include <hip/hip_runtime.h>
#include <hipfft.h>

// HIPFFT 错误检查宏
#define HIPFFT_CHECK(call) \
    do { \
        hipfftResult err = call; \
        if (err != HIPFFT_SUCCESS) { \
            std::cerr << "HIPFFT error: " << err \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while(0)

// 简单的 1D FFT 测试
void test_fft_1d(int n, const std::string& name) {
    print_test_header(name);

    // 分配主机内存
    hipfftComplex *h_data, *h_result;
    hipfftComplex *d_data, *d_result;

    HIP_CHECK(hipHostMalloc(&h_data, n * sizeof(hipfftComplex)));
    HIP_CHECK(hipHostMalloc(&h_result, n * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_data, n * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_result, n * sizeof(hipfftComplex)));

    // 初始化数据 - 使用简单的正弦波
    for (int i = 0; i < n; i++) {
        float t = 2.0f * M_PI * i / n;
        h_data[i].x = std::sin(10.0f * t) + 0.5f * std::sin(20.0f * t);
        h_data[i].y = 0.0f;
    }

    HIP_CHECK(hipMemcpy(d_data, h_data, n * sizeof(hipfftComplex), hipMemcpyHostToDevice));

    // 创建 FFT plan
    hipfftHandle plan;
    HIPFFT_CHECK(hipfftCreate(&plan));
    HIPFFT_CHECK(hipfftPlan1d(&plan, n, HIPFFT_C2C, 1));

    Timer timer;
    int iterations = 100;

    // Warmup
    for (int i = 0; i < 5; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    HIP_CHECK(hipMemcpy(h_result, d_result, n * sizeof(hipfftComplex), hipMemcpyDeviceToHost));

    // 计算性能
    double time_per_fft = time / iterations;
    double gflops = calculate_gflops(5LL * n * log2(n) * iterations, time);

    print_result("FFT 大小", (double)n, "points");
    print_result("平均执行时间", time_per_fft * 1000, "ms");
    print_result("GFLOPS", gflops, "");

    // 逆变换验证
    HIPFFT_CHECK(hipfftExecC2C(plan, d_result, d_data, HIPFFT_BACKWARD));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_data, d_data, n * sizeof(hipfftComplex), hipMemcpyDeviceToHost));

    // 归一化
    for (int i = 0; i < n; i++) {
        h_data[i].x /= n;
        h_data[i].y /= n;
    }

    // 验证结果
    bool correct = true;
    for (int i = 0; i < n; i++) {
        if (std::abs(h_result[i].x - h_data[i].x) > 1e-3 ||
            std::abs(h_result[i].y - h_data[i].y) > 1e-3) {
            correct = false;
            break;
        }
    }

    print_result("逆变换验证", correct ? "通过" : "失败", "");

    // 清理
    HIPFFT_CHECK(hipfftDestroy(plan));
    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_result));
    HIP_CHECK(hipHostFree(h_data));
    HIP_CHECK(hipHostFree(h_result));
}

// 批量 FFT 测试
void test_fft_batch(int n, int batch, const std::string& name) {
    print_test_header(name);

    hipfftComplex *h_data, *h_result;
    hipfftComplex *d_data, *d_result;

    int total_size = n * batch;

    HIP_CHECK(hipHostMalloc(&h_data, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipHostMalloc(&h_result, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_data, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_result, total_size * sizeof(hipfftComplex)));

    // 初始化数据
    for (int b = 0; b < batch; b++) {
        for (int i = 0; i < n; i++) {
            float t = 2.0f * M_PI * i / n;
            h_data[b * n + i].x = std::sin((b + 1) * 10.0f * t);
            h_data[b * n + i].y = 0.0f;
        }
    }

    HIP_CHECK(hipMemcpy(d_data, h_data, total_size * sizeof(hipfftComplex), hipMemcpyHostToDevice));

    // 创建批量 FFT plan
    hipfftHandle plan;
    HIPFFT_CHECK(hipfftCreate(&plan));
    HIPFFT_CHECK(hipfftPlan1d(&plan, n, HIPFFT_C2C, batch));

    Timer timer;
    int iterations = 100;

    for (int i = 0; i < 5; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    double time_per_fft = time / iterations / batch;
    double gflops = calculate_gflops(5LL * n * log2(n) * batch * iterations, time);

    print_result("FFT 大小", (double)n, "points");
    print_result("批量大小", (double)batch, "");
    print_result("平均执行时间/FFT", time_per_fft * 1000, "ms");
    print_result("GFLOPS", gflops, "");

    // 清理
    HIPFFT_CHECK(hipfftDestroy(plan));
    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_result));
    HIP_CHECK(hipHostFree(h_data));
    HIP_CHECK(hipHostFree(h_result));
}

// 2D FFT 测试
void test_fft_2d(int nx, int ny, const std::string& name) {
    print_test_header(name);

    hipfftComplex *h_data, *h_result;
    hipfftComplex *d_data, *d_result;

    int total_size = nx * ny;

    HIP_CHECK(hipHostMalloc(&h_data, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipHostMalloc(&h_result, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_data, total_size * sizeof(hipfftComplex)));
    HIP_CHECK(hipMalloc(&d_result, total_size * sizeof(hipfftComplex)));

    // 初始化数据 - 2D 正弦波
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            float tx = 2.0f * M_PI * x / nx;
            float ty = 2.0f * M_PI * y / ny;
            h_data[y * nx + x].x = std::sin(10.0f * tx) * std::sin(10.0f * ty);
            h_data[y * nx + x].y = 0.0f;
        }
    }

    HIP_CHECK(hipMemcpy(d_data, h_data, total_size * sizeof(hipfftComplex), hipMemcpyHostToDevice));

    // 创建 2D FFT plan
    hipfftHandle plan;
    HIPFFT_CHECK(hipfftCreate(&plan));
    HIPFFT_CHECK(hipfftPlan2d(&plan, nx, ny, HIPFFT_C2C));

    Timer timer;
    int iterations = 100;

    for (int i = 0; i < 5; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIPFFT_CHECK(hipfftExecC2C(plan, d_data, d_result, HIPFFT_FORWARD));
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    double gflops = calculate_gflops(5LL * nx * ny * (log2(nx) + log2(ny)) * iterations, time);

    print_result("FFT 尺寸", (double)nx, "x " + std::to_string(ny));
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("GFLOPS", gflops, "");

    // 清理
    HIPFFT_CHECK(hipfftDestroy(plan));
    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_result));
    HIP_CHECK(hipHostFree(h_data));
    HIP_CHECK(hipHostFree(h_result));
}

int main() {
    print_gpu_info();

    // 测试不同大小的 FFT
    test_fft_1d(1024 * 1024, "1D FFT 测试 (1M points)");
    test_fft_1d(2048 * 2048, "1D FFT 测试 (4M points)");

    test_fft_batch(1024, 64, "批量 FFT 测试 (1024 points x 64 batches)");

    test_fft_2d(1024, 1024, "2D FFT 测试 (1024x1024)");

    return 0;
}
