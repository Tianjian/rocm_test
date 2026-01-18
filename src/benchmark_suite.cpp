#include "utils.h"
#include <hip/hip_runtime.h>
#include <vector>
#include <map>
#include <iomanip>
#include <fstream>

// 性能结果结构体
struct BenchmarkResult {
    std::string name;
    double value;
    std::string unit;
};

// 测试套件类
class BenchmarkSuite {
private:
    std::vector<BenchmarkResult> results;
    std::map<std::string, double> gpu_metrics;

public:
    // 添加测试结果
    void add_result(const std::string& name, double value, const std::string& unit) {
        results.push_back({name, value, unit});
    }

    // 记录 GPU 状态
    void record_gpu_metrics() {
        // 这里可以调用 rocm-smi 来获取实时 GPU 状态
        // 简化版，只记录温度和利用率
        gpu_metrics["timestamp"] = std::chrono::system_clock::now().time_since_epoch().count();
    }

    // 打印所有结果摘要
    void print_summary() {
        print_test_header("性能测试摘要报告");

        std::cout << "\n【矩阵计算性能】" << std::endl;
        std::cout << "┌─────────────────────────────────┬────────────┬───────────┐" << std::endl;
        std::cout << "│ 测试项目                        │ 数值       │ 单位      │" << std::endl;
        std::cout << "├─────────────────────────────────┼────────────┼───────────┤" << std::endl;

        for (const auto& result : results) {
            if (result.name.find("矩阵") != std::string::npos ||
                result.name.find("GFLOPS") != std::string::npos) {
                std::cout << "│ " << std::setw(31) << std::left << result.name
                          << "│ " << std::setw(10) << std::fixed << std::setprecision(2) << result.value
                          << "│ " << std::setw(9) << result.unit << "│" << std::endl;
            }
        }
        std::cout << "└─────────────────────────────────┴────────────┴───────────┘" << std::endl;

        std::cout << "\n【内存带宽性能】" << std::endl;
        std::cout << "┌─────────────────────────────────┬────────────┬───────────┐" << std::endl;
        std::cout << "│ 测试项目                        │ 数值       │ 单位      │" << std::endl;
        std::cout << "├─────────────────────────────────┼────────────┼───────────┤" << std::endl;

        for (const auto& result : results) {
            if (result.unit == "GB/s" && result.name.find("带宽") != std::string::npos) {
                std::cout << "│ " << std::setw(31) << std::left << result.name
                          << "│ " << std::setw(10) << std::fixed << std::setprecision(2) << result.value
                          << "│ " << std::setw(9) << result.unit << "│" << std::endl;
            }
        }
        std::cout << "└─────────────────────────────────┴────────────┴───────────┘" << std::endl;

        std::cout << "\n【图像处理性能】" << std::endl;
        std::cout << "┌─────────────────────────────────┬────────────┬───────────┐" << std::endl;
        std::cout << "│ 测试项目                        │ 数值       │ 单位      │" << std::endl;
        std::cout << "├─────────────────────────────────┼────────────┼───────────┤" << std::endl;

        for (const auto& result : results) {
            if (result.name.find("Sobel") != std::string::npos ||
                result.name.find("高斯") != std::string::npos ||
                result.name.find("旋转") != std::string::npos ||
                result.name.find("直方图") != std::string::npos) {
                std::cout << "│ " << std::setw(31) << std::left << result.name
                          << "│ " << std::setw(10) << std::fixed << std::setprecision(2) << result.value
                          << "│ " << std::setw(9) << result.unit << "│" << std::endl;
            }
        }
        std::cout << "└─────────────────────────────────┴────────────┴───────────┘" << std::endl;

        std::cout << "\n【FFT 性能】" << std::endl;
        std::cout << "┌─────────────────────────────────┬────────────┬───────────┐" << std::endl;
        std::cout << "│ 测试项目                        │ 数值       │ 单位      │" << std::endl;
        std::cout << "├─────────────────────────────────┼────────────┼───────────┤" << std::endl;

        for (const auto& result : results) {
            if (result.name.find("FFT") != std::string::npos) {
                std::cout << "│ " << std::setw(31) << std::left << result.name
                          << "│ " << std::setw(10) << std::fixed << std::setprecision(2) << result.value
                          << "│ " << std::setw(9) << result.unit << "│" << std::endl;
            }
        }
        std::cout << "└─────────────────────────────────┴────────────┴───────────┘" << std::endl;

        // 计算综合评分
        double avg_gflops = 0.0;
        double avg_bandwidth = 0.0;
        int gflops_count = 0;
        int bandwidth_count = 0;

        for (const auto& result : results) {
            if (result.unit == "GFLOPS") {
                avg_gflops += result.value;
                gflops_count++;
            }
            if (result.unit == "GB/s") {
                avg_bandwidth += result.value;
                bandwidth_count++;
            }
        }

        if (gflops_count > 0) avg_gflops /= gflops_count;
        if (bandwidth_count > 0) avg_bandwidth /= bandwidth_count;

        std::cout << "\n【综合性能评分】" << std::endl;
        std::cout << "┌─────────────────────────────────┬────────────┬───────────┐" << std::endl;
        std::cout << "│ 指标                            │ 数值       │ 单位      │" << std::endl;
        std::cout << "├─────────────────────────────────┼────────────┼───────────┤" << std::endl;
        std::cout << "│ 平均 GFLOPS                     │ " << std::setw(10) << std::fixed << std::setprecision(2) << avg_gflops << "│ GFLOPS    │" << std::endl;
        std::cout << "│ 平均内存带宽                    │ " << std::setw(10) << std::fixed << std::setprecision(2) << avg_bandwidth << "│ GB/s      │" << std::endl;
        std::cout << "└─────────────────────────────────┴────────────┴───────────┘" << std::endl;

        // 硬件信息
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));

        std::cout << "\n【硬件信息】" << std::endl;
        std::cout << "┌─────────────────────────────────┬───────────────────────┐" << std::endl;
        std::cout << "│ 项目                            │ 信息                  │" << std::endl;
        std::cout << "├─────────────────────────────────┼───────────────────────┤" << std::endl;
        std::cout << "│ GPU 型号                        │ " << std::setw(21) << std::left << prop.name << "│" << std::endl;
        std::cout << "│ 计算能力                        │ " << std::setw(21) << std::left << (std::to_string(prop.major) + "." + std::to_string(prop.minor)) << "│" << std::endl;
        std::cout << "│ 全局内存                        │ " << std::setw(21) << std::left << (std::to_string(prop.totalGlobalMem / (1024 * 1024)) + " MB") << "│" << std::endl;
        std::cout << "│ 多处理器数量                    │ " << std::setw(21) << std::left << std::to_string(prop.multiProcessorCount) << "│" << std::endl;
        std::cout << "│ 时钟频率                        │ " << std::setw(21) << std::left << (std::to_string(prop.clockRate / 1000) + " MHz") << "│" << std::endl;
        std::cout << "└─────────────────────────────────┴───────────────────────┘" << std::endl;

        std::cout << "\n测试完成！" << std::endl;
        std::cout << "========================================\n" << std::endl;
    }

    // 保存结果到文件
    void save_results(const std::string& filename) {
        std::ofstream file(filename);
        if (file.is_open()) {
            file << "ROCm 性能测试结果\n";
            file << "==================\n\n";

            for (const auto& result : results) {
                file << result.name << ": " << result.value << " " << result.unit << "\n";
            }

            file.close();
            std::cout << "结果已保存到: " << filename << std::endl;
        }
    }
};

// 简单的性能测试 kernel
__global__ void simple_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = data[idx] * 2.0f + 1.0f;
    }
}

int main() {
    print_gpu_info();

    BenchmarkSuite suite;

    // 运行一些基础测试作为示例
    print_test_header("综合性能测试套件");

    const int size = 64 * 1024 * 1024;
    float *d_data;

    HIP_CHECK(hipMalloc(&d_data, size * sizeof(float)));

    dim3 blockSize(256);
    dim3 gridSize((size + blockSize.x - 1) / blockSize.x);

    Timer timer;
    int iterations = 100;

    // Warmup
    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(simple_kernel, gridSize, blockSize, 0, 0, d_data, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(simple_kernel, gridSize, blockSize, 0, 0, d_data, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    int64_t operations = size * 2 * iterations;
    double gflops = calculate_gflops(operations, time);
    double bandwidth = calculate_bandwidth(size * sizeof(float) * 2 * iterations, time);

    suite.add_result("简单内核吞吐量", gflops, "GFLOPS");
    suite.add_result("简单内核带宽", bandwidth, "GB/s");

    HIP_CHECK(hipFree(d_data));

    // 打印摘要
    suite.print_summary();

    return 0;
}
