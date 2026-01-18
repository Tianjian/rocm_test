#ifndef UTILS_H
#define UTILS_H

#include <hip/hip_runtime.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>

// GPU 错误检查宏
#define HIP_CHECK(call) \
    do { \
        hipError_t err = call; \
        if (err != hipSuccess) { \
            std::cerr << "HIP error: " << hipGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while(0)

// 性能计时器类
class Timer {
public:
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    double stop() {
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end_time - start_time;
        return elapsed.count();
    }

    double stop_ms() {
        return stop() * 1000.0;
    }

private:
    std::chrono::high_resolution_clock::time_point start_time;
};

// GPU 信息查询
inline void print_gpu_info() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    std::cout << "GPU 信息:" << std::endl;
    std::cout << "  设备名称: " << prop.name << std::endl;
    std::cout << "  计算能力: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "  全局内存: " << prop.totalGlobalMem / (1024.0 * 1024.0) << " MB" << std::endl;
    std::cout << "  共享内存/块: " << prop.sharedMemPerBlock / 1024.0 << " KB" << std::endl;
    std::cout << "  最大线程/块: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "  最大线程/维度: " << prop.maxThreadsDim[0] << std::endl;
    std::cout << "  最大块/维度: " << prop.maxGridSize[0] << std::endl;
    std::cout << "  时钟频率: " << prop.clockRate / 1000.0 << " MHz" << std::endl;
    std::cout << "  多处理器数量: " << prop.multiProcessorCount << std::endl;
    std::cout << "  L2 缓存: " << prop.l2CacheSize / 1024.0 << " KB" << std::endl;
    std::cout << std::endl;
}

// 打印测试标题
inline void print_test_header(const std::string& title) {
    std::cout << "\n========================================" << std::endl;
    std::cout << title << std::endl;
    std::cout << "========================================\n" << std::endl;
}

// 打印性能结果
inline void print_result(const std::string& name, double value, const std::string& unit) {
    std::cout << std::setw(30) << std::left << name
              << ": " << std::setw(10) << std::fixed << std::setprecision(2)
              << value << " " << unit << std::endl;
}

// 打印性能结果 (字符串版本)
inline void print_result(const std::string& name, const std::string& value, const std::string& unit) {
    std::cout << std::setw(30) << std::left << name
              << ": " << std::setw(10) << value
              << " " << unit << std::endl;
}

// 计算吞吐量 (GFLOPS)
inline double calculate_gflops(int64_t operations, double time_seconds) {
    if (time_seconds <= 0.0) return 0.0;
    return (operations / time_seconds) / 1e9;
}

// 计算带宽 (GB/s)
inline double calculate_bandwidth(int64_t bytes, double time_seconds) {
    if (time_seconds <= 0.0) return 0.0;
    return (bytes / time_seconds) / 1e9;
}

// 验证矩阵结果
inline bool verify_matrix(const float* h_A, const float* h_B, int size, float epsilon = 1e-3) {
    for (int i = 0; i < size; i++) {
        if (std::abs(h_A[i] - h_B[i]) > epsilon) {
            return false;
        }
    }
    return true;
}

#endif // UTILS_H
