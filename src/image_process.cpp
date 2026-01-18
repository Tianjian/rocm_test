#include "utils.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>

// 图像卷积 kernel (3x3 Sobel 边缘检测)
__global__ void sobel_edge_detection_kernel(const unsigned char* input,
                                           unsigned char* output,
                                           int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 2 && y < height - 2) {
        // Sobel Gx kernel
        int gx = -1 * input[(y) * width + x] +
                  1 * input[(y) * width + x + 2] +
                 -2 * input[(y + 1) * width + x] +
                  2 * input[(y + 1) * width + x + 2] +
                 -1 * input[(y + 2) * width + x] +
                  1 * input[(y + 2) * width + x + 2];

        // Sobel Gy kernel
        int gy = -1 * input[(y) * width + x] +
                 -2 * input[(y) * width + x + 1] +
                 -1 * input[(y) * width + x + 2] +
                  1 * input[(y + 2) * width + x] +
                  2 * input[(y + 2) * width + x + 1] +
                  1 * input[(y + 2) * width + x + 2];

        int magnitude = sqrt(gx * gx + gy * gy);
        output[(y + 1) * width + x + 1] = min(255, magnitude);
    }
}

// 高斯模糊 kernel (5x5)
__global__ void gaussian_blur_kernel(const unsigned char* input,
                                    unsigned char* output,
                                    int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 2 && x < width - 2 && y >= 2 && y < height - 2) {
        // 5x5 高斯核
        float kernel[25] = {
            1, 4, 7, 4, 1,
            4, 16, 26, 16, 4,
            7, 26, 41, 26, 7,
            4, 16, 26, 16, 4,
            1, 4, 7, 4, 1
        };

        float sum = 0.0f;
        float weight_sum = 0.0f;

        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int px = x + kx;
                int py = y + ky;
                float weight = kernel[(ky + 2) * 5 + (kx + 2)];
                sum += input[py * width + px] * weight;
                weight_sum += weight;
            }
        }

        output[y * width + x] = (unsigned char)(sum / weight_sum);
    }
}

// 图像旋转 kernel
__global__ void image_rotate_kernel(const unsigned char* input,
                                   unsigned char* output,
                                   int width, int height,
                                   float angle) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float center_x = width / 2.0f;
    float center_y = height / 2.0f;
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    // 逆变换
    float src_x = (x - center_x) * cos_a + (y - center_y) * sin_a + center_x;
    float src_y = -(x - center_x) * sin_a + (y - center_y) * cos_a + center_y;

    if (x < width && y < height) {
        if (src_x >= 0 && src_x < width - 1 && src_y >= 0 && src_y < height - 1) {
            // 双线性插值
            int x0 = (int)src_x;
            int y0 = (int)src_y;
            float dx = src_x - x0;
            float dy = src_y - y0;

            output[y * width + x] =
                (unsigned char)(
                    (1 - dx) * (1 - dy) * input[y0 * width + x0] +
                    dx * (1 - dy) * input[y0 * width + (x0 + 1)] +
                    (1 - dx) * dy * input[(y0 + 1) * width + x0] +
                    dx * dy * input[(y0 + 1) * width + (x0 + 1)]
                );
        } else {
            output[y * width + x] = 0; // 边界填充黑色
        }
    }
}

// 直方图计算 kernel
__global__ void histogram_kernel(const unsigned char* input,
                                unsigned int* histogram,
                                int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ unsigned int s_hist[256];

    if (threadIdx.x < 256) {
        s_hist[threadIdx.x] = 0;
    }
    __syncthreads();

    if (idx < size) {
        atomicAdd(&s_hist[input[idx]], 1);
    }
    __syncthreads();

    if (threadIdx.x < 256) {
        atomicAdd(&histogram[threadIdx.x], s_hist[threadIdx.x]);
    }
}

// 测试 Sobel 边缘检测
void test_sobel_edge_detection(int width, int height) {
    print_test_header("Sobel 边缘检测测试");

    int size = width * height;

    unsigned char *h_input, *h_output, *h_temp;
    unsigned char *d_input, *d_output, *d_temp;

    HIP_CHECK(hipHostMalloc(&h_input, size));
    HIP_CHECK(hipHostMalloc(&h_output, size));
    HIP_CHECK(hipHostMalloc(&h_temp, size));
    HIP_CHECK(hipMalloc(&d_input, size));
    HIP_CHECK(hipMalloc(&d_output, size));
    HIP_CHECK(hipMalloc(&d_temp, size));

    // 生成测试图像 - 渐变加噪声
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float gradient = (float)x / width * 255;
            int noise = (rand() % 20) - 10;
            h_input[y * width + x] = (unsigned char)std::max(0, std::min(255, (int)gradient + noise));
        }
    }

    HIP_CHECK(hipMemcpy(d_input, h_input, size, hipMemcpyHostToDevice));

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    int iterations = 100;
    Timer timer;

    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(sobel_edge_detection_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(sobel_edge_detection_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    print_result("图像尺寸", (double)width, "x " + std::to_string(height));
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", width * height / (time / iterations) / 1e6, "MPixels/s");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipFree(d_temp));
    HIP_CHECK(hipHostFree(h_input));
    HIP_CHECK(hipHostFree(h_output));
    HIP_CHECK(hipHostFree(h_temp));
}

// 测试高斯模糊
void test_gaussian_blur(int width, int height) {
    print_test_header("高斯模糊测试");

    int size = width * height;

    unsigned char *h_input, *h_output;
    unsigned char *d_input, *d_output;

    HIP_CHECK(hipHostMalloc(&h_input, size));
    HIP_CHECK(hipHostMalloc(&h_output, size));
    HIP_CHECK(hipMalloc(&d_input, size));
    HIP_CHECK(hipMalloc(&d_output, size));

    // 生成测试图像
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            h_input[y * width + x] = (unsigned char)((x + y) % 256);
        }
    }

    HIP_CHECK(hipMemcpy(d_input, h_input, size, hipMemcpyHostToDevice));

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    int iterations = 100;
    Timer timer;

    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(gaussian_blur_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(gaussian_blur_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    print_result("图像尺寸", (double)width, "x " + std::to_string(height));
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", width * height / (time / iterations) / 1e6, "MPixels/s");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipHostFree(h_input));
    HIP_CHECK(hipHostFree(h_output));
}

// 测试图像旋转
void test_image_rotation(int width, int height) {
    print_test_header("图像旋转测试");

    int size = width * height;

    unsigned char *h_input, *h_output;
    unsigned char *d_input, *d_output;

    HIP_CHECK(hipHostMalloc(&h_input, size));
    HIP_CHECK(hipHostMalloc(&h_output, size));
    HIP_CHECK(hipMalloc(&d_input, size));
    HIP_CHECK(hipMalloc(&d_output, size));

    // 生成测试图像
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            h_input[y * width + x] = (unsigned char)((x + y) % 256);
        }
    }

    HIP_CHECK(hipMemcpy(d_input, h_input, size, hipMemcpyHostToDevice));

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    float angle = M_PI / 6; // 30 degrees

    int iterations = 100;
    Timer timer;

    for (int i = 0; i < 5; i++) {
        hipLaunchKernelGGL(image_rotate_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height, angle);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        hipLaunchKernelGGL(image_rotate_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_output, width, height, angle);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    print_result("图像尺寸", (double)width, "x " + std::to_string(height));
    print_result("旋转角度", angle * 180 / M_PI, "degrees");
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", width * height / (time / iterations) / 1e6, "MPixels/s");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipHostFree(h_input));
    HIP_CHECK(hipHostFree(h_output));
}

// 测试直方图计算
void test_histogram(int width, int height) {
    print_test_header("直方图计算测试");

    int size = width * height;

    unsigned char *h_input;
    unsigned int *h_histogram, *h_histogram_gold;
    unsigned char *d_input;
    unsigned int *d_histogram;

    HIP_CHECK(hipHostMalloc(&h_input, size));
    HIP_CHECK(hipHostMalloc(&h_histogram, 256 * sizeof(unsigned int)));
    HIP_CHECK(hipHostMalloc(&h_histogram_gold, 256 * sizeof(unsigned int)));
    HIP_CHECK(hipMalloc(&d_input, size));
    HIP_CHECK(hipMalloc(&d_histogram, 256 * sizeof(unsigned int)));

    // 生成测试图像
    for (int i = 0; i < size; i++) {
        h_input[i] = (unsigned char)(rand() % 256);
    }

    HIP_CHECK(hipMemcpy(d_input, h_input, size, hipMemcpyHostToDevice));

    // CPU 计算参考结果
    memset(h_histogram_gold, 0, 256 * sizeof(unsigned int));
    for (int i = 0; i < size; i++) {
        h_histogram_gold[h_input[i]]++;
    }

    dim3 blockSize(256);
    dim3 gridSize((size + blockSize.x - 1) / blockSize.x);

    int iterations = 100;
    Timer timer;

    for (int i = 0; i < 5; i++) {
        HIP_CHECK(hipMemset(d_histogram, 0, 256 * sizeof(unsigned int)));
        hipLaunchKernelGGL(histogram_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_histogram, size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    timer.start();
    for (int i = 0; i < iterations; i++) {
        HIP_CHECK(hipMemset(d_histogram, 0, 256 * sizeof(unsigned int)));
        hipLaunchKernelGGL(histogram_kernel, gridSize, blockSize, 0, 0,
                          d_input, d_histogram, size);
        HIP_CHECK(hipDeviceSynchronize());
    }
    double time = timer.stop();

    HIP_CHECK(hipMemcpy(h_histogram, d_histogram, 256 * sizeof(unsigned int), hipMemcpyDeviceToHost));

    // 验证
    bool correct = true;
    for (int i = 0; i < 256; i++) {
        if (h_histogram[i] != h_histogram_gold[i]) {
            correct = false;
            break;
        }
    }

    print_result("图像尺寸", (double)width, "x " + std::to_string(height));
    print_result("平均执行时间", time / iterations * 1000, "ms");
    print_result("吞吐量", size / (time / iterations) / 1e6, "MPixels/s");
    print_result("结果验证", correct ? "通过" : "失败", "");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_histogram));
    HIP_CHECK(hipHostFree(h_input));
    HIP_CHECK(hipHostFree(h_histogram));
    HIP_CHECK(hipHostFree(h_histogram_gold));
}

int main() {
    print_gpu_info();

    int width = 4096;
    int height = 4096;

    test_sobel_edge_detection(width, height);
    test_gaussian_blur(width, height);
    test_image_rotation(width, height);
    test_histogram(width, height);

    return 0;
}
