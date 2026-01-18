# ROCm 性能测试程序 - 快速开始

## 系统要求
- ROCm 7.1.1 或更高版本
- AMD Radeon RX 6800 XT (或兼容的 AMD GPU)
- Linux 系统

## 编译

```bash
# 编译所有测试程序
make all

# 编译单个程序
make build/matrix_mul_test
make build/vector_ops_test
make build/bandwidth_test
make build/fft_test
make build/image_process_test
```

## 运行测试

### 单个测试
```bash
./build/matrix_mul_test      # 矩阵乘法测试
./build/vector_ops_test      # 向量操作测试
./build/bandwidth_test      # 内存带宽测试
./build/fft_test           # FFT 测试
./build/image_process_test  # 图像处理测试
./build/benchmark_suite     # 综合测试套件
```

### 运行所有测试
```bash
make run
```

## 测试结果示例

### 矩阵乘法 (4096x4096x4096)
- 优化版本吞吐量: ~2500 GFLOPS
- 相比简单版本加速比: ~3.3x

### 内存带宽
- Host → Device: ~28 GB/s
- Device → Host: ~28 GB/s
- Kernel 拷贝: ~450 GB/s

### 图像处理 (4096x4096)
- Sobel 边缘检测: ~38,000 MPixels/s
- 高斯模糊: ~70,000 MPixels/s
- 图像旋转: ~86,000 MPixels/s

### FFT (4M points)
- 1D FFT: ~1600 GFLOPS
- 2D FFT (1024x1024): ~1200 GFLOPS

## 注意事项

1. GPU 可能需要从低功耗状态唤醒，第一次运行时性能可能较低
2. 测试数据量较大，建议至少 16GB 系统内存

## 清理

```bash
make clean
```

## 问题排查

如果编译失败，请检查：
- ROCm 是否正确安装：`which hipcc`
- GPU 驱动是否正常：`rocm-smi`
- 环境变量是否正确设置：`echo $ROCM_PATH`
