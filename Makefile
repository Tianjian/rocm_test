# ROCm 性能测试程序集合 Makefile

HIPCC = hipcc
HIPCC_FLAGS = -O3 -Wall -Wextra -I/opt/rocm-7.1.1/include/hipfft
ROCBLAS_LIB = -lrocblas
ROCFFT_LIB = -lrocfft

BUILD_DIR = build
SRC_DIR = src

# 测试程序
TARGETS = $(BUILD_DIR)/matrix_mul_test \
          $(BUILD_DIR)/vector_ops_test \
          $(BUILD_DIR)/bandwidth_test \
          $(BUILD_DIR)/fft_test \
          $(BUILD_DIR)/image_process_test \
          $(BUILD_DIR)/benchmark_suite

# 源文件
MATRIX_MUL_SRC = $(SRC_DIR)/matrix_mul.cpp $(SRC_DIR)/utils.cpp
VECTOR_OPS_SRC = $(SRC_DIR)/vector_ops.cpp $(SRC_DIR)/utils.cpp
BANDWIDTH_SRC = $(SRC_DIR)/bandwidth.cpp $(SRC_DIR)/utils.cpp
FFT_SRC = $(SRC_DIR)/fft.cpp $(SRC_DIR)/utils.cpp
IMAGE_PROCESS_SRC = $(SRC_DIR)/image_process.cpp $(SRC_DIR)/utils.cpp
BENCHMARK_SUITE_SRC = $(SRC_DIR)/benchmark_suite.cpp $(SRC_DIR)/utils.cpp

.PHONY: all clean run mkdir

all: mkdir $(TARGETS)

mkdir:
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/matrix_mul_test: $(MATRIX_MUL_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^

$(BUILD_DIR)/vector_ops_test: $(VECTOR_OPS_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^

$(BUILD_DIR)/bandwidth_test: $(BANDWIDTH_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^

$(BUILD_DIR)/fft_test: $(FFT_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^ -lhipfft

$(BUILD_DIR)/image_process_test: $(IMAGE_PROCESS_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^

$(BUILD_DIR)/benchmark_suite: $(BENCHMARK_SUITE_SRC)
	$(HIPCC) $(HIPCC_FLAGS) -o $@ $^ $(ROCBLAS_LIB) $(ROCFFT_LIB)

run: all
	@echo "=== ROCm 性能测试 ===" && echo
	@echo "1. 矩阵乘法测试"
	./$(BUILD_DIR)/matrix_mul_test
	@echo && echo "2. 向量操作测试"
	./$(BUILD_DIR)/vector_ops_test
	@echo && echo "3. 带宽测试"
	./$(BUILD_DIR)/bandwidth_test
	@echo && echo "4. FFT 测试"
	./$(BUILD_DIR)/fft_test
	@echo && echo "5. 图像处理测试"
	./$(BUILD_DIR)/image_process_test
	@echo && echo "=== 完整测试套件 ==="
	./$(BUILD_DIR)/benchmark_suite

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "ROCm 性能测试程序"
	@echo ""
	@echo "可用目标:"
	@echo "  make all        - 编译所有测试程序"
	@echo "  make run        - 运行所有测试"
	@echo "  make clean      - 清理编译输出"
	@echo "  make help       - 显示此帮助信息"
