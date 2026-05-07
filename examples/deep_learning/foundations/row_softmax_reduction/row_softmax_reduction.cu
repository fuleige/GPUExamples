#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kThreadsPerBlock = 256;
static_assert((kThreadsPerBlock & (kThreadsPerBlock - 1)) == 0,
              "reduction block size must be a power of two");

void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status == cudaSuccess) {
        return;
    }

    std::ostringstream message;
    message << "CUDA error at " << file << ":" << line << " while running " << expression
            << ": " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

// 所有 CUDA API 都通过统一入口检查。这样错误信息会带上失败表达式和源码位置，
// main 中的 RAII 对象也能在异常路径上正常析构，避免显存或 event 泄漏。
#define CUDA_CHECK(call) check_cuda((call), #call, __FILE__, __LINE__)

// 教学示例保留 cudaMalloc/cudaFree 的显式形态，便于看清 CUDA 资源生命周期；
// 但把生命周期绑定到 C++ 对象上，避免任意一步失败后忘记释放 device memory。
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        reset();
    }

    float* get() const {
        return ptr_;
    }

private:
    void reset() noexcept {
        if (ptr_ == nullptr) {
            return;
        }

        const cudaError_t status = cudaFree(ptr_);
        if (status != cudaSuccess) {
            std::cerr << "CUDA cleanup error while running cudaFree: "
                      << cudaGetErrorString(status) << std::endl;
        }
        ptr_ = nullptr;
    }

    float* ptr_ = nullptr;
};

// event 用于测量 kernel 时间，也属于 CUDA 资源。这里同样使用 RAII，保证
// cudaEventCreate 成功后，无论后续 memcpy、kernel launch 或校验在哪一步失败，
// cudaEventDestroy 都会被执行。
class CudaEvent {
public:
    CudaEvent() {
        CUDA_CHECK(cudaEventCreate(&event_));
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    ~CudaEvent() {
        reset();
    }

    cudaEvent_t get() const {
        return event_;
    }

private:
    void reset() noexcept {
        if (event_ == nullptr) {
            return;
        }

        const cudaError_t status = cudaEventDestroy(event_);
        if (status != cudaSuccess) {
            std::cerr << "CUDA cleanup error while running cudaEventDestroy: "
                      << cudaGetErrorString(status) << std::endl;
        }
        event_ = nullptr;
    }

    cudaEvent_t event_ = nullptr;
};

// 神经网络中的 softmax 常见形态是对二维 logits 的最后一维做归一化：
//
//     probs[row, col] = exp(logits[row, col] - max(logits[row, :])) /
//                       sum(exp(logits[row, :] - max(logits[row, :])))
//
// 这里每个 block 负责一整行。block 内 thread 以 stride 方式遍历列，因此 cols 不需要
// 等于 blockDim.x，也不需要是 2 的倍数。shared memory 只保存 block 内的中间归约值：
// 第一轮归约得到行最大值，第二轮归约得到指数和，最后再写回每个元素的概率。
__global__ void row_softmax_kernel(const float* __restrict__ logits,
                                   float* __restrict__ probabilities,
                                   int rows,
                                   int cols) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    extern __shared__ float shared_values[];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row_offset = static_cast<std::size_t>(row) * cols;
    const float* row_logits = logits + row_offset;
    float* row_probabilities = probabilities + row_offset;

    // 第一阶段：按行求 max。softmax 先减去行最大值是数值稳定性的关键，
    // 否则 exp(large_logits) 很容易溢出成 inf。每个 thread 先在自己负责的列上求局部 max，
    // 再用 shared memory 做 block 内树形归约。
    float local_max = -CUDART_INF_F;
    for (int col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, row_logits[col]);
    }

    shared_values[tid] = local_max;
    __syncthreads();

    // block 内归约要求每一轮所有 thread 都完成写入后，下一轮才能读取对应位置。
    // kThreadsPerBlock 是 2 的幂，所以 stride 每次折半可以覆盖整个 block。
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_values[tid] = fmaxf(shared_values[tid], shared_values[tid + stride]);
        }
        __syncthreads();
    }
    const float row_max = shared_values[0];

    // 第二阶段：对 exp(logit - row_max) 求和。这里是 softmax 的另一个按行归约。
    // 为了节省 global memory，本示例不把中间 exp 值写到额外数组，而是在最后写回时再算一次；
    // 真实工程会在“少一次 exp”和“少一次显存读写”之间按模型尺寸和硬件做取舍或融合。
    float local_exp_sum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) {
        local_exp_sum += expf(row_logits[col] - row_max);
    }

    shared_values[tid] = local_exp_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_values[tid] += shared_values[tid + stride];
        }
        __syncthreads();
    }
    const float inv_exp_sum = 1.0f / shared_values[0];

    // 第三阶段：写回归一化结果。每个元素只由一个 thread 写入，不需要原子操作。
    // 边界由 stride 循环的 col < cols 保证，因此 cols 不是 blockDim.x 倍数时不会越界。
    for (int col = tid; col < cols; col += blockDim.x) {
        row_probabilities[col] = expf(row_logits[col] - row_max) * inv_exp_sum;
    }
}

class InputError : public std::invalid_argument {
public:
    explicit InputError(const std::string& message) : std::invalid_argument(message) {}
};

int parse_positive_int(const char* text, const char* name) {
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        throw InputError(std::string(name) + " must be a positive 32-bit integer");
    }

    return static_cast<int>(value);
}

std::size_t checked_element_count(int rows, int cols, const char* name) {
    const std::size_t row_count = static_cast<std::size_t>(rows);
    const std::size_t col_count = static_cast<std::size_t>(cols);
    if (row_count > std::numeric_limits<std::size_t>::max() / col_count) {
        throw InputError(std::string(name) + " element count overflows size_t");
    }
    return row_count * col_count;
}

std::size_t checked_byte_count(std::size_t element_count, const char* name) {
    if (element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw InputError(std::string(name) + " byte count overflows size_t");
    }
    return element_count * sizeof(float);
}

void validate_launch_configuration(const cudaDeviceProp& properties, int rows) {
    constexpr std::size_t shared_memory_bytes = kThreadsPerBlock * sizeof(float);

    // 启动前主动检查硬件限制，能把配置错误变成清晰的 host 端异常。
    // 本 kernel 的 block 数等于行数，因此 rows 还必须落在一维 grid.x 的上限内。
    if (kThreadsPerBlock > properties.maxThreadsPerBlock) {
        throw std::runtime_error("thread block size exceeds device maxThreadsPerBlock");
    }

    if (shared_memory_bytes > static_cast<std::size_t>(properties.sharedMemPerBlock)) {
        throw std::runtime_error("shared memory per block exceeds device limit");
    }

    if (static_cast<std::size_t>(rows) >
        static_cast<std::size_t>(properties.maxGridSize[0])) {
        std::ostringstream message;
        message << "row count " << rows << " exceeds one-dimensional grid limit "
                << properties.maxGridSize[0];
        throw std::runtime_error(message.str());
    }
}

void initialize_logits(std::vector<float>& logits, int rows, int cols) {
    // 使用确定性伪 logits，避免随机输入让学习者每次看到不同结果。
    // 数值范围刻意包含较大的正负值，用来说明 softmax 减 max 的稳定性价值。
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int pattern = static_cast<int>(
                (static_cast<long long>(row) * 17 + static_cast<long long>(col) * 31 +
                 static_cast<long long>(row % 7) * static_cast<long long>(col % 5)) %
                97);
            logits[static_cast<std::size_t>(row) * cols + col] =
                static_cast<float>(pattern - 48) / 3.0f;
        }
    }
}

void softmax_cpu_reference(const std::vector<float>& logits,
                           std::vector<float>& probabilities,
                           int rows,
                           int cols) {
    // CPU 参考实现使用 double 做中间累加，只用于验证 GPU 结果，不作为性能基准。
    for (int row = 0; row < rows; ++row) {
        const std::size_t row_offset = static_cast<std::size_t>(row) * cols;
        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = 0; col < cols; ++col) {
            row_max = std::max(row_max, static_cast<double>(logits[row_offset + col]));
        }

        double exp_sum = 0.0;
        for (int col = 0; col < cols; ++col) {
            exp_sum += std::exp(static_cast<double>(logits[row_offset + col]) - row_max);
        }

        for (int col = 0; col < cols; ++col) {
            const double shifted = static_cast<double>(logits[row_offset + col]) - row_max;
            probabilities[row_offset + col] = static_cast<float>(std::exp(shifted) / exp_sum);
        }
    }
}

bool validate_result(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     int cols,
                     float tolerance,
                     float* max_abs_error,
                     float* max_row_sum_error) {
    *max_abs_error = 0.0f;
    *max_row_sum_error = 0.0f;

    double row_sum = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float abs_error = std::fabs(actual[i] - expected[i]);
        const float scaled_tolerance = tolerance * std::max(1.0f, std::fabs(expected[i]));
        *max_abs_error = std::max(*max_abs_error, abs_error);

        if (abs_error > scaled_tolerance) {
            std::cerr << "Validation failed at index " << i << ": actual=" << actual[i]
                      << ", expected=" << expected[i] << ", abs_error=" << abs_error
                      << ", tolerance=" << scaled_tolerance << std::endl;
            return false;
        }

        row_sum += static_cast<double>(actual[i]);
        if ((i + 1) % static_cast<std::size_t>(cols) == 0) {
            *max_row_sum_error =
                std::max(*max_row_sum_error, static_cast<float>(std::fabs(row_sum - 1.0)));
            row_sum = 0.0;
        }
    }

    return true;
}

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " [ROWS COLS]\n"
              << "Computes row-wise softmax for a logits matrix [ROWS x COLS].\n"
              << "Default: ROWS=512 COLS=1024" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    int rows = 512;
    int cols = 1024;

    try {
        if (argc != 1 && argc != 3) {
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }

        if (argc == 3) {
            rows = parse_positive_int(argv[1], "ROWS");
            cols = parse_positive_int(argv[2], "COLS");
        }

        const std::size_t element_count = checked_element_count(rows, cols, "logits");
        const std::size_t byte_count = checked_byte_count(element_count, "logits");

        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));
        cudaDeviceProp device_properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&device_properties, device_id));
        validate_launch_configuration(device_properties, rows);

        std::vector<float> host_logits(element_count);
        std::vector<float> host_probabilities(element_count, 0.0f);
        std::vector<float> reference_probabilities(element_count, 0.0f);

        initialize_logits(host_logits, rows, cols);

        DeviceBuffer device_logits(byte_count);
        DeviceBuffer device_probabilities(byte_count);

        CUDA_CHECK(
            cudaMemcpy(device_logits.get(), host_logits.data(), byte_count, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(device_probabilities.get(), 0, byte_count));

        CudaEvent start;
        CudaEvent stop;

        const dim3 block(kThreadsPerBlock);
        const dim3 grid(static_cast<unsigned int>(rows));
        constexpr std::size_t shared_memory_bytes = kThreadsPerBlock * sizeof(float);

        CUDA_CHECK(cudaEventRecord(start.get()));
        row_softmax_kernel<<<grid, block, shared_memory_bytes>>>(
            device_logits.get(), device_probabilities.get(), rows, cols);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop.get()));
        CUDA_CHECK(cudaEventSynchronize(stop.get()));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()));
        CUDA_CHECK(cudaMemcpy(host_probabilities.data(), device_probabilities.get(), byte_count,
                              cudaMemcpyDeviceToHost));

        softmax_cpu_reference(host_logits, reference_probabilities, rows, cols);

        float max_abs_error = 0.0f;
        float max_row_sum_error = 0.0f;
        const bool ok = validate_result(host_probabilities, reference_probabilities, cols,
                                        1.0e-5f, &max_abs_error, &max_row_sum_error);

        if (!ok) {
            return EXIT_FAILURE;
        }

        std::cout << "Row-wise softmax reduction succeeded\n"
                  << "Logits: " << rows << " x " << cols << "\n"
                  << "Threads per row: " << kThreadsPerBlock << "\n"
                  << "Blocks: " << rows << "\n"
                  << "Shared memory per block: " << shared_memory_bytes << " bytes\n"
                  << "Kernel time: " << elapsed_ms << " ms\n"
                  << "Max probability error: " << max_abs_error << "\n"
                  << "Max row sum error: " << max_row_sum_error << std::endl;

        return EXIT_SUCCESS;
    } catch (const InputError& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        print_usage(argv[0]);
        return EXIT_FAILURE;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return EXIT_FAILURE;
    }
}
