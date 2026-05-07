#include <cuda_runtime.h>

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

constexpr int kTileSize = 16;

void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status == cudaSuccess) {
        return;
    }

    std::ostringstream message;
    message << "CUDA error at " << file << ":" << line << " while running " << expression
            << ": " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

// 统一封装 CUDA API 错误检查：一旦失败就抛出异常，而不是直接 exit。
// 这样 main 中已经构造完成的 RAII 对象可以正常析构，显存和 event 不会因为错误路径被跳过。
#define CUDA_CHECK(call) check_cuda((call), #call, __FILE__, __LINE__)

// README 中的“资源管理”：显存生命周期绑定到 C++ 对象生命周期。
// 教学示例里显式保留 cudaMalloc/cudaFree，便于学习 CUDA API；同时用 RAII 避免手写多条
// return/异常路径时遗漏 cudaFree。析构函数只记录清理错误，不再抛异常，避免析构期间终止程序。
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

// README 中的“资源管理”和“event”：event 用来测量 kernel 时间，也需要显式销毁。
// 这里和 DeviceBuffer 采用相同模式，保证 cudaEventCreate 成功后，不管后续 memcpy、kernel
// launch 或结果校验在哪一步失败，cudaEventDestroy 都会被执行。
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

// README 中的 tiled matrix multiplication：每个 block 负责 C 的一个 16 x 16 输出 tile，
// 每个 thread 负责其中一个 C(row, col)。A 的 tile 形状是 16 x K 子段，B 的 tile 形状是
// K x 16 子段；两者先放入 shared memory，再在 block 内复用，减少同一输出 tile 内对
// global memory 的重复访问。
__global__ void matmul_tiled_kernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int rows_a,
                                    int shared_dim,
                                    int cols_b,
                                    int tile_cols) {
    // shared memory 是 block 内所有 thread 共享的片上缓存。每轮循环中，每个 thread 各加载
    // A 和 B 的一个元素，随后整个 block 共同复用这两个 tile 来完成 16 次乘加。
    __shared__ float tile_a[kTileSize][kTileSize];
    __shared__ float tile_b[kTileSize][kTileSize];

    // README 中的“一维 grid 映射”：blockIdx.x 是线性输出 tile 编号。
    // tile 按行主序展开，先用除法得到 tile_row，再用取模得到 tile_col。这样 grid 只使用 x
    // 维，可以覆盖更大的行数，避免大 M 矩阵让二维 grid.y 超过设备限制。
    const int output_tile = static_cast<int>(blockIdx.x);
    const int tile_row = output_tile / tile_cols;
    const int tile_col = output_tile % tile_cols;
    const int row = tile_row * kTileSize + static_cast<int>(threadIdx.y);
    const int col = tile_col * kTileSize + static_cast<int>(threadIdx.x);

    float sum = 0.0f;
    // shared_dim 是矩阵乘法里的 K 维。每次循环处理 K 方向上的一个 16 元素 tile；
    // 最后一轮可能不足 16 个元素，后面的加载逻辑会用 0 填充。
    const int tile_count = 1 + (shared_dim - 1) / kTileSize;

    for (int tile = 0; tile < tile_count; ++tile) {
        const int a_col = tile * kTileSize + threadIdx.x;
        const int b_row = tile * kTileSize + threadIdx.y;

        // README 中的“边界处理”：矩阵 M、K、N 任一维都可能不是 16 的倍数。
        // 对 A 或 B 的越界加载统一写入 0，相当于把边缘 tile 补齐成 16 x 16；这样内层乘加
        // 仍能固定循环 16 次，同时不会访问无效 global memory。
        float a_value = 0.0f;
        if (row < rows_a && a_col < shared_dim) {
            const std::size_t a_index =
                static_cast<std::size_t>(row) * shared_dim + a_col;
            a_value = a[a_index];
        }

        float b_value = 0.0f;
        if (b_row < shared_dim && col < cols_b) {
            const std::size_t b_index =
                static_cast<std::size_t>(b_row) * cols_b + col;
            b_value = b[b_index];
        }

        tile_a[threadIdx.y][threadIdx.x] = a_value;
        tile_b[threadIdx.y][threadIdx.x] = b_value;

        // README 中的“同步需求”：shared memory 由 block 内多个 thread 协作填充。
        // 没有这次同步时，部分 thread 可能在其他 thread 写入 tile_a/tile_b 前就开始读取，
        // 导致结果依赖调度顺序，属于数据竞争。
        __syncthreads();

        for (int k = 0; k < kTileSize; ++k) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }

        // 下一轮会覆盖 shared memory，必须等本轮所有 thread 都读完。
        // 这次同步把“当前 tile 的计算阶段”和“下一 tile 的加载阶段”隔开，避免快 thread
        // 提前覆盖慢 thread 仍在读取的数据。
        __syncthreads();
    }

    if (row < rows_a && col < cols_b) {
        // 输出写回也要做边界检查，因为边缘 block 中有些 thread 只负责填补 tile 形状，
        // 并不对应真实的 C(row, col) 元素。
        const std::size_t c_index = static_cast<std::size_t>(row) * cols_b + col;
        c[c_index] = sum;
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

int ceil_div_positive(int value, int divisor) {
    return 1 + (value - 1) / divisor;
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

void validate_launch_configuration(const cudaDeviceProp& properties,
                                   std::size_t output_tile_count) {
    constexpr int threads_per_block = kTileSize * kTileSize;
    constexpr std::size_t shared_memory_bytes =
        2 * kTileSize * kTileSize * sizeof(float);

    // README 中的“启动参数检查”：教学代码在 launch 前主动检查硬件限制。
    // 这样非法配置会给出清晰错误，而不是只在 kernel launch 后得到较难定位的
    // invalid configuration argument。
    if (threads_per_block > properties.maxThreadsPerBlock) {
        throw std::runtime_error("thread block size exceeds device maxThreadsPerBlock");
    }

    if (shared_memory_bytes > static_cast<std::size_t>(properties.sharedMemPerBlock)) {
        throw std::runtime_error("shared memory per block exceeds device limit");
    }

    if (output_tile_count > static_cast<std::size_t>(properties.maxGridSize[0])) {
        std::ostringstream message;
        message << "output tile count " << output_tile_count
                << " exceeds one-dimensional grid limit " << properties.maxGridSize[0];
        throw std::runtime_error(message.str());
    }
}

void initialize_matrix(std::vector<float>& matrix, int rows, int cols, int seed) {
    // 使用确定性的伪数据而不是随机数，保证每次运行的 GPU 输出和 CPU 参考结果可复现。
    // 数值范围控制在 [-1, 1] 附近，便于观察浮点误差，也避免大输入值掩盖实现错误。
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int value = static_cast<int>(
                (static_cast<long long>(row) * 13 + static_cast<long long>(col) * 7 + seed) %
                19);
            matrix[static_cast<std::size_t>(row) * cols + col] =
                static_cast<float>(value - 9) / 9.0f;
        }
    }
}

void matmul_cpu_reference(const std::vector<float>& a,
                          const std::vector<float>& b,
                          std::vector<float>& c,
                          int rows_a,
                          int shared_dim,
                          int cols_b) {
    // CPU 参考实现保持简单确定，只用于验证 GPU 结果，不作为性能对比基准。
    for (int row = 0; row < rows_a; ++row) {
        for (int col = 0; col < cols_b; ++col) {
            double sum = 0.0;
            for (int k = 0; k < shared_dim; ++k) {
                sum += static_cast<double>(a[static_cast<std::size_t>(row) * shared_dim + k]) *
                       static_cast<double>(b[static_cast<std::size_t>(k) * cols_b + col]);
            }
            c[static_cast<std::size_t>(row) * cols_b + col] = static_cast<float>(sum);
        }
    }
}

bool validate_result(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     float tolerance,
                     float* max_abs_error) {
    *max_abs_error = 0.0f;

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
    }

    return true;
}

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " [M K N]\n"
              << "Computes C[M x N] = A[M x K] * B[K x N].\n"
              << "Default: M=256 K=256 N=256" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    int rows_a = 256;
    int shared_dim = 256;
    int cols_b = 256;

    try {
        if (argc != 1 && argc != 4) {
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }

        if (argc == 4) {
            rows_a = parse_positive_int(argv[1], "M");
            shared_dim = parse_positive_int(argv[2], "K");
            cols_b = parse_positive_int(argv[3], "N");
        }

        const std::size_t elements_a = checked_element_count(rows_a, shared_dim, "A");
        const std::size_t elements_b = checked_element_count(shared_dim, cols_b, "B");
        const std::size_t elements_c = checked_element_count(rows_a, cols_b, "C");
        const std::size_t bytes_a = checked_byte_count(elements_a, "A");
        const std::size_t bytes_b = checked_byte_count(elements_b, "B");
        const std::size_t bytes_c = checked_byte_count(elements_c, "C");

        const int tile_rows = ceil_div_positive(rows_a, kTileSize);
        const int tile_cols = ceil_div_positive(cols_b, kTileSize);
        const std::size_t output_tile_count =
            checked_element_count(tile_rows, tile_cols, "output tile grid");

        // 查询当前设备属性后再启动 kernel；这和 README 的“启动参数检查”对应。
        // 对学习者来说，这一步能把 block 线程数、shared memory 用量和 grid 大小这些
        // host 端 launch 参数，与 GPU 硬件上限直接联系起来。
        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));
        cudaDeviceProp device_properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&device_properties, device_id));
        validate_launch_configuration(device_properties, output_tile_count);

        std::vector<float> host_a(elements_a);
        std::vector<float> host_b(elements_b);
        std::vector<float> host_c(elements_c, 0.0f);
        std::vector<float> reference_c(elements_c, 0.0f);

        initialize_matrix(host_a, rows_a, shared_dim, 3);
        initialize_matrix(host_b, shared_dim, cols_b, 11);

        DeviceBuffer device_a(bytes_a);
        DeviceBuffer device_b(bytes_b);
        DeviceBuffer device_c(bytes_c);

        CUDA_CHECK(cudaMemcpy(device_a.get(), host_a.data(), bytes_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(device_b.get(), host_b.data(), bytes_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(device_c.get(), 0, bytes_c));

        CudaEvent start;
        CudaEvent stop;

        const dim3 block(kTileSize, kTileSize);
        const dim3 grid(static_cast<unsigned int>(output_tile_count));

        CUDA_CHECK(cudaEventRecord(start.get()));
        matmul_tiled_kernel<<<grid, block>>>(device_a.get(), device_b.get(), device_c.get(),
                                             rows_a, shared_dim, cols_b, tile_cols);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop.get()));
        CUDA_CHECK(cudaEventSynchronize(stop.get()));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()));
        CUDA_CHECK(cudaMemcpy(host_c.data(), device_c.get(), bytes_c, cudaMemcpyDeviceToHost));

        matmul_cpu_reference(host_a, host_b, reference_c, rows_a, shared_dim, cols_b);

        float max_abs_error = 0.0f;
        const bool ok = validate_result(host_c, reference_c, 1.0e-3f, &max_abs_error);

        if (!ok) {
            return EXIT_FAILURE;
        }

        std::cout << "Matrix multiplication succeeded\n"
                  << "A: " << rows_a << " x " << shared_dim << "\n"
                  << "B: " << shared_dim << " x " << cols_b << "\n"
                  << "C: " << rows_a << " x " << cols_b << "\n"
                  << "Tile size: " << kTileSize << " x " << kTileSize << "\n"
                  << "Output tiles: " << tile_rows << " x " << tile_cols
                  << " (" << output_tile_count << " blocks)\n"
                  << "Kernel time: " << elapsed_ms << " ms\n"
                  << "Max absolute error: " << max_abs_error << std::endl;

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
