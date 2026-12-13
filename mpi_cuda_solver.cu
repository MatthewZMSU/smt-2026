#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

enum SendTag { SOME_TAG };

enum class LogLevel {
    DEBUG,
    INFO,
    WARNING
};

int rank = -1, size = -1;
LogLevel LOG_LEVEL = LogLevel::INFO;
const double PI = std::acos(-1.0);

void log_msg(LogLevel log_level, std::string msg) {
    if (log_level >= LOG_LEVEL) {
        std::cout << msg << std::endl;
    }
}

struct Configuration {
    size_t n = 128,
           steps = 20;
    double tau = 0.001;
    int pdims[3] = {0, 0, 0};
    std::string json_outputfile;
    bool dims_pi = false;
    LogLevel log_level = LogLevel::INFO;
};

void print_parser_help() {
    std::cout << "MPI+CUDA 3D Hyperbolic Equation Solver." << std::endl
              << "Options:" << std::endl
              << "\t--n 128    N - размер сетки" << std::endl
              << "\t--steps 20    K - количество шагов" << std::endl
              << "\t--tau 0.001    tau - шаг времени " << std::endl
              << "\t--px 1    (py, pz) Количество, процеесов, выделяемых на ось x (y, z). px*py*pz == {общее количество процессов}" << std::endl
              << "\t--json-outputfile path/to/file    Путь к файлу для сохранения результатов вычислений" << std::endl
              << "\t--dims-pi    Меняет Lx, Ly, Lz с 1 (default) на пи (pi)" << std::endl
              << "\t--log-level    Уровень логирования: DEBUG, INFO, WARNING" << std::endl;
    std::cout.flush();
}

size_t parse_size_t(const std::string &key, const std::string &value) {
    if (value.empty()) {
        throw std::invalid_argument("Invalid value " + value + " for parameter " + key);
    }
    size_t parsed_value = 0;
    for (size_t i = 0; i < value.size(); ++i) {
        const char digit = value[i];
        if (digit < '0' || digit > '9') {
            throw std::invalid_argument("Invalid value " + value + " for parameter " + key);
        }
        parsed_value = parsed_value * 10 + (digit - '0');
    }
    return parsed_value;
}

double parse_positive_double(const std::string &key, const std::string &value) {
    size_t ind;
    double parsed_value = std::stod(value, &ind);
    if (ind != value.size() || !std::isfinite(parsed_value) || parsed_value <= 0) {
        throw std::invalid_argument("Expected positive double value for " + key + ", but got " + value);
    }
    return parsed_value;
}

LogLevel parse_log_level(const std::string &key, const std::string &value) {
    if (value == "DEBUG") {
        return LogLevel::DEBUG;
    } else if (value == "INFO") {
        return LogLevel::INFO;
    } else if (value == "WARNING") {
        return LogLevel::WARNING;
    } else {
        throw std::invalid_argument("Expected correct LogLevel value for " + key + ", but got " + value);
    }
}

bool check_schema_sustainability(double tau, double h_x, double h_y, double h_z) {
    if (tau * tau * (1 / (h_x * h_x) + 1 / (h_y * h_y) + 1 / (h_z * h_z)) <= 1) {
        return true;
    }
    return false;
}

Configuration parse_arguments(int argc, char **argv) {
    Configuration configuration;
    for (int arg_ind = 1; arg_ind < argc; arg_ind++) {
        std::string key = argv[arg_ind];
        if (key == "--dims-pi") {
            configuration.dims_pi = true;
            continue;
        }
        if (++arg_ind == argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[arg_ind];
        if (key == "--n") {
            configuration.n = parse_size_t(key, value);
        } else if (key == "--steps") {
            configuration.steps = parse_size_t(key, value);
        } else if (key == "--tau")  {
            configuration.tau = parse_positive_double(key, value);
        }  else if (key == "--px") {
            configuration.pdims[0] = parse_size_t(key, value);
        }  else if (key == "--py") {
            configuration.pdims[1] = parse_size_t(key, value);
        }  else if (key == "--pz") {
            configuration.pdims[2] = parse_size_t(key, value);
        } else if (key == "--json-outputfile") {
            configuration.json_outputfile = value;
        } else if (key == "--log-level") {
            configuration.log_level = parse_log_level(key, value);
        } else {
            throw std::invalid_argument("Unknown argument: " + key + "\nSee help.");
        }
    }
    if (!configuration.json_outputfile.size()) {
        throw std::invalid_argument("json-outputfile argument must be present and valid");
    }
    double l = configuration.dims_pi ? PI : 1.0;
    if (!check_schema_sustainability(configuration.tau, l / configuration.n, l / configuration.n, l / configuration.n)) {
        throw std::invalid_argument("tau and grid's steps must be consistent: tau^2*(1/h_x^2+1/h_y^2+1/h_z^2)<=1");
    }
    if (configuration.pdims[0] * configuration.pdims[1] * configuration.pdims[2] != size) {
        throw std::invalid_argument("p{xyz} Должны присутствовать и быть положительными. В добавок: px*py*pz == {общее количество процессов}");
    }
    return configuration;
}

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void wait_cuda_kernel(const char *operation) {
    check_cuda(cudaGetLastError(), operation);
    check_cuda(cudaDeviceSynchronize(), operation);
}

template <typename T>
using CudaPtr = std::unique_ptr<T, decltype(&cudaFree)>;

template <typename T>
CudaPtr<T> cuda_malloc_with_check(size_t count, bool pinned = false) {
    void *storage = nullptr;
    if (count) {
        const size_t bytes = count * sizeof(T);
        if (pinned) check_cuda(cudaMallocHost(&storage, bytes), "cudaMallocHost");
        else check_cuda(cudaMalloc(&storage, bytes), "cudaMalloc");
    }
    return CudaPtr<T>(static_cast<T *>(storage), pinned ? cudaFreeHost : cudaFree);
}

enum Axis { X, Y, Z };

// Interior coordinates start at 1. Index 0 and count+1 are ghost planes.
__device__ size_t grid_index(size_t i, size_t j, size_t k, int ny, int nz) {
    return (i * (ny + 2) + j) * (nz + 2) + k;
}

__device__ size_t halo_index(Axis axis, int plane, size_t offset, int ny, int nz) {
    if (axis == X) return grid_index(plane, offset / nz + 1, offset % nz + 1, ny, nz);
    if (axis == Y) return grid_index(offset / nz + 1, plane, offset % nz + 1, ny, nz);
    return grid_index(offset / ny + 1, offset % ny + 1, plane, ny, nz);
}

enum HaloOperation { Pack, Unpack };

__global__ void copy_halo_kernel(double *values, double *buffer, int ny, int nz,
                              Axis axis, int plane, size_t count, HaloOperation operation) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset >= count) return;
    const size_t index = halo_index(axis, plane, offset, ny, nz);
    if (operation == Pack) buffer[offset] = values[index];
    else values[index] = buffer[offset];
}

__global__ void calc_zero_step_kernel(double *current, const double *xm, const double *ym, const double *zm,
                                  int ny, int nz, int x_start, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z + 1;
    if (j > ny || k > nz) return;
    const int x = x_start + i - 1;
    current[grid_index(i, j, k, ny, nz)] = (x == 0 || x == n)
        ? 0.0 : xm[i - 1] * ym[j - 1] * zm[k - 1];
}

__global__ void calc_next_step_kernel(const double *previous, const double *current, double *next,
                             int ny, int nz, int x_start, int n,
                             double tau_squared, double inv_h_squared, bool first_step) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z + 1;
    if (j > ny || k > nz) return;
    const size_t index = grid_index(i, j, k, ny, nz);
    const int x = x_start + i - 1;
    if (x == 0 || x == n) {
        next[index] = 0.0;
        return;
    }

    const double center = current[index];
    const double twice_center = 2.0 * center;
    const size_t y_stride = nz + 2;
    const size_t x_stride = (ny + 2) * y_stride;
    const double laplacian =
        inv_h_squared * (current[index - x_stride] - twice_center + current[index + x_stride]) +
        inv_h_squared * (current[index - y_stride] - twice_center + current[index + y_stride]) +
        inv_h_squared * (current[index - 1] - twice_center + current[index + 1]);
    next[index] = first_step ? 0.5 * tau_squared * laplacian + center
                            : tau_squared * laplacian + twice_center - previous[index];
}

struct ErrorSums {
    double maximum, absolute_sum, square_sum;
};

constexpr int LinearThreadsPerBlock = 256;
constexpr int WarpSize = 32;
constexpr int ErrorWarpsPerBlock = LinearThreadsPerBlock / WarpSize;

__device__ void reduce_warp_errors(ErrorSums sums, ErrorSums *output) {
    // All lanes participate. Each warp writes one record to global memory.
    for (int offset = WarpSize / 2; offset > 0; offset /= 2) {
        const double maximum = __shfl_down_sync(0xffffffffu, sums.maximum, offset);
        const double absolute = __shfl_down_sync(0xffffffffu, sums.absolute_sum, offset);
        const double square = __shfl_down_sync(0xffffffffu, sums.square_sum, offset);
        sums.maximum = fmax(sums.maximum, maximum);
        sums.absolute_sum += absolute;
        sums.square_sum += square;
    }
    if (threadIdx.x % WarpSize == 0) {
        output[blockIdx.x * ErrorWarpsPerBlock + threadIdx.x / WarpSize] = sums;
    }
}

__global__ void collect_errors_kernel(const double *values, const double *xm, const double *ym, const double *zm,
                               int nx, int ny, int nz, double time_factor, ErrorSums *partial) {
    ErrorSums sums{};
    const size_t rows = static_cast<size_t>(nx) * ny;
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int i = row / ny + 1;
        const int j = row % ny + 1;
        const double xy = xm[i - 1] * ym[j - 1];
        const size_t begin = grid_index(i, j, 1, ny, nz);
        for (int k = threadIdx.x; k < nz; k += blockDim.x) {
            const double error = xy * zm[k] * time_factor - values[begin + k];
            const double magnitude = fabs(error);
            sums.maximum = fmax(sums.maximum, magnitude);
            sums.absolute_sum += magnitude;
            sums.square_sum += error * error;
        }
    }
    reduce_warp_errors(sums, partial);
}

enum Phase {
    Barrier, PackHalo, HaloDeviceToHost, MpiHalo, HaloHostToDevice, UnpackHalo,
    Update, ErrorKernel, ErrorDeviceToHost, ErrorHostReduction, MpiMetrics, LayerWall, PhaseCount
};

const char *const phase_names[] = {
    "barrier", "halo_pack_kernel", "halo_device_to_host", "mpi_halo", "halo_host_to_device",
    "halo_unpack_and_local_copy_kernels", "update_kernel", "error_kernel", "error_device_to_host",
    "error_host_reduction", "mpi_metrics", "layer_wall"
};
static_assert(sizeof(phase_names) / sizeof(*phase_names) == PhaseCount, "Timing names are incomplete");
using PhaseTimes = std::array<double, PhaseCount>;

class Grid {
    double *values, *send_values = nullptr, *recv_values = nullptr;
    CudaPtr<double> device_face{nullptr, cudaFree};
    double lx, ly, lz;
    double h, _inv_h2;
    size_t _n, _px, _py, _pz;
    size_t x, x_start, x_end, x_diff;
    size_t y, y_start, y_end, y_diff;
    size_t z, z_start, z_end, z_diff;
    MPI_Request requests[10];

    size_t get_halo_size(Axis axis) const {
        if (axis == X) return y_diff * z_diff;
        if (axis == Y) return x_diff * z_diff;
        return x_diff * y_diff;
    }

    size_t get_local_plane(Axis axis, size_t global_plane) const {
        return global_plane - (axis == X ? x_start : axis == Y ? y_start : z_start) + 1;
    }

    size_t get_max_halo_size() const {
        return std::max({get_halo_size(X), get_halo_size(Y), get_halo_size(Z)});
    }

    void pack_send_halo(Axis axis, size_t global_plane, size_t &offset, PhaseTimes &times) {
        const size_t count = get_halo_size(axis);
        auto start = Clock::now();
        copy_halo_kernel<<<(count + LinearThreadsPerBlock - 1) / LinearThreadsPerBlock, LinearThreadsPerBlock>>>(
            values, device_face.get(), y_diff, z_diff, axis, get_local_plane(axis, global_plane), count, Pack);
        wait_cuda_kernel("Pack CUDA face");
        times[PackHalo] += elapsed(start);

        start = Clock::now();
        check_cuda(cudaMemcpy(send_values + offset, device_face.get(), count * sizeof(double),
                              cudaMemcpyDeviceToHost), "Copy outgoing halo to host");
        times[HaloDeviceToHost] += elapsed(start);
        offset += count;
    }

    void unpack_recv_halo(Axis axis, size_t global_plane, PhaseTimes &times) {
        const size_t count = get_halo_size(axis);
        auto start = Clock::now();
        check_cuda(cudaMemcpy(device_face.get(), recv_values, count * sizeof(double),
                              cudaMemcpyHostToDevice), "Copy incoming halo to GPU");
        times[HaloHostToDevice] += elapsed(start);

        start = Clock::now();
        copy_halo_kernel<<<(count + LinearThreadsPerBlock - 1) / LinearThreadsPerBlock, LinearThreadsPerBlock>>>(
            values, device_face.get(), y_diff, z_diff, axis, get_local_plane(axis, global_plane), count, Unpack);
        wait_cuda_kernel("Unpack CUDA face");
        times[UnpackHalo] += elapsed(start);
    }

public:
    Grid(double lx, double ly, double lz, size_t n, size_t px, size_t py, size_t pz, bool exchange = false)
            : lx(lx), ly(ly), lz(lz), _n(n), _px(px), _py(py), _pz(pz) {
        log_msg(LogLevel::DEBUG, "Init Grid");

        x = rank / (pz * py);
        y = (rank / pz) % py;
        z = rank % pz;

        x_start = x * ((n + 1) / px) + std::min(x, (n + 1) % px);
        x_diff = (n + 1) / px + (x < (n + 1) % px);
        x_end = x_start + x_diff;
        y_start = y * ((n + 1) / py) + std::min(y, (n + 1) % py);
        y_diff = (n + 1) / py + (y < (n + 1) % py);
        y_end = y_start + y_diff;
        z_start = z * ((n + 1) / pz) + std::min(z, (n + 1) % pz);
        z_diff = (n + 1) / pz + (z < (n + 1) % pz);
        z_end = z_start + z_diff;

        auto device_values = cuda_malloc_with_check<double>(get_storage_size());
        if (exchange) {
            device_face = cuda_malloc_with_check<double>(get_max_halo_size());
            auto send = cuda_malloc_with_check<double>(2 * get_halo_size(X) + 4 * (get_halo_size(Y) + get_halo_size(Z)), true);
            auto recv = cuda_malloc_with_check<double>(get_max_halo_size(), true);
            send_values = send.release();
            recv_values = recv.release();
        }
        values = device_values.release();
        h = lx / n;
        _inv_h2 = 1 / (h * h);
    }

    size_t index(size_t i, size_t j, size_t k) const {
        // Turns global (i,j,k) into local value index
        return (i - x_start + 1) * (y_diff + 2) * (z_diff + 2) + (j - y_start + 1) * (z_diff + 2) + (k - z_start + 1);  // TODO: check if these numbers are valid.
    }

    double *get_device_values() const { return values; }

    size_t get_storage_size() const {
        return (x_diff + 2) * (y_diff + 2) * (z_diff + 2);
    }

    size_t get_device_bytes() const {
        return (get_storage_size() + (device_face ? get_max_halo_size() : 0)) * sizeof(double);
    }

    double get_x(size_t i) {
        return lx / _n * i;  // TODO: cache in an array?
    }

    double get_y(size_t j) {
        return ly / _n * j;  // TODO: cache in an array?
    }

    double get_z(size_t k) {
        return lz / _n * k;  // TODO: cache in an array?
    }

    double inv_h2() const {
        return _inv_h2;
    }

    size_t n() const {
        return _n;
    }

    size_t get_x_start() const {
        return x_start;
    }

    size_t get_x_end() const {
        return x_end;
    }

    size_t get_x_diff() const {
        return x_diff;
    }

    size_t get_y_start() const {
        return y_start;
    }

    size_t get_y_end() const {
        return y_end;
    }

    size_t get_y_diff() const {
        return y_diff;
    }

    size_t get_z_start() const {
        return z_start;
    }

    size_t get_z_diff() const {
        return z_diff;
    }

    size_t get_z_end() const {
        return z_end;
    }

    double* swap_values(double *values) {
        double *prev_values = this->values;
        this->values = values;
        return prev_values;
    }

    size_t I_send_halo(PhaseTimes &times) {
        // x_start, No need to send zeros
        size_t prev_offset = 0, offset = 0;
        size_t requests_num = 0;
        if (x_start != 0) {
            pack_send_halo(X, x_start, offset, times);
            int send_rank = ((x - 1) * _py + y) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // x_end, No need to send zeros
        if (x_end != _n + 1) {
            pack_send_halo(X, x_end - 1, offset, times);
            int send_rank = ((x + 1) * _py + y) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y_start
        if (y > 0) {
            pack_send_halo(Y, y_start, offset, times);
            int send_rank = (x * _py + (y - 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y_end
        if (y < _py - 1) {
            pack_send_halo(Y, y_end - 1, offset, times);
            int send_rank = (x * _py + (y + 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y=1, periodic
        if (y_start <= 1 && y_end > 1) {
            pack_send_halo(Y, 1, offset, times);
            int send_rank = (x * _py + (_py - 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y=_n-1, periodic
        if (y_start <= _n - 1 && y_end > _n - 1) {
            pack_send_halo(Y, _n - 1, offset, times);
            int send_rank = (x * _py + 0) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z_start
        if (z > 0) {
            pack_send_halo(Z, z_start, offset, times);
            int send_rank = (x * _py + y) * _pz + (z - 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z_end
        if (z < _pz - 1) {
            pack_send_halo(Z, z_end - 1, offset, times);
            int send_rank = (x * _py + y) * _pz + (z + 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z=1, periodic
        if (z_start <= 1 && z_end > 1) {
            pack_send_halo(Z, 1, offset, times);
            int send_rank = (x * _py + y) * _pz + (_pz - 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z=_n-1, periodic
        if (z_start <= _n - 1 && z_end > _n - 1) {
            pack_send_halo(Z, _n - 1, offset, times);
            int send_rank = (x * _py + y) * _pz + 0;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        return requests_num;
    }

    void recv_halo(PhaseTimes &times) {
        // x_end, No need to recv zeros
        MPI_Status status;
        if (x_end != _n + 1) {
            int recv_rank = ((x + 1) * _py + y) * _pz + z;
            MPI_Recv(recv_values, y_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(X, x_end, times);
        }

        // x_start, No need to recv zeros
        if (x_start != 0) {
            int recv_rank = ((x - 1) * _py + y) * _pz + z;
            MPI_Recv(recv_values, y_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(X, x_start - 1, times);
        }

        // y_end
        if (y < _py - 1) {
            int recv_rank = (x * _py + (y + 1)) * _pz + z;
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Y, y_end, times);
        }

        // y_start
        if (y > 0) {
            int recv_rank = (x * _py + (y - 1)) * _pz + z;
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Y, y_start - 1, times);
        }

        const size_t y_last_count = (_n + 1) / _py;
        const size_t y_first_count = y_last_count + ((_n + 1) % _py != 0);

        // Right periodic halo receives j = 1.
        if (y == _py - 1) {
            const size_t source_y = y_first_count >= 2 ? 0 : 1;
            const int recv_rank = static_cast<int>((x * _py + source_y) * _pz + z);
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Y, y_end, times);
        }

        // Left periodic halo receives j = n - 1.
        if (y == 0) {
            const size_t source_y = y_last_count >= 2 ? _py - 1 : _py - 2;
            const int recv_rank = static_cast<int>((x * _py + source_y) * _pz + z);
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Y, y_start - 1, times);
        }

        // z_end
        if (z < _pz - 1) {
            int recv_rank = (x * _py + y) * _pz + (z + 1);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Z, z_end, times);
        }

        // z_start
        if (z > 0) {
            int recv_rank = (x * _py + y) * _pz + (z - 1);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Z, z_start - 1, times);
        }

        const size_t z_last_count = (_n + 1) / _pz;
        const size_t z_first_count = z_last_count + ((_n + 1) % _pz != 0);

        // Right periodic halo receives k = 1.
        if (z == _pz - 1) {
            const size_t source_z = z_first_count >= 2 ? 0 : 1;
            const int recv_rank = static_cast<int>((x * _py + y) * _pz + source_z);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Z, z_end, times);
        }

        // Left periodic halo receives k = n - 1.
        if (z == 0) {
            const size_t source_z = z_last_count >= 2 ? _pz - 1 : _pz - 2;
            const int recv_rank = static_cast<int>((x * _py + y) * _pz + source_z);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            unpack_recv_halo(Z, z_start - 1, times);
        }
    }

    void swap_halo(PhaseTimes &times) {
        const auto start = Clock::now();
        size_t requests_num = I_send_halo(times);
        recv_halo(times);
        MPI_Waitall(requests_num, requests, MPI_STATUSES_IGNORE);
        times[MpiHalo] = std::max(0.0, elapsed(start) - times[PackHalo] - times[HaloDeviceToHost]
                                - times[HaloHostToDevice] - times[UnpackHalo]);
    }

    ~Grid() {
        log_msg(LogLevel::DEBUG, "Destr Grid");
        cudaFree(values);
        if (send_values) cudaFreeHost(send_values);
        if (recv_values) cudaFreeHost(recv_values);
    }
};

class UNumerical {
    Grid prev, cur, next;
    double tau;

    static dim3 get_block_size() { return dim3(WarpSize, 4); }

    dim3 get_grid_size() const {
        const dim3 block = get_block_size();
        return dim3((cur.get_z_diff() + block.x - 1) / block.x,
                    (cur.get_y_diff() + block.y - 1) / block.y, cur.get_x_diff());
    }

    void launch_step_kernel(bool first_step) {
        calc_next_step_kernel<<<get_grid_size(), get_block_size()>>>(
            prev.get_device_values(), cur.get_device_values(), next.get_device_values(),
            cur.get_y_diff(), cur.get_z_diff(), cur.get_x_start(), cur.n(),
            tau * tau, cur.inv_h2(), first_step);
        wait_cuda_kernel("Update CUDA layer");
    }
public:
    UNumerical(double tau, double lx, double ly, double lz, size_t n, size_t px, size_t py, size_t pz)
            : prev(lx, ly, lz, n, px, py, pz), cur(lx, ly, lz, n, px, py, pz, true), next(lx, ly, lz, n, px, py, pz),
              tau(tau) {}

    size_t get_device_bytes() const {
        return prev.get_device_bytes() + cur.get_device_bytes() + next.get_device_bytes();
    }

    void calc_zero_step(const double *xm, const double *ym, const double *zm) {
        log_msg(LogLevel::DEBUG, "Initing zero step");
        calc_zero_step_kernel<<<get_grid_size(), get_block_size()>>>(
            cur.get_device_values(), xm + cur.get_x_start(), ym + cur.get_y_start(), zm + cur.get_z_start(),
            cur.get_y_diff(), cur.get_z_diff(), cur.get_x_start(), cur.n());
        wait_cuda_kernel("Initialize CUDA layer");
    }

    void calc_first_step() {
        launch_step_kernel(true);
    }

    void calc_next_step() {
        launch_step_kernel(false);
    }

    void swap_grids() {
        double *next_values = next.swap_values(nullptr);
        double *cur_values = cur.swap_values(next_values);
        double *prev_memory = prev.swap_values(cur_values);
        next.swap_values(prev_memory);
    }

    void swap_cur_halo(PhaseTimes &times) {
        cur.swap_halo(times);
    }

    const Grid &current_grid() const {
        return cur;
    }
};

class UAnalytical {
    CudaPtr<double> xm{nullptr, cudaFree}, ym{nullptr, cudaFree}, zm{nullptr, cudaFree};
    std::vector<double> tm;
    double upload_seconds = 0.0;
public:
    UAnalytical(double tau, double lx, double ly, double lz, size_t n, size_t k) {
        log_msg(LogLevel::DEBUG, "Init UAnalytical");
        // u_analytical components
        std::vector<double> x_host(n + 1), yz_host(n + 1);
        tm.resize(k + 1);

        for (size_t i = 0; i <= n; i++) {
            x_host[i] = std::sin(3 * PI / n * i);
            yz_host[i] = std::sin(2 * PI / n * i);
        }
        xm = cuda_malloc_with_check<double>(n + 1);
        ym = cuda_malloc_with_check<double>(n + 1);
        zm = cuda_malloc_with_check<double>(n + 1);
        const size_t bytes = (n + 1) * sizeof(double);
        const auto start = Clock::now();
        check_cuda(cudaMemcpy(xm.get(), x_host.data(), bytes, cudaMemcpyHostToDevice), "Copy x factors");
        check_cuda(cudaMemcpy(ym.get(), yz_host.data(), bytes, cudaMemcpyHostToDevice), "Copy y factors");
        check_cuda(cudaMemcpy(zm.get(), yz_host.data(), bytes, cudaMemcpyHostToDevice), "Copy z factors");
        upload_seconds = elapsed(start);

        double alpha = PI * std::hypot(std::hypot(3 / lx, 2 / ly), 2 / lz);
        for (size_t i = 0; i <= k; i++) {
            tm[i] = std::cos(alpha * tau * i + 4 * PI);  // `+ 4 * PI` seems redundant
        }
    }

    const double *get_xm() const { return xm.get(); }
    const double *get_ym() const { return ym.get(); }
    const double *get_zm() const { return zm.get(); }
    double get_tm(size_t step) const { return tm[step]; }
    double get_upload_time() const { return upload_seconds; }
};

struct StepMetrics {
    size_t step;
    double time;
    double max_error;
    double mae;
    double rmse;
    PhaseTimes timings;

    static StepMetrics collect(const UAnalytical &analytical, const Grid &grid,
                               size_t step, double local_time, PhaseTimes &times) {
        const int error_blocks = std::min<size_t>(1024, grid.get_x_diff() * grid.get_y_diff());
        std::vector<ErrorSums> host_partial(error_blocks * ErrorWarpsPerBlock);
        auto partial = cuda_malloc_with_check<ErrorSums>(host_partial.size());
        auto started = Clock::now();
        collect_errors_kernel<<<error_blocks, LinearThreadsPerBlock>>>(
            grid.get_device_values(), analytical.get_xm() + grid.get_x_start(),
            analytical.get_ym() + grid.get_y_start(), analytical.get_zm() + grid.get_z_start(),
            grid.get_x_diff(), grid.get_y_diff(), grid.get_z_diff(), analytical.get_tm(step), partial.get());
        wait_cuda_kernel("Measure CUDA errors");
        times[ErrorKernel] = elapsed(started);

        started = Clock::now();
        check_cuda(cudaMemcpy(host_partial.data(), partial.get(), host_partial.size() * sizeof(ErrorSums),
                              cudaMemcpyDeviceToHost), "Copy CUDA error sums to host");
        times[ErrorDeviceToHost] = elapsed(started);

        started = Clock::now();
        double local_max_error = 0.0;
        double local_absolute_error_sum = 0.0;
        double local_squared_error_sum = 0.0;
        for (const auto &warp : host_partial) {
            local_max_error = std::max(local_max_error, warp.maximum);
            local_absolute_error_sum += warp.absolute_sum;
            local_squared_error_sum += warp.square_sum;
        }
        times[ErrorHostReduction] = elapsed(started);

        const double local_maxima[] = {local_time, local_max_error};
        const double local_sums[] = {local_absolute_error_sum, local_squared_error_sum};
        double global_maxima[2];
        double global_sums[2];
        const double before_reduce = MPI_Wtime();
        MPI_Reduce(local_maxima, global_maxima, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(local_sums, global_sums, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        times[MpiMetrics] = MPI_Wtime() - before_reduce;
        if (rank != 0) return {};

        // The owned blocks include both endpoints along each axis.
        const double nodes_per_axis = ((double) grid.n()) + 1.0;
        const double node_count = nodes_per_axis * nodes_per_axis * nodes_per_axis;
        return {step, global_maxima[0], global_maxima[1],
                global_sums[0] / node_count, std::sqrt(global_sums[1] / node_count), {}};
    }
};

void write_double_to_json(std::ofstream &out, double value) {
    if (std::isnan(value)) out << "\"NaN\"";
    else if (std::isinf(value)) out << (value < 0 ? "\"-Infinity\"" : "\"Infinity\"");
    else out << value;
}

enum RunField { Initialization, SetupCopy, Cleanup, GpuBytes, GpuFraction, RunFieldCount };
using RunStats = std::array<double, RunFieldCount>;

void save_metrics_to_json(const std::string &filename, const std::vector<StepMetrics> &metrics,
                          const RunStats &stats, double finalize, Clock::time_point started) {
    const auto write_started = Clock::now();
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open file: " + filename);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "[\n";
    for (const StepMetrics &layer : metrics) {
        if (layer.step > 0) out << ",\n";
        out << "  {\"step\": " << layer.step
            << ", \"time\": " << layer.time << ", \"max_error\": ";
        write_double_to_json(out, layer.max_error);
        out << ", \"mae\": ";
        write_double_to_json(out, layer.mae);
        out << ", \"rmse\": ";
        write_double_to_json(out, layer.rmse);
        out << ", \"timings\": {";
        for (size_t i = 0; i < layer.timings.size(); ++i) {
            if (i > 0) out << ", ";
            out << '"' << phase_names[i] << "\": " << layer.timings[i];
        }
        out << '}';
        if (&layer == &metrics.back()) {
            // Measure writing the layer metrics before adding the run summary.
            out.flush();
            const double write_metrics = elapsed(write_started);
            const double wall = elapsed(started);
            out << ",\n   \"run_timings\": {\n"
                << "     \"initialization_max\": " << stats[Initialization]
                << ",\n     \"initial_factor_host_to_device_max\": " << stats[SetupCopy]
                << ",\n     \"cuda_cleanup_max\": " << stats[Cleanup]
                << ",\n     \"write_metrics_rank0\": " << write_metrics
                << ",\n     \"mpi_finalize_rank0\": " << finalize
                << ",\n     \"wall_rank0\": " << wall
                << ",\n     \"allocated_gpu_bytes_max\": " << stats[GpuBytes]
                << ",\n     \"gpu_memory_fraction_max\": " << stats[GpuFraction]
                << "\n   }\n  ";
        }
        out << '}';
    }
    out << "\n]\n";
    out.close();
    if (!out) throw std::runtime_error("Cannot write file: " + filename);
}

void make_step(size_t step, const UAnalytical &u_analytical, UNumerical &u_numerical,
               std::vector<StepMetrics> &metrics) {
    PhaseTimes times{};
    const double before_barrier = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    times[Barrier] = start - before_barrier;
    if (step > 0) u_numerical.swap_cur_halo(times);
    const double after_halo = MPI_Wtime();

    if (step == 0) {
        u_numerical.calc_zero_step(u_analytical.get_xm(), u_analytical.get_ym(),
                                   u_analytical.get_zm());
    } else if (step == 1) {
        u_numerical.calc_first_step();
    } else {
        u_numerical.calc_next_step();
    }
    if (step > 0) u_numerical.swap_grids();
    const double after_update = MPI_Wtime();
    const double local_time = after_update - start;

    times[Update] = after_update - after_halo;
    StepMetrics step_metrics = StepMetrics::collect(u_analytical, u_numerical.current_grid(),
                                                    step, local_time, times);
    times[LayerWall] = MPI_Wtime() - before_barrier;
    MPI_Reduce(times.data(), step_metrics.timings.data(), PhaseCount, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        metrics.push_back(step_metrics);
        std::ostringstream msg;
        msg << "Step: " << step << std::endl
            << "Time elapsed: " << step_metrics.time << std::endl
            << "Metrics:" << std::endl
            << "\tMAX_ERROR: " << step_metrics.max_error << std::endl
            << "\tMAE: " << step_metrics.mae << std::endl
            << "\tRMSE: " << step_metrics.rmse << std::endl;
        log_msg(LogLevel::INFO, msg.str());
    }
}

std::vector<StepMetrics> solve_equation(const Configuration &config, RunStats &stats,
                                        Clock::time_point started) {
    double l = config.dims_pi ? PI : 1.0;
    std::vector<StepMetrics> metrics;
    size_t free_bytes, memory_bytes;
    check_cuda(cudaMemGetInfo(&free_bytes, &memory_bytes), "cudaMemGetInfo");
    Clock::time_point before_cleanup;
    {
        UAnalytical u_analytical(config.tau, l, l, l, config.n, config.steps);
        UNumerical u_numerical(config.tau, l, l, l, config.n, config.pdims[0], config.pdims[1], config.pdims[2]);

        const auto &grid = u_numerical.current_grid();
        const size_t error_blocks = std::min<size_t>(1024, grid.get_x_diff() * grid.get_y_diff());
        const size_t device_bytes = u_numerical.get_device_bytes() + 3 * (config.n + 1) * sizeof(double) +
                                    error_blocks * ErrorWarpsPerBlock * sizeof(ErrorSums);
        stats[Initialization] = elapsed(started);
        stats[SetupCopy] = u_analytical.get_upload_time();
        stats[GpuBytes] = device_bytes;
        stats[GpuFraction] = static_cast<double>(device_bytes) / memory_bytes;
        for (size_t step = 0; step <= config.steps; ++step) {
            make_step(step, u_analytical, u_numerical, metrics);
        }
        before_cleanup = Clock::now();
    }
    check_cuda(cudaDeviceReset(), "Destroy CUDA context");
    stats[Cleanup] = elapsed(before_cleanup);
    return metrics;
}

void select_gpu() {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int local_rank, local_size;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);

    int visible;
    check_cuda(cudaGetDeviceCount(&visible), "cudaGetDeviceCount");
    const int device = visible == 1 ? 0 : local_rank;
    if (device >= visible) {
        throw std::runtime_error("Need one visible CUDA device per local MPI rank");
    }

    char bus_id[32] = {};
    check_cuda(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cudaDeviceGetPCIBusId");
    std::vector<char> devices(static_cast<size_t>(local_size) * sizeof(bus_id));
    MPI_Allgather(bus_id, sizeof(bus_id), MPI_CHAR, devices.data(), sizeof(bus_id), MPI_CHAR, local);
    MPI_Comm_free(&local);
    for (int peer = 0; peer < local_size; ++peer) {
        if (peer != local_rank && std::string(bus_id) == devices.data() + peer * sizeof(bus_id)) {
            throw std::runtime_error("Multiple local MPI ranks selected the same GPU");
        }
    }
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    check_cuda(cudaFree(nullptr), "Initialize CUDA context");
    log_msg(LogLevel::INFO, "Rank " + std::to_string(rank) + " uses GPU " + bus_id);
}

int main(int argc, char **argv) {
    const auto started = Clock::now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return EXIT_FAILURE;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            if (rank == 0) print_parser_help();
            MPI_Finalize();
            return 0;
        }
    }

    Configuration config;
    try {
        config = parse_arguments(argc, argv);
    } catch (const std::exception &error) {
        if (rank == 0) std::cerr << error.what() << '\n';
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    LOG_LEVEL = config.log_level;
    RunStats max_stats{};
    std::vector<StepMetrics> metrics;
    try {
        RunStats stats{};
        select_gpu();
        metrics = solve_equation(config, stats, started);
        MPI_Reduce(stats.data(), max_stats.data(), RunFieldCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    } catch (const std::exception &error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    const auto before_finalize = Clock::now();
    const int status = MPI_Finalize();
    if (status != MPI_SUCCESS) return EXIT_FAILURE;
    const double finalize = elapsed(before_finalize);
    if (rank == 0) {
        try {
            save_metrics_to_json(config.json_outputfile, metrics, max_stats, finalize, started);
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return EXIT_FAILURE;
        }
    }
    return 0;
}
