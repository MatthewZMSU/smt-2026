#include "mpi.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
const double PI = std::acos(-1.0);

struct Configuration {
    int n = 128;
    size_t steps = 20;
    double tau = 0.001;
    bool dims_pi = false;
    std::string output;
    std::string log_level = "INFO";
    int process_dims[3] = {0, 0, 0};
};

void print_help() {
    std::cout << "MPI 3D Hyperbolic Equation Solver (variant 4).\nOptions:\n"
              << "  --n 128                  Number of intervals per axis (>=2)\n"
              << "  --steps 20               Number of time steps (>=0)\n"
              << "  --tau 0.001              Positive time step satisfying CFL\n"
              << "  --px PX --py PY --pz PZ Required positive process counts per axis\n"
              << "                          PX*PY*PZ must equal the MPI process count\n"
              << "  --dims-pi / --dims_pi    Set Lx=Ly=Lz=pi instead of 1\n"
              << "  --json-outputfile PATH  Required output file\n"
              << "  --log-level LEVEL       DEBUG, INFO or WARNING\n"
              << "  --help\n";
}

size_t parse_size(const std::string &key, const std::string &value) {
    if (value.empty()) throw std::invalid_argument("Empty value for " + key);
    size_t result = 0;
    for (char c : value) {
        if (c < '0' || c > '9' ||
            result > (std::numeric_limits<size_t>::max() - (c - '0')) / 10)
            throw std::invalid_argument("Invalid value for " + key + ": " + value);
        result = result * 10 + (c - '0');
    }
    return result;
}

Configuration parse_arguments(int argc, char **argv) {
    Configuration config;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--dims-pi" || key == "--dims_pi") {
            config.dims_pi = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i];
        if (key == "--n") {
            const size_t n = parse_size(key, value);
            if (n < 2 || n > static_cast<size_t>(std::numeric_limits<int>::max() - 3))
                throw std::invalid_argument("--n must be in [2, INT_MAX-3]");
            config.n = static_cast<int>(n);
        } else if (key == "--steps") {
            config.steps = parse_size(key, value);
            if (config.steps == std::numeric_limits<size_t>::max())
                throw std::invalid_argument("--steps is too large");
        } else if (key == "--px" || key == "--py" || key == "--pz") {
            const size_t parts = parse_size(key, value);
            if (parts < 1 || parts > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument(key + " must be in [1, INT_MAX]");
            const int axis = key == "--px" ? 0 : (key == "--py" ? 1 : 2);
            config.process_dims[axis] = static_cast<int>(parts);
        } else if (key == "--tau") {
            size_t end = 0;
            config.tau = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(config.tau) || config.tau <= 0)
                throw std::invalid_argument("--tau must be finite and positive");
        } else if (key == "--json-outputfile") {
            config.output = value;
        } else if (key == "--log-level") {
            if (value != "DEBUG" && value != "INFO" && value != "WARNING")
                throw std::invalid_argument("Invalid log level: " + value);
            config.log_level = value;
        } else {
            throw std::invalid_argument("Unknown argument: " + key);
        }
    }
    if (config.output.empty()) throw std::invalid_argument("--json-outputfile is required");
    const char *dimension_keys[3] = {"--px", "--py", "--pz"};
    for (int axis = 0; axis < 3; ++axis)
        if (config.process_dims[axis] == 0)
            throw std::invalid_argument(std::string(dimension_keys[axis]) + " is required");
    const double h = (config.dims_pi ? PI : 1.0) / config.n;
    if (3 * (config.tau / h) * (config.tau / h) > 1)
        throw std::invalid_argument("CFL requires tau^2*(1/hx^2+1/hy^2+1/hz^2)<=1");
    if (!std::isfinite(config.steps * config.tau))
        throw std::invalid_argument("Final time is not finite");
    int processes;
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    // Divide the process count to check the product without overflowing even
    // when all three user-supplied dimensions approach INT_MAX.
    int remaining = processes;
    for (int axis = 0; axis < 3; ++axis) {
        if (remaining % config.process_dims[axis] != 0)
            throw std::invalid_argument("--px * --py * --pz must equal the MPI process count (" +
                                        std::to_string(processes) + ")");
        remaining /= config.process_dims[axis];
    }
    if (remaining != 1)
        throw std::invalid_argument("--px * --py * --pz must equal the MPI process count (" +
                                    std::to_string(processes) + ")");
    const int global[3] = {config.n + 1, config.n, config.n};
    for (int axis = 0; axis < 3; ++axis)
        if (config.process_dims[axis] > global[axis])
            throw std::invalid_argument("Too many processes for this grid: empty blocks");
    return config;
}

// Each process owns one rectangular block, with one ghost cell on every face.
// Only unique periodic nodes are stored: x=0..N, y,z=0..N-1.
class Domain {
public:
    MPI_Comm comm = MPI_COMM_NULL;
    int rank = 0;
    int dims[3] = {0, 0, 0};
    int begin[3], count[3], shape[3];
    MPI_Datatype send_low[3], send_high[3], recv_low[3], recv_high[3];
    int low[3], high[3];
    size_t volume;

    explicit Domain(const Configuration &config) {
        std::copy(config.process_dims, config.process_dims + 3, dims);
        const int global[3] = {config.n + 1, config.n, config.n};
        int periods[3] = {0, 1, 1};
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        int coords[3];
        MPI_Cart_coords(comm, rank, 3, coords);
        volume = 1;
        for (int axis = 0; axis < 3; ++axis) {
            // The first remainder blocks get one extra node; N need not be
            // divisible by any dimension of the process topology.
            const int base = global[axis] / dims[axis];
            const int remainder = global[axis] % dims[axis];
            count[axis] = base + (coords[axis] < remainder ? 1 : 0);
            begin[axis] = coords[axis] * base + std::min(coords[axis], remainder);
            shape[axis] = count[axis] + 2;
            if (volume > std::numeric_limits<size_t>::max() / shape[axis])
                throw std::length_error("Local grid size overflow");
            volume *= shape[axis];
            MPI_Cart_shift(comm, axis, 1, &low[axis], &high[axis]);
        }
        if (volume > std::vector<double>().max_size())
            throw std::length_error("Local grid exceeds maximum allocation size");
        for (int axis = 0; axis < 3; ++axis) {
            send_low[axis] = face(axis, 1);
            send_high[axis] = face(axis, count[axis]);
            recv_low[axis] = face(axis, 0);
            recv_high[axis] = face(axis, count[axis] + 1);
        }
    }

    MPI_Datatype face(int axis, int position) const {
        int sizes[3] = {count[0], count[1], count[2]};
        int starts[3] = {1, 1, 1};
        sizes[axis] = 1;
        starts[axis] = position;
        MPI_Datatype type;
        MPI_Type_create_subarray(3, shape, sizes, starts, MPI_ORDER_C, MPI_DOUBLE, &type);
        MPI_Type_commit(&type);
        return type;
    }

    size_t index(int i, int j, int k) const {
        return (static_cast<size_t>(i) * shape[1] + j) * shape[2] + k;
    }

    void exchange(std::vector<double> &grid) const {
        // Transverse owned extents agree between face neighbours, including
        // uneven blocks. A seven-point stencil needs no edges or corners.
        for (int axis = 0; axis < 3; ++axis) {
            MPI_Sendrecv(grid.data(), 1, send_low[axis], low[axis], 2 * axis,
                         grid.data(), 1, recv_high[axis], high[axis], 2 * axis,
                         comm, MPI_STATUS_IGNORE);
            MPI_Sendrecv(grid.data(), 1, send_high[axis], high[axis], 2 * axis + 1,
                         grid.data(), 1, recv_low[axis], low[axis], 2 * axis + 1,
                         comm, MPI_STATUS_IGNORE);
        }
    }

    ~Domain() {
        // Leave cleanup to MPI_Abort in main if a rank fails: MPI_Comm_free
        // during stack unwinding could wait for neighbours doing other work.
        if (std::uncaught_exception()) return;
        for (int axis = 0; axis < 3; ++axis) {
            MPI_Type_free(&send_low[axis]);
            MPI_Type_free(&send_high[axis]);
            MPI_Type_free(&recv_low[axis]);
            MPI_Type_free(&recv_high[axis]);
        }
        MPI_Comm_free(&comm);
    }

    Domain(const Domain &) = delete;
    Domain &operator=(const Domain &) = delete;
};

struct StepMetrics {
    size_t step;
    double time, max_error, mae, rmse;
};

void save_metrics(const std::string &filename, const std::vector<StepMetrics> &metrics) {
    std::ofstream out(filename.c_str());
    if (!out) throw std::runtime_error("Could not open file: " + filename);
    out << std::setprecision(17) << "[\n";
    for (size_t i = 0; i < metrics.size(); ++i) {
        const StepMetrics &m = metrics[i];
        if (i) out << ",\n";
        out << "{\"step\": " << m.step << ", \"time\": " << m.time
            << ", \"max_error\": " << m.max_error << ", \"mae\": " << m.mae
            << ", \"rmse\": " << m.rmse << "}";
    }
    out << "\n]\n";
    out.close();
    if (!out) throw std::runtime_error("Cannot write file: " + filename);
}

int solve(const Configuration &config) {
    Domain d(config);
    if (d.rank == 0 && config.log_level != "WARNING")
        std::cout << "Process grid: " << d.dims[0] << 'x' << d.dims[1] << 'x'
                  << d.dims[2] << std::endl;
    std::vector<double> prev(d.volume, 0), cur(d.volume, 0), next(d.volume, 0);
    std::vector<double> sine[3];
    for (int axis = 0; axis < 3; ++axis) {
        sine[axis].resize(d.count[axis] + 1);
        for (int i = 1; i <= d.count[axis]; ++i)
            sine[axis][i] = std::sin((axis == 0 ? 3 : 2) * PI / config.n *
                                     (d.begin[axis] + i - 1));
    }
    const double length = config.dims_pi ? PI : 1.0;
    const double inv_h2 = (config.n / length) * (config.n / length);
    const double alpha = PI * std::hypot(std::hypot(3 / length, 2 / length), 2 / length);
    const size_t stride_x = static_cast<size_t>(d.shape[1]) * d.shape[2];
    const size_t stride_y = d.shape[2];
    std::vector<StepMetrics> metrics;
    for (size_t step = 0; step <= config.steps; ++step) {
        MPI_Barrier(d.comm);
        const double start = MPI_Wtime();
        if (step > 0) d.exchange(cur);
        for (int i = 1; i <= d.count[0]; ++i)
        for (int j = 1; j <= d.count[1]; ++j)
        for (int k = 1; k <= d.count[2]; ++k) {
            const size_t p = d.index(i, j, k);
            const int x = d.begin[0] + i - 1;
            if (step == 0) {
                cur[p] = (x == 0 || x == config.n) ? 0 :
                         sine[0][i] * sine[1][j] * sine[2][k];
            } else if (x == 0 || x == config.n) {
                next[p] = 0;
            } else {
                const double laplace =
                    inv_h2 * (cur[p - stride_x] - 2 * cur[p] + cur[p + stride_x]) +
                    inv_h2 * (cur[p - stride_y] - 2 * cur[p] + cur[p + stride_y]) +
                    inv_h2 * (cur[p - 1] - 2 * cur[p] + cur[p + 1]);
                next[p] = step == 1 ? cur[p] + 0.5 * config.tau * config.tau * laplace :
                    config.tau * config.tau * laplace + 2 * cur[p] - prev[p];
            }
        }
        if (step > 0) {
            prev.swap(cur);
            cur.swap(next);
        }
        const double elapsed = MPI_Wtime() - start;
        double max_time = 0;
        MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, d.comm);

        double local_max = 0, local_sums[2] = {0, 0};
        const double temporal = std::cos(alpha * config.tau * step + 4 * PI);
        for (int i = 1; i <= d.count[0]; ++i)
        for (int j = 1; j <= d.count[1]; ++j)
        for (int k = 1; k <= d.count[2]; ++k) {
            const double expected = sine[0][i] * sine[1][j] * sine[2][k] * temporal;
            const double diff = std::abs(expected - cur[d.index(i, j, k)]);
            // Include the periodic endpoint copies in (N+1)^3 metrics without
            // storing or communicating duplicate Y=N and Z=N planes.
            const int weight = (d.begin[1] + j - 1 == 0 ? 2 : 1) *
                               (d.begin[2] + k - 1 == 0 ? 2 : 1);
            if (!std::isfinite(diff)) throw std::runtime_error("Non-finite numerical solution");
            local_max = std::max(local_max, diff);
            local_sums[0] += weight * diff;
            local_sums[1] += weight * diff * diff;
        }
        double global_max = 0, global_sums[2] = {0, 0};
        MPI_Reduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, 0, d.comm);
        MPI_Reduce(local_sums, global_sums, 2, MPI_DOUBLE, MPI_SUM, 0, d.comm);
        if (d.rank == 0) {
            const double nodes = static_cast<double>(config.n) + 1;
            const double total = nodes * nodes * nodes;
            metrics.push_back(StepMetrics{step, max_time, global_max,
                                         global_sums[0] / total,
                                         std::sqrt(global_sums[1] / total)});
            if (config.log_level != "WARNING")
                std::cout << "Step: " << step << "\nTime elapsed: " << max_time
                          << "\nMAX_ERROR: " << global_max << "\nMAE: " << metrics.back().mae
                          << "\nRMSE: " << metrics.back().rmse << std::endl;
        }
    }
    // Every rank has finished computing, so output errors can also terminate
    // collectively without aborting peers or losing the root's diagnostic.
    int output_failed = 0;
    if (d.rank == 0) {
        try {
            save_metrics(config.output, metrics);
        } catch (const std::exception &error) {
            std::cerr << "Rank 0: " << error.what() << std::endl;
            output_failed = 1;
        }
    }
    MPI_Bcast(&output_failed, 1, MPI_INT, 0, d.comm);
    return output_failed;
}
}  // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int exit_code = 0;
    try {
        bool help = false;
        for (int i = 1; i < argc; ++i) help = help || std::string(argv[i]) == "--help";
        if (help) {
            if (rank == 0) print_help();
        } else {
            Configuration config;
            int invalid = 0;
            try {
                config = parse_arguments(argc, argv);
            } catch (const std::exception &error) {
                std::cerr << "Rank " << rank << ": " << error.what() << std::endl;
                invalid = 1;
            }
            // All ranks must agree before entering solver collectives. Finish
            // normally for input errors: MPI_Abort can discard diagnostics
            // that the launcher's proxies have not yet forwarded to stderr.
            MPI_Allreduce(&invalid, &exit_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if (!exit_code) exit_code = solve(config);
        }
    } catch (const std::exception &error) {
        // A rank must not leave its neighbours blocked in a collective or halo
        // exchange, including when only this rank fails to allocate memory.
        std::cerr << "Rank " << rank << ": " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return exit_code;
}
