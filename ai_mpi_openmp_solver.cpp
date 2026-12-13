#include "mpi.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

enum class LogLevel {
    DEBUG,
    INFO,
    WARNING
};

enum SendTag {
    SOME_TAG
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
    std::cout << "MPI 3D Hyperbolic Equation Solver." << std::endl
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
        if (digit < '0' || digit > '9' ||
            parsed_value > (std::numeric_limits<size_t>::max() - (digit - '0')) / 10) {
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

void *malloc_with_check(size_t size) {
    void *memory = malloc(size);
    if (!memory) {
        throw std::runtime_error("Could not allocate memory");
    }
    return memory;
}

class Grid {
    double *values, *send_values, *recv_values;
    double lx, ly, lz;
    double h, _inv_h2;
    size_t _n, _px, _py, _pz;
    size_t x, x_start, x_end, x_diff;
    size_t y, y_start, y_end, y_diff;
    size_t z, z_start, z_end, z_diff;
    MPI_Request requests[10];

public:
    Grid(double lx, double ly, double lz, size_t n, size_t px, size_t py, size_t pz)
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

        values = (double *) malloc_with_check((x_diff + 2) * (y_diff + 2) * (z_diff + 2) * sizeof(*values));
        send_values = (double *) malloc_with_check((2 * y_diff * z_diff + 4 * (x_diff * z_diff + x_diff * y_diff)) * sizeof(*send_values));
        recv_values = (double *) malloc_with_check((2 * y_diff * z_diff + 4 * (x_diff * z_diff + x_diff * y_diff)) * sizeof(*recv_values));
        h = lx / n;
        _inv_h2 = 1 / (h * h);
    }

    size_t index(size_t i, size_t j, size_t k) const {
        // Turns global (i,j,k) into local value index
        return (i - x_start + 1) * (y_diff + 2) * (z_diff + 2) + (j - y_start + 1) * (z_diff + 2) + (k - z_start + 1);  // TODO: check if these numbers are valid.
    }

    double get_value(size_t i, size_t j, size_t k) const {
        // Get value from global (i,j,k)
        if (i == 0 || i == _n) {
            return 0.0;
        }
        // TODO: looks like the code below is useless
        // if (j == -1) {
        //     return values[index(i, y_start - 1, k)];
        // }
        // if (k == -1) {
        //     return values[index(i, j, z_start - 1)];
        // }
        return values[index(i, j, k)];
    }

    void set_value(double value, size_t i, size_t j, size_t k) {
        // std::ostringstream msg;
        // msg << "set_value(" << value << ", " << i << ", " << j << ", " << k << ")";
        // log_msg(LogLevel::DEBUG, msg.str());
        values[index(i, j, k)] = value;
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

    size_t I_send_halo() {
        // x_start, No need to send zeros
        size_t prev_offset = 0, offset = 0;
        size_t requests_num = 0;
        if (x_start != 0) {
            for (size_t j = y_start; j < y_end; j++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(x_start, j, k);
            }
            int send_rank = ((x - 1) * _py + y) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // x_end, No need to send zeros
        if (x_end != _n + 1) {
            for (size_t j = y_start; j < y_end; j++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(x_end - 1, j, k);
            }
            int send_rank = ((x + 1) * _py + y) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y_start
        if (y > 0) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(i, y_start, k);
            }
            int send_rank = (x * _py + (y - 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y_end
        if (y < _py - 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(i, y_end - 1, k);
            }
            int send_rank = (x * _py + (y + 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y=1, periodic
        if (y_start <= 1 && y_end > 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(i, 1, k);
            }
            int send_rank = (x * _py + (_py - 1)) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // y=_n-1, periodic
        if (y_start <= _n - 1 && y_end > _n - 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                send_values[offset++] = get_value(i, _n - 1, k);
            }
            int send_rank = (x * _py + 0) * _pz + z;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z_start
        if (z > 0) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                send_values[offset++] = get_value(i, j, z_start);
            }
            int send_rank = (x * _py + y) * _pz + (z - 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z_end
        if (z < _pz - 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                send_values[offset++] = get_value(i, j, z_end - 1);
            }
            int send_rank = (x * _py + y) * _pz + (z + 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z=1, periodic
        if (z_start <= 1 && z_end > 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                send_values[offset++] = get_value(i, j, 1);
            }
            int send_rank = (x * _py + y) * _pz + (_pz - 1);
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        // z=_n-1, periodic
        if (z_start <= _n - 1 && z_end > _n - 1) {
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                send_values[offset++] = get_value(i, j, _n - 1);
            }
            int send_rank = (x * _py + y) * _pz + 0;
            MPI_Isend(&send_values[prev_offset], offset - prev_offset, MPI_DOUBLE, send_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &requests[requests_num++]);
            prev_offset = offset;
        }

        return requests_num;
    }

    void recv_halo() {
        // x_end, No need to recv zeros
        MPI_Status status;
        size_t offset = 0;
        if (x_end != _n + 1) {
            int recv_rank = ((x + 1) * _py + y) * _pz + z;
            MPI_Recv(recv_values, y_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t j = y_start; j < y_end; j++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], x_end, j, k);
            }
            offset = 0;
        }

        // x_start, No need to recv zeros
        if (x_start != 0) {
            int recv_rank = ((x - 1) * _py + y) * _pz + z;
            MPI_Recv(recv_values, y_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t j = y_start; j < y_end; j++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], x_start - 1, j, k);
            }
            offset = 0;
        }

        // y_end
        if (y < _py - 1) {
            int recv_rank = (x * _py + (y + 1)) * _pz + z;
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], i, y_end, k);
            }
            offset = 0;
        }

        // y_start
        if (y > 0) {
            int recv_rank = (x * _py + (y - 1)) * _pz + z;
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], i, y_start - 1, k);
            }
            offset = 0;
        }

        const size_t y_last_count = (_n + 1) / _py;
        const size_t y_first_count = y_last_count + ((_n + 1) % _py != 0);

        // Right periodic halo receives j = 1.
        if (y == _py - 1) {
            const size_t source_y = y_first_count >= 2 ? 0 : 1;
            const int recv_rank = static_cast<int>((x * _py + source_y) * _pz + z);
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], i, y_end, k);
            }
            offset = 0;
        }

        // Left periodic halo receives j = n - 1.
        if (y == 0) {
            const size_t source_y = y_last_count >= 2 ? _py - 1 : _py - 2;
            const int recv_rank = static_cast<int>((x * _py + source_y) * _pz + z);
            MPI_Recv(recv_values, x_diff * z_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t k = z_start; k < z_end; k++) {
                set_value(recv_values[offset++], i, y_start - 1, k);
            }
            offset = 0;
        }

        // z_end
        if (z < _pz - 1) {
            int recv_rank = (x * _py + y) * _pz + (z + 1);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                set_value(recv_values[offset++], i, j, z_end);
            }
            offset = 0;
        }

        // z_start
        if (z > 0) {
            int recv_rank = (x * _py + y) * _pz + (z - 1);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                set_value(recv_values[offset++], i, j, z_start - 1);
            }
            offset = 0;
        }

        const size_t z_last_count = (_n + 1) / _pz;
        const size_t z_first_count = z_last_count + ((_n + 1) % _pz != 0);

        // Right periodic halo receives k = 1.
        if (z == _pz - 1) {
            const size_t source_z = z_first_count >= 2 ? 0 : 1;
            const int recv_rank = static_cast<int>((x * _py + y) * _pz + source_z);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                set_value(recv_values[offset++], i, j, z_end);
            }
            offset = 0;
        }

        // Left periodic halo receives k = n - 1.
        if (z == 0) {
            const size_t source_z = z_last_count >= 2 ? _pz - 1 : _pz - 2;
            const int recv_rank = static_cast<int>((x * _py + y) * _pz + source_z);
            MPI_Recv(recv_values, x_diff * y_diff, MPI_DOUBLE, recv_rank, SendTag::SOME_TAG, MPI_COMM_WORLD, &status);
            for (size_t i = x_start; i < x_end; i++)
            for (size_t j = y_start; j < y_end; j++) {
                set_value(recv_values[offset++], i, j, z_start - 1);
            }
            offset = 0;
        }
    }

    void swap_halo() {
        size_t requests_num = I_send_halo();
        recv_halo();
        MPI_Waitall(requests_num, requests, MPI_STATUSES_IGNORE);
    }

    ~Grid() {
        log_msg(LogLevel::DEBUG, "Destr Grid");
        free(values);
        free(send_values);
        free(recv_values);
    }
};

class UNumerical {
    Grid prev, cur, next;
    double tau;

    double calc_laplas_operator(size_t i, size_t j, size_t k) const {
        // std::ostringstream msg;
        // msg << "Calculating laplas operator with i = " << i << ", j = " << j << ", k = " << k << "";
        // log_msg(LogLevel::DEBUG, msg.str());
        return cur.inv_h2() * (cur.get_value(i - 1, j, k) - 2 * cur.get_value(i, j, k) + cur.get_value(i + 1, j, k)) +
            cur.inv_h2() * (cur.get_value(i, j - 1, k) - 2 * cur.get_value(i, j, k) + cur.get_value(i, j + 1, k )) +
            cur.inv_h2() * (cur.get_value(i, j, k - 1) - 2 * cur.get_value(i, j, k) + cur.get_value(i, j, k + 1));
    }

    double calc_next_u(size_t i, size_t j, size_t k) {
        // Each iteration reads from cur and prev and writes one cell in next.
        double next_u;
        if (i == 0 || i == next.n()) {
            next_u = 0;
        }
        // TODO: looks like the code below is useless
        // else if (j == next.n()) {
        //     next_u = next.get_value(i, 0, k);
        // } else if (k == next.n()) {
        //     next_u = next.get_value(i, j, 0);
        // }
        else {
            next_u = tau * tau * calc_laplas_operator(i, j, k) + 2 * cur.get_value(i, j, k) - prev.get_value(i, j, k);
        }
        next.set_value(next_u, i, j, k);
        return next_u;
    }
public:
    UNumerical(double tau, double lx, double ly, double lz, size_t n, size_t px, size_t py, size_t pz)
            : prev(lx, ly, lz, n, px, py, pz), cur(lx, ly, lz, n, px, py, pz), next(lx, ly, lz, n, px, py, pz),
              tau(tau) {}

    void calc_zero_step() {
        // phi components
        double *xm = (double *) malloc_with_check(cur.get_x_diff() * sizeof(*xm)),
               *ym = (double *) malloc_with_check(cur.get_y_diff() * sizeof(*ym)),
               *zm = (double *) malloc_with_check(cur.get_z_diff() * sizeof(*zm));
        for (size_t i = 0; i < cur.get_x_diff(); i++) {
            xm[i] = std::sin(3 * PI / cur.n() * (i + cur.get_x_start()));
        }
        for (size_t j = 0; j < cur.get_y_diff(); j++) {
            ym[j] = std::sin(2 * PI / cur.n() * (j + cur.get_y_start()));
        }
        for (size_t k = 0; k < cur.get_z_diff(); k++) {
            zm[k] = std::sin(2 * PI / cur.n() * (k + cur.get_z_start()));
        }
        log_msg(LogLevel::DEBUG, "Initing zero step");
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t i = cur.get_x_start(); i < cur.get_x_end(); i++)
        for (size_t j = cur.get_y_start(); j < cur.get_y_end(); j++)
        for (size_t k = cur.get_z_start(); k < cur.get_z_end(); k++) {
            cur.set_value(xm[i - cur.get_x_start()] * ym[j - cur.get_y_start()] * zm[k - cur.get_z_start()], i, j, k);
        }
        free(xm);
        free(ym);
        free(zm);
    }

    void calc_first_step() {
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t i = next.get_x_start(); i < next.get_x_end(); i++)
        for (size_t j = next.get_y_start(); j < next.get_y_end(); j++)
        for (size_t k = next.get_z_start(); k < next.get_z_end(); k++) {
            double next_u;
            if (i == 0 || i == next.n()) {
                next_u = 0;
            }
            // TODO: looks like the code below is useless
            // else if (j == next.n()) {
            //     next_u = next.get_value(i, 0, k);
            // } else if (k == next.n()) {
            //     next_u = next.get_value(i, j, 0);
            // }
            else {
                next_u = 0.5 * tau * tau * calc_laplas_operator(i, j, k) + cur.get_value(i, j, k);
            }
            next.set_value(next_u, i, j, k);
        }
    }

    void calc_next_step() {
        #pragma omp parallel for schedule(static) collapse(2)
        for (size_t i = next.get_x_start(); i < next.get_x_end(); i++)
        for (size_t j = next.get_y_start(); j < next.get_y_end(); j++)
        for (size_t k = next.get_z_start(); k < next.get_z_end(); k++) {
            calc_next_u(i, j, k);
        }
    }

    void swap_grids() {
        double *next_values = next.swap_values(nullptr);
        double *cur_values = cur.swap_values(next_values);
        double *prev_memory = prev.swap_values(cur_values);
        next.swap_values(prev_memory);
    }

    void swap_cur_halo() {
        cur.swap_halo();
    }

    const Grid &current_grid() const {
        return cur;
    }
};

class UAnalytical {
    double *xm, *ym, *zm, *tm;
    double tau;
public:
    UAnalytical(double tau, double lx, double ly, double lz, size_t n, size_t k) {
        log_msg(LogLevel::DEBUG, "Init UAnalytical");
        // u_analytical components
        xm = (double *) malloc_with_check((n + 1) * sizeof(*xm));
        ym = (double *) malloc_with_check((n + 1) * sizeof(*ym));
        zm = (double *) malloc_with_check((n + 1) * sizeof(*zm));
        tm = (double *) malloc_with_check((k + 1) * sizeof(*tm));

        for (size_t i = 0; i <= n; i++) {
            xm[i] = std::sin(3 * PI / n * i);
            ym[i] = zm[i] = std::sin(2 * PI / n * i);
        }
        double alpha = PI * std::hypot(std::hypot(3 / lx, 2 / ly), 2 / lz);
        for (size_t i = 0; i <= k; i++) {
            tm[i] = std::cos(alpha * tau * i + 4 * PI);  // `+ 4 * PI` seems redundant
        }
    }

    double get_value(size_t i, size_t j, size_t k, size_t tn) const {
        return xm[i] * ym[j] * zm[k] * tm[tn];
    }

    ~UAnalytical() {
        log_msg(LogLevel::DEBUG, "Destr UAnalytical");
        free(xm);
        free(ym);
        free(zm);
        free(tm);
    }
};

struct StepMetrics {
    size_t step;
    double time;
    double max_error;
    double mae;
    double rmse;

    static StepMetrics collect(const UAnalytical &analytical, const Grid &grid,
                               size_t step, double local_time) {
        double local_max_error = 0.0;
        double local_absolute_error_sum = 0.0;
        double local_squared_error_sum = 0.0;
        #pragma omp parallel for schedule(static) collapse(2) \
            reduction(max: local_max_error) \
            reduction(+: local_absolute_error_sum, local_squared_error_sum)
        for (size_t i = grid.get_x_start(); i < grid.get_x_end(); ++i)
        for (size_t j = grid.get_y_start(); j < grid.get_y_end(); ++j)
        for (size_t k = grid.get_z_start(); k < grid.get_z_end(); ++k) {
            const double error = analytical.get_value(i, j, k, step) - grid.get_value(i, j, k);
            const double absolute_error = std::abs(error);
            local_max_error = std::max(local_max_error, absolute_error);
            local_absolute_error_sum += absolute_error;
            local_squared_error_sum += error * error;
        }

        const double local_maxima[] = {local_time, local_max_error};
        const double local_sums[] = {local_absolute_error_sum, local_squared_error_sum};
        double global_maxima[2];
        double global_sums[2];
        MPI_Reduce(local_maxima, global_maxima, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(local_sums, global_sums, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank != 0) return {};

        // The owned blocks include both endpoints along each axis.
        const double nodes_per_axis = ((double) grid.n()) + 1.0;
        const double node_count = nodes_per_axis * nodes_per_axis * nodes_per_axis;
        return {step, global_maxima[0], global_maxima[1],
                global_sums[0] / node_count, std::sqrt(global_sums[1] / node_count)};
    }
};

void write_double_to_json(std::ofstream &out, const double value) {
    if (std::isnan(value)) {
        log_msg(LogLevel::WARNING, "NaN value");
        out << "\"NaN\"";
    } else if (std::isinf(value)) {
        log_msg(LogLevel::WARNING, "Infinite value");
        out << (value >= 0 ? "" : "-") << "\"Infinity\"";
    } else {
        out << value;
    }
}

void save_metrics_to_json(const std::string &filename, const std::vector<StepMetrics> &metrics) {
    std::ofstream out(filename);
    if (!out) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    out << "[\n";
    for (size_t i = 0; i < metrics.size(); i++) {
        if (i != 0) out << ",\n";
        const StepMetrics &step_metrics = metrics[i];
        
        out << "{\n"
            << "\"step\": " << step_metrics.step;
        out << ",\n\"time\": ";
        write_double_to_json(out, step_metrics.time);
        out << ",\n\"max_error\": ";
        write_double_to_json(out, step_metrics.max_error);
        out << ",\n\"mae\": ";
        write_double_to_json(out, step_metrics.mae);
        out << ",\n\"rmse\": ";
        write_double_to_json(out, step_metrics.rmse);
        out << "\n}";
    }
    out << "\n]\n";
    out.close();

    if (!out) {
        throw std::runtime_error("Cannot write file: " + filename);
    }
}

void make_step(size_t step, const UAnalytical &u_analytical, UNumerical &u_numerical,
               std::vector<StepMetrics> &metrics) {
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (step > 0) u_numerical.swap_cur_halo();

    if (step == 0) {
        u_numerical.calc_zero_step();
    } else if (step == 1) {
        u_numerical.calc_first_step();
    } else {
        u_numerical.calc_next_step();
    }
    if (step > 0) u_numerical.swap_grids();
    const double local_time = MPI_Wtime() - start;

    const StepMetrics step_metrics = StepMetrics::collect(u_analytical, u_numerical.current_grid(),
                                                           step, local_time);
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

std::vector<StepMetrics> solve_equation(const Configuration &config) {
    double l = config.dims_pi ? PI : 1.0;
    std::vector<StepMetrics> metrics;
    UAnalytical u_analytical(config.tau, l, l, l, config.n, config.steps);
    UNumerical u_numerical(config.tau, l, l, l, config.n, config.pdims[0], config.pdims[1], config.pdims[2]);

    for (size_t step = 0; step <= config.steps; ++step) {
        make_step(step, u_analytical, u_numerical, metrics);
    }
    return metrics;
}

int main(int argc, char **argv) {
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        std::cerr << "MPI_Init_thread failed" << std::endl;
        return EXIT_FAILURE;
    }
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI+OpenMP requires MPI_THREAD_FUNNELED" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    for (int arg_ind = 0; arg_ind < argc; arg_ind++) {
        if (std::string(argv[arg_ind]) == "--help") {
            if (rank == 0) print_parser_help();
            MPI_Finalize();
            return 0;
        }
    }
    Configuration configuration;
    try {
        configuration = parse_arguments(argc, argv);
    } catch (const std::invalid_argument &exc) {
        if (rank == 0) print_parser_help();
        throw;
    }
    LOG_LEVEL = configuration.log_level;
    if (rank == 0) log_msg(LogLevel::DEBUG, "Solving equation");
    std::vector<StepMetrics> metrics = solve_equation(configuration);
    if (rank == 0) log_msg(LogLevel::DEBUG, "Saving Metrics");
    if (rank == 0) save_metrics_to_json(configuration.json_outputfile, metrics);
    MPI_Finalize();
    return 0;
}
