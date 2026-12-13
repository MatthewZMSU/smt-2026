#include <algorithm>
#include <chrono>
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
    std::string json_outputfile;
    bool dims_pi = false;
    LogLevel log_level = LogLevel::INFO;
};

void print_parser_help() {
    std::cout << "Sequential 3D Hyperbolic Equation Solver." << std::endl
              << "Options:" << std::endl
              << "\t--n 128    N - размер сетки" << std::endl
              << "\t--steps 20    K - количество шагов" << std::endl
              << "\t--tau 0.001    tau - шаг времени " << std::endl
              << "\t--json_outputfile path/to/file    Путь к файлу для сохранения результатов вычислений" << std::endl
              << "\t--dims_pi    Меняет Lx, Ly, Lz с 1 (default) на пи (pi)" << std::endl;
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
        if (key == "--dims_pi") {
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
        } else if (key == "--json-outputfile") {
            configuration.json_outputfile = value;
        } else if (key == "--log-level") {
            configuration.log_level = parse_log_level(key, value);
        } else {
            print_parser_help();
            throw std::invalid_argument("Unknown argument: " + key + "See help.");
        }
    }
    if (!configuration.json_outputfile.size()) {
        throw std::invalid_argument("json-outputfile argument must be present and valid");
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
    double *values;
    double lx, ly, lz;
    double h, _inv_h2;
    size_t _n;

public:
    Grid(double lx, double ly, double lz, size_t n)
            : lx(lx), ly(ly), lz(lz), _n(n) {
        log_msg(LogLevel::DEBUG, "Init Grid");
        values = (double *) malloc_with_check((n + 1) * (n + 1) * (n + 1) * sizeof(*values));
        if (!values) throw std::runtime_error("Not enough memory for allocation `values` in Grid");
        h = lx / n;
        _inv_h2 = 1 / (h * h);
    }

    size_t index(size_t i, size_t j, size_t k) const {
        return i * (_n + 1) * (_n + 1) + j * (_n + 1) + k;  // TODO: check if these numbers are valid.
    }

    double get_value(size_t i, size_t j, size_t k) const {
        if (i == 0 || i == _n) {
            return 0.0;
        }
        if (j == -1) {
            return get_value(i, _n - 1, k);
        }
        if (k == -1) {
            return get_value(i, j, _n - 1);
        }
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

    double* swap_values(double *values) {
        double *prev_values = this->values;
        this->values = values;
        return prev_values;
    }

    ~Grid() {
        log_msg(LogLevel::DEBUG, "Destr Grid");
        free(values);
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
        /*
         * This method supposes that next[i, 0, k] or next[i, j, 0] is calculated
         * in order to calculate next[i, n, k] or next[i, j, n] coreespondingly.
         */
        double next_u;
        if (i == 0 || i == next.n()) {
            next_u = 0;
        } else if (j == next.n()) {
            next_u = next.get_value(i, 0, k);
        } else if (k == next.n()) {
            next_u = next.get_value(i, j, 0);
        } else {
            next_u = tau * tau * calc_laplas_operator(i, j, k) + 2 * cur.get_value(i, j, k) - prev.get_value(i, j, k);
        }
        next.set_value(next_u, i, j, k);
        return next_u;
    }
public:
    UNumerical(double tau, double lx, double ly, double lz, size_t n)
            : prev(lx, ly, lz, n), cur(lx, ly, lz, n), next(lx, ly, lz, n),
              tau(tau) {}

    void calc_next_step() {
        #pragma omp parallel for
        for (size_t i = 0; i <= next.n(); i++)
        for (size_t j = 0; j <= next.n(); j++)
        for (size_t k = 0; k <= next.n(); k++) {
            calc_next_u(i, j, k);
        }
    }

    void calc_zero_step() {
        // phi components
        double *xm = (double *) malloc_with_check((cur.n() + 1) * sizeof(*xm)),
               *ym = (double *) malloc_with_check((cur.n() + 1) * sizeof(*ym)),
               *zm = (double *) malloc_with_check((cur.n() + 1) * sizeof(*zm));
        for (size_t i = 0; i <= cur.n(); i++) {
            xm[i] = std::sin(3 * PI / cur.n() * i);
            ym[i] = zm[i] = std::sin(2 * PI / cur.n() * i);
        }
        log_msg(LogLevel::DEBUG, "Initing zero step");
        #pragma omp parallel for
        for (size_t i = 0; i <= next.n(); i++)
        for (size_t j = 0; j <= next.n(); j++)
        for (size_t k = 0; k <= next.n(); k++) {
            cur.set_value(xm[i] * ym[j] * zm[k], i, j, k);
        }
        free(xm);
        free(ym);
        free(zm);
    }

    void calc_first_step() {
        #pragma omp parallel for
        for (size_t i = 0; i <= next.n(); i++)
        for (size_t j = 0; j <= next.n(); j++)
        for (size_t k = 0; k <= next.n(); k++) {
            double next_u;
            if (i == 0 || i == next.n()) {
                next_u = 0;
            } else if (j == next.n()) {
                next_u = next.get_value(i, 0, k);
            } else if (k == next.n()) {
                next_u = next.get_value(i, j, 0);
            } else {
                next_u = 0.5 * tau * tau * calc_laplas_operator(i, j, k) + cur.get_value(i, j, k);
            }
            next.set_value(next_u, i, j, k);
        }
    }

    void swap_grids() {
        double *next_values = next.swap_values(nullptr);
        double *cur_values = cur.swap_values(next_values);
        double *prev_memory = prev.swap_values(cur_values);
        next.swap_values(prev_memory);
    }

    double get_value(size_t i, size_t j, size_t k) const {
        return cur.get_value(i, j, k);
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

    static StepMetrics from_funcs(const UAnalytical &u_analytical, const UNumerical &u_numerical, const size_t step, const size_t n, const double time) {
        double max_error = 0.0, abs_error_sum = 0.0, squared_error_sum = 0.0;
        #pragma omp parallel for \
            reduction(max: max_error) reduction(+: abs_error_sum, squared_error_sum)
        for (size_t i = 0; i <= n; i++)
        for (size_t j = 0; j <= n; j++)
        for (size_t k = 0; k <= n; k++) {
            const double diff = u_analytical.get_value(i, j, k, step) - u_numerical.get_value(i, j, k);
            const double abs_diff = std::abs(diff);

            max_error = std::max(max_error, abs_diff);
            abs_error_sum += abs_diff;
            squared_error_sum += diff * diff;
        }
        const size_t count = (n + 1) * (n + 1) * (n + 1);
        return {step, time, max_error,
                abs_error_sum / count, std::sqrt(squared_error_sum / count)};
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

void make_step(const size_t step, size_t n, UAnalytical &u_analytical, UNumerical &u_numerical, std::vector<StepMetrics> &metrics) {
    auto start = std::chrono::steady_clock::now();
    if (step == 0) {
        u_numerical.calc_zero_step();
    } else if (step == 1) {
        u_numerical.calc_first_step();
    } else {
        u_numerical.calc_next_step();
    }
    auto end = std::chrono::steady_clock::now();
    const double time_diff = std::chrono::duration<double>(end - start).count();

    if (step > 0) u_numerical.swap_grids();

    metrics.emplace_back(StepMetrics::from_funcs(u_analytical, u_numerical, step, n, time_diff));

    std::ostringstream msg;
    msg << "Step: " << step << std::endl
        << "Time elapsed: " << time_diff << std::endl
        << "Metrics:" << std::endl
        << "\tMAX_ERROR: " << metrics.back().max_error << std::endl
        << "\tMAE: " << metrics.back().mae << std::endl
        << "\tRMSE: " << metrics.back().rmse << std::endl;
    log_msg(LogLevel::INFO, msg.str());
}

std::vector<StepMetrics> solve_equation(const Configuration &config) {
    double l = config.dims_pi ? PI : 1.0;
    if (!check_schema_sustainability(config.tau, l / config.n, l / config.n, l / config.n)) {
        throw std::invalid_argument("tau and grid's steps must be consistent: tau^2*(1/h_x^2+1/h_y^2+1/h_z^2)<=1");
    }
    std::vector<StepMetrics> metrics;
    UAnalytical u_analytical(config.tau, l, l, l, config.n, config.steps);
    UNumerical u_numerical(config.tau, l, l, l, config.n);

    make_step(0, config.n, u_analytical, u_numerical, metrics);
    make_step(1, config.n, u_analytical, u_numerical, metrics);
    for (size_t step = 2; step <= config.steps; step++) {
        make_step(step, config.n, u_analytical, u_numerical, metrics);
    }
    return metrics;
}

int main(int argc, char **argv) {
    if (std::string(argv[argc - 1]) == "--help") {
        print_parser_help();
        return 0;
    }
    Configuration configuration = parse_arguments(argc, argv);
    LOG_LEVEL = configuration.log_level;
    log_msg(LogLevel::DEBUG, "Solving equation");
    std::vector<StepMetrics> metrics = solve_equation(configuration);
    log_msg(LogLevel::DEBUG, "Saving Metrics");
    save_metrics_to_json(configuration.json_outputfile, metrics);
    return 0;
}
