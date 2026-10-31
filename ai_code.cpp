#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Последовательное решение варианта 4: Дирихле по x, периодичность по y,z.
struct Parameters {
    int n = 32, steps = 20;
    std::array<double, 3> lengths{1, 1, 1};
    double dt = 0.001;
    bool full_json = false, summary_json = false;
};

int integer(const std::string& s) {
    const std::size_t first_digit = !s.empty() && s[0] == '-' ? 1 : 0;
    if (s.size() == first_digit || s.find_first_not_of("0123456789", first_digit) != std::string::npos)
        throw std::runtime_error("Invalid integer: " + s);
    const long long value = std::stoll(s);
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        throw std::runtime_error("Invalid integer: " + s);
    return static_cast<int>(value);
}

double positive(const std::string& s) {
    std::size_t end = 0;
    double value = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(value) || value <= 0)
        throw std::runtime_error("Expected a positive finite number: " + s);
    return value;
}

Parameters parse(int argc, char** argv) {
    Parameters p;
    for (int a = 1; a < argc; ++a) {
        std::string key = argv[a];
        if (key == "--test-json") { p.full_json = true; continue; }
        if (key == "--summary-json") { p.summary_json = true; continue; }
        if (key != "--n" && key != "--steps" && key != "--variant" &&
            key != "--lx" && key != "--ly" && key != "--lz" && key != "--dt")
            throw std::runtime_error("Unknown argument: " + key);
        if (++a == argc) throw std::runtime_error("Missing value for " + key);
        const std::string value = argv[a];
        if (key == "--n") p.n = integer(value);
        else if (key == "--steps") p.steps = integer(value);
        else if (key == "--variant") {
            if (integer(value) != 4) throw std::runtime_error("Only variant 4 is supported");
        } else if (key == "--dt") p.dt = positive(value);
        else p.lengths[key == "--lx" ? 0 : key == "--ly" ? 1 : 2] = positive(value);
    }
    if (p.n < 2 || p.steps < 0) throw std::runtime_error("Require n >= 2 and steps >= 0");
    if (p.full_json && p.summary_json) throw std::runtime_error("Choose one JSON mode");
    if (!std::isfinite(p.steps * p.dt)) throw std::runtime_error("Final time overflow");
    return p;
}

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() / b)
        throw std::runtime_error("Grid size overflow");
    return a * b;
}

void solve(const Parameters& p) {
    const double pi = std::acos(-1.0);
    const std::size_t side = static_cast<std::size_t>(p.n) + 1;
    const std::size_t count = checked_product(checked_product(side, side), side);
    checked_product(count, 3 * sizeof(double));
    if (count > std::vector<double>().max_size()) throw std::runtime_error("Grid too large");
    std::array<double, 3> weights;
    double cfl = 0;
    for (int a = 0; a < 3; ++a) {
        double r = p.dt * p.n / p.lengths[a];
        weights[a] = r * r;
        if (!std::isfinite(weights[a]) || weights[a] == 0)
            throw std::runtime_error("Grid coefficients overflow or underflow");
        cfl += weights[a];
    }
    if (cfl > 1) throw std::runtime_error("CFL condition violated: dt^2 * sum(1/h^2) > 1");
    const double omega = std::hypot(std::hypot(3 * pi / p.lengths[0],
                                             2 * pi / p.lengths[1]), 2 * pi / p.lengths[2]);
    if (!std::isfinite(omega) || !std::isfinite(omega * (p.steps * p.dt)))
        throw std::runtime_error("Analytical frequency or phase overflow");
    auto index = [side](int i, int j, int k) {
        return (static_cast<std::size_t>(i) * side + j) * side + k;
    };
    const auto start = std::chrono::steady_clock::now();
    std::vector<double> previous(count, 0), current(count, 0), next(count, 0);
    std::vector<double> sx(side), sy(side), sz(side);
    for (int i = 0; i <= p.n; ++i) {
        sx[i] = std::sin(3 * pi * i / p.n);
        sy[i] = sz[i] = std::sin(2 * pi * i / p.n);
    }
    // Узлы N периодических осей — копии узлов 0, а не новые неизвестные.
    auto copy_periodic = [&](std::vector<double>& field) {
        for (int i = 1; i < p.n; ++i) {
            for (int k = 0; k < p.n; ++k)
                field[index(i, p.n, k)] = field[index(i, 0, k)];
            for (int j = 0; j <= p.n; ++j)
                field[index(i, j, p.n)] = field[index(i, j, 0)];
        }
    };
    for (int i = 1; i < p.n; ++i)
        for (int j = 0; j < p.n; ++j)
            for (int k = 0; k < p.n; ++k)
                current[index(i, j, k)] = sx[i] * sy[j] * sz[k];
    copy_periodic(current);
    double elapsed = 0, max_error = 0;
    std::ostringstream layers;
    layers << std::setprecision(17);
    auto record = [&](int step) {
        const auto error_start = std::chrono::steady_clock::now();
        double error = 0;
        const double factor = std::cos(omega * (step * p.dt));
        for (int i = 0; i <= p.n; ++i)
            for (int j = 0; j <= p.n; ++j)
                for (int k = 0; k <= p.n; ++k)
                    error = std::max(error, std::abs(current[index(i,j,k)] -
                                                   sx[i] * sy[j] * sz[k] * factor));
        max_error = std::max(max_error, error);
        elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - error_start).count();
        if (p.full_json || p.summary_json) {
            if (step) layers << ',';
            layers << "{\"step\":" << step << ",\"time\":" << step*p.dt
                   << ",\"max_error\":" << error;
            if (p.full_json) {
                layers << ",\"values\":[";
                for (std::size_t q = 0; q < count; ++q) {
                    if (q) layers << ',';
                    layers << current[q];
                }
                layers << ']';
            }
            layers << '}';
        }
    };
    auto finish = std::chrono::steady_clock::now();
    elapsed += std::chrono::duration<double>(finish - start).count();
    // Сериализация исключена из времени расчёта; вычисление ошибки включено.
    for (int step = 0;;) {
        record(step);
        if (step == p.steps) break;
        ++step;
        auto begin = std::chrono::steady_clock::now();
        for (int i = 1; i < p.n; ++i)
            for (int j = 0; j < p.n; ++j)
                for (int k = 0; k < p.n; ++k) {
                    const auto q = index(i,j,k);
                    const double c = current[q];
                    const double lap = weights[0] * (current[index(i-1,j,k)] - 2*c + current[index(i+1,j,k)])
                        + weights[1] * (current[index(i,(j+p.n-1)%p.n,k)] - 2*c + current[index(i,(j+1)%p.n,k)])
                        + weights[2] * (current[index(i,j,(k+p.n-1)%p.n)] - 2*c + current[index(i,j,(k+1)%p.n)]);
                    next[q] = step == 1 ? c + lap/2 : 2*c - previous[q] + lap;
                }
        copy_periodic(next);
        previous.swap(current);
        current.swap(next);
        elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
    std::cout << std::setprecision(17);
    if (p.full_json || p.summary_json) {
        std::cout << "{\"schema_version\":1,\"variant\":4,\"n\":" << p.n
                  << ",\"steps\":" << p.steps << ",\"lengths\":[" << p.lengths[0]
                  << ',' << p.lengths[1] << ',' << p.lengths[2] << "],\"dt\":" << p.dt
                  << ",\"ranks\":1,\"threads\":1,\"process_grid\":[1,1,1],\"elapsed_seconds\":"
                  << elapsed << ",\"max_error\":" << max_error << ",\"layers\":[" << layers.str() << "]}\n";
    } else {
        std::cout << "Variant: 4\nN: " << p.n << "\nSteps: " << p.steps << "\ndt: " << p.dt
                  << "\nElapsed seconds: " << elapsed << "\nMax error over all layers: " << max_error << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Sequential variant 4 solver\n"
                         "Options: --variant 4 --n 32 --steps 20 --lx 1 --ly 1 --lz 1 --dt 0.001\n"
                         "Output: --test-json (all fields) or --summary-json (errors only)\n";
            return 0;
        }
        solve(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
