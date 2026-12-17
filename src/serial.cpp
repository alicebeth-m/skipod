#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "profile.hpp"

constexpr int time_steps = 20;
constexpr double pi = 3.14159265358979323846;

using Plane = std::vector<std::vector<double>>;
using Grid = std::vector<Plane>;

static Grid make_grid(int n) {
    return Grid(n, Plane(n, std::vector<double>(n, 0.0)));
}

int main(int argc, char *argv[]) {
    Profile profile;
    const double program_begin = Profile::now();
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s N lx ly lz\n", argv[0]);
        return 1;
    }

    const int n = std::atoi(argv[1]);
    const double lx = std::atof(argv[2]);
    const double ly = std::atof(argv[3]);
    const double lz = std::atof(argv[4]);

    const double inv_hx = (n - 1) / lx;
    const double inv_hy = n / ly;
    const double inv_hz = (n - 1) / lz;
    const double tau = 0.5 / std::hypot(std::hypot(inv_hx, inv_hy), inv_hz);
    const double omega = pi * std::hypot(std::hypot(1.0 / lx, 2.0 / ly), 3.0 / lz);

    if (tau == 0 || !std::isfinite(time_steps * tau) || !std::isfinite(omega)) {
        std::fprintf(stderr, "Invalid time step for this grid\n");
        return 1;
    }

    const double rx = tau * inv_hx;
    const double ry = tau * inv_hy;
    const double rz = tau * inv_hz;
    const double cx = rx * rx, cy = ry * ry, cz = rz * rz;

    Grid u_prev = make_grid(n);
    Grid u_cur = make_grid(n);
    Grid u_next = make_grid(n);
    Grid phi = make_grid(n);

    const double init_grid_begin = Profile::now();
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 1; i < n - 1; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 1; k < n - 1; ++k) {
                phi[i][j][k] = std::sin(pi * i / (n - 1)) * std::sin(2.0 * pi * j / n)
                             * std::sin(3.0 * pi * k / (n - 1));
                u_cur[i][j][k] = phi[i][j][k];
            }
        }
    }

    profile.add(InitGrid, init_grid_begin);
    profile.add(Init, program_begin);
    double max_error = 0.0;
    const auto begin = std::chrono::steady_clock::now();

    for (int step = 1; step <= time_steps; ++step) {
        double phase_begin = Profile::now();
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int i = 1; i < n - 1; ++i) {
            for (int j = 0; j < n; ++j) {
                const int j_left = j == 0 ? n - 1 : j - 1;
                const int j_right = j == n - 1 ? 0 : j + 1;
                for (int k = 1; k < n - 1; ++k) {
                    const double center = u_cur[i][j][k];
                    const double dxx = u_cur[i - 1][j][k] - 2.0 * center + u_cur[i + 1][j][k];
                    const double dyy = u_cur[i][j_left][k] - 2.0 * center + u_cur[i][j_right][k];
                    const double dzz = u_cur[i][j][k - 1] - 2.0 * center + u_cur[i][j][k + 1];
                    const double tau2_lap = cx * dxx + cy * dyy + cz * dzz;

                    if (step == 1) {
                        u_next[i][j][k] = center + 0.5 * tau2_lap;
                    } else {
                        u_next[i][j][k] = 2.0 * center - u_prev[i][j][k] + tau2_lap;
                    }
                }
            }
        }

        profile.add(Interior, phase_begin);
        u_prev.swap(u_cur);
        u_cur.swap(u_next);

        phase_begin = Profile::now();
        const double amplitude = std::cos(omega * (step * tau));
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static) reduction(max : max_error)
#endif
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    const double exact = phi[i][j][k] * amplitude;
                    max_error = std::max(max_error, std::abs(u_cur[i][j][k] - exact));
                }
            }
        }
        profile.add(Error, phase_begin);
    }

    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
    profile.seconds[Solve] = elapsed.count();
    const double finish_begin = Profile::now();
    std::printf("n=%d\n", n);
    std::printf("final_time=%.12f\n", time_steps * tau);
    std::printf("max_error=%.12e\n", max_error);
    std::printf("elapsed_time=%.6f\n", elapsed.count());
#ifdef PROFILE_RUN
    Grid().swap(u_prev);
    Grid().swap(u_cur);
    Grid().swap(u_next);
    Grid().swap(phi);
#endif
    profile.add(Finish, finish_begin);
    profile.add(Total, program_begin);
    profile.print();
}
