#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mpi.h>
#include <sstream>
#include <vector>
#include "profile.hpp"

#ifdef USE_OPENMP
#include <omp.h>
#endif

constexpr int time_steps = 20;
constexpr double pi = 3.14159265358979323846;

using Plane = std::vector<std::vector<double>>;
using Grid = std::vector<Plane>;

#ifdef USE_OPENMP
static std::vector<double> thread_times;
#endif

static Grid make_grid(std::size_t nx, std::size_t ny, std::size_t nz) {
    return Grid(nx, Plane(ny, std::vector<double>(nz, 0.0)));
}

void start_exchange(const int local[3], const Grid &u_cur,
                    const int left[3], const int right[3], const int count[3],
                    std::vector<double> sendbuf[3][2], std::vector<double> recvbuf[3][2],
                    MPI_Comm cart, MPI_Request requests[12], Profile &profile) {
    double phase_begin = Profile::now();
    const int local_nx = local[0], local_ny = local[1], local_nz = local[2];

    int q = 0;
    for (int j = 1; j <= local_ny; ++j) {
        for (int k = 1; k <= local_nz; ++k) {
            sendbuf[0][0][q] = u_cur[1][j][k];
            sendbuf[0][1][q] = u_cur[local_nx][j][k];
            ++q;
        }
    }

    q = 0;
    for (int i = 1; i <= local_nx; ++i) {
        for (int k = 1; k <= local_nz; ++k) {
            sendbuf[1][0][q] = u_cur[i][1][k];
            sendbuf[1][1][q] = u_cur[i][local_ny][k];
            ++q;
        }
    }

    q = 0;
    for (int i = 1; i <= local_nx; ++i) {
        for (int j = 1; j <= local_ny; ++j) {
            sendbuf[2][0][q] = u_cur[i][j][1];
            sendbuf[2][1][q] = u_cur[i][j][local_nz];
            ++q;
        }
    }

    profile.add(Pack, phase_begin);
    phase_begin = Profile::now();
    int r = 0;
    for (int d = 0; d < 3; ++d) {
        MPI_Irecv(recvbuf[d][0].data(), count[d], MPI_DOUBLE, left[d], 2 * d + 1,
                  cart, &requests[r++]);
        MPI_Irecv(recvbuf[d][1].data(), count[d], MPI_DOUBLE, right[d], 2 * d,
                  cart, &requests[r++]);
        MPI_Isend(sendbuf[d][0].data(), count[d], MPI_DOUBLE, left[d], 2 * d,
                  cart, &requests[r++]);
        MPI_Isend(sendbuf[d][1].data(), count[d], MPI_DOUBLE, right[d], 2 * d + 1,
                  cart, &requests[r++]);
    }
    profile.add(Post, phase_begin);
}

void finish_exchange(const int local[3], Grid &u_cur,
                     const int left[3], const int right[3],
                     const std::vector<double> recvbuf[3][2], MPI_Request requests[12],
                     Profile &profile) {
    double phase_begin = Profile::now();
    MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);
    profile.add(Wait, phase_begin);
    phase_begin = Profile::now();

    const int local_nx = local[0], local_ny = local[1], local_nz = local[2];

    int q = 0;
    for (int j = 1; j <= local_ny; ++j) {
        for (int k = 1; k <= local_nz; ++k) {
            if (left[0] != MPI_PROC_NULL) u_cur[0][j][k] = recvbuf[0][0][q];
            if (right[0] != MPI_PROC_NULL) u_cur[local_nx + 1][j][k] = recvbuf[0][1][q];
            ++q;
        }
    }

    q = 0;
    for (int i = 1; i <= local_nx; ++i) {
        for (int k = 1; k <= local_nz; ++k) {
            if (left[1] != MPI_PROC_NULL) u_cur[i][0][k] = recvbuf[1][0][q];
            if (right[1] != MPI_PROC_NULL) u_cur[i][local_ny + 1][k] = recvbuf[1][1][q];
            ++q;
        }
    }

    q = 0;
    for (int i = 1; i <= local_nx; ++i) {
        for (int j = 1; j <= local_ny; ++j) {
            if (left[2] != MPI_PROC_NULL) u_cur[i][j][0] = recvbuf[2][0][q];
            if (right[2] != MPI_PROC_NULL) u_cur[i][j][local_nz + 1] = recvbuf[2][1][q];
            ++q;
        }
    }
    profile.add(Unpack, phase_begin);
}

void calculate(const int local[3], const int start[3], int n,
               const Grid &u_prev, const Grid &u_cur, Grid &u_next,
               double cx, double cy, double cz, int step, bool inner_part) {
    const int local_nx = local[0], local_ny = local[1], local_nz = local[2];

#ifdef USE_OPENMP
#pragma omp parallel
#endif
    {
#ifdef USE_OPENMP
        const double begin = omp_get_wtime();
#pragma omp for collapse(2) schedule(static) nowait
#endif
        for (int i = 1; i <= local_nx; ++i) {
            for (int j = 1; j <= local_ny; ++j) {
                for (int k = 1; k <= local_nz; ++k) {
                    const bool inside = i > 1 && i < local_nx && j > 1 && j < local_ny
                                     && k > 1 && k < local_nz;
                    if (inside != inner_part) continue;

                    const int global_i = start[0] + i - 1;
                    const int global_k = start[2] + k - 1;
                    if (global_i == 0 || global_i == n - 1 || global_k == 0 || global_k == n - 1) {
                        u_next[i][j][k] = 0.0;
                        continue;
                    }

                    const double center = u_cur[i][j][k];
                    const double dxx = u_cur[i - 1][j][k] - 2.0 * center + u_cur[i + 1][j][k];
                    const double dyy = u_cur[i][j - 1][k] - 2.0 * center + u_cur[i][j + 1][k];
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
#ifdef USE_OPENMP
        double &total = thread_times[omp_get_thread_num()];
        total = std::max(0.0, total) + (omp_get_wtime() - begin);
#endif
    }
}

double update_error(double max_error, const int local[3], const Grid &u_cur,
                    const Grid &phi, double omega, double time) {
    const double amplitude = std::cos(omega * time);

#ifdef USE_OPENMP
#pragma omp parallel reduction(max : max_error)
#endif
    {
#ifdef USE_OPENMP
        const double begin = omp_get_wtime();
#pragma omp for collapse(2) schedule(static) nowait
#endif
        for (int i = 1; i <= local[0]; ++i) {
            for (int j = 1; j <= local[1]; ++j) {
                for (int k = 1; k <= local[2]; ++k) {
                    const double exact = phi[i][j][k] * amplitude;
                    max_error = std::max(max_error, std::abs(u_cur[i][j][k] - exact));
                }
            }
        }
#ifdef USE_OPENMP
        double &total = thread_times[omp_get_thread_num()];
        total = std::max(0.0, total) + (omp_get_wtime() - begin);
#endif
    }
    return max_error;
}

int main(int argc, char *argv[]) {
    Profile profile;
    const double program_begin = Profile::now();
#ifdef USE_OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::fprintf(stderr, "MPI_THREAD_FUNNELED is not supported.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
#else
    MPI_Init(&argc, &argv);
#endif

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 5) {
        fprintf(stderr, "Usage: %s N lx ly lz [time]\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);

    double lx = atof(argv[2]);
    double ly = atof(argv[3]);
    double lz = atof(argv[4]);

    const double inv_hx = (n - 1) / lx;
    const double inv_hy = n / ly;
    const double inv_hz = (n - 1) / lz;

    const double tau = 0.5 / std::hypot(std::hypot(inv_hx, inv_hy), inv_hz);;
    const double omega = pi * std::hypot(std::hypot(1.0 / lx, 2.0 / ly), 3.0 / lz);

    if (tau == 0 || !std::isfinite(time_steps * tau) || !std::isfinite(omega)) {
        if (rank == 0) std::fprintf(stderr, "Invalid time step\n");
        MPI_Finalize();
        return 1;
    }

    const double rx = tau * inv_hx;
    const double ry = tau * inv_hy;
    const double rz = tau * inv_hz;
    const double cx = rx * rx, cy = ry * ry, cz = rz * rz;

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);

    const int periods[3] = {0, 1, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int coords[3];
    MPI_Cart_coords(cart, rank, 3, coords);

    int local[3], start[3], left[3], right[3];
    for (int d = 0; d < 3; ++d) {
        const int base = n / dims[d];
        const int rest = n % dims[d];
        local[d] = base + (coords[d] < rest ? 1 : 0);
        start[d] = coords[d] * base + std::min(coords[d], rest);
        MPI_Cart_shift(cart, d, 1, &left[d], &right[d]);
    }

    const std::size_t nx = static_cast<std::size_t>(local[0]) + 2;
    const std::size_t ny = static_cast<std::size_t>(local[1]) + 2;
    const std::size_t nz = static_cast<std::size_t>(local[2]) + 2;

    const std::size_t face_size[3] = {static_cast<std::size_t>(local[1]) * local[2],
                                      static_cast<std::size_t>(local[0]) * local[2],
                                      static_cast<std::size_t>(local[0]) * local[1]};

    int count[3];
    std::vector<double> sendbuf[3][2], recvbuf[3][2];
    for (int d = 0; d < 3; ++d) {
        count[d] = static_cast<int>(face_size[d]);
        for (int side = 0; side < 2; ++side) {
            sendbuf[d][side].resize(count[d]);
            recvbuf[d][side].resize(count[d]);
        }
    }

    Grid u_prev = make_grid(nx, ny, nz);
    Grid u_cur = make_grid(nx, ny, nz);
    Grid u_next = make_grid(nx, ny, nz);
    Grid phi = make_grid(nx, ny, nz);

    const double init_grid_begin = Profile::now();
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 1; i <= local[0]; ++i) {
        for (int j = 1; j <= local[1]; ++j) {
            for (int k = 1; k <= local[2]; ++k) {
                const int global_i = start[0] + i - 1;
                const int global_j = start[1] + j - 1;
                const int global_k = start[2] + k - 1;
                if (global_i == 0 || global_i == n - 1 || global_k == 0 || global_k == n - 1) {
                    continue;
                }

                phi[i][j][k] = std::sin(pi * global_i / (n - 1)) * std::sin(2.0 * pi * global_j / n)
                             * std::sin(3.0 * pi * global_k / (n - 1));
                u_cur[i][j][k] = phi[i][j][k];
            }
        }
    }

    profile.add(InitGrid, init_grid_begin);
    double max_error = 0.0;
#ifdef USE_OPENMP
    thread_times.resize(omp_get_max_threads(), -1.0);
#endif
    MPI_Barrier(cart);
    profile.add(Init, program_begin);
    const double begin = MPI_Wtime();

    for (int step = 1; step <= time_steps; ++step) {
        MPI_Request requests[12];
        start_exchange(local, u_cur, left, right, count, sendbuf, recvbuf, cart, requests, profile);
        double phase_begin = Profile::now();
        calculate(local, start, n, u_prev, u_cur, u_next, cx, cy, cz, step, true);
        profile.add(Interior, phase_begin);
        finish_exchange(local, u_cur, left, right, recvbuf, requests, profile);
        phase_begin = Profile::now();
        calculate(local, start, n, u_prev, u_cur, u_next, cx, cy, cz, step, false);
        profile.add(Boundary, phase_begin);

        u_prev.swap(u_cur);
        u_cur.swap(u_next);

        phase_begin = Profile::now();
        max_error = update_error(max_error, local, u_cur, phi, omega, step * tau);
        profile.add(Error, phase_begin);
    }

    struct Timing {
        double seconds;
        int id;
    };
    const Timing elapsed{MPI_Wtime() - begin, rank};
    profile.seconds[Solve] = elapsed.seconds;
    const double finish_begin = Profile::now();
    Timing slowest;
    double global_error;
    MPI_Reduce(&max_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Allreduce(&elapsed, &slowest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, cart);

#ifdef USE_OPENMP
    Timing fastest{std::numeric_limits<double>::infinity(), -1};
    if (rank == slowest.id) {
        for (int t = 0; t < static_cast<int>(thread_times.size()); ++t) {
            if (thread_times[t] >= 0.0 && thread_times[t] < fastest.seconds) {
                fastest = {thread_times[t], t};
            }
        }
    }
    MPI_Bcast(&fastest, 1, MPI_DOUBLE_INT, slowest.id, cart);
#endif
    profile.add(Reduce, finish_begin);

    if (rank == 0) {
        std::printf("n=%d processes=%d dims=%d,%d,%d\n", n, size, dims[0], dims[1], dims[2]);
        std::printf("final_time=%.12f\n", time_steps * tau);
        std::printf("max_error=%.12e\n", global_error);
        std::printf("elapsed_time=%.6f\n", slowest.seconds);
        std::printf("max_time_rank=%d\n", slowest.id);
#ifdef USE_OPENMP
        std::printf("min_time_thread=%d\n", fastest.id);
        std::printf("min_thread_time=%.6f\n", fastest.seconds);
#endif
    }

    MPI_Comm_free(&cart);
#ifdef PROFILE_RUN
    Grid().swap(u_prev);
    Grid().swap(u_cur);
    Grid().swap(u_next);
    Grid().swap(phi);
    for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
            std::vector<double>().swap(sendbuf[d][side]);
            std::vector<double>().swap(recvbuf[d][side]);
        }
    }
#endif
    MPI_Finalize();
    profile.add(Finish, finish_begin);
    profile.add(Total, program_begin);
    if (rank == slowest.id) profile.print();
}
