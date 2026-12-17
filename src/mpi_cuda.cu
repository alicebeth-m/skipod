#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mpi.h>
#include <utility>
#include <vector>
#include "profile.hpp"

constexpr int time_steps = 20;
constexpr int block_size = 128;
constexpr int warp_size = 32;
constexpr double pi = 3.14159265358979323846;

struct Domain {
    int local[3];
    int start[3];
    int n;
};

struct Plane {
    char *ptr;
    std::size_t pitch;

    __device__ double *operator[](int j) const {
        return reinterpret_cast<double *>(ptr + j * pitch);
    }
};

struct Grid {
    cudaPitchedPtr data;

    __device__ Plane operator[](int i) const {
        return {static_cast<char *>(data.ptr) + i * data.ysize * data.pitch, data.pitch};
    }
};

struct Faces {
    int count[3];
    int offset[3][2];
    bool has_neighbor[3][2];
};

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        std::fprintf(stderr, "rank %d: CUDA: %s\n", rank, cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct CudaProfile {
#ifdef PROFILE_RUN
    cudaEvent_t events[time_steps + 1][PhaseCount][2] = {};
    int interior_pending = 0;

    void mark(int step, Phase phase, int end) {
        cudaEvent_t &event = events[step][phase][end];
        check(cudaEventCreate(&event));
        check(cudaEventRecord(event));
    }

    void after_wait(int step) {
        const cudaError_t state = cudaEventQuery(events[step][Interior][1]);
        if (state == cudaErrorNotReady) ++interior_pending;
        else check(state);
    }

    void collect(Profile &profile) {
        for (auto &step : events) {
            for (int p = 0; p < PhaseCount; ++p) {
                if (!step[p][0]) continue;
                check(cudaEventSynchronize(step[p][1]));
                float ms;
                check(cudaEventElapsedTime(&ms, step[p][0], step[p][1]));
                profile.seconds[p] += static_cast<double>(ms) * 0.001;
                check(cudaEventDestroy(step[p][0]));
                check(cudaEventDestroy(step[p][1]));
            }
        }
    }
#else
    void mark(int, Phase, int) {}
    void after_wait(int) {}
    void collect(Profile &) {}
#endif
};

static Grid make_grid(std::size_t nx, std::size_t ny, std::size_t nz) {
    const cudaExtent extent = make_cudaExtent(nz * sizeof(double), ny, nx);
    Grid grid;
    check(cudaMalloc3D(&grid.data, extent));
    check(cudaMemset3D(grid.data, 0, extent));
    return grid;
}

__global__ void initialize(Grid u_cur, Grid phi, Domain domain) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > domain.local[0] || j > domain.local[1] || k > domain.local[2]) return;

    const int n = domain.n;
    const int global_i = domain.start[0] + i - 1;
    const int global_j = domain.start[1] + j - 1;
    const int global_k = domain.start[2] + k - 1;
    if (global_i == 0 || global_i == n - 1 || global_k == 0 || global_k == n - 1) return;

    phi[i][j][k] = sin(pi * global_i / (n - 1)) * sin(2.0 * pi * global_j / n)
                 * sin(3.0 * pi * global_k / (n - 1));
    u_cur[i][j][k] = phi[i][j][k];
}

__global__ void transfer_faces(Grid u_cur, double *buffer, Domain domain,
                               Faces faces, bool unpack) {
    const int d = blockIdx.y;
    const int side = blockIdx.z;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= faces.count[d] || !faces.has_neighbor[d][side]) return;

    const int local_nx = domain.local[0], local_ny = domain.local[1], local_nz = domain.local[2];
    int i, j, k;
    if (d == 0) {
        i = side == 0 ? 1 : local_nx;
        if (unpack) i += side == 0 ? -1 : 1;
        j = q / local_nz + 1;
        k = q % local_nz + 1;
    } else if (d == 1) {
        i = q / local_nz + 1;
        j = side == 0 ? 1 : local_ny;
        if (unpack) j += side == 0 ? -1 : 1;
        k = q % local_nz + 1;
    } else {
        i = q / local_ny + 1;
        j = q % local_ny + 1;
        k = side == 0 ? 1 : local_nz;
        if (unpack) k += side == 0 ? -1 : 1;
    }

    double &cell = u_cur[i][j][k];
    double &packed = buffer[faces.offset[d][side] + q];
    if (unpack) cell = packed;
    else packed = cell;
}

void start_exchange(const Domain &domain, Grid u_cur,
                    const int left[3], const int right[3], const Faces &faces,
                    double *sendbuf[3][2], double *recvbuf[3][2], MPI_Comm cart,
                    MPI_Request requests[12], dim3 face_blocks, double *d_sendbuf,
                    std::size_t face_bytes, int step, Profile &profile, CudaProfile &gpu) {
    gpu.mark(step, Pack, 0);
    transfer_faces<<<face_blocks, block_size>>>(u_cur, d_sendbuf, domain, faces, false);
    check(cudaGetLastError());
    gpu.mark(step, Pack, 1);
    gpu.mark(step, DeviceToHost, 0);
    check(cudaMemcpy(sendbuf[0][0], d_sendbuf, face_bytes, cudaMemcpyDeviceToHost));
    gpu.mark(step, DeviceToHost, 1);

    const double phase_begin = Profile::now();
    const int *count = faces.count;
    int r = 0;
    for (int d = 0; d < 3; ++d) {
        MPI_Irecv(recvbuf[d][0], count[d], MPI_DOUBLE, left[d], 2 * d + 1,
                  cart, &requests[r++]);
        MPI_Irecv(recvbuf[d][1], count[d], MPI_DOUBLE, right[d], 2 * d,
                  cart, &requests[r++]);
        MPI_Isend(sendbuf[d][0], count[d], MPI_DOUBLE, left[d], 2 * d,
                  cart, &requests[r++]);
        MPI_Isend(sendbuf[d][1], count[d], MPI_DOUBLE, right[d], 2 * d + 1,
                  cart, &requests[r++]);
    }
    profile.add(Post, phase_begin);
}

void finish_exchange(const Domain &domain, Grid u_cur, const Faces &faces,
                     double *recvbuf[3][2], MPI_Request requests[12],
                     dim3 face_blocks, double *d_recvbuf, std::size_t face_bytes,
                     int step, Profile &profile, CudaProfile &gpu) {
    const double phase_begin = Profile::now();
    MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);
    profile.add(Wait, phase_begin);
    gpu.after_wait(step);
    gpu.mark(step, HostToDevice, 0);
    check(cudaMemcpy(d_recvbuf, recvbuf[0][0], face_bytes, cudaMemcpyHostToDevice));
    gpu.mark(step, HostToDevice, 1);
    gpu.mark(step, Unpack, 0);
    transfer_faces<<<face_blocks, block_size>>>(u_cur, d_recvbuf, domain, faces, true);
    check(cudaGetLastError());
    gpu.mark(step, Unpack, 1);
}

__global__ void calculate(Domain domain, Grid u_prev, Grid u_cur, Grid u_next,
                          double cx, double cy, double cz, int step, bool inner_part) {
    const int local_nx = domain.local[0], local_ny = domain.local[1], local_nz = domain.local[2];
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > local_nx || j > local_ny || k > local_nz) return;

    const bool inside = i > 1 && i < local_nx && j > 1 && j < local_ny
                     && k > 1 && k < local_nz;
    if (inside != inner_part) return;

    const int n = domain.n;
    const int global_i = domain.start[0] + i - 1;
    const int global_k = domain.start[2] + k - 1;
    if (global_i == 0 || global_i == n - 1 || global_k == 0 || global_k == n - 1) {
        u_next[i][j][k] = 0.0;
        return;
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

__global__ void update_error(Domain domain, Grid u_cur, Grid phi,
                             double amplitude, double *warp_errors) {
    const int t = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    double error = 0.0;
    if (i <= domain.local[0] && j <= domain.local[1] && k <= domain.local[2]) {
        const double exact = phi[i][j][k] * amplitude;
        error = fabs(u_cur[i][j][k] - exact);
    }
    for (int stride = warp_size / 2; stride > 0; stride /= 2) {
        error = fmax(error, __shfl_down_sync(0xffffffffu, error, stride));
    }
    if (t % warp_size == 0) {
        const int block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
        const int warp = block * (block_size / warp_size) + t / warp_size;
        warp_errors[warp] = fmax(warp_errors[warp], error);
    }
}

int main(int argc, char *argv[]) {
    Profile profile;
    CudaProfile gpu;
    const double program_begin = Profile::now();
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 5) {
        if (rank == 0) std::fprintf(stderr, "Usage: %s N lx ly lz\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const int n = std::atoi(argv[1]);
    const double lx = std::atof(argv[2]);
    const double ly = std::atof(argv[3]);
    const double lz = std::atof(argv[4]);
    if (n <= 0 || !(lx > 0.0 && ly > 0.0 && lz > 0.0)) {
        if (rank == 0) std::fprintf(stderr, "N and lengths must be positive\n");
        MPI_Finalize();
        return 1;
    }

    const double inv_hx = (n - 1) / lx;
    const double inv_hy = n / ly;
    const double inv_hz = (n - 1) / lz;
    const double tau = 0.5 / std::hypot(std::hypot(inv_hx, inv_hy), inv_hz);
    const double omega = pi * std::hypot(std::hypot(1.0 / lx, 2.0 / ly), 3.0 / lz);
    const double rx = tau * inv_hx, ry = tau * inv_hy, rz = tau * inv_hz;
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
    const Domain domain{{local[0], local[1], local[2]}, {start[0], start[1], start[2]}, n};

    MPI_Comm node;
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int local_rank, devices;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        std::fprintf(stderr, "rank %d: no CUDA devices visible\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    check(cudaSetDevice(local_rank % devices));

#ifdef PROFILE_RUN
    std::size_t free_before, device_total;
    check(cudaMemGetInfo(&free_before, &device_total));
#endif
    const std::size_t nx = static_cast<std::size_t>(local[0]) + 2;
    const std::size_t ny = static_cast<std::size_t>(local[1]) + 2;
    const std::size_t nz = static_cast<std::size_t>(local[2]) + 2;

    Faces faces{{local[1] * local[2], local[0] * local[2], local[0] * local[1]}, {}, {}};
    int face_cells = 0;
    for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
            faces.offset[d][side] = face_cells;
            face_cells += faces.count[d];
        }
        faces.has_neighbor[d][0] = left[d] != MPI_PROC_NULL;
        faces.has_neighbor[d][1] = right[d] != MPI_PROC_NULL;
    }

    const dim3 threads(warp_size, 2, block_size / (2 * warp_size));
    const dim3 blocks((local[2] + threads.x - 1) / threads.x,
                      (local[1] + threads.y - 1) / threads.y,
                      (local[0] + threads.z - 1) / threads.z);
    const int max_face = *std::max_element(faces.count, faces.count + 3);
    const dim3 face_blocks((max_face + block_size - 1) / block_size, 3, 2);
    const int num_blocks = blocks.x * blocks.y * blocks.z;
    const std::size_t face_bytes = face_cells * sizeof(double);
    const int num_warps = num_blocks * (block_size / warp_size);
    const std::size_t error_bytes = num_warps * sizeof(double);

    Grid u_prev = make_grid(nx, ny, nz);
    Grid u_cur = make_grid(nx, ny, nz);
    Grid u_next = make_grid(nx, ny, nz);
    Grid phi = make_grid(nx, ny, nz);

    std::vector<double> send_data(face_cells), recv_data(face_cells);
    double *sendbuf[3][2], *recvbuf[3][2];
    for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
            sendbuf[d][side] = send_data.data() + faces.offset[d][side];
            recvbuf[d][side] = recv_data.data() + faces.offset[d][side];
        }
    }

    std::vector<double> warp_errors(num_warps);
    double *d_sendbuf, *d_recvbuf, *d_warp_errors;
    check(cudaMalloc(&d_sendbuf, face_bytes));
    check(cudaMalloc(&d_recvbuf, face_bytes));
    check(cudaMalloc(&d_warp_errors, error_bytes));
    check(cudaMemset(d_sendbuf, 0, face_bytes));
    check(cudaMemset(d_warp_errors, 0, error_bytes));
    gpu.mark(0, InitGrid, 0);
    initialize<<<blocks, threads>>>(u_cur, phi, domain);
    check(cudaGetLastError());
    gpu.mark(0, InitGrid, 1);
    check(cudaDeviceSynchronize());

#ifdef PROFILE_RUN
    std::size_t free_after;
    check(cudaMemGetInfo(&free_after, &device_total));
#endif
    MPI_Barrier(cart);
    profile.add(Init, program_begin);
    const double begin = MPI_Wtime();

    for (int step = 1; step <= time_steps; ++step) {
        MPI_Request requests[12];
        start_exchange(domain, u_cur, left, right, faces, sendbuf, recvbuf, cart,
                       requests, face_blocks, d_sendbuf, face_bytes, step, profile, gpu);
        gpu.mark(step, Interior, 0);
        calculate<<<blocks, threads>>>(domain, u_prev, u_cur, u_next, cx, cy, cz, step, true);
        check(cudaGetLastError());
        gpu.mark(step, Interior, 1);
        finish_exchange(domain, u_cur, faces, recvbuf, requests, face_blocks, d_recvbuf, face_bytes,
                        step, profile, gpu);
        gpu.mark(step, Boundary, 0);
        calculate<<<blocks, threads>>>(domain, u_prev, u_cur, u_next, cx, cy, cz, step, false);
        check(cudaGetLastError());
        gpu.mark(step, Boundary, 1);

        std::swap(u_prev, u_cur);
        std::swap(u_cur, u_next);

        const double amplitude = std::cos(omega * (step * tau));
        gpu.mark(step, Error, 0);
        update_error<<<blocks, threads>>>(domain, u_cur, phi, amplitude, d_warp_errors);
        check(cudaGetLastError());
        gpu.mark(step, Error, 1);
    }
    gpu.mark(0, ReadError, 0);
    check(cudaMemcpy(warp_errors.data(), d_warp_errors, error_bytes, cudaMemcpyDeviceToHost));
    gpu.mark(0, ReadError, 1);
    const double max_error = *std::max_element(warp_errors.begin(), warp_errors.end());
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
    profile.add(Reduce, finish_begin);

    if (rank == 0) {
        std::printf("n=%d processes=%d dims=%d,%d,%d\n", n, size, dims[0], dims[1], dims[2]);
        std::printf("final_time=%.12f\n", time_steps * tau);
        std::printf("max_error=%.12e\n", global_error);
        std::printf("elapsed_time=%.6f\n", slowest.seconds);
        std::printf("max_time_rank=%d\n", slowest.id);
    }

    gpu.collect(profile);
    check(cudaFree(d_warp_errors));
    check(cudaFree(d_recvbuf));
    check(cudaFree(d_sendbuf));
    check(cudaFree(phi.data.ptr));
    check(cudaFree(u_next.data.ptr));
    check(cudaFree(u_cur.data.ptr));
    check(cudaFree(u_prev.data.ptr));
    MPI_Comm_free(&cart);
    MPI_Finalize();
    profile.add(Finish, finish_begin);
    profile.add(Total, program_begin);
    if (rank == slowest.id) {
        profile.print();
#ifdef PROFILE_RUN
        std::printf("profile_gpu_used_bytes=%zu\n", free_before >= free_after ? free_before - free_after : 0);
        std::printf("profile_gpu_total_bytes=%zu\n", device_total);
        std::printf("profile_interior_pending_steps=%d\n", gpu.interior_pending);
#endif
    }
}
