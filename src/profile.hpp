#ifndef SKIPOD_PROFILE_HPP
#define SKIPOD_PROFILE_HPP

#include <chrono>
#include <cstdio>

enum Phase {
    Init, InitGrid, Solve, Pack, DeviceToHost, Post, Interior, Wait,
    HostToDevice, Unpack, Boundary, Error, ReadError, Reduce, Finish, Total,
    PhaseCount
};

struct Profile {
    double seconds[PhaseCount] = {};

    static double now() {
#ifdef PROFILE_RUN
        using Clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
#else
        return 0.0;
#endif
    }

    void add(Phase phase, double begin) {
        seconds[phase] += now() - begin;
    }

    void print() const {
#ifdef PROFILE_RUN
        static const char *names[] = {
            "init", "init_grid", "solve", "pack", "d2h", "post", "interior", "wait",
            "h2d", "unpack", "boundary", "error", "read_error", "reduce", "finish", "total"
        };
        for (int p = 0; p < PhaseCount; ++p) {
            std::printf("profile_%s=%.9f\n", names[p], seconds[p]);
        }
#endif
    }
};

#endif
