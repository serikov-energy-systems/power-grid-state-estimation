// Contingency screening: the critical clearing time of every (fault bus, tripped line) pair of a reduced
// multi-machine model, by bisection with fourth-order Runge-Kutta. The same kernel runs with OpenMP threads,
// with MPI ranks, or both:
//
//   g++ -O3 -march=native -fopenmp screen.cpp -o screen
//   mpicxx -O3 -march=native -fopenmp -DUSE_MPI screen.cpp -o screen_mpi
//   ./screen input.bin output.csv            (OMP_NUM_THREADS sets the threads)
//   mpirun -np 4 ./screen_mpi input.bin output.csv
//
// input.bin (little endian): int32 machines m, int32 contingencies n; double dt, t_end, upper, tol;
// double[m] H, D, E, delta0, Pm; then per contingency complex128[m*m] reduced admittance during the fault and
// after clearing.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif

namespace {

constexpr double W_S = 2.0 * M_PI * 50.0;

struct System {
    int m = 0, n = 0;
    double dt = 0, t_end = 0, upper = 0, tol = 0;
    std::vector<double> h, d, e, delta0, pm;
    std::vector<std::complex<double>> y;     // n x 2 x m x m
    const std::complex<double> *matrix(int c, int stage) const {
        return y.data() + (static_cast<size_t>(c) * 2 + stage) * static_cast<size_t>(m) * m;
    }
};

struct Work {
    std::vector<double> re, im, x, k1, k2, k3, k4, tmp;
    explicit Work(int m) : re(m), im(m), x(2 * m), k1(2 * m), k2(2 * m), k3(2 * m), k4(2 * m), tmp(2 * m) {}
};

// state: angles then speeds; Pe_i = Re(V_i conj(sum_k Y_ik V_k)) with V = E exp(j delta)
void derivative(const System &s, const std::complex<double> *y, const std::vector<double> &x,
                std::vector<double> &dx, Work &w) {
    const int m = s.m;
    for (int i = 0; i < m; ++i) {
        w.re[i] = s.e[i] * std::cos(x[i]);
        w.im[i] = s.e[i] * std::sin(x[i]);
    }
    for (int i = 0; i < m; ++i) {
        double cr = 0.0, ci = 0.0;
        const std::complex<double> *row = y + static_cast<size_t>(i) * m;
        for (int k = 0; k < m; ++k) {
            const double a = row[k].real(), b = row[k].imag();
            cr += a * w.re[k] - b * w.im[k];
            ci += a * w.im[k] + b * w.re[k];
        }
        const double pe = w.re[i] * cr + w.im[i] * ci;
        const double speed = x[m + i] - 1.0;
        dx[i] = W_S * speed;
        dx[m + i] = (s.pm[i] - pe - s.d[i] * speed) / (2.0 * s.h[i]);
    }
}

void rk4(const System &s, const std::complex<double> *y, Work &w) {
    const int n = 2 * s.m;
    const double dt = s.dt;
    derivative(s, y, w.x, w.k1, w);
    for (int i = 0; i < n; ++i) w.tmp[i] = w.x[i] + 0.5 * dt * w.k1[i];
    derivative(s, y, w.tmp, w.k2, w);
    for (int i = 0; i < n; ++i) w.tmp[i] = w.x[i] + 0.5 * dt * w.k2[i];
    derivative(s, y, w.tmp, w.k3, w);
    for (int i = 0; i < n; ++i) w.tmp[i] = w.x[i] + dt * w.k3[i];
    derivative(s, y, w.tmp, w.k4, w);
    for (int i = 0; i < n; ++i) w.x[i] += dt / 6.0 * (w.k1[i] + 2.0 * w.k2[i] + 2.0 * w.k3[i] + w.k4[i]);
}

bool stable(const System &s, int c, double clear, Work &w) {
    const int m = s.m;
    for (int i = 0; i < m; ++i) {
        w.x[i] = s.delta0[i];
        w.x[m + i] = 1.0;
    }
    double total_h = 0.0;
    for (double h : s.h) total_h += h;
    const int steps = static_cast<int>(std::llround(s.t_end / s.dt));
    for (int k = 0; k < steps; ++k) {
        rk4(s, s.matrix(c, k * s.dt < clear - 1e-12 ? 0 : 1), w);
        double centre = 0.0;
        for (int i = 0; i < m; ++i) centre += s.h[i] * w.x[i];
        centre /= total_h;
        for (int i = 0; i < m; ++i)
            if (std::fabs(w.x[i] - centre) > M_PI) return false;
    }
    return true;
}

double critical_time(const System &s, int c, Work &w) {
    if (stable(s, c, s.upper, w)) return s.upper;
    double low = 0.0, high = s.upper;
    while (high - low > s.tol) {
        const double mid = 0.5 * (low + high);
        (stable(s, c, mid, w) ? low : high) = mid;
    }
    return low;
}

template <class T> void read(std::ifstream &f, T *p, size_t count) {
    f.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) {
        std::cerr << "input file too short\n";
        std::exit(2);
    }
}

System load(const char *path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(2);
    }
    System s;
    int32_t head[2];
    read(f, head, 2);
    s.m = head[0];
    s.n = head[1];
    double times[4];
    read(f, times, 4);
    s.dt = times[0];
    s.t_end = times[1];
    s.upper = times[2];
    s.tol = times[3];
    for (auto *v : {&s.h, &s.d, &s.e, &s.delta0, &s.pm}) {
        v->resize(s.m);
        read(f, v->data(), s.m);
    }
    s.y.resize(static_cast<size_t>(s.n) * 2 * s.m * s.m);
    read(f, s.y.data(), s.y.size());
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    int rank = 0, ranks = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
    if (argc != 3) {
        if (rank == 0) std::cerr << "usage: screen input.bin output.csv\n";
        return 2;
    }
    const System s = load(argv[1]);
    std::vector<double> result(s.n, 0.0);
    int threads = 1;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    const auto start = std::chrono::steady_clock::now();
#pragma omp parallel
    {
        Work w(s.m);
#ifdef _OPENMP
#pragma omp single
        threads = omp_get_num_threads();
#endif
        // contingencies differ a lot in cost (bisection depth, early loss of synchronism): dynamic scheduling
#pragma omp for schedule(dynamic, 1)
        for (int c = rank; c < s.n; c += ranks) result[c] = critical_time(s, c, w);
    }
#ifdef USE_MPI
    std::vector<double> all(s.n, 0.0);
    MPI_Reduce(result.data(), all.data(), s.n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    result.swap(all);
#endif
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (rank == 0) {
        std::ofstream out(argv[2]);
        out << "contingency,critical_clearing_time_s\n";
        out.precision(9);
        for (int c = 0; c < s.n; ++c) out << c << ',' << result[c] << '\n';
        std::printf("{\"machines\": %d, \"contingencies\": %d, \"ranks\": %d, \"threads\": %d, \"seconds\": %.4f}\n",
                    s.m, s.n, ranks, threads, seconds);
    }
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
