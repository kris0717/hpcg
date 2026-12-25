#include "kernels.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>

using namespace spmv;
using Clock = std::chrono::steady_clock;
constexpr int warmups = 3, trials = 11;
constexpr int team_sizes[] = {1, 2, 4, 8, 16};
static volatile double guard;

template<class F>
static double timed_ms(int repeats, F&& f) {
  const auto start = Clock::now();
  for (int k = 0; k < repeats; ++k) f();
  const auto elapsed = Clock::now() - start;
  return std::chrono::duration<double, std::milli>(elapsed).count() / repeats;
}

static void set_team(int threads) {
  omp_set_num_threads(threads);
  int actual = 0;
  #pragma omp parallel
  {
    #pragma omp single
    actual = omp_get_num_threads();
  }
  if (actual != threads) throw std::runtime_error("OpenMP team size differs from request");
}

// Independent FMA chains, kept in registers. Use all lanes in the checksum.
static double fma_probe(int steps) {
  double checksum = 0;
  #pragma omp parallel reduction(+:checksum)
  {
    const auto m = _mm256_set1_pd(0.9999999);
    const auto b = _mm256_set_pd(1, 2, 3, 4);
    __m256d v[8];
    for (int j = 0; j < 8; ++j) v[j] = _mm256_set1_pd(omp_get_thread_num() + j);
    for (int i = 0; i < steps; ++i)
      for (auto& t : v) t = _mm256_fmadd_pd(t, m, b);
    for (auto t : v) {
      double lanes[4];
      _mm256_storeu_pd(lanes, t);
      for (double x : lanes) checksum += x;
    }
  }
  return checksum;
}

static void calibrate(std::ostream& out) {
  constexpr int n = 1 << 23, steps = 2000000;
  Values a(n), b(n, 2), c(n, 3);
  out << "threads,trial,triad_gbs,fma_gflops\n";
  for (int t : team_sizes) {
    set_team(t);
    for (int rep = 1 - warmups; rep <= trials; ++rep) {
      const double mem = timed_ms(1, [&] {
        #pragma omp parallel for simd schedule(static)
        for (int i = 0; i < n; ++i) a[i] = b[i] + 1.5 * c[i];
      });
      guard = a[n / 2];
      const double cpu = timed_ms(1, [&] { guard = fma_probe(steps); });
      if (rep > 0)
        out << t << ',' << rep << ',' << n * 24.0 / (mem * 1e6) << ','
            << t * 64.0 * steps / (cpu * 1e6) << '\n';
    }
  }
}

static double check(const Values& y, const Values& expected) {
  double worst = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    double err = std::abs(y[i] - expected[i]);
    if (!(err <= 1e-12 * (1 + std::abs(expected[i]))))
      throw std::runtime_error("incorrect result at row " + std::to_string(i));
    worst = std::max(worst, err);
  }
  return worst;
}

static void run(std::ostream& out, int side, int points, bool varying) {
  std::cerr << "grid=" << side << " points=" << points << " varying=" << varying << '\n';
  set_team(1);
  Grid grid(side, points, varying);
  const auto start = Clock::now();
  const Csr a(grid.a);
  const auto packed = Clock::now();
  const RowPlan plan(a);
  const auto ready = Clock::now();
  using Ms = std::chrono::duration<double, std::milli>;
  const double csr_ms = Ms(packed - start).count(), plan_ms = Ms(ready - packed).count();
  Values x(a.rows()), y(a.rows()), expected(a.rows());
  for (int i = 0; i < a.rows(); ++i) x[i] = std::sin(i * 0.57) + 0.25 * std::cos(i * 0.013);
  grid.multiply(x, expected);
  const char* names[] = {"ref", "csr", "gather", "rows"};
  const int repeats = side < 64 ? 20 : 3;
  for (int t : team_sizes) {
    set_team(t);
    auto apply = [&](int id) {
      switch (id) {
        case 0: grid.multiply(x, y); break;
        case 1: a.multiply(x.data(), y.data()); break;
        case 2: gather(a, x.data(), y.data()); break;
        case 3: plan.multiply(x.data(), y.data()); break;
      }
    };
    for (int id = 0; id < 4; ++id) {
      std::fill(y.begin(), y.end(), NAN);
      for (int k = 0; k < warmups; ++k) apply(id);
      check(y, expected);
    }
    // Rotate first position so no implementation always follows the same warm-up.
    for (int rep = 1; rep <= trials; ++rep) {
      for (int pos = 0; pos < 4; ++pos) {
        const int id = (rep - 1 + pos) % 4;
        const double ms = timed_ms(repeats, [&] { apply(id); });
        const double err = check(y, expected);
        out << side << ',' << points << ',' << varying << ',' << t << ',' << names[id]
            << ',' << rep << ',' << ms << ',' << err << ',' << a.rows() << ','
            << a.offsets.back() << ',' << plan.simd_rows() << ',' << csr_ms << ','
            << plan_ms << ',' << plan.plan_bytes() << '\n';
      }
    }
  }
}

int main() {
  omp_set_dynamic(0);
  std::ofstream raw, calibration;
  for (auto* file : {&raw, &calibration}) {
    file->exceptions(std::ios::failbit | std::ios::badbit);
    *file << std::setprecision(12);
  }
  raw.open("raw.csv");
  calibration.open("calibration.csv");
  calibrate(calibration);
  calibration.close();
  raw << "side,points,varying,threads,kernel,trial,ms,max_abs,rows,nnz,simd_rows,"
         "csr_ms,plan_ms,plan_bytes\n";
  run(raw, 32, 27, false);
  for (int points : {7, 19, 27}) run(raw, 96, points, false);
  run(raw, 96, 27, true);
  raw.close();
}
