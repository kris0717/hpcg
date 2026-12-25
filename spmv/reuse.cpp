// Time a whole batch, charging format setup once per batch, from the
// same pre-existing HPCG matrix. Stop the clock before freeing storage.
#include "kernels.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <optional>

using namespace spmv;
using Clock = std::chrono::steady_clock;

int main() {
  omp_set_dynamic(0);
  omp_set_num_threads(1);
  Grid grid(96, 27);
  Values x(grid.a.localNumberOfRows), y(x.size()), ref(x.size());
  for (int i = 0; i < grid.a.localNumberOfRows; ++i)
    x[i] = std::sin(i * 0.57) + 0.25 * std::cos(i * 0.013);
  grid.multiply(x, ref);
  omp_set_num_threads(16);
  int team = 0;
  #pragma omp parallel
  {
    #pragma omp single
    team = omp_get_num_threads();
  }
  if (team != 16) throw std::runtime_error("expected 16 threads");

  std::cout << "calls,trial,kernel,total_ms,max_abs\n" << std::setprecision(12);
  for (int calls : {1, 24, 100}) {
    for (int trial = 0; trial <= 7; ++trial) {
      for (int pos = 0; pos < 2; ++pos) {
        const bool rows = (trial + pos) % 2;
        std::optional<Csr> csr;
        std::optional<RowPlan> plan;
        std::fill(y.begin(), y.end(), NAN);
        const auto start = Clock::now();
        if (rows) {
          csr.emplace(grid.a);
          plan.emplace(*csr);
          for (int i = 0; i < calls; ++i) plan->multiply(x.data(), y.data());
        } else {
          for (int i = 0; i < calls; ++i) grid.multiply(x, y);
        }
        const double ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
          double e = std::abs(ref[i] - y[i]);
          if (!(e <= 1e-12 * (1 + std::abs(ref[i]))))
            throw std::runtime_error("batch verification failed");
          worst = std::max(worst, e);
        }
        if (trial)
          std::cout << calls << ',' << trial << ',' << (rows ? "rows" : "ref")
                    << ',' << ms << ',' << worst << '\n';
      }
    }
  }
}
