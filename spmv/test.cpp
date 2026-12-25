#include "problem.hpp"
#include <iostream>
#include <omp.h>
using namespace spmv;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("SpMV regression");
}

// For each displaced axis, there are 2*(n-1) directed edges. Choose
// 0, 1, 2 or 3 displaced axes to count the nonzeros independently.
static int expected_nnz(int n, int points) {
  const int e = 2 * (n - 1);
  return n*n*n + 3*n*n*e + (points >= 19 ? 3*n*e*e : 0)
       + (points == 27 ? e*e*e : 0);
}

int main() {
  omp_set_dynamic(0);
  omp_set_num_threads(2);
  for (int side : {1, 2, 3, 7, 18, 35}) {
    for (int points : {7, 19, 27}) {
      Grid grid(side, points);
      Csr csr(grid.a);
      const int n = side * side * side;
      check(csr.rows() == n && csr.offsets.back() == expected_nnz(side, points));
      Values x(n, 1.0), ref(n), y(n);
      grid.multiply(x, ref);
      csr.multiply(x.data(), y.data());
      for (int i = 0; i < n; ++i) {
        check(y[i] == ref[i]);
        check(y[i] == 27 - grid.a.nonzerosInRow[i]);
        check(*grid.a.matrixDiagonal[i] == 26);
      }
    }
  }
  std::cout << "Grid and CSR checks passed\n";
}
