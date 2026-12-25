#pragma once

#include "ComputeSPMV_ref.hpp"
#include "GenerateProblem_ref.hpp"
#include "SetupHalo_ref.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace spmv {

using Values = std::vector<double>;

// Keep the reference allocation and row pointers intact. For the smaller
// stencils, compact the retained neighbours within each original row.
class Grid {
 public:
  SparseMatrix a{};
  Grid(int side, int points, bool varying = false) {
    if (side < 1 || side > 200 || (points != 7 && points != 19 && points != 27))
      throw std::invalid_argument("expected a side in [1,200] and 7, 19 or 27 points");
    auto* g = new Geometry{};
    g->size = g->npx = g->npy = g->npz = g->numThreads = 1;
    g->nx = g->ny = g->nz = side;
    g->gnx = g->gny = g->gnz = side;
    InitializeSparseMatrix(a, g);
    GenerateProblem_ref(a, nullptr, nullptr, nullptr);
    if (points != 27) filter(side, points == 7 ? 1 : 2);
    SetupHalo_ref(a);
    if (varying) {
      // Same sparsity, but adjacent rows cannot reuse the same coefficients.
      for (int i = 0; i < a.localNumberOfRows; ++i)
        *a.matrixDiagonal[i] += (i % 13) / 16.0;
    }
  }
  Grid(const Grid&) = delete;
  Grid& operator=(const Grid&) = delete;
  ~Grid() { DeleteMatrix(a); }

  void multiply(Values& x, Values& y) const {
    Vector input{static_cast<int>(x.size()), x.data(), nullptr};
    Vector output{static_cast<int>(y.size()), y.data(), nullptr};
    if (ComputeSPMV_ref(a, input, output)) throw std::runtime_error("reference failed");
  }

 private:
  void filter(int n, int radius) {
    int nnz = 0;
    for (int i = 0; i < a.localNumberOfRows; ++i) {
      int count = 0;
      for (int j = 0; j < a.nonzerosInRow[i]; ++j) {
        const int col = static_cast<int>(a.mtxIndG[i][j]);
        int d = std::abs(i % n - col % n) + std::abs(i / n % n - col / n % n)
              + std::abs(i / (n*n) - col / (n*n));
        if (d > radius) continue;
        a.mtxIndG[i][count] = col;
        a.matrixValues[i][count] = a.matrixValues[i][j];
        if (col == i) a.matrixDiagonal[i] = &a.matrixValues[i][count];
        ++count;
      }
      a.nonzerosInRow[i] = static_cast<char>(count);
      nnz += count;
    }
    a.localNumberOfNonzeros = nnz;
    a.totalNumberOfNonzeros = nnz;
  }
};

struct Csr {
  std::vector<int> offsets{0}, columns;
  Values values;

  explicit Csr(const SparseMatrix& a) {
    offsets.reserve(a.localNumberOfRows + 1);
    columns.reserve(a.localNumberOfNonzeros);
    values.reserve(a.localNumberOfNonzeros);
    for (int i = 0; i < a.localNumberOfRows; ++i) {
      const int len = a.nonzerosInRow[i];
      columns.insert(columns.end(), a.mtxIndL[i], a.mtxIndL[i] + len);
      values.insert(values.end(), a.matrixValues[i], a.matrixValues[i] + len);
      offsets.push_back(offsets.back() + len);
    }
  }
  int rows() const { return static_cast<int>(offsets.size()) - 1; }

  double dot(int row, const double* x) const {
    double sum = 0;
    for (int k = offsets[row]; k < offsets[row+1]; ++k)
      sum += values[k] * x[columns[k]];
    return sum;
  }

  void multiply(const double* x, double* y) const {
    const int n = rows();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) y[i] = dot(i, x);
  }
};

} // namespace spmv
