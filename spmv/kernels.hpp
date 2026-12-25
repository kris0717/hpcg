#pragma once

#include "problem.hpp"
#include <immintrin.h>

namespace spmv {

// Four entries of a single row. Summing lanes changes the reduction order.
inline void gather(const Csr& a, const double* x, double* y) {
  const int n = a.rows();
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    __m256d acc = _mm256_setzero_pd();
    int k = a.offsets[i];
    const int end = a.offsets[i+1];
    for (; k + 4 <= end; k += 4) {
      auto index = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&a.columns[k]));
      auto v = _mm256_i32gather_pd(x, index, 8);
      acc = _mm256_fmadd_pd(_mm256_loadu_pd(&a.values[k]), v, acc);
    }
    auto pair = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
    double sum = _mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair));
    for (; k < end; ++k) sum += a.values[k] * x[a.columns[k]];
    y[i] = sum;
  }
}

// Store half-open ranges, not copies of rows. The CSR arrays must remain
// alive and unchanged for as long as the plan is used.
class RowPlan {
  struct Run { int first, end; };
  const Csr& a;
  std::vector<Run> runs;
  int reusable = 0;

  bool translated(int first, int row) const {
    const int base = a.offsets[first], start = a.offsets[row];
    const int len = a.offsets[first+1] - base;
    if (a.offsets[row+1] - start != len) return false;
    for (int k = 0; k < len; ++k) {
      if (a.columns[start+k] - a.columns[base+k] != row - first ||
          a.values[start+k] != a.values[base+k]) return false;
    }
    return true;
  }

  // Each SIMD lane produces a different output row. Every input address
  // below was checked against that row's original index in translated().
  template<int packs>
  void block(int first, int delta, const double* x, double* y) const {
    __m256d sums[packs]{};
    for (int k = a.offsets[first]; k < a.offsets[first+1]; ++k) {
      auto coeff = _mm256_set1_pd(a.values[k]);
      const double* src = x + a.columns[k] + delta;
      for (int p = 0; p < packs; ++p)
        sums[p] = _mm256_fmadd_pd(coeff, _mm256_loadu_pd(src + 4*p), sums[p]);
    }
    for (int p = 0; p < packs; ++p)
      _mm256_storeu_pd(y + first + delta + 4*p, sums[p]);
  }

 public:
  explicit RowPlan(const Csr& matrix) : a(matrix) {
    for (int first = 0; first < a.rows();) {
      int end = first + 1;
      while (end < a.rows() && translated(first, end)) ++end;
      reusable += (end - first) / 4 * 4;
      runs.push_back({first, end});
      first = end;
    }
  }
  RowPlan(Csr&&) = delete;
  int simd_rows() const { return reusable; }
  size_t plan_bytes() const { return runs.size() * sizeof(Run); }

  void multiply(const double* x, double* y) const {
    if (!reusable) return a.multiply(x, y);
    const int count = static_cast<int>(runs.size());
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < count; ++r) {
      const auto [first, end] = runs[r];
      int row = first;
      for (; row + 16 <= end; row += 16) block<4>(first, row-first, x, y);
      for (; row + 4 <= end; row += 4) block<1>(first, row-first, x, y);
      for (; row < end; ++row) y[row] = a.dot(row, x);
    }
  }
};

} // namespace spmv
