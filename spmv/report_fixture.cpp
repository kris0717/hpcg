// Synthetic inputs to ReportResults only. No measured benchmark is involved.
#include "ReportResults.hpp"
#include <cstdlib>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int levels = std::atoi(argv[1]);
  const int post = std::atoi(argv[2]);
  if ((levels != 1 && levels != 2) || post < 0) return 2;

  Geometry geom{};
  geom.size = geom.numThreads = geom.npx = geom.npy = geom.npz = 1;
  geom.nx = geom.ny = geom.nz = geom.gnx = geom.gny = geom.gnz = 4;
  SparseMatrix fine{}, coarse{};
  InitializeSparseMatrix(fine, &geom);
  InitializeSparseMatrix(coarse, &geom);
  fine.totalNumberOfRows = fine.localNumberOfRows = fine.localNumberOfColumns = 64;
  fine.totalNumberOfNonzeros = fine.localNumberOfNonzeros = 1000;
  coarse.totalNumberOfRows = coarse.localNumberOfRows = coarse.localNumberOfColumns = 8;
  coarse.totalNumberOfNonzeros = coarse.localNumberOfNonzeros = 64;
  MGData mg{};
  if (levels == 2) {
    InitializeMGData(0, 0, 0, 0, mg);
    mg.numberOfPostsmootherSteps = post;
    fine.Ac = &coarse;
    fine.mgData = &mg;
  }

  // One second makes Raw Write B/W in GB/s equal to the write count in GB.
  // Mark the report invalid so the fixture cannot be mistaken for a real run.
  double times[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  ReportResults(fine, levels, 1, 1, 1, times, TestCGData{}, TestSymmetryData{},
                TestNormsData{}, 1, false);
}
