"""Check the complete bench.cpp run and summarize it with the Python standard library."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
from math import ceil
from pathlib import Path
from statistics import median, quantiles

# Keep this design in sync with bench.cpp. Checking only observed groups misses
# truncated files that end on a complete trial or matrix boundary.
GRIDS = [(32, 27, 0), (96, 7, 0), (96, 19, 0), (96, 27, 0), (96, 27, 1)]
THREADS = (1, 2, 4, 8, 16)
KERNELS = ("ref", "csr", "gather", "rows")
TRIALS = range(1, 12)
RAW = ("side points varying threads kernel trial ms max_abs rows nnz simd_rows "
       "csr_ms plan_ms plan_bytes").split()
CAL = "threads trial triad_gbs fma_gflops".split()
SUMMARY = ("side points varying threads kernel rows nnz density_pct simd_pct ms "
           "q1_ms q3_ms gflops speedup same_threads csr_gbs csr_ai roof_gflops "
           "setup_ms breakeven max_abs").split()


def read(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if next(reader, None) != columns:
            raise ValueError(f"{path}: unexpected header")
        for row in reader:
            try:
                if len(row) != len(columns):
                    raise ValueError("wrong number of columns")
                values = {}
                for name, text in zip(columns, row):
                    if name == "kernel":
                        values[name] = text
                    elif name.endswith("_ms") or name in ("ms", "max_abs", "triad_gbs", "fma_gflops"):
                        value = Decimal(text)
                        if not value.is_finite() or value < 0 or (not value and name != "max_abs"):
                            raise ValueError(f"invalid {name}")
                        values[name] = value
                    else:
                        values[name] = int(text)
                yield values
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc


def collect(path, columns, expected, key):
    missing = set(expected)
    data = {}
    for item in read(path, columns):
        index = key(item)
        if index not in missing:
            raise ValueError(f"{path}: unexpected or duplicate sample {index}")
        missing.remove(index)
        data[index] = item
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} samples, including {min(missing)}")
    return data


def matrix_settings(data, grid):
    side, points, varying = grid
    fields = ("rows", "nnz", "simd_rows", "csr_ms", "plan_ms", "plan_bytes")
    settings = {tuple(data[grid, t, k, i][f] for f in fields)
                for t, k, i in product(THREADS, KERNELS, TRIALS)}
    if len(settings) != 1:
        raise ValueError(f"{grid}: inconsistent matrix or preprocessing data")
    rows, nnz, simd, csr_ms, plan_ms, plan_bytes = settings.pop()
    # Count directed neighbors, including the center and excluding out-of-grid points.
    edges = 2 * (side - 1)
    expected = side**3 + 3 * side**2 * edges
    if points >= 19:
        expected += 3 * side * edges**2
    if points == 27:
        expected += edges**3
    if rows != side**3 or nnz != expected or not 0 <= simd <= rows or simd % 4:
        raise ValueError(f"{grid}: invalid row, nonzero or SIMD count")
    if (varying and simd) or plan_bytes <= 0:
        raise ValueError(f"{grid}: invalid row plan")
    return rows, nnz, simd, csr_ms, plan_ms


def summarize(data, calibration):
    for grid in GRIDS:
        n, nnz, simd, csr_ms, plan_ms = matrix_settings(data, grid)
        setup = {"ref": 0, "csr": csr_ms, "gather": csr_ms, "rows": csr_ms + plan_ms}
        size = 12 * nnz + 20 * n + 4
        intensity = Decimal(2 * nnz) / size
        times = {(t, k): [data[grid, t, k, i]["ms"] for i in TRIALS]
                 for t, k in product(THREADS, KERNELS)}
        baseline = median(times[1, "ref"])
        for t, k in product(THREADS, KERNELS):
            ref = median(times[t, "ref"])
            q1, ms, q3 = quantiles(times[t, k], n=4, method="inclusive")
            err = max(data[grid, t, k, i]["max_abs"] for i in TRIALS)
            # Decimal avoids rounding a whole-number break-even up by one.
            count = ceil(setup[k] / (ref - ms)) if ms < ref else None
            gbs = ai = roof = None
            if k in ("csr", "gather"):
                triad, fma = calibration[t]
                gbs, ai = size / (ms * 10**6), intensity
                roof = min(fma, ai * triad)
            yield (*grid, t, k, n, nnz, Decimal(100 * nnz) / n**2, Decimal(100 * simd) / n,
                   ms, q1, q3, 2 * nnz / (ms * 10**6), baseline / ms, ref / ms,
                   gbs, ai, roof, setup[k], count, err)


def write(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(format(x, ".12g") if isinstance(x, Decimal) else x for x in row)


def analyze(directory):
    probes = collect(directory / "calibration.csv", CAL, product(THREADS, TRIALS),
                     lambda r: (r["threads"], r["trial"]))
    calibration = {t: tuple(median(probes[t, i][name] for i in TRIALS) for name in CAL[2:])
                   for t in THREADS}
    data = collect(directory / "raw.csv", RAW, product(GRIDS, THREADS, KERNELS, TRIALS),
                   lambda r: ((r["side"], r["points"], r["varying"]),
                              r["threads"], r["kernel"], r["trial"]))
    rows = list(summarize(data, calibration))  # Validate all groups before writing either file.
    write(directory / "summary.csv", SUMMARY, rows)
    write(directory / "calibration_summary.csv", ["threads", *CAL[2:]],
          ((t, *calibration[t]) for t in THREADS))
    print(f"Checked {len(data)} kernel and {len(probes)} calibration samples, {len(rows)} summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        analyze(parser.parse_args().directory)
    except (ValueError, OSError, csv.Error, ArithmeticError) as error:
        parser.error(str(error))
