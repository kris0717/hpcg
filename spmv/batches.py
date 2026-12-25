"""Report per-batch medians for the setup-inclusive experiment."""
import csv
import math
import sys
from itertools import product
from statistics import median


def summarize(path):
    batches = (1, 24, 100)
    trials = range(1, 8)
    keys = set(product(batches, trials, ("ref", "rows")))
    times = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r["calls"]), int(r["trial"]), r["kernel"]
            t = float(r["total_ms"])
            if k not in keys or not (math.isfinite(t) and t > 0):
                raise ValueError(f"unexpected batch or duration: {r}")
            keys.remove(k)
            times[k] = t
    if keys:
        raise ValueError(f"missing {len(keys)} samples")
    print("calls,ref_ms,rows_ms,speedup,rows_faster")
    for n in batches:
        ref, rows = ([times[n, i, k] for i in trials] for k in ("ref", "rows"))
        a, b = median(ref), median(rows)
        wins = sum(x > y for x, y in zip(ref, rows))
        print(f"{n},{a:.4f},{b:.4f},{a/b:.6f},{wins}")


if __name__ == "__main__":
    summarize(sys.argv[1])
