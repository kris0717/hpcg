"""Build from the fork root or any other directory with Python 3 and g++."""
import os
from pathlib import Path
import subprocess
import shlex
import argparse
import json
import platform

HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-fopenmp", "-mavx2", "-mfma",
         "-DHPCG_NO_MPI", "-DHPCG_CONTIGUOUS_ARRAYS", "-I../src"]
UPSTREAM = ["../src/" + name + "_ref.cpp" for name in
            ("ComputeSPMV", "GenerateProblem", "SetupHalo")]
FLAGS.extend(shlex.split(os.environ.get("SPMV_CXXFLAGS", "")))


def build(target):
    (HERE / "build").mkdir(exist_ok=True)
    exe = HERE / "build" / (target + (".exe" if os.name == "nt" else ""))
    subprocess.run([os.environ.get("CXX", "g++"), *FLAGS, target + ".cpp",
                    *UPSTREAM, "-o", str(exe.relative_to(HERE))], cwd=HERE, check=True)
    return exe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, help="write measurements in a new directory")
    parser.add_argument("--reuse", type=Path, help="write setup-inclusive batches to a new CSV")
    args = parser.parse_args()
    subprocess.run([build("test")], check=True)
    if args.bench:
        exe = build("bench")
        output = args.bench.resolve()
        output.mkdir(parents=True, exist_ok=False)
        compiler = os.environ.get("CXX", "g++")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        metadata = dict(compiler=version, flags=FLAGS, platform=platform.platform(),
                        python=platform.python_version(), omp={k: v for k, v in os.environ.items()
                                                             if k.startswith("OMP_")})
        (output / "build.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        subprocess.run([exe], cwd=output, check=True)
    if args.reuse:
        exe = build("reuse")
        with args.reuse.open("x", encoding="utf-8") as stream:
            subprocess.run([exe], stdout=stream, check=True)
