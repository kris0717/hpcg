"""Build from the fork root or any other directory with Python 3 and g++."""
import os
from pathlib import Path
import subprocess
import shlex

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
    subprocess.run([build("test")], check=True)
