"""Compile a .cu file for the CPU with clang++ (or g++) and load it with ctypes."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SHIM = Path(__file__).resolve().parent
_LAUNCH = re.compile(r"(\w+(?:<[^<>;(){}]*>)?)<<<(.+?), (\w+), 0, stream>>>\(")


def load(path: Path) -> ctypes.CDLL:
    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler, "needs clang++ or g++"
    source, launches = _LAUNCH.subn(
        lambda m: f"host_launch({m[2]}, {m[3]}, [](auto... a) {{ {m[1]}(a...); }})(", path.read_text()
    )
    assert launches and "<<<" not in source
    out = Path(tempfile.mkdtemp(prefix="cuda_cpu_"))
    (out / "kernel.cpp").write_text(source)
    subprocess.run(
        [compiler, "-std=c++20", "-D_DARWIN_C_SOURCE", "-O2", "-ffp-contract=off", "-w", "-fPIC", "-shared", f"-I{SHIM}"]
        + [str(out / "kernel.cpp"), "-o", str(out / "kernel.so")],
        check=True,
    )
    return ctypes.CDLL(str(out / "kernel.so"))
