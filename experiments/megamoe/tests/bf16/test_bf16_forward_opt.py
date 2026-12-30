# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def bf16_forward_opt_bin(tmp_path_factory):
    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    src = Path(__file__).with_name("bf16_forward_opt_test.cpp")
    build = tmp_path_factory.mktemp("bf16_forward_opt")

    # Compile the output adapter with a host copy recorder, without the device-only GEMM dependencies.
    kernels = root / "experiments/megamoe/csrc/kernels/mega_moe"
    header = (kernels / "catlass_gmm/mega_moe_bf16_catlass_impl.hpp").read_text(encoding="utf-8")
    start = header.index("template <class Tensor>\nstruct WaveGateUpOutput")
    end = header.index("template <class WeightLayout>\nstruct WaveGmTileCopy", start)
    (build / "wave_output_copy.inc").write_text(header[start:end], encoding="utf-8")

    binary = build / "bf16_forward_opt"
    flags = ["-std=c++17", "-O2", "-UNDEBUG", "-Wall", "-Wextra", "-Werror", f"-iquote{root}", f"-iquote{build}"]
    subprocess.run([cc, *flags, str(src), "-o", str(binary)], check=True, timeout=120)
    return binary


@pytest.mark.parametrize("mode", ["gate-up", "unpermute"])
def test_bf16_forward_opt(bf16_forward_opt_bin, mode):
    subprocess.run([str(bf16_forward_opt_bin), mode], check=True, timeout=60)
