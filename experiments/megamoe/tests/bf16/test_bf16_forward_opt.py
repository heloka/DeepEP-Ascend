# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


def test_bf16_forward_four_stage_and_unpermute_prefetch(tmp_path):
    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    binary = tmp_path / "bf16_forward_opt"
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-iquote{root}",
            f"-iquote{root / 'csrc'}",
            f"-iquote{root / 'experiments/megamoe/csrc/kernels/mega_moe'}",
            str(Path(__file__).with_name("bf16_forward_opt_test.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=120,
    )
    out = subprocess.run([str(binary)], check=True, timeout=60, capture_output=True, text=True)
    assert "PASS BF16 forward 4-stage raw layout and Unpermute 4-slot prefetch" in out.stdout


def test_wave_gate_up_output_split_and_merged_contracts(tmp_path):
    """Compile-probe WaveGateUpOutput, WaveMergedGateUpOutput, and WaveOutputCopy
    against both shared BF16 split-plane and routed BF16 merged-plane callers."""
    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    catlass_src = (
        root / "experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/mega_moe_bf16_catlass_impl.hpp"
    ).read_text(encoding="utf-8")
    shared_src = (root / "experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_shared_bf16.hpp").read_text(
        encoding="utf-8"
    )

    # Extract the exact WaveGateUpOutput / WaveMergedGateUpOutput / WaveOutputCopy definitions.
    start = catlass_src.index("template <class Tensor>\nstruct WaveGateUpOutput")
    end = catlass_src.index("template <class WeightLayout>\nstruct WaveGmTileCopy", start)
    output_defs = catlass_src[start:end]

    # Confirm both production call sites exist verbatim.
    assert "WaveGateUpOutput<decltype(gg)> result(gg, uu);" in shared_src
    assert "WaveMergedGateUpOutput<decltype(tileMerged)> output(tileMerged);" in catlass_src

    probe_cpp = tmp_path / "wave_output_probe.cpp"
    probe_cpp.write_text(
        """
#include <cassert>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

#define __aicore__

namespace MegaMoeBF16Impl::Wave {
constexpr uint32_t kPairedColumns = 128U;
}
struct ArchTag {};

namespace tla {
using Shape2 = std::pair<uint32_t, uint32_t>;
using Coord2 = std::pair<uint32_t, uint32_t>;
inline Shape2 MakeShape(uint32_t m, uint32_t n) { return {m, n}; }
inline Coord2 MakeCoord(uint32_t m, uint32_t n) { return {m, n}; }
template <int I> inline uint32_t get(const Shape2& s) { return I == 0 ? s.first : s.second; }
struct StubTensor {
    int id = 0;
    Coord2 coord{0, 0};
    Shape2 shape{0, 0};
    Shape2 originShape() const { return shape; }
};
inline StubTensor GetTile(const StubTensor& t, Coord2 c, Shape2 s) {
    return StubTensor{t.id, {t.coord.first + c.first, t.coord.second + c.second}, s};
}
}  // namespace tla

struct CopyRecord { int dstId; uint32_t srcCol; uint32_t dstM; uint32_t dstN; uint8_t unitFlag; };
static std::vector<CopyRecord> g_records;

namespace Catlass::Gemm::Tile {
enum class ScaleGranularity { NO_QUANT };
template <class Arch, class Src, class Dst, ScaleGranularity G, bool B>
struct CopyL0CToGmTla {
    void operator()(const Dst& dst, const Src& src, uint8_t unitFlag) {
        g_records.push_back({dst.id, src.coord.second, dst.originShape().first, dst.originShape().second, unitFlag});
    }
};
}  // namespace Catlass::Gemm::Tile

"""
        + output_defs
        + """
int main() {
    tla::StubTensor l0c{0, {0, 0}, {192, 256}};
    // 1. Shared BF16 caller: 2-arg split planes (gg, uu).
    tla::StubTensor gg{1, {0, 0}, {192, 128}};
    tla::StubTensor uu{2, {0, 0}, {192, 128}};
    WaveGateUpOutput<decltype(gg)> result(gg, uu);
    WaveOutputCopy<decltype(result)> splitCopy;
    splitCopy(result, l0c, 7);
    assert(g_records.size() == 2);
    assert(g_records[0].dstId == 1 && g_records[0].srcCol == 0 && g_records[0].dstM == 192 && g_records[0].dstN == 128);
    assert(g_records[1].dstId == 2 && g_records[1].srcCol == 128 && g_records[1].dstM == 192 && g_records[1].dstN == 128);

    // 2. Routed BF16 GateUp caller: 1-arg merged [m, 256] single Fixpipe.
    g_records.clear();
    tla::StubTensor tileMerged{3, {0, 0}, {192, 256}};
    WaveMergedGateUpOutput<decltype(tileMerged)> output(tileMerged);
    WaveOutputCopy<decltype(output)> mergedCopy;
    mergedCopy(output, l0c, 5);
    assert(g_records.size() == 1);
    assert(g_records[0].dstId == 3 && g_records[0].srcCol == 0 && g_records[0].dstM == 192 && g_records[0].dstN == 256);
    assert(g_records[0].unitFlag == 5);

    // 3. Plain tensor caller (Down / GMM2).
    g_records.clear();
    tla::StubTensor plainDst{4, {0, 0}, {128, 256}};
    WaveOutputCopy<decltype(plainDst)> plainCopy;
    plainCopy(plainDst, l0c, 3);
    assert(g_records.size() == 1 && g_records[0].dstId == 4 && g_records[0].dstN == 256);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "wave_output_probe"
    subprocess.run(
        [cc, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(probe_cpp), "-o", str(binary)],
        check=True,
        timeout=120,
    )
    subprocess.run([str(binary)], check=True, timeout=60)

    # Verify hybrid 216 KiB UB budget is wired into forward/backward callers and epilogue.
    epilogue_src = (
        root / "experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_swiglu_bf16.hpp"
    ).read_text(encoding="utf-8")
    wave_src = (root / "experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_bf16.hpp").read_text(encoding="utf-8")
    bwd_src = (root / "experiments/megamoe/csrc/kernels/mega_moe/mega_moe_bf16_backward.hpp").read_text(
        encoding="utf-8"
    )
    assert "kHybridUbBytes = 216U * 1024U" in epilogue_src
    assert "kWeightOffset = kHybridUbBytes - kWeightBytes" in epilogue_src
    assert "Plan::kHybridUbBytes" in wave_src
    assert "UnpermutePlan::kHybridUbBytes" in bwd_src
    assert "UnpermuteByHiddenChunk<TopkWeightT, HasDropped, true>(" in bwd_src

    unpermute_src = (root / "experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_unpermute_bf16.hpp").read_text(
        encoding="utf-8"
    )
    chunk_body = unpermute_src[unpermute_src.index("UnpermuteByHiddenChunk(") :]
    assert "if constexpr (Backward)" in chunk_body
    assert "Adds(sum, sum, 0.0F, count);" in chunk_body
    assert chunk_body.index("SyncFunc<HardEvent::MTE3_MTE2>();") < chunk_body.index("SyncFunc<HardEvent::MTE3_V>();")
