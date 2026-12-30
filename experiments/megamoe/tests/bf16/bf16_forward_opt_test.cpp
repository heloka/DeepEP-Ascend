// Copyright (c) 2026, FlexBal contributors
#include <array>
#include <cassert>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_bf16_wave_plan.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_unpermute_plan.hpp"

namespace {
using namespace MegaMoeBF16Impl;
using namespace MegaMoeBF16Impl::Wave;
using MegaMoeBF16Routing::UnpermutePlan;

// Record the transfers selected by WaveOutputCopy without emulating the device.
namespace tla {
using std::get;
using Shape = std::pair<uint32_t, uint32_t>;
using MakeShape = Shape;
using MakeCoord = Shape;
struct Tensor {
    uint32_t id;
    Shape shape;
    uint32_t column = 0;
    Shape originShape() const
    {
        return shape;
    }
};
Tensor GetTile(Tensor src, Shape coord, Shape shape)
{
    return {src.id, shape, coord.second};
}
}  // namespace tla

struct ArchTag {};
using Writes = std::vector<std::array<uint32_t, 4>>;
Writes writes;
namespace Catlass::Gemm::Tile {
enum class ScaleGranularity { NO_QUANT };
template <class, class Src, class Dst, ScaleGranularity, bool>
struct CopyL0CToGmTla {
    void operator()(const Dst& dst, const Src& src, uint8_t flag) const
    {
        assert(dst.shape == src.shape);
        writes.push_back({dst.id, src.column, src.shape.second, flag});
    }
};
}  // namespace Catlass::Gemm::Tile

#define __aicore__
#include "wave_output_copy.inc"
#undef __aicore__

void TestGateUp()
{
    static_assert(kRawStages == 4 && kGmm1Rows == 256 && kPairedColumns == 128 && kTileColumns == 256);
    // Both layouts use the same workspace. Check all cores through a full ring wrap.
    constexpr uint64_t halfTile = 256 * 128;
    constexpr uint64_t planeBytes = kMaxCores * 4 * halfTile * kBf16Bytes;
    const ForwardTransientWorkspaceLayout transient(4096, 18, 131072);
    const ForwardWorkspaceLayout layout(transient.totalBytes, 131072, 18, 2048, 2, 8192, 4, 131072);
    assert(layout.rawGateOffset % kAlignment512 == 0);
    assert(layout.rawUpOffset == layout.rawGateOffset + planeBytes);
    assert(layout.totalBytes == layout.rawGateOffset + 2 * planeBytes);
    for (uint32_t core = 0; core < kMaxCores; ++core) {
        for (uint32_t seq = 0; seq < 8; ++seq) {
            const auto offset = (core * 4 + seq % 4) * halfTile;
            assert(RawTileOffset(core, seq) == offset);
            assert(RawGateUpTileOffset(core, seq) == 2 * offset);
        }
    }

    using tla::Tensor;
    const Tensor src{0, {192, 256}};
    WaveGateUpOutput<Tensor> split({1, {192, 128}}, {2, {192, 128}});
    WaveMergedGateUpOutput<Tensor> merged({3, {192, 256}});
    WaveOutputCopy<decltype(split)>{}(split, src, 7);
    WaveOutputCopy<decltype(merged)>{}(merged, src, 5);
    WaveOutputCopy<Tensor>{}({4, {192, 256}}, src, 3);
    const Writes expected{{1, 0, 128, 7}, {2, 128, 128, 7}, {3, 0, 256, 5}, {4, 0, 256, 3}};
    assert(writes == expected);
}

void TestUnpermutePlan()
{
    constexpr uint32_t ub = UnpermutePlan::kHybridUbBytes;
    static_assert(ub == 216 * 1024);
    // At H=2048 four inputs, two outputs, two FP32 rows and the index table need exactly 44 KiB.
    constexpr uint32_t fourSlotBytes = 44 * 1024;
    const struct {
        uint32_t hidden, topK, budget, slots;
    } cases[] = {
        {2048, 16, ub, 4},
        {7168, 8, ub, 4},
        {2048, 16, fourSlotBytes, 4},
        {2048, 16, fourSlotBytes - 1, 2},
        {12288, 8, ub, 2},
        {13568, 16, ub, 2},
        {13568, 16, ub - 1, 0},
        {14336, 8, ub, 0},
        {2048, 1, ub, 4},
        {2048, 3, ub, 4},
        {2048, 1024, ub, 4},
        {2048, 1025, ub, 0},
        {0, 16, ub, 0},
        {2056, 16, ub, 0},
        {2048, 0, ub, 0},
        {1U << 28, 16, ub, 0},
    };
    for (const auto& c : cases) {
        const UnpermutePlan plan(c.hidden, c.topK, c.budget);
        assert(plan.enabled == (c.slots != 0) && plan.inputSlots == c.slots);
        if (!plan.enabled) continue;
        assert(plan.bf16Rows == 2 + c.slots && plan.rowBytes == c.hidden * kBf16Bytes);
        assert(plan.batchTokens == 1024 / c.topK);
    }

    const UnpermutePlan plan(2048, 16, ub);
    assert(plan.BatchCount(0) == 0 && plan.BatchCount(12) == 12 && plan.BatchCount(140) == 64);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    const std::string_view mode(argv[1]);
    if (mode == "gate-up")
        TestGateUp();
    else if (mode == "unpermute")
        TestUnpermutePlan();
    else
        return 2;
}
