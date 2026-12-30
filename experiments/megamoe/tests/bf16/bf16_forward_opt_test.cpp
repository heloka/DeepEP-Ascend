// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_bf16_wave_plan.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_unpermute_plan.hpp"

namespace {

using namespace MegaMoeBF16Impl::Wave;
using MegaMoeBF16Routing::UnpermutePlan;

void TestRawGateUpFourStageLayout()
{
    static_assert(kRawStages == 4U);
    static_assert(kRawTileElements == 256ULL * 128ULL);
    static_assert(kRawGateUpTileElements == 256ULL * 256ULL);
    static_assert(RawGateUpTileOffset(kMaxCores, 0U) == 2ULL * RawTileOffset(kMaxCores, 0U));

    const MegaMoeBF16Impl::ForwardTransientWorkspaceLayout transient(4096U, 18U, 131072ULL);
    const ForwardWorkspaceLayout layout(transient.totalBytes, 131072ULL, 18U, 2048U, 2U, 8192U, 4U, 131072ULL);
    const uint64_t rawRegionBytes = layout.totalBytes - layout.rawGateOffset;
    assert(rawRegionBytes == 36ULL * 4ULL * 256ULL * 256ULL * sizeof(uint16_t));
    assert(layout.rawGateOffset % 512ULL == 0ULL);

    // Every (core, stage) merged [256, 256] slot must be pairwise disjoint and inside rawRegionBytes.
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(kMaxCores * kRawStages);
    for (uint32_t core = 0; core < kMaxCores; ++core) {
        for (uint32_t stage = 0; stage < kRawStages; ++stage) {
            const uint64_t begin = RawGateUpTileOffset(core, stage) * sizeof(uint16_t);
            const uint64_t end = begin + kRawGateUpTileElements * sizeof(uint16_t);
            assert(begin % 512ULL == 0ULL);
            assert(end <= rawRegionBytes);
            // Wrap-around sequences alias the same slot.
            assert(RawGateUpTileOffset(core, stage + kRawStages) == RawGateUpTileOffset(core, stage));
            assert(RawGateUpTileOffset(core, stage + 13U * kRawStages) == RawGateUpTileOffset(core, stage));
            intervals.emplace_back(begin, end);
        }
    }
    std::sort(intervals.begin(), intervals.end());
    for (size_t i = 0; i < intervals.size(); ++i) {
        if (i == 0) {
            assert(intervals[i].first == 0ULL);
        } else {
            assert(intervals[i].first == intervals[i - 1].second);
        }
    }
    assert(intervals.back().second == rawRegionBytes);

    // Verify interleaved UB layout [256, 256] -> split Gate/Up views match exact addresses.
    // Use bit 7 (0x0080) as the plane discriminator: row occupies bits 8..15 and col occupies bits 0..6,
    // so Gate and Up remain pairwise distinct across all 256 rows and 128 columns.
    constexpr uint32_t mSize = 256U;
    constexpr uint32_t kCols = 128U;
    constexpr uint32_t kUbStride = 2U * kCols;
    constexpr uint32_t kSrcStrideBlocks = (kCols * sizeof(uint16_t)) / 32U;
    static_assert(kSrcStrideBlocks == 8U);
    std::vector<uint16_t> mergedUb(mSize * kUbStride);
    for (uint32_t r = 0; r < mSize; ++r) {
        for (uint32_t c = 0; c < kCols; ++c) {
            const uint16_t gateVal = static_cast<uint16_t>((r << 8U) | c);
            const uint16_t upVal = static_cast<uint16_t>((r << 8U) | 0x0080U | c);
            assert(gateVal != upVal);
            mergedUb[r * kUbStride + c] = gateVal;
            mergedUb[r * kUbStride + kCols + c] = upVal;
        }
    }
    // Simulate DataCopyPad UB->GM with blockLen=256B, srcStride=8*32B=256B.
    for (uint32_t startRow : {0U, 1U, 17U, 128U, 255U}) {
        const uint32_t rows = mSize - startRow;
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t byteAdvance = i * (kCols * sizeof(uint16_t) + kSrcStrideBlocks * 32U);
            const uint32_t gateIdx = startRow * kUbStride + byteAdvance / sizeof(uint16_t);
            const uint32_t upIdx = startRow * kUbStride + kCols + byteAdvance / sizeof(uint16_t);
            for (uint32_t c = 0; c < kCols; ++c) {
                const uint16_t expectedGate = static_cast<uint16_t>(((startRow + i) << 8U) | c);
                const uint16_t expectedUp = static_cast<uint16_t>(((startRow + i) << 8U) | 0x0080U | c);
                assert(mergedUb[gateIdx + c] == expectedGate);
                assert(mergedUb[upIdx + c] == expectedUp);
                assert(mergedUb[gateIdx + c] != mergedUb[upIdx + c]);
            }
        }
    }
}

std::vector<uint64_t> SimulateUnpermuteRing(uint32_t hidden, uint32_t topK, uint32_t ubBytes, bool hasDropped,
                                            bool hasShared, uint32_t tokenBegin, uint32_t tokenCount,
                                            uint32_t groupStride)
{
    const UnpermutePlan plan(hidden, topK, ubBytes);
    assert(plan.enabled);
    assert(plan.bf16Rows == UnpermutePlan::kOutputRows + plan.inputSlots);
    const uint64_t usedUb = uint64_t{plan.bf16Rows} * plan.rowBytes +
                            uint64_t{UnpermutePlan::kFp32Rows} * hidden * sizeof(float) + UnpermutePlan::kIndexBytes;
    assert(usedUb <= ubBytes);
    if (tokenCount == 0U) {
        return {};
    }

    // Event token counters matching hardware SetFlag/WaitFlag balance.
    std::array<int, 4> vToMte2{0, 0, 0, 0};
    std::array<int, 4> mte2ToV{0, 0, 0, 0};
    std::array<int, 2> mte3ToV{0, 0};
    std::array<int, 4> slotRow{-999, -999, -999, -999};

    for (uint32_t s = 0; s < plan.inputSlots; ++s) {
        vToMte2[s] += 1;
    }
    mte3ToV[0] += 1;
    mte3ToV[1] += 1;

    auto loadInput = [&](int32_t row, uint32_t slot, bool dropAware) {
        if (dropAware && row < 0) {
            return;
        }
        assert(vToMte2[slot] == 1);
        vToMte2[slot] -= 1;
        slotRow[slot] = row;
        assert(mte2ToV[slot] == 0);
        mte2ToV[slot] += 1;
    };

    std::vector<uint64_t> visitedRows;
    visitedRows.reserve(tokenCount);
    uint32_t batches = 0U;
    for (uint32_t offset = 0; offset < tokenCount;) {
        const uint32_t count = groupStride > 1U ? UnpermutePlan::kInterleaveRows : plan.BatchCount(tokenCount - offset);
        assert(count > 0U && offset + count <= tokenCount);
        const uint64_t begin = uint64_t{tokenBegin} + uint64_t{offset} * groupStride;
        const uint32_t prime = std::min(topK, plan.inputSlots);
        for (uint32_t token = 0; token < count; ++token) {
            const uint64_t globalTok = begin + token;
            visitedRows.push_back(globalTok);
            std::vector<int32_t> tokRoutes(topK);
            for (uint32_t k = 0; k < topK; ++k) {
                if (hasDropped && ((globalTok == 0ULL) || ((globalTok + k) % 3ULL == 0ULL))) {
                    tokRoutes[k] = -1;
                } else {
                    tokRoutes[k] = static_cast<int32_t>(globalTok * topK + k);
                }
            }
            for (uint32_t s = 0; s < prime; ++s) {
                loadInput(tokRoutes[s], s, hasDropped);
            }
            std::vector<int32_t> consumedOrder;
            for (uint32_t expert = 0; expert < topK; ++expert) {
                const uint32_t inputSlot = expert % plan.inputSlots;
                if (!hasDropped || tokRoutes[expert] >= 0) {
                    assert(mte2ToV[inputSlot] == 1);
                    mte2ToV[inputSlot] -= 1;
                    assert(slotRow[inputSlot] == tokRoutes[expert]);
                    consumedOrder.push_back(slotRow[inputSlot]);
                    assert(vToMte2[inputSlot] == 0);
                    vToMte2[inputSlot] += 1;
                }
                if (expert + plan.inputSlots < topK) {
                    loadInput(tokRoutes[expert + plan.inputSlots], inputSlot, hasDropped);
                }
            }
            // Verify strict TopK accumulation order (bit-exactness).
            std::vector<int32_t> expectedOrder;
            for (uint32_t expert = 0; expert < topK; ++expert) {
                if (!hasDropped || tokRoutes[expert] >= 0) {
                    expectedOrder.push_back(tokRoutes[expert]);
                }
            }
            assert(consumedOrder == expectedOrder);

            const uint32_t outputSlot = (offset + token) % UnpermutePlan::kOutputRows;
            assert(mte3ToV[outputSlot] == 1);
            mte3ToV[outputSlot] -= 1;
            if (hasShared) {
                loadInput(static_cast<int32_t>(globalTok), 0U, false);
                assert(mte2ToV[0] == 1);
                mte2ToV[0] -= 1;
                assert(slotRow[0] == static_cast<int32_t>(globalTok));
                assert(vToMte2[0] == 0);
                vToMte2[0] += 1;
            }
            assert(mte3ToV[outputSlot] == 0);
            mte3ToV[outputSlot] += 1;

            // End-of-token invariant: every input slot ready for MTE2, none pending for V.
            for (uint32_t s = 0; s < plan.inputSlots; ++s) {
                assert(vToMte2[s] == 1);
                assert(mte2ToV[s] == 0);
            }
        }
        offset += count;
        ++batches;
    }
    assert(batches > 0U);

    // Drain invariant.
    for (uint32_t s = 0; s < plan.inputSlots; ++s) {
        assert(vToMte2[s] == 1);
        vToMte2[s] -= 1;
        assert(mte2ToV[s] == 0);
    }
    assert(mte3ToV[0] == 1 && mte3ToV[1] == 1);
    return visitedRows;
}

void TestUnpermutePlanAndRing()
{
    constexpr uint32_t kUb = UnpermutePlan::kHybridUbBytes;
    static_assert(kUb == 216U * 1024U);

    // K3.2-Flash H=2048 -> 4 input slots (44 KiB <= 216 KiB).
    const UnpermutePlan flash(2048U, 16U, kUb);
    assert(flash.enabled && flash.inputSlots == 4U && flash.bf16Rows == 6U && flash.batchTokens == 64U);

    // H=3584, H=7168, and H=10240 -> 4 input slots (74 / 144 / 204 KiB <= 216 KiB).
    const UnpermutePlan k3(3584U, 16U, kUb);
    assert(k3.enabled && k3.inputSlots == 4U && k3.bf16Rows == 6U);
    const UnpermutePlan wide(7168U, 16U, kUb);
    assert(wide.enabled && wide.inputSlots == 4U && wide.bf16Rows == 6U);
    const UnpermutePlan maxFourSlot(10240U, 16U, kUb);
    assert(maxFourSlot.enabled && maxFourSlot.inputSlots == 4U && maxFourSlot.bf16Rows == 6U);

    // Under 216 KiB hybrid budget: H=12288 -> 2-slot fallback (196 KiB <= 216 KiB); H=14336 -> chunked (228 KiB > 216
    // KiB).
    const UnpermutePlan fallback2(12288U, 8U, kUb);
    assert(fallback2.enabled && fallback2.inputSlots == 2U && fallback2.bf16Rows == 4U);
    assert(!UnpermutePlan(14336U, 8U, kUb).enabled);

    // Zero-token early return.
    assert(SimulateUnpermuteRing(2048U, 16U, kUb, false, false, 0U, 0U, 1U).empty());
    assert(SimulateUnpermuteRing(2048U, 16U, kUb, true, true, 16U, 0U, 8U).empty());

    // Multi-batch contiguous coverage (140 tokens with topK=16 crosses batchTokens=64 boundaries: 64 + 64 + 12).
    const auto multiBatch = SimulateUnpermuteRing(2048U, 16U, kUb, true, true, 17U, 140U, 1U);
    assert(multiBatch.size() == 140U);
    for (uint32_t i = 0; i < 140U; ++i) {
        assert(multiBatch[i] == 17ULL + i);
    }

    // Interleaved multi-worker partition coverage matching mega_moe_wave_bf16.hpp (groupStride = blockAivNum).
    constexpr uint32_t kWorkers = 8U;
    constexpr uint32_t kRowsPerWorker = 12U;  // 3 groups of 4 rows per worker -> 96 total rows.
    std::vector<uint64_t> allInterleaved;
    for (uint32_t worker = 0; worker < kWorkers; ++worker) {
        auto workerRows = SimulateUnpermuteRing(2048U, 16U, kUb, true, true, UnpermutePlan::kInterleaveRows * worker,
                                                kRowsPerWorker, kWorkers);
        allInterleaved.insert(allInterleaved.end(), workerRows.begin(), workerRows.end());
    }
    std::sort(allInterleaved.begin(), allInterleaved.end());
    assert(allInterleaved.size() == kWorkers * kRowsPerWorker);
    for (uint32_t i = 0; i < allInterleaved.size(); ++i) {
        assert(allInterleaved[i] == i);
    }

    // Exhaustive ring balance & order checks across 4-slot and 2-slot modes, odd/tiny/large TopK, dropped & shared.
    for (uint32_t hidden : {2048U, 7168U, 12288U}) {
        for (uint32_t topK : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 15U, 16U, 17U}) {
            for (bool hasDropped : {false, true}) {
                for (bool hasShared : {false, true}) {
                    SimulateUnpermuteRing(hidden, topK, kUb, hasDropped, hasShared, 0U, 12U, 1U);
                    if (topK <= UnpermutePlan::kIndexElements / UnpermutePlan::kInterleaveRows) {
                        SimulateUnpermuteRing(hidden, topK, kUb, hasDropped, hasShared, 4U, 12U, 64U);
                    }
                }
            }
        }
    }
}

uint16_t FloatToBf16Rint(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
        return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16U);
}

float Bf16ToFloat(uint16_t b)
{
    const uint32_t bits = static_cast<uint32_t>(b) << 16U;
    float v = 0.0F;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void TestUnpermuteChunkFallback()
{
    constexpr uint32_t kUb = UnpermutePlan::kHybridUbBytes;
    constexpr uint32_t kChunkCols = 4096U;
    // Bounded chunked UB footprint is 40 KiB, strictly below 216 KiB for every hidden width.
    static_assert(kChunkCols * (sizeof(uint16_t) + 2U * sizeof(float)) == 40U * 1024U);
    static_assert(kChunkCols * (sizeof(uint16_t) + 2U * sizeof(float)) <= kUb);

    // Under 216 KiB hybrid budget, the last supported 256-aligned width for 2-slot TryUnpermute is
    // H=13568 (4 * 27136 + 2 * 54272 + 4096 = 216 KiB); H >= 13824 falls back to UnpermuteByHiddenChunk.
    const UnpermutePlan maxTwoSlot(13568U, 16U, kUb);
    assert(maxTwoSlot.enabled && maxTwoSlot.inputSlots == 2U && maxTwoSlot.bf16Rows == 4U);
    for (uint32_t hidden : {13824U, 14080U, 14336U, 15616U}) {
        assert(!UnpermutePlan(hidden, 16U, kUb).enabled);
    }

    // Regression: H=14336, all-dropped tokens + valid tokens + signed-zero route + shared output, forward & backward.
    constexpr uint32_t kHidden = 14336U;
    constexpr uint32_t kTopK = 4U;
    // tok0 & tok1: all-dropped; tok2: route 0 (-0.0F) + route 1 (valid); tok3: lone -0.0F route + -0.0F shared.
    constexpr uint32_t kTokens = 4U;
    std::vector<int32_t> indices = {
        -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, 0, -1, -1, -1,
    };
    std::vector<uint16_t> expanded(2U * kHidden, 0U);
    for (uint32_t c = 0; c < kHidden; ++c) {
        expanded[0U * kHidden + c] = 0x8000U;  // -0.0F in BF16 (tests Backward +0.0F normalization)
        expanded[1U * kHidden + c] = FloatToBf16Rint(0.25F * static_cast<float>((c % 7U) + 1U));
    }
    std::vector<uint16_t> shared(kTokens * kHidden, 0U);
    for (uint32_t t = 0; t < 3U; ++t) {
        for (uint32_t c = 0; c < kHidden; ++c) {
            shared[t * kHidden + c] =
                FloatToBf16Rint(1.5F + 0.125F * static_cast<float>(t) + 0.0625F * static_cast<float>(c % 11U));
        }
    }
    for (uint32_t c = 0; c < kHidden; ++c) {
        shared[3U * kHidden + c] = 0x8000U;  // -0.0F so (-0.0F + -0.0F) distinguishes Forward vs Backward (+0.0F)
    }

    auto runChunkModel = [&](bool backward, bool emitMte3VSync, bool& detectedHazard) {
        std::vector<uint16_t> output(kTokens * kHidden, 0U);
        detectedHazard = false;
        bool rowInFlightOnMte3 = false;
        bool mte3SyncedToMte2 = false;
        bool mte3SyncedToV = false;

        for (uint32_t token = 0; token < kTokens; ++token) {
            for (uint32_t col = 0; col < kHidden; col += kChunkCols) {
                const uint32_t count = std::min(kChunkCols, kHidden - col);
                std::vector<uint16_t> row(count, 0U);
                std::vector<float> sum(count, 0.0F);
                for (uint32_t route = 0; route < kTopK; ++route) {
                    const int32_t idx = indices[token * kTopK + route];
                    if (idx < 0) {
                        if (route == 0U) {
                            std::fill(sum.begin(), sum.end(), 0.0F);
                        }
                        continue;
                    }
                    if (rowInFlightOnMte3 && !mte3SyncedToMte2) detectedHazard = true;
                    rowInFlightOnMte3 = false;
                    mte3SyncedToV = true;  // MTE2_V transitively retires prior MTE3->MTE2 wait
                    for (uint32_t i = 0; i < count; ++i) {
                        row[i] = expanded[static_cast<uint32_t>(idx) * kHidden + col + i];
                        const float v = Bf16ToFloat(row[i]);
                        sum[i] = (route == 0U) ? (backward ? (v + 0.0F) : v) : (sum[i] + v);
                    }
                }
                // Cast(row, sum, CAST_RINT) writes `row` on PIPE_V: MTE3->V must have retired!
                if (rowInFlightOnMte3 && !mte3SyncedToV) detectedHazard = true;
                rowInFlightOnMte3 = false;
                for (uint32_t i = 0; i < count; ++i) {
                    row[i] = FloatToBf16Rint(sum[i]);
                }
                // AddSharedOutput in BF16-rounded routed + shared order.
                for (uint32_t i = 0; i < count; ++i) {
                    const float routed = Bf16ToFloat(row[i]);
                    const float sh = Bf16ToFloat(shared[token * kHidden + col + i]);
                    row[i] = FloatToBf16Rint(routed + sh);
                }
                // Launch output DMA on MTE3; both sync flags clear until explicit barriers run.
                for (uint32_t i = 0; i < count; ++i) {
                    output[token * kHidden + col + i] = row[i];
                }
                rowInFlightOnMte3 = true;
                mte3SyncedToMte2 = false;
                mte3SyncedToV = false;
                // SyncFunc<HardEvent::MTE3_MTE2>()
                mte3SyncedToMte2 = true;
                // if constexpr (HasDropped) SyncFunc<HardEvent::MTE3_V>()
                if (emitMte3VSync) mte3SyncedToV = true;
            }
        }
        return output;
    };

    // Confirm removing MTE3_V is detected as a PIPE_V vs PIPE_MTE3 overwrite hazard on all-dropped tokens.
    bool missingSyncHazard = false;
    runChunkModel(false, false, missingSyncHazard);
    assert(missingSyncHazard);

    for (bool backward : {false, true}) {
        bool hazard = false;
        const auto output = runChunkModel(backward, true, hazard);
        assert(!hazard);
        // All-dropped tokens equal exact non-zero shared output.
        for (uint32_t t = 0; t < 2U; ++t) {
            for (uint32_t c = 0; c < kHidden; ++c) {
                assert(output[t * kHidden + c] == shared[t * kHidden + c]);
            }
        }
        // tok2: routed + shared with intermediate BF16 rounding.
        for (uint32_t c = 0; c < kHidden; ++c) {
            const float expectedRouted =
                Bf16ToFloat(FloatToBf16Rint((backward ? (-0.0F + 0.0F) : -0.0F) + Bf16ToFloat(expanded[kHidden + c])));
            const uint16_t expected = FloatToBf16Rint(expectedRouted + Bf16ToFloat(shared[2U * kHidden + c]));
            assert(output[2U * kHidden + c] == expected);
        }
        // tok3: lone -0.0F route + -0.0F shared distinguishes Forward (-0.0F = 0x8000) vs Backward (+0.0F = 0x0000).
        const uint16_t expectedSignedZero = backward ? 0x0000U : 0x8000U;
        for (uint32_t c = 0; c < kHidden; ++c) {
            assert(output[3U * kHidden + c] == expectedSignedZero);
        }
    }
}

}  // namespace

int main()
{
    TestRawGateUpFourStageLayout();
    TestUnpermutePlanAndRing();
    TestUnpermuteChunkFallback();
    std::printf("PASS BF16 forward 4-stage raw layout and Unpermute 4-slot prefetch\n");
    return 0;
}
