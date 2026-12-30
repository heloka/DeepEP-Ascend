// Copyright (c) 2026, Lu Lu
// Modified by xixing 2026

#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>

namespace MegaMoeBF16Impl::Wave {

// Four credits overlap multiple Gate/Up Fixpipe writes with the AIV0 epilogue.
// Event IDs 8..11 (full) and 12..15 (empty) stay within AIV0's 0..15 Mode 4 range,
// leaving AIV1's 16..31 range (used by Gmm2AivCompletion) untouched.
// AIV0 releases each raw GM slot on PIPE_MTE2 as soon as LoadRawTile finishes reading it;
// subsequent activation and saving operate on private UB, and GM addresses are distinct.
struct GateUpCompletion {
    static constexpr uint32_t kStages = 4, kFull = 8, kEmpty = 12;
    static_assert(kFull + kStages <= kEmpty);
    static_assert(kEmpty + kStages <= 16);
    __aicore__ static inline void InitConsumer()
    {
        for (uint32_t i = 0; i < kStages; ++i) asc_sync_intra_arrive(PIPE_MTE2, kEmpty + i);
    }
    __aicore__ static inline void Acquire(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_FIX, kEmpty + sequence % kStages);
    }
    __aicore__ static inline void Publish(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_FIX, kFull + sequence % kStages);
    }
    __aicore__ static inline void Wait(uint32_t sequence)
    {
        asc_sync_intra_wait(PIPE_MTE2, kFull + sequence % kStages);
    }
    __aicore__ static inline void Release(uint32_t sequence)
    {
        asc_sync_intra_arrive(PIPE_MTE2, kEmpty + sequence % kStages);
    }
    __aicore__ static inline void Drain()
    {
        for (uint32_t i = 0; i < kStages; ++i) asc_sync_intra_wait(PIPE_FIX, kEmpty + i);
        AscendC::SyncFunc<AscendC::HardEvent::FIX_S>();
    }
};
}  // namespace MegaMoeBF16Impl::Wave
