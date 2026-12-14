// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
#pragma once

#include <span>
#include "sim/search/SimpleAgent.h"

namespace sts::bot {
    void playPolicyToEnd(BattleContext &state, search::SimpleAgent &agent, int steps = 0);

    // One score per (policy, seed), in row-major order. Policies on the same seed can share
    // action execution until their first different move. Each agent keeps its own tie-break RNG.
    void tuningValues(const BattleContext &start, std::span<const search::PlayPolicy> policies,
                      std::span<const std::uint64_t> seeds, int potionMode, double *values);
}
