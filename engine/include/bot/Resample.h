// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// Honest copies of a run (PLAN.md 5.3, 5.8, 14.2): everything the player cannot know, drawn anew.
//
//   resampledCopy(gc, seed)  a deep copy (with its own map) whose hidden state comes from `seed`:
//                            the run seed, every rng stream (their counters kept), the order of the
//                            relic pools, the act's coming hallway and elite fights, the second act-3
//                            boss at A20 while the first is still ahead, a closed chest's gold and
//                            relic tier, and Dead Adventurer's remaining rewards.
//
// The strategic planners execute an option on such a copy and encode the result: an option without
// randomness gives the same state on every copy, a random one gives a fair sample of its outcome,
// and nothing the player cannot see reaches the bot. A plain copy (GameContext's copy constructor)
// would carry the real seed and pools, and it shares the map with the original, so moving it to the
// next act would overwrite the real game's map.

#ifndef STS_BOT_RESAMPLE_H
#define STS_BOT_RESAMPLE_H

#include <cstdint>

#include "game/GameContext.h"

namespace sts::bot {

    // Draw the hidden state of gc anew from seed (gc must have a map of its own).
    // keepCounters false (seeds by place, GameContext::placeSeed): every stream starts at counter 0, so that
    // games with different histories draw the same from the same seed.
    void resampleHidden(GameContext &gc, std::uint64_t seed, bool keepCounters = true);

    GameContext resampledCopy(const GameContext &gc, std::uint64_t seed);

}

#endif
