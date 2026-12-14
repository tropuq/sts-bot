//
// Ascension as one flag per modifier (PLAN.md 6.3).
//

#ifndef STS_LIGHTSPEED_ASCENSION_H
#define STS_LIGHTSPEED_ASCENSION_H

#include <cstdint>

namespace sts {

    // Bit k-1 holds level k's modifier, k = 1..20. Level N of the game is flags 1..N; any other
    // set is a mix that only the simulator plays. Where levels give one number tiers (2 and 17,
    // say), the highest flag that is on picks the tier.
    typedef std::uint32_t AscensionFlags;

    constexpr int MAX_ASCENSION = 20;
    constexpr AscensionFlags ALL_ASCENSION_FLAGS = (1u << MAX_ASCENSION) - 1;

    // The flags of level N: 1..N (none below 1, all above 20).
    constexpr AscensionFlags ascensionFlagsOfLevel(int level) {
        return level <= 0 ? 0 : level >= MAX_ASCENSION ? ALL_ASCENSION_FLAGS : (1u << level) - 1;
    }

    // Level k's modifier is on (never for k outside 1..20).
    constexpr bool hasAscension(AscensionFlags flags, int k) {
        return k >= 1 && k <= MAX_ASCENSION && ((flags >> (k - 1)) & 1u);
    }

}

#endif //STS_LIGHTSPEED_ASCENSION_H
