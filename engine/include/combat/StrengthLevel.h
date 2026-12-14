// The enemy-strength knob alpha (sts-bot, PLAN.md 6.3).

#ifndef STS_LIGHTSPEED_STRENGTHLEVEL_H
#define STS_LIGHTSPEED_STRENGTHLEVEL_H

#include <cmath>
#include <cstdint>

namespace sts {

    // An ascension level that only makes enemies stronger: A2-A4 (damage of normal enemies, elites
    // and bosses) and A7-A9 (their HP, and a few other numbers). The enemy-strength knob alpha (0..1)
    // scales what the level adds: a number the level raises from `base` to `raised` is `raised` at
    // alpha = 1 and `base` at alpha = 0. In between it moves by whole steps, each at its own point:
    // base + floor(alpha * (raised - base) + t), where t in [0, 1) comes from a hash of the level and
    // the two numbers. Most differences are 1 or 2, so with plain rounding nearly all of them would
    // switch at alpha = 0.5; with t spread like this enemies get stronger evenly with alpha, on
    // average over the numbers, while each number stays fixed for a given alpha.
    // A level that is off gives `base`. Integer arithmetic (alpha in millionths), so every platform
    // gets the same numbers. There is no conversion to bool on purpose: every use of the level has
    // to give both numbers.
    struct StrengthLevel {
        int level = 0;
        bool on = false;
        double strength = 1.0;      // alpha

        [[nodiscard]] int operator()(int raised, int base) const {
            if (!on || strength <= 0.0) {
                return base;
            }
            if (strength >= 1.0) {
                return raised;
            }
            constexpr std::int64_t ONE = 1'000'000;
            const std::int64_t a = std::llround(strength * static_cast<double>(ONE));
            const std::int64_t d = raised - base;
            const std::int64_t steps = (a * (d < 0 ? -d : d) + threshold(raised, base)) / ONE;
            return base + static_cast<int>(d < 0 ? -steps : steps);
        }

        // values[0] below this level, values[1] from it, values[2] from the behaviour level above it
        // (A17-A19), which alpha does not touch
        [[nodiscard]] int tri(const int (&values)[3], bool above) const {
            return above ? values[2] : (*this)(values[1], values[0]);
        }

    private:
        // t in millionths, 0 .. 999'999 (splitmix64 of the level and the two numbers)
        [[nodiscard]] std::int64_t threshold(int raised, int base) const {
            std::uint64_t x = static_cast<std::uint64_t>(level) * 0x9E3779B97F4A7C15ULL
                    ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(base)) * 0xBF58476D1CE4E5B9ULL
                    ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(raised)) * 0x94D049BB133111EBULL;
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x ^= x >> 31;
            return static_cast<std::int64_t>(x % 1'000'000ULL);
        }
    };

}

#endif //STS_LIGHTSPEED_STRENGTHLEVEL_H
