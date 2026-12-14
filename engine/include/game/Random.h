//
// Created by gamerpuppy on 6/24/2021.
//

#ifndef STS_LIGHTSPEED_RANDOM_H
#define STS_LIGHTSPEED_RANDOM_H

namespace java {

    class Random {
    private:
        std::uint64_t seed;
        static constexpr std::uint64_t multiplier = 0x5DEECE66DULL;
        static constexpr std::uint64_t addend = 0xBULL;
        static constexpr std::uint64_t mask = (1ULL << 48) - 1;
        static constexpr double DOUBLE_UNIT = 0x1.0p-53; // 1.0 / (1L << 53)

        static std::uint64_t initialScramble(std::uint64_t seed) {
            return (seed ^ multiplier) & mask;
        }

    public:
        Random(std::uint64_t seed) : seed(initialScramble(seed)) {}

        std::int32_t next(std::int32_t bits) {
            seed = (seed * multiplier + addend) & mask;
            return static_cast<std::int32_t>(seed >> (48 - bits));
        }

        int32_t nextInt() {
            return next(32);
        }

        int32_t nextInt(int32_t bound) {
            int r = next(31);
            int m = bound - 1;
            if ((bound & m) == 0)  // i.e., bound is a power of 2
                r = static_cast<int32_t>( ((bound * static_cast<std::uint64_t>(r)) >> 31) );
            else {
                for (int32_t u = r;
                     u - (r = u % bound) + m < 0;
                     u = next(31))
                    ;
            }
            return r;
        }
    };

    namespace Collections {

        template <typename ForwardIterator>
        void shuffle(ForwardIterator begin, ForwardIterator end, java::Random rnd) {
            auto size = static_cast<int32_t>(end-begin);

            for (int i=size; i>1; i--) {
                std::swap(*(begin + i - 1), *(begin + rnd.nextInt(i)));
            }
        }

    }
}


namespace sts {

    struct CardInstance;

    // sts-bot (not part of Ziegler's fork, see NOTICE.md): the turn planner lists the outcomes of
    // an action that consumes randomness instead of sampling them (PLAN.md 5.1). While a chooser
    // is set on a Random, the calls the planner can list ask it which outcome to take; the others
    // tell it they happened and draw from the generator as always. No chooser: no change at all.
    struct RandomChooser {
        virtual ~RandomChooser() = default;
        virtual int choose(int n) = 0;                              // uniform over [0, n)
        // Uniform over n cards in a row (an unknown draw pile, the hand): cards equal in all but
        // their uniqueId make the same outcome, so the chooser may take one of them for all.
        virtual int chooseCard(const CardInstance *cards, int n) = 0;
        virtual bool chooseBool(float chance) = 0;                  // true with this probability
        virtual void unlisted() = 0;                                // a call it cannot list
        // The exact solver (bot/ExactSolver.h): true asks callers that can (a monster's move roll)
        // to give their outcomes by effect, with their probabilities, through chooseWeighted
        // rather than one per raw value. False (the planner): every call as above.
        [[nodiscard]] virtual bool groupsOutcomes() const { return false; }
        virtual int chooseWeighted(const double *weights, int n) { (void)weights; return n > 0 ? 0 : -1; }
    };

    class Random {
    public:
        static constexpr double NORM_DOUBLE = 1.1102230246251565E-16;
        static constexpr double NORM_FLOAT = 5.9604644775390625E-8;
        static constexpr std::uint64_t ONE_IN_MOST_SIGNIFICANT = static_cast<std::uint64_t>(1) << 63;

        std::int32_t counter;
        std::uint64_t seed0;
        std::uint64_t seed1;
        RandomChooser *chooser = nullptr;   // sts-bot: see RandomChooser

        static constexpr std::uint64_t murmurHash3(std::uint64_t x) {
            x ^= x >> 33;
            x *= static_cast<std::uint64_t>(-49064778989728563LL);
            x ^= x >> 33;
            x *= static_cast<std::uint64_t>(-4265267296055464877LL);
            x ^= x >> 33;
            return x;
        }

        std::uint64_t nextLong() {
            std::uint64_t s1 = seed0;
            std::uint64_t s0 = seed1;
            seed0 = s0;
            s1 ^= s1 << 23;

            seed1 = s1 ^ s0 ^ s1 >> 17 ^ s0 >> 26;
            return seed1 + s0;
        }


        // n must be greater than 0
        std::uint64_t nextLong(std::uint64_t n) {
            std::uint64_t bits;
            std::uint64_t value;
            do {
                bits = static_cast<std::uint64_t>(nextLong()) >> 1;
                value = bits % n;
            } while (static_cast<int64_t>(bits - value + n - 1) < 0LL);
            return static_cast<std::uint64_t>(value);
        }

        // Exact unbiased uniform integer in [0, n) using Lemire's 128-bit multiply-high (no 64-bit division).
        // Used only in fast-rollout paths so real GameContext / MCTS tree RNG streams stay bit-identical.
        std::uint64_t nextLongFast(std::uint64_t n) {
#if defined(__SIZEOF_INT128__)
            std::uint64_t x = nextLong();
            __uint128_t m = static_cast<__uint128_t>(x) * static_cast<__uint128_t>(n);
            std::uint64_t l = static_cast<std::uint64_t>(m);
            if (l < n) [[unlikely]] {
                const std::uint64_t t = -n % n;
                while (l < t) {
                    x = nextLong();
                    m = static_cast<__uint128_t>(x) * static_cast<__uint128_t>(n);
                    l = static_cast<std::uint64_t>(m);
                }
            }
            return static_cast<std::uint64_t>(m >> 64);
#else
            return nextLong(n);
#endif
        }

        std::int32_t nextInt() {
            return static_cast<std::int32_t>(nextLong());
        }

        double nextDouble() {
            auto x = nextLong() >> 11;
            return static_cast<double>(x) * NORM_DOUBLE;
        }

        float nextFloat() {
            auto x = nextLong() >> 40;
            double d = static_cast<double>(x) * NORM_FLOAT;
            return static_cast<float>(d);
        }

        bool nextBoolean() {
            return nextLong() & 1;
        }

        bool randomBoolean(float chance) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] {
                return chooser->chooseBool(chance);
            }
            return nextFloat() < chance;
        }

        // sts-bot: a uniform pick among n cards in a row (see RandomChooser::chooseCard); without a
        // chooser the same call as random(n - 1).
        std::int32_t randomCard(const CardInstance *cards, std::int32_t n) {
            if (chooser != nullptr) [[unlikely]] {
                ++counter;
                return chooser->chooseCard(cards, n);
            }
            return random(n - 1);
        }

        std::int32_t randomCardFast(const CardInstance *cards, std::int32_t n) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] {
                return chooser->chooseCard(cards, n);
            }
            return static_cast<std::int32_t>(nextLongFast(static_cast<std::uint64_t>(n)));
        }


    public:

        Random() : Random(0) {}

        Random(std::uint64_t seed) {
            counter = 0;
            seed0 = murmurHash3(seed == 0 ? ONE_IN_MOST_SIGNIFICANT : seed);
            seed1 = murmurHash3(seed0);
        }

        Random(std::uint64_t seed, std::int32_t targetCounter) : Random(seed) {
            for (int i = 0; i < targetCounter; i++) {
                random(999);
            }
        }

        void setCounter(int targetCounter) {
            while (counter < targetCounter) {
                randomBoolean();
            }
        }

        std::int32_t random(std::int32_t range) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] {
                return chooser->choose(range + 1);
            }
            return nextInt(range + 1);
        }

        std::int32_t random(std::int32_t start, std::int32_t end) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] {
                return start + chooser->choose(end - start + 1);
            }
            return start + nextInt(end - start + 1);
        }

        std::int64_t random(std::int64_t range) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            double d = nextDouble() * static_cast<double>(range);
            return static_cast<std::int64_t>(d);
        }

        std::int64_t random(std::int64_t start, std::int64_t end) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            double d = nextDouble() * static_cast<double>(end - start);
            return start + static_cast<int64_t>(d);
        }

        float random() {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            return nextFloat();
        }

        float random(float range) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            return nextFloat() * range;
        }

        float random(float start, float end) {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            return start + nextFloat() * (end - start);
        }

        std::int64_t randomLong() {
            ++counter;
            if (chooser != nullptr) [[unlikely]] chooser->unlisted();
            return nextLong();
        }

        bool randomBoolean() {
            ++counter;
            if (chooser != nullptr) [[unlikely]] {
                return chooser->chooseBool(0.5f);
            }
            return nextBoolean();
        }

        std::int32_t nextInt(std::int32_t n) {
            return static_cast<std::int32_t>(nextLong(n));
        }
        
        bool operator==(const Random &rhs) const {
            return counter == rhs.counter &&
                   seed0 == rhs.seed0 &&
                   seed1 == rhs.seed1;
        }
    };

}




#endif //STS_LIGHTSPEED_RANDOM_H
