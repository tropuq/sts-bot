// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// The outcomes of an action that consumes randomness, for the turn planner (PLAN.md 5.1).
//
// An OutcomeChooser is set on a copy's rng (Random::chooser) while an action runs on the copy.
// Every random call it can list (a uniform pick among n values, a card among n cards, a coin with
// a known chance) asks it which outcome to take:
//
//   listing    runs the action once per sequence of outcomes, depth first, and gives each run the
//              probability of its sequence. Cards equal in all but their uniqueId are one outcome
//              (the first of them, with their share), so drawing a card gives one run per distinct
//              card of the pile. It gives up (failed()) past maxRuns runs, past maxCalls calls in a
//              run and at a call it cannot list (a float, a long). A run it gave up in still ends:
//              its outcomes then come from a fixed generator.
//   sampling   runs the action `runs` times. Run j takes, at the i-th call of each kind (cards or
//              other calls), the outcome at u = (p(j) + offset) / runs of the call's distribution,
//              where the permutation p and the offset come from the seed, the kind and i (Latin
//              hypercube sampling): each call's outcomes spread evenly over the runs, and the hands
//              apart from the enemies' rolls. Calls it cannot list draw from the copy's own rng.
//
//   multiset   (listing, setMultisetDraws) consecutive card calls on one pile, a draw of several
//              cards, are listed in a canonical order only (each card not before the last one),
//              and the run's probability is multiplied by the number of orders of its cards
//              (exchangeability): each set of drawn cards is one run instead of up to 5! runs.
//              A run the canonical order rules out has probability 0. The caller turns it off
//              when a drawn card can change how many cards are drawn (Evolve, Fire Breathing).
//   grouped    (setGroupOutcomes) a monster's move roll lists one outcome per distinct result
//              (the moves its choice gives, with their chances), weighted by the rolls behind it.
//
// Neither reads the game's rng. The planner seeds the sampling and the copies' rngs from what the
// player sees, so a plan does not depend on the real future draws.

#ifndef STS_BOT_OUTCOMES_H
#define STS_BOT_OUTCOMES_H

#include <cstdint>
#include <vector>

#include "combat/BattleContext.h"
#include "game/Random.h"
#include "sim/search/Action.h"

namespace sts::bot {

    class OutcomeChooser final : public RandomChooser {
    public:
        void startListing(int maxRuns, int maxCalls);
        // After a listed run: move to the next sequence. False when there is none or listing failed.
        bool nextRun();
        void startSampling(std::uint64_t seed, int runs);
        void beginSample(int run);

        [[nodiscard]] bool failed() const { return fail; }
        [[nodiscard]] double probability() const;  // of the last listed run
        void setMultisetDraws(bool on) { multiset = on; }
        // A monster's move roll listed by the moves it gives (Monster::groupedRoll), and rolls
        // nothing reads as one outcome, instead of 100 raw values. Off by default.
        void setGroupOutcomes(bool on) { group = on; }
        [[nodiscard]] bool groupsOutcomes() const override { return group; }
        int chooseWeighted(const double *weights, int n) override;
        // Calls in the last run with more than one outcome (an unlisted call counts): none means
        // the action gives one outcome whatever the rng.
        [[nodiscard]] int branching() const { return branches; }

        int choose(int n) override;
        int chooseCard(const CardInstance *cards, int n) override;
        bool chooseBool(float chance) override;
        void unlisted() override;

    private:
        struct Option {
            int value;
            double weight;
        };
        struct Call {
            int first;      // its options in opts
            int count;
            int chosen;
        };
        // The options of a call are in `scratch`; returns the value taken.
        int pick(int kind);
        void closeBurst();                  // multiplies prob by the open burst's number of orders
        [[nodiscard]] double burstOrders() const;

        bool listing = true;
        bool fail = false;
        int maxRuns = 0;
        int maxCalls = 0;
        int runsDone = 0;
        std::vector<Option> scratch;
        std::vector<Option> opts;       // listing: the options of the calls on the path
        std::vector<Call> path;
        int depth = 0;                  // listed calls in this run
        int branches = 0;
        double prob = 1.0;
        std::uint64_t fallback = 0;     // listing gave up: the rest of the run comes from here
        std::uint64_t seed = 0;         // sampling
        int runs = 1;
        int run = 0;
        int kindCalls[2] = {0, 0};
        // Multiset draws: the open burst of card calls on one pile.
        bool multiset = false;
        bool group = false;
        bool zero = false;                  // a run the canonical order rules out
        bool burstOpen = false;
        const CardInstance *burstCards = nullptr;
        int burstN = 0;                     // n of the burst's last call
        int burstSize = 0;
        std::vector<int> burstRuns;         // how many of each card, in canonical order
        CardInstance burstLast{};
    };

    enum class OutcomeKind { SINGLE, LISTED, SAMPLED };

    // The outcomes of `action` from `state`, as the planner makes them with listed outcomes: one when
    // the action gives one whatever the rng (SINGLE); with `list` every outcome sequence with its
    // probability (LISTED), unless there are more than maxRuns or a call cannot be listed; else
    // `samples` Latin hypercube samples of weight 1 each (SAMPLED). Every random choice comes from
    // `seed`. The outcomes go to states[0, n) (their memory is reused) and weights[0, n); -> n.
    int makeOutcomes(OutcomeChooser &chooser, const BattleContext &state, const search::Action &action,
                     std::uint64_t seed, bool list, int maxRuns, int samples,
                     std::vector<BattleContext> &states, std::vector<double> &weights, OutcomeKind &kind);

    std::uint64_t splitmix64(std::uint64_t x);

    // Whether a drawn card can change what is drawn next (Evolve draws on a Status, Fire Breathing
    // can end the fight between draws): then multiset draws are off.
    bool drawOrderMatters(const BattleContext &bc);
}

#endif
