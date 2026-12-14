// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// A rollout policy that plans every turn (PLAN.md 14.2, part 10, the user's request of 2026-11-17 23:40: how much
// better rollouts can give): at a player decision of a rollout the turn planner (bot/TurnPlanner.h) lists the lines of
// play to the end of the turn, values each end with a one-turn objective, and the policy plays the best line. It is
// followed while the rollout stays on it (the search hash of each state matches); after a random move that lands
// elsewhere, at a cut leaf or at the next turn it plans again.
//
// The objective of a turn's end, in HP units: the HP taken from the enemies alive at the plan's start, minus lossWeight
// times the HP lost (in the turn, and in the enemy turn after it as the enemies' intents against the block), plus small
// prices for what pays later: strength and dexterity gained, power cards played. A won fight is worth 1000 plus the HP
// left, a lost one -1000. Tactics within the turn are exact (sequencing, energy, targets, draws as sampled by the
// planner); what pays only after the turn is guessed by those prices, so the policy can still undervalue setup.
//
// Search (sim/search/BattleSearcher.h, rolloutPolicy): off unless set; the bindings set it per searcher
// (sts.bot.set_planner_rollouts). A rollout's randomness stays the rollout's own (reseeded), so nothing reads the
// game's rng.

#ifndef STS_BOT_PLANNERROLLOUT_H
#define STS_BOT_PLANNERROLLOUT_H

#include <cstddef>
#include <utility>
#include <vector>

#include "bot/TurnPlanner.h"
#include "combat/BattleContext.h"
#include "sim/search/Action.h"

namespace sts::bot {

    struct PlannerRolloutConfig {
        int maxNodes = 200;          // decision states expanded per plan
        int maxTotalNodes = 1000;
        int chanceSamples = 1;       // outcomes sampled for a random move inside the turn
        int maxChanceDepth = 1;      // random moves on one line before the line becomes a leaf
        bool potions = false;        // may the plan drink potions (off: SimpleAgent's rollouts do not either)
        float lossWeight = 2.f;      // per HP lost
        float strengthWeight = 4.f;  // per strength gained in the turn
        float dexterityWeight = 3.f; // per dexterity gained
        float powerWeight = 8.f;     // per power card played
        // Critical turns only: SimpleAgent (with the fight's tuned table) decides, except when its turn may end the
        // fight. A turn is critical when the enemies' intents beat the block by the player's HP or more (the plan
        // looks for the line that lives), or when the enemies' HP and block add up to winGate or less (the plan looks
        // for a line that wins this turn and is followed only if it finds one). A line once planned is followed
        // while the rollout stays on it.
        bool criticalOnly = false;
        int winGate = 40;
    };

    struct PlannerRolloutStats {
        long long plans = 0;         // turn plans made
        long long followed = 0;      // moves taken from a line already planned
        long long nodes = 0;         // decision states of all plans
        long long fallbacks = 0;     // decisions left to SimpleAgent (the plan had no move)
        long long critical = 0;      // criticalOnly: decisions that passed a gate
        long long noWin = 0;         // of them, win checks without a winning line
    };

    class PlannerRollout {
    public:
        explicit PlannerRollout(const PlannerRolloutConfig &cfg = {});
        // A move for a player decision (PLAYER_NORMAL; card choices stay SimpleAgent's); false: let SimpleAgent decide.
        bool choose(const BattleContext &bc, search::Action &out);
        [[nodiscard]] const PlannerRolloutStats &stats() const { return st; }
        [[nodiscard]] const PlannerRolloutConfig &config() const { return cfg; }

    private:
        PlannerRolloutConfig cfg;
        TurnPlanner planner;
        std::vector<std::pair<std::size_t, search::Action>> line;  // (search hash before the move, the move)
        std::size_t pos = 0;
        PlannerRolloutStats st;
    };

    // The objective of a turn's end x planned from start (the comment above), for tests.
    float plannerRolloutValue(const PlannerRolloutConfig &cfg, const BattleContext &start, const BattleContext &x);
}

#endif
