//
// Created by keega on 9/27/2021.
//

#ifndef STS_LIGHTSPEED_SIMPLEAGENT_H
#define STS_LIGHTSPEED_SIMPLEAGENT_H

#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "game/GameAction.h"

namespace sts::search {

    // A deck's own play priorities (scripts/deck_policy.py): for this thread, in place of the fixed
    // table and of STS_BLOCK_OFFSET. Null, the default: the fixed table.
    struct PlayPolicy {
        int cardPlay[372];
        int blockOffset;
        // Two tables (PLAN.md 14.2, "Testy propozycji z przeglądu sieci walki"): with calm set, a turn in which no
        // enemy attacks plays by cardPlayCalm, a turn under attack by cardPlay.
        bool calm = false;
        int cardPlayCalm[372];
    };
    extern thread_local const PlayPolicy *threadPlayPolicy;
    void defaultPlayPriorities(int out[372]);
    // The rollout rules for boss and act 4 elite powers (bit mask, STS_BOSS_RULES in SimpleAgent.cpp; 0 by default):
    // the process's setting, for tests that compare masks on the same states (scripts/rollout_bias.py).
    void setRolloutBossRules(int mask);
    int rolloutBossRulesMask();

    // A learnt linear rollout policy (scripts/rollout_policy.py): each playable card and END_TURN gets the
    // sum of the weights of its features (linearRolloutFeatures), the highest plays. Off (nullptr) by
    // default; the rollouts then play SimpleAgent's heuristic bit for bit as before.
    constexpr int LINEAR_ROLLOUT_FEATURES = 17253;  // the first 792 are the first layout (lr0), 9054 the second (lr1)
    struct LinearRolloutPolicy {
        std::vector<float> w;   // LINEAR_ROLLOUT_FEATURES weights
        // Optional tables per turn of the fight (rollout_policy.py --per-turn, lr0t): byTurn[b] plays from turn
        // turnFirst[b] (ascending) on; before the first bucket, and with none, w plays.
        std::vector<std::vector<float>> byTurn;
        std::vector<int> turnFirst;
        const float *weightsAt(int turn) const {
            for (int b = static_cast<int>(turnFirst.size()) - 1; b >= 0; --b) {
                if (turn >= turnFirst[b]) return byTurn[b].data();
            }
            return w.data();
        }
    };
    extern const LinearRolloutPolicy *linearRolloutPolicy;
    using LinearRow = fixed_list<std::pair<short, float>, 64>;

    struct FastRng {
        using result_type = std::uint64_t;
        std::uint64_t s = 0x9E3779B97F4A7C15ULL;
        FastRng() = default;
        explicit FastRng(std::uint64_t seedVal) { seed(seedVal); }
        void seed(std::uint64_t x) {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            s = x ^ (x >> 31);
            if (s == 0) s = 0x9E3779B97F4A7C15ULL;
        }
        std::uint64_t operator()() {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            return s * 0x2545F4914F6CDD1DULL;
        }
        int nextIndex(int n) {
            return static_cast<int>((static_cast<std::uint64_t>(static_cast<std::uint32_t>((*this)() >> 32))
                                     * static_cast<std::uint32_t>(n)) >> 32);
        }
        static constexpr std::uint64_t min() { return 0; }
        static constexpr std::uint64_t max() { return ~std::uint64_t{0}; }
    };

    struct SimpleAgent {

        std::vector<int> actionHistory;

        fixed_list<int,16> mapPath;

        bool print = false;
        bool randomize = false;
        // The rollout potion policy (choosePotionAction): -1 = STS_ROLLOUT_POTION_MODE (the process's setting),
        // 0-4 = that mode for this agent (BattleSearcher sets it from EvalWeights::rolloutPotionMode).
        int potionMode = -1;
        FastRng rng;

        SimpleAgent();
        SimpleAgent(bool randomizeMode, std::uint64_t seed = 0);

        [[nodiscard]] int getIncomingDamage(const BattleContext &bc) const;

        void playout(GameContext &gc);

        void takeAction(GameContext &gc, GameAction a);
        void takeAction(BattleContext &bc, Action a);
        void playoutBattle(BattleContext &bc);

        Action chooseBattleCardPlay(BattleContext &bc);
        Action chooseBattleCardPlaySimple(BattleContext &bc);
        // The candidates of a PLAYER_NORMAL decision (hand indices, -1 for END_TURN) and their features,
        // with simple (SimpleAgent's own pick) marked; what the linear policy scores and the learner sees.
        void linearRolloutRows(BattleContext &bc, const Action &simple, fixed_list<int,11> &cands,
                               std::vector<LinearRow> &rows);
        template <class Emit>
        void linearFeatures(BattleContext &bc, const Action &simple, fixed_list<int,11> &cands, Emit &&emit);
        int cardTarget(const BattleContext &bc, int handIdx);
        Action chooseBattleCardSelect(BattleContext &bc);

        void stepOutOfCombat(GameContext &gc);
        void stepEventScreen(sts::GameContext &gc);
        void stepRestScreen(GameContext &gc);
        void stepRewardsScreen(GameContext &gc);
        void stepCardReward(GameContext &gc);
        void stepShopScreen(GameContext &gc);

        bool playPotion(BattleContext &bc);
        // MCTS-rollout potion policy (STS_ROLLOUT_POTION_MODE). Returns true and fills outAction
        // if the rollout should drink a potion at this decision point. 0 = never (default),
        // 1 = dump at rollout start in boss fights, 2 = always dump, 3 = heuristic opportune timing.
        bool choosePotionAction(const BattleContext &bc, Action &outAction);
        bool chooseOpportunePotionAction(const BattleContext &bc, Action &outAction);
        static fixed_list<int,16> getBestMapPathForWeights(const Map &m, const int *weights);
        static void runAgentsMt(int threadCount, std::uint64_t startSeed, int playoutCount, bool print);
    };

}

#endif //STS_LIGHTSPEED_SIMPLEAGENT_H
