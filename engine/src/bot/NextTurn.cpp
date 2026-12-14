// sts-bot code, not part of Ziegler's fork (see NOTICE.md). See bot/NextTurn.h.

#include "bot/NextTurn.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <unordered_map>

#include "bot/Outcomes.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "sim/search/BattleSearcher.h"
#include "sim/search/SimpleAgent.h"

namespace sts::search {
    // Defined in BattleSearcher.cpp: hash of the gameplay state, ignoring the rng.
    std::size_t hashBattleState(const BattleContext &bc);
}

using namespace sts;
using namespace sts::bot;

namespace {
    constexpr std::uint64_t LIST_SALT = 0x6a09e667f3bcc909ULL;
    constexpr std::uint64_t ENEMY_SALT = 0xbb67ae8584caa73bULL;
    constexpr int MAX_CALLS = 64;       // random calls in one listed END_TURN (a draw is 5 to 10)
    constexpr float WON = 1000.f;

    // Next-turn states, equal ones merged (search hash, then equalForSearch: hand as a multiset,
    // the draw pile as the player's information set).
    struct Distinct {
        std::vector<BattleContext> states;
        std::vector<double> weights;
        std::unordered_map<std::size_t, std::vector<int>> byHash;
        void add(const BattleContext &s, double w) {
            const std::size_t h = search::hashBattleState(s);
            auto &bucket = byHash[h];
            for (const int i : bucket) {
                if (states[static_cast<std::size_t>(i)].equalForSearch(s)) {
                    weights[static_cast<std::size_t>(i)] += w;
                    return;
                }
            }
            bucket.push_back(static_cast<int>(states.size()));
            states.push_back(s);
            weights.push_back(w);
        }
        void clear() {
            states.clear();
            weights.clear();
            byHash.clear();
        }
    };

    constexpr std::uint64_t FINISH_SALT = 0x3c6ef372fe94f82bULL;

    // A state the planner did not expand, played on to the end of its turn by Ziegler's simple policy (the
    // move that would end the turn is not made), on a copy whose rng comes from the visible state.
    BattleContext finishTurn(const BattleContext &x, std::uint64_t seed) {
        BattleContext c = x;
        const std::uint64_t s = splitmix64(static_cast<std::uint64_t>(search::hashBattleState(x)) ^ seed ^ FINISH_SALT);
        c.rng = Random(s);
        search::SimpleAgent agent(false, s);
        const int turn = c.turn;
        for (int steps = 0; steps < 300 && c.outcome == Outcome::UNDECIDED && c.turn == turn; ++steps) {
            search::Action a;
            if (c.inputState == InputState::CARD_SELECT) {
                a = agent.chooseBattleCardSelect(c);
            } else if (c.inputState == InputState::PLAYER_NORMAL) {
                a = agent.chooseBattleCardPlay(c);
                if (a.getActionType() == search::ActionType::END_TURN) {
                    break;
                }
            } else {
                break;
            }
            a.execute(c);
        }
        return c;
    }

    // HP taken from the enemies alive at the turn's start (a dead, escaped or half-dead enemy has 0).
    int damageDealt(const BattleContext &start, const BattleContext &x) {
        int dealt = 0;
        const int n = std::min(start.monsters.monsterCount, x.monsters.monsterCount);
        for (int i = 0; i < n; ++i) {
            const auto &a = start.monsters.arr[i];
            if (a.isDeadOrEscaped() || a.isHalfDead()) {
                continue;
            }
            const auto &b = x.monsters.arr[i];
            const int after = (b.isDeadOrEscaped() || b.isHalfDead()) ? 0 : std::max(0, b.curHp);
            dealt += std::max(0, std::max(0, a.curHp) - after);
        }
        return dealt;
    }

    // The leaf value of a state the next turn's plan can end in, for one objective (NextTurn.h).
    // The enemy turn after it is estimated from the intents against the block, which is cheap
    // enough for every leaf; the strategy's ends get the enemy turn played (endOf).
    float leafValue(int objective, const BattleContext &start, const BattleContext &x) {
        if (x.outcome == Outcome::PLAYER_VICTORY) {
            return WON + static_cast<float>(x.player.curHp);
        }
        if (x.outcome == Outcome::PLAYER_LOSS) {
            return -WON;
        }
        const float dealt = static_cast<float>(damageDealt(start, x));
        int lost = std::max(0, start.player.curHp - x.player.curHp);
        if (x.turn == start.turn) {     // a turn that ended by itself has its enemy turn in curHp
            lost += std::max(0, incomingDamage(x) - x.player.block);
        }
        const float loss = static_cast<float>(lost);
        switch (objective) {
            case NT_DEFEND:
                return -loss + 0.01f * dealt;
            case NT_ATTACK:
                return dealt - 0.001f * loss;
            default:
                return dealt - 2.f * loss;
        }
    }

    struct TurnEnd {
        int block = 0;
        int dealt = 0;
        int lost = 0;       // HP lost in the turn and in the enemy turn after it
        int energy = 0;
        bool won = false;
        bool lost_fight = false;
    };

    // Where a strategy ends, measured. The enemy turn after a line that ends the turn is played once
    // on a copy whose rng comes from the visible state (the enemies' intents are known; what they
    // roll for later turns does not matter here).
    TurnEnd endOf(const BattleContext &start, const BattleContext &x, TurnPlanner::LeafHow how, std::uint64_t seed) {
        TurnEnd e;
        e.block = x.player.block;
        e.dealt = damageDealt(start, x);
        e.energy = x.player.energy;
        e.lost = std::max(0, start.player.curHp - x.player.curHp);
        if (x.outcome == Outcome::PLAYER_VICTORY) {
            e.won = true;
            return e;
        }
        if (x.outcome == Outcome::PLAYER_LOSS) {
            e.lost_fight = true;
            e.lost = std::max(0, start.player.curHp);
            return e;
        }
        if (x.turn != start.turn) {
            return e;           // the turn ended by itself (Time Eater): its enemy turn is in curHp
        }
        if (how != TurnPlanner::LEAF_END && x.inputState != InputState::PLAYER_NORMAL) {
            e.lost += std::max(0, incomingDamage(x) - x.player.block);  // a state mid-choice: estimate
            return e;
        }
        BattleContext c = x;
        c.rng = Random(splitmix64(static_cast<std::uint64_t>(search::hashBattleState(x)) ^ seed));
        search::Action(search::ActionType::END_TURN).execute(c);
        if (c.outcome == Outcome::PLAYER_LOSS) {
            e.lost_fight = true;
            e.lost += std::max(0, x.player.curHp);
        } else {
            e.lost += std::max(0, x.player.curHp - c.player.curHp);
            e.won = c.outcome == Outcome::PLAYER_VICTORY;
        }
        return e;
    }
}

int sts::bot::incomingDamage(const BattleContext &bc) {
    int incoming = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isDeadOrEscaped() || m.isHalfDead()) {
            continue;
        }
        DamageInfo d;
        if (m.pendingMoveRolls > 0) {
            d = {5 * bc.gameContext->act, 1};
        } else {
            d = m.getMoveBaseDamage(bc);
            d.damage = m.calculateDamageToPlayer(bc, d.damage);
        }
        incoming += d.damage * d.attackCount;
    }
    return incoming;
}

void sts::bot::nextTurnDistribution(const BattleContext &endState, const NextTurnConfig &cfg, NextTurnResult &out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int nb = cfg.maxBlock + 1;
    const int nd = cfg.maxDamage + 1;
    const int nh = cfg.maxHpLoss + 1;
    const int ne = cfg.maxEnergy + 1;
    out = NextTurnResult{};
    out.block.assign(static_cast<std::size_t>(NT_OBJECTIVES * nb), 0.0);
    out.damage.assign(static_cast<std::size_t>(NT_OBJECTIVES * nd), 0.0);
    out.hpLoss.assign(static_cast<std::size_t>(NT_OBJECTIVES * nh), 0.0);
    out.energy.assign(static_cast<std::size_t>(NT_OBJECTIVES * ne), 0.0);
    out.won.assign(NT_OBJECTIVES, 0.0);
    out.lost.assign(NT_OBJECTIVES, 0.0);
    if (endState.outcome != Outcome::UNDECIDED || endState.inputState != InputState::PLAYER_NORMAL) {
        out.valid = false;  // END_TURN is not a move here
        return;
    }

    // 1. The end of the turn, the enemy turn and the next draw: every outcome, or samples.
    const std::uint64_t seed = splitmix64(static_cast<std::uint64_t>(search::hashBattleState(endState)) ^ cfg.seed
                                          ^ LIST_SALT);
    const search::Action endTurn(search::ActionType::END_TURN);
    OutcomeChooser chooser;
    chooser.setMultisetDraws(cfg.multisetDraws && !drawOrderMatters(endState));
    chooser.setGroupOutcomes(cfg.groupRolls);
    Distinct starts;
    BattleContext scratch;
    auto run = [&](std::uint64_t rngSeed) {
        scratch = endState;
        const Random parentRng = scratch.rng;
        scratch.rng = Random(rngSeed);
        scratch.rng.chooser = &chooser;
        endTurn.execute(scratch);
        scratch.rng = parentRng;    // drops the chooser; the rng is no part of a state's identity
    };
    bool listed = false;
    if (cfg.samples <= 0) {
        listed = true;
        int runs = 0;
        chooser.startListing(cfg.maxRuns, MAX_CALLS);
        do {
            run(splitmix64(seed ^ 2));
            if (chooser.failed()) {
                listed = false;
                break;
            }
            const double p = chooser.probability();
            if (p > 0.0) {
                starts.add(scratch, p);
            }
            ++runs;
        } while (chooser.nextRun());
        listed = listed && !chooser.failed();
        if (listed) {
            out.runs = runs;
        }
    }
    if (!listed) {
        starts.clear();
        const int samples = std::max(1, cfg.samples > 0 ? cfg.samples : cfg.fallbackSamples);
        chooser.startSampling(seed, samples);
        for (int j = 0; j < samples; ++j) {
            chooser.beginSample(j);
            run(splitmix64(seed ^ (static_cast<std::uint64_t>(j) + 1)));
            starts.add(scratch, 1.0);
        }
        out.runs = samples;
    }
    out.listed = listed;
    out.starts = static_cast<int>(starts.states.size());
    double total = 0.0;
    for (const double w : starts.weights) {
        total += w;
    }

    // 2. Each next-turn state planned to the end of that turn, once per objective's strategy.
    PlannerConfig pc;
    pc.customLeaves = true;
    pc.chanceMode = 1;
    pc.multisetDraws = cfg.multisetDraws;
    pc.groupRolls = cfg.groupRolls;
    pc.maxNodes = cfg.maxNodes;
    pc.maxTotalNodes = cfg.maxTotalNodes;
    pc.maxOutcomes = cfg.maxOutcomes;
    pc.maxChanceDepth = cfg.maxChanceDepth;
    pc.chanceSamples = cfg.chanceSamples;
    pc.potionDepth = cfg.potions ? 0 : -1;
    pc.seed = cfg.seed;
    TurnPlanner planner(pc);
    std::vector<TurnPlanner::Terminal> terms;
    std::vector<TurnEnd> ends;
    std::vector<char> measured;
    std::vector<int> finishedAt;                // per node: its finished state in finishedStates, or -1
    std::deque<BattleContext> finishedStates;   // a deque: references to it stay valid as it grows
    const std::uint64_t enemySeed = seed ^ ENEMY_SALT;

    for (std::size_t i = 0; i < starts.states.size(); ++i) {
        const BattleContext &start = starts.states[i];
        const double p = starts.weights[i] / total;
        if (start.outcome != Outcome::UNDECIDED) {
            (start.outcome == Outcome::PLAYER_VICTORY ? out.endedWon : out.endedLost) += p;
            continue;
        }
        planner.plan(start);
        ++out.plans;
        out.nodes += planner.stats().nodes;
        out.leaves += planner.stats().leaves;
        measured.assign(static_cast<std::size_t>(planner.nodeCount()), 0);
        ends.resize(static_cast<std::size_t>(planner.nodeCount()));
        finishedAt.assign(static_cast<std::size_t>(planner.nodeCount()), -1);
        finishedStates.clear();
        // The state a leaf stands for: an unexpanded state of this turn finished by the simple policy (once).
        auto standsFor = [&](int node, const BattleContext &x, TurnPlanner::LeafHow how) -> const BattleContext & {
            if (!cfg.finishCut || how != TurnPlanner::LEAF_CUT || x.outcome != Outcome::UNDECIDED || x.turn != start.turn) {
                return x;
            }
            int &at = finishedAt[static_cast<std::size_t>(node)];
            if (at < 0) {
                at = static_cast<int>(finishedStates.size());
                finishedStates.push_back(finishTurn(x, enemySeed));
                ++out.finished;
            }
            return finishedStates[static_cast<std::size_t>(at)];
        };
        for (int o = 0; o < NT_OBJECTIVES; ++o) {
            planner.valueLeaves([&](int node, const BattleContext &x, TurnPlanner::LeafHow how) {
                return leafValue(o, start, standsFor(node, x, how));
            });
            planner.strategyTerminals(terms);
            for (const auto &t : terms) {
                const auto k = static_cast<std::size_t>(t.node);
                if (!measured[k]) {
                    const BattleContext &x = planner.nodeState(t.node);
                    const BattleContext &y = standsFor(t.node, x, t.how);
                    ends[k] = endOf(start, y, &y == &x ? t.how : TurnPlanner::LEAF_END, enemySeed);
                    measured[k] = 1;
                }
                const TurnEnd &e = ends[k];
                const double q = p * t.probability;
                const auto row = static_cast<std::size_t>(o);
                out.block[row * nb + static_cast<std::size_t>(std::clamp(e.block, 0, cfg.maxBlock))] += q;
                out.damage[row * nd + static_cast<std::size_t>(std::clamp(e.dealt, 0, cfg.maxDamage))] += q;
                out.hpLoss[row * nh + static_cast<std::size_t>(std::clamp(e.lost, 0, cfg.maxHpLoss))] += q;
                out.energy[row * ne + static_cast<std::size_t>(std::clamp(e.energy, 0, cfg.maxEnergy))] += q;
                if (e.won) {
                    out.won[row] += q;
                }
                if (e.lost_fight) {
                    out.lost[row] += q;
                }
                ++out.terminals;
                if (t.how == TurnPlanner::LEAF_CUT) {
                    ++out.cut;
                    out.cutMass += q / static_cast<double>(NT_OBJECTIVES);
                }
            }
        }
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
