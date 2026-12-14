// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// Turn-level MCTS of the turn planner (PLAN.md 5.1, MCTS for bosses). How it works is at the top of
// bot/TurnPlanner.h; it reuses the deeper search's second planner, its row sink and saved plans.

#include "bot/TurnPlanner.h"
#include "sim/search/SimpleAgent.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace sts;
using namespace sts::bot;

namespace sts::search {
    // Defined in BattleSearcher.cpp: hash of the gameplay state, ignoring the rng.
    std::size_t hashBattleState(const BattleContext &bc);
}

namespace {
    // The mix of TurnPlanner.cpp.
    std::uint64_t splitmix(std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Keeps the seeds of the tree's samples apart from those of deepen() and the chance actions.
    constexpr std::uint64_t MCTS_SALT = 0x510e527fade682d1ULL;
    constexpr std::uint64_t ROLLOUT_SALT = 0x9b05688c2b3e6c1fULL;
    // A rollout still going after this many actions counts as lost (an endless fight).
    constexpr int MAX_ROLLOUT_ACTIONS = 4000;
    constexpr std::size_t KEEP_PLACES = 1 << 16;

    float median(std::vector<float> &v) {
        if (v.empty()) {
            return 0.f;
        }
        std::sort(v.begin(), v.end());
        const std::size_t m = v.size();
        return m % 2 ? v[m / 2] : 0.5f * (v[m / 2 - 1] + v[m / 2]);
    }
}

void TurnPlanner::mctsClear(bool release) {
    if (release) {
        std::vector<MctsDecision>().swap(mDecisions);
        std::vector<MctsChance>().swap(mChances);
    } else {
        mDecisions.clear();
        mChances.clear();
    }
    mRootChance.clear(KEEP_PLACES);
    mTurn = -1;
}

int TurnPlanner::mctsValued(const MctsConfig &mc, int chunkRows, const RowValues &evaluate) {
    if (chunkRows <= 0) {
        throw std::invalid_argument("TurnPlanner::mctsValued: chunkRows must be positive");
    }
    if (mc.sims < 1 || mc.candidates < 2 || mc.depth < 1 || mc.children < 1 || mc.draws < 1) {
        throw std::invalid_argument("TurnPlanner::mctsValued: sims, depth, children and draws must be "
                                    "positive and candidates at least 2");
    }
    const auto start = std::chrono::steady_clock::now();
    // deepen()'s lines of this plan are gone, and set_deep_values() has nothing to take.
    deepLines.clear();
    deepDraws.clear();
    savedUsed = 0;
    deepApplied = true;
    tgt.clear();
    dst = DeepStats{};
    mst = MctsStats{};
    mRootLines.clear();
    deep.rows.clear();
    deep.rowByKey.clear(KEEP_PLACES);
    deep.flushed = 0;
    deep.values.clear();
    deep.chunk = chunkRows;
    deep.evaluate = &evaluate;
    if (nodes.empty()) {
        return 0;
    }
    if (mTurn != rootTurn) {
        // A new turn: a new tree, and seeds from what the player sees (the search hash leaves out the rng).
        mctsClear(false);
        mTurn = rootTurn;
        mSeed = splitmix(static_cast<std::uint64_t>(search::hashBattleState(nodes[0].state))
                         ^ splitmix(cfg.seed ^ MCTS_SALT));
    }
    // The distinct end-of-turn states (equal network inputs share a slot), best first.
    std::vector<std::pair<float, int>> cand;
    std::vector<std::uint8_t> taken(slots.size(), 0);
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        const int s = nodes[i].endSlot;
        if (s >= 0 && !taken[s]) {
            taken[s] = 1;
            cand.emplace_back(slots[s].value, i);
        }
    }
    if (cand.size() < 2) {
        deep.evaluate = nullptr;
        return 0;
    }
    const int m = std::min(mc.candidates, static_cast<int>(cand.size()));
    std::partial_sort(cand.begin(), cand.begin() + m, cand.end(), [](const auto &a, const auto &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (!inner) {
        inner = std::make_unique<TurnPlanner>(innerCfg);
    }
    std::vector<int> arms(static_cast<std::size_t>(m));
    for (int c = 0; c < m; ++c) {
        const int ni = cand[c].second;
        const std::uint64_t key = slots[nodes[ni].endSlot].key;
        if (const int *known = mRootChance.find(key)) {
            arms[c] = *known;
        } else {
            arms[c] = mctsChance(nodes[ni].state, 1);
            mRootChance.set(key, arms[c]);
        }
        mRootLines.push_back({key, cand[c].first, cand[c].first, 0});
    }
    mst.candidates = m;

    // Sequential halving: rounds of equal shares for the arms still in, the better half going on.
    // The shares are visit targets, so arms visited at an earlier decision of the turn need fewer.
    int rounds = 1;
    while ((1 << rounds) < m) {
        ++rounds;
    }
    std::vector<int> alive(static_cast<std::size_t>(m));
    std::iota(alive.begin(), alive.end(), 0);
    int target = 0;
    for (int r = 0; r < rounds && !mst.timedOut; ++r) {
        target += std::max(1, mc.sims / (rounds * static_cast<int>(alive.size())));
        for (int a : alive) {
            while (mChances[arms[a]].visits < target) {
                if (mc.maxSeconds > 0.0
                    && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > mc.maxSeconds) {
                    mst.timedOut = true;
                    break;
                }
                mctsSimulate(arms[a], mc);
                ++mst.sims;
            }
            if (mst.timedOut) {
                break;
            }
        }
        if (r + 1 < rounds) {
            // Ties keep the network's order.
            std::stable_sort(alive.begin(), alive.end(), [&](int a, int b) {
                return mChances[arms[a]].value > mChances[arms[b]].value;
            });
            alive.resize((alive.size() + 1) / 2);
        }
    }

    // The root's end-of-turn states the race valued take the tree's values, the other leaves move
    // by the median gap (as in deepen()), and the root is backed up again.
    std::vector<float> gaps;
    std::vector<std::uint8_t> searched(slots.size(), 0);
    for (int c = 0; c < m; ++c) {
        const MctsChance &ch = mChances[arms[c]];
        mRootLines[c].visits = ch.visits;
        if (ch.visits > 0) {
            mRootLines[c].tree = ch.value;
            gaps.push_back(ch.value - cand[c].first);
        }
    }
    const float shift = median(gaps);
    for (int c = 0; c < m; ++c) {
        const int s = nodes[cand[c].second].endSlot;
        if (mRootLines[c].visits > 0) {
            searched[s] = 1;
            slots[s].value = mRootLines[c].tree;
        }
    }
    for (std::size_t s = 0; s < slots.size(); ++s) {
        if (!searched[s] && !slots[s].exact) {
            slots[s].value += shift;
        }
    }
    backupRoot();

    deep.evaluate = nullptr;
    mst.shift = shift;
    mst.pending = deep.flushed;
    mst.decisionNodes = static_cast<int>(mDecisions.size());
    mst.chanceNodes = static_cast<int>(mChances.size());
    for (const auto &d : mDecisions) {
        mst.maxDepth = std::max(mst.maxDepth, d.depth);
    }
    // What NetBattle counts for every deepened decision.
    dst.lines = m;
    dst.draws = mst.samples;
    dst.exact = mst.exact;
    dst.plans = mst.plans;
    dst.nodes = mst.nodes;
    dst.pending = mst.pending;
    dst.shift = shift;
    return mst.pending;
}

int TurnPlanner::mctsChance(const BattleContext &state, int depth) {
    MctsChance ch;
    ch.state = state;
    ch.depth = depth;
    mChances.push_back(std::move(ch));
    return static_cast<int>(mChances.size()) - 1;
}

void TurnPlanner::mctsSimulate(int chance, const MctsConfig &mc) {
    // Down from a root arm to the first new decision node (planned), the end of the fight or the
    // last turn; then every node on the way takes its new value, bottom up.
    std::vector<std::pair<bool, int>> path;     // (decision node?, index)
    int c = chance;
    while (true) {
        path.emplace_back(false, c);
        MctsChance *ch = &mChances[c];
        ++ch->visits;
        // Outcomes at the last turn cannot be gone on from, so each visit there takes a new sample.
        const bool last = ch->depth >= mc.depth;
        const int allowed = std::clamp(
            last ? ch->visits : static_cast<int>(std::ceil(std::pow(static_cast<double>(ch->visits), mc.widen) - 1e-9)),
            1, mc.draws);
        int next = -1;
        if (ch->samples < allowed) {
            // The end of the turn, the enemy turn and the next draw, on a copy with a fresh rng. Sample
            // k of every chance node at one depth has the same seed: lines are compared on the same rolls.
            const int k = ch->samples++;
            ++mst.samples;
            BattleContext s = ch->state;
            s.rng = Random(static_cast<std::int64_t>(splitmix(mSeed ^ splitmix(static_cast<std::uint64_t>(ch->depth)))
                                                     + static_cast<std::uint64_t>(k)));
            search::Action(search::ActionType::END_TURN).execute(s);
            if (s.outcome == Outcome::UNDECIDED && s.inputState == InputState::CARD_SELECT
                && s.cardSelectInfo.cardSelectTask == CardSelectTask::CODEX) {
                // Nilry's Codex: skipped as in deepen(), or the next turn would be just that choice.
                search::Action(search::ActionType::SINGLE_CARD_SELECT, 3).execute(s);
            }
            if (s.outcome != Outcome::UNDECIDED) {
                ++mst.exact;
                const float v = s.outcome == Outcome::PLAYER_VICTORY ? wonValue(s) : 0.f;
                auto same = std::find_if(ch->outcomes.begin(), ch->outcomes.end(), [v](const MctsOutcome &o) {
                    return o.decision < 0 && o.exact == v;
                });
                if (same != ch->outcomes.end()) {
                    same->weight += 1.f;
                    ++same->visits;
                } else {
                    ch->outcomes.push_back({-1, v, 1.f, 1});
                }
                break;
            }
            const std::size_t h = search::hashBattleState(s);
            for (int o = 0; o < static_cast<int>(ch->outcomes.size()); ++o) {
                const int d = ch->outcomes[o].decision;
                if (d >= 0 && mDecisions[d].hash == h && mDecisions[d].root.equalForSearch(s)) {
                    next = o;
                    break;
                }
            }
            if (next < 0) {
                const int d = mctsPlan(std::move(s), ch->depth, mc);
                ch = &mChances[c];
                ch->outcomes.push_back({d, 0.f, 1.f, 1});
                path.emplace_back(true, d);
                break;
            }
            ch->outcomes[next].weight += 1.f;
        } else {
            // The outcome visited least for its weight.
            float best = std::numeric_limits<float>::infinity();
            for (int o = 0; o < static_cast<int>(ch->outcomes.size()); ++o) {
                const float load = static_cast<float>(ch->outcomes[o].visits) / ch->outcomes[o].weight;
                if (load < best) {
                    best = load;
                    next = o;
                }
            }
        }
        MctsOutcome &out = ch->outcomes[next];
        ++out.visits;
        if (out.decision < 0) {
            break;
        }
        const int di = out.decision;
        path.emplace_back(true, di);
        MctsDecision &dn = mDecisions[di];
        ++dn.visits;
        if (dn.depth >= mc.depth || dn.children.empty()) {
            break;
        }
        // UCB among the best ceil(sqrt(N)) children, on values scaled to 0..1 within the node (at
        // least 1 HP unit apart); a child not searched yet counts with its rollouts' mix or else
        // its shifted network value.
        const int open = std::min(static_cast<int>(dn.children.size()),
                                  static_cast<int>(std::ceil(std::sqrt(static_cast<double>(dn.visits)) - 1e-9)));
        std::vector<float> q(static_cast<std::size_t>(open));
        float lo = std::numeric_limits<float>::infinity();
        float hi = -lo;
        for (int k = 0; k < open; ++k) {
            const MctsChild &kid = dn.children[k];
            q[k] = kid.chance >= 0 && mChances[kid.chance].visits > 0 ? mChances[kid.chance].value
                   : kid.rolled ? kid.mixed : kid.net + dn.shift;
            lo = std::min(lo, q[k]);
            hi = std::max(hi, q[k]);
        }
        const float range = std::max(hi - lo, 1.f);
        const double logN = std::log(static_cast<double>(dn.visits));
        int pick = 0;
        double bestScore = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < open; ++k) {
            const int n = dn.children[k].chance >= 0 ? mChances[dn.children[k].chance].visits : 0;
            const double score = (q[k] - lo) / range + mc.explore * std::sqrt(logN / (n + 1));
            if (score > bestScore) {
                bestScore = score;
                pick = k;
            }
        }
        if (dn.children[pick].chance < 0) {
            const int made = mctsChance(dn.childStates[pick], dn.depth + 1);
            mDecisions[di].children[pick].chance = made;
        }
        c = mDecisions[di].children[pick].chance;
    }
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        if (it->first) {
            mctsDecisionValue(mDecisions[it->second]);
            continue;
        }
        MctsChance &ch = mChances[it->second];
        double sum = 0.0;
        double weight = 0.0;
        for (const auto &o : ch.outcomes) {
            sum += o.weight * (o.decision >= 0 ? mDecisions[o.decision].value : o.exact);
            weight += o.weight;
        }
        ch.value = weight > 0.0 ? static_cast<float>(sum / weight) : 0.f;
    }
}

int TurnPlanner::mctsPlan(BattleContext &&state, int depth, const MctsConfig &mc) {
    // The leaves get their rows in `deep`, shared with this call's earlier plans, and are valued
    // at once: the tree backs the plan up before the next simulation.
    inner->cfg = depth <= 1 ? innerCfg : farCfg;
    inner->build(state, deep.rows, 0, &deep);
    deep.flush();
    ++mst.plans;
    mst.nodes += inner->st.nodes;

    MctsDecision d;
    d.depth = depth;
    d.visits = 1;
    d.hash = search::hashBattleState(state);
    SavedPlan &sp = d.plan;
    sp.nodes.resize(inner->nodes.size());
    for (std::size_t i = 0; i < inner->nodes.size(); ++i) {
        const Node &n = inner->nodes[i];
        sp.nodes[i] = SavedPlan::Lite{n.firstEdge, n.edgeCount, n.endSlot, n.leafSlot, 0.f, 0};
    }
    sp.edges.assign(inner->edges.begin(), inner->edges.end());
    sp.outcomes.assign(inner->outcomes.begin(), inner->outcomes.end());
    sp.slots.assign(inner->slots.begin(), inner->slots.end());
    d.base.resize(sp.slots.size());
    for (std::size_t s = 0; s < sp.slots.size(); ++s) {
        Slot &slot = sp.slots[s];
        if (slot.pendingRow >= 0) {
            slot.value = deep.values[slot.pendingRow];
            // Later plans find them cached, and so does the real next turn when it matches.
            inner->cache.set(slot.key, slot.value);
            cache.set(slot.key, slot.value);
        }
        d.base[s] = slot.value;
    }
    // The children: the plan's best distinct end-of-turn states, with their states kept.
    std::vector<std::pair<float, int>> ends;
    std::vector<std::uint8_t> taken(sp.slots.size(), 0);
    for (int i = 0; i < static_cast<int>(inner->nodes.size()); ++i) {
        const int s = inner->nodes[i].endSlot;
        if (s >= 0 && !taken[s]) {
            taken[s] = 1;
            ends.emplace_back(d.base[s], i);
        }
    }
    const int k = std::min(mc.children, static_cast<int>(ends.size()));
    std::partial_sort(ends.begin(), ends.begin() + k, ends.end(), [](const auto &a, const auto &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (int i = 0; i < k; ++i) {
        MctsChild kid;
        kid.slot = inner->nodes[ends[i].second].endSlot;
        kid.net = kid.mixed = ends[i].first;
        if (mc.rollouts > 0 && mc.rolloutWeight > 0.f && !sp.slots[kid.slot].exact) {
            kid.mixed = (1.f - mc.rolloutWeight) * kid.net
                        + mc.rolloutWeight * mctsRollouts(inner->nodes[ends[i].second].state, depth, mc);
            kid.rolled = true;
        }
        d.children.push_back(kid);
        d.childStates.push_back(inner->nodes[ends[i].second].state);
    }
    d.root = std::move(state);
    mDecisions.push_back(std::move(d));
    mctsDecisionValue(mDecisions.back());
    return static_cast<int>(mDecisions.size()) - 1;
}

float TurnPlanner::mctsDecisionValue(MctsDecision &d) {
    // A child's own value: its subtree's once searched, else its rollouts' mix, else none.
    auto own = [&](const MctsChild &kid, float &v) {
        if (kid.chance >= 0 && mChances[kid.chance].visits > 0) {
            v = mChances[kid.chance].value;
            return true;
        }
        v = kid.mixed;
        return kid.rolled;
    };
    std::vector<float> gaps;
    float v = 0.f;
    for (const auto &kid : d.children) {
        if (own(kid, v)) {
            gaps.push_back(v - kid.net);
        }
    }
    d.shift = median(gaps);
    SavedPlan &sp = d.plan;
    for (std::size_t s = 0; s < sp.slots.size(); ++s) {
        sp.slots[s].value = sp.slots[s].exact ? d.base[s] : d.base[s] + d.shift;
    }
    for (const auto &kid : d.children) {
        if (own(kid, v)) {
            sp.slots[kid.slot].value = v;
        }
    }
    for (auto &n : sp.nodes) {
        n.mark = 0;
    }
    d.value = backup(sp.nodes, sp.edges, sp.outcomes, sp.slots, 0);
    return d.value;
}

float TurnPlanner::mctsRollouts(const BattleContext &end, int depth, const MctsConfig &mc) {
    // The end of the turn, then Ziegler's simple policy to the end of the fight (as BattleSearcher's
    // rolloutToEnd), on a copy whose rng is fresh: rollout j at one depth has the same seed for every
    // line, so lines are compared on the same rolls. A won fight is worth wonValue, a lost one 0.
    double sum = 0.0;
    for (int j = 0; j < mc.rollouts; ++j) {
        const std::uint64_t seed = splitmix(mSeed ^ ROLLOUT_SALT ^ splitmix(static_cast<std::uint64_t>(depth) * 1000003ULL
                                                                            + static_cast<std::uint64_t>(j)));
        BattleContext s = end;
        s.rng = Random(static_cast<std::int64_t>(seed));
        search::SimpleAgent agent(true, splitmix(seed));
        search::Action(search::ActionType::END_TURN).execute(s);
        for (int steps = 0; s.outcome == Outcome::UNDECIDED && steps < MAX_ROLLOUT_ACTIONS; ++steps) {
            search::Action action;
            if (s.inputState == InputState::PLAYER_NORMAL) {
                // A hidden (Runic Dome) intent gets a sampled roll first, as in rolloutToEnd.
                for (int i = 0; i < s.monsters.monsterCount; ++i) {
                    auto &m = s.monsters.arr[i];
                    if (m.pendingMoveRolls > 0 && !m.isDeadOrEscaped()) {
                        m.materializePendingMove(s);
                    }
                }
                if (!agent.choosePotionAction(s, action)) {
                    action = agent.chooseBattleCardPlay(s);
                }
            } else if (s.inputState == InputState::CARD_SELECT) {
                action = agent.chooseBattleCardSelect(s);
            } else {
                break;
            }
            action.execute(s);
        }
        sum += s.outcome == Outcome::PLAYER_VICTORY ? wonValue(s) : 0.0;
        ++mst.rollouts;
    }
    return static_cast<float>(sum / mc.rollouts);
}
