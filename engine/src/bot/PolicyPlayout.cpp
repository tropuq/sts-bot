// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
#include "bot/PolicyPlayout.h"
#include "sim/search/BattleSearcher.h"

#include <algorithm>
#include <deque>
#include <numeric>

namespace sts::bot {
namespace {
    constexpr int maxSteps = 4000;

    void materializeIntents(BattleContext &state) {
        if (state.inputState == InputState::CARD_SELECT) return;
        for (int i = 0; i < state.monsters.monsterCount; ++i) {
            auto &monster = state.monsters.arr[i];
            if (monster.pendingMoveRolls > 0 && !monster.isDeadOrEscaped())
                monster.materializePendingMove(state);
        }
    }

    // Only the agent's private RNG may advance while picking. The battle changes at execute().
    search::Action pick(BattleContext &state, search::SimpleAgent &agent) {
        if (state.inputState == InputState::CARD_SELECT) return agent.chooseBattleCardSelect(state);
        search::Action action;
        return agent.choosePotionAction(state, action) ? action : agent.chooseBattleCardPlay(state);
    }

    struct Branch {
        BattleContext state;
        std::size_t first, end;  // this branch's slice of the candidate indices
        int steps;
    };

    struct RestorePolicy {
        const search::PlayPolicy *previous = search::threadPlayPolicy;
        ~RestorePolicy() { search::threadPlayPolicy = previous; }
    };
}

void playPolicyToEnd(BattleContext &state, search::SimpleAgent &agent, int steps) {
    state.cards.drawPile.setUnsorted(true);
    state.cards.discardPile.setUnsorted(true);
    state.cards.exhaustPile.setUnsorted(true);
    for (; steps < maxSteps && state.outcome == Outcome::UNDECIDED; ++steps) {
        materializeIntents(state);
        pick(state, agent).execute(state);
    }
}

void tuningValues(const BattleContext &start, std::span<const search::PlayPolicy> policies,
                  std::span<const std::uint64_t> seeds, int potionMode, double *values) {
    if (policies.empty() || seeds.empty()) return;
    RestorePolicy restore;
    const search::EvalWeights weights;
    std::vector<std::size_t> order(policies.size());
    std::vector<search::Action> moves(policies.size());
    std::vector<search::SimpleAgent> agents;
    agents.reserve(policies.size());
    std::deque<Branch> branches(1);  // stable references and reusable pile storage across seeds

    for (std::size_t s = 0; s < seeds.size(); ++s) {
        agents.clear();
        for (std::size_t i = 0; i < policies.size(); ++i)
            agents.emplace_back(true, seeds[s]).potionMode = potionMode;
        std::iota(order.begin(), order.end(), std::size_t{0});
        Branch &root = branches.front();
        root.state = start;
        root.state.rng = Random(seeds[s]);
        root.state.cards.drawPile.setUnsorted(true);
        root.state.cards.discardPile.setUnsorted(true);
        root.state.cards.exhaustPile.setUnsorted(true);
        root.first = 0;
        root.end = policies.size();
        root.steps = 0;

        std::size_t live = 1;
        while (live > 0) {
            Branch &b = branches[live - 1];
            if (b.end - b.first == 1) {
                const auto i = order[b.first];
                search::threadPlayPolicy = &policies[i];
                playPolicyToEnd(b.state, agents[i], b.steps);
            } else if (b.steps < maxSteps && b.state.outcome == Outcome::UNDECIDED) {
                ++b.steps;
                materializeIntents(b.state);
                for (auto k = b.first; k < b.end; ++k) {
                    const auto i = order[k];
                    search::threadPlayPolicy = &policies[i];
                    moves[i] = pick(b.state, agents[i]);
                }
                // Fork only where policies actually differ. All siblings start with the same
                // already-materialized state and simulated RNG, before the move is executed.
                while (b.first + 1 < b.end) {
                    const auto action = moves[order[b.first]];
                    const auto cut = std::partition(order.begin() + b.first + 1, order.begin() + b.end,
                        [&](std::size_t i) { return moves[i].bits == action.bits; });
                    const auto split = static_cast<std::size_t>(cut - order.begin());
                    if (split == b.end) break;
                    if (live == branches.size()) branches.emplace_back();
                    Branch &child = branches[live++];
                    child.state = b.state;
                    child.first = b.first;
                    child.end = split;
                    child.steps = b.steps;
                    action.execute(child.state);
                    b.first = split;
                }
                moves[order[b.first]].execute(b.state);
                continue;
            }

            const double value = search::BattleSearcher::evaluateEndState(b.state, start, weights);
            for (auto k = b.first; k < b.end; ++k) values[order[k] * seeds.size() + s] = value;
            --live;
        }
    }
}
}
