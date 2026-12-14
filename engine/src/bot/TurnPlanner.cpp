// sts-bot code, not part of Ziegler's fork (see NOTICE.md).

#include "bot/TurnPlanner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "game/GameContext.h"

using namespace sts;
using namespace sts::bot;

namespace sts::search {
    // Defined in BattleSearcher.cpp: hash of the gameplay state, ignoring the rng.
    std::size_t hashBattleState(const BattleContext &bc);
}

namespace {
    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

    bool sameCardAction(const CardInstance &a, const CardInstance &b) {
        return a.id == b.id && a.getUpgradeCount() == b.getUpgradeCount() && a.cost == b.cost
               && a.costForTurn == b.costForTurn && a.freeToPlayOnce == b.freeToPlayOnce
               && a.specialData == b.specialData && a.retain == b.retain;
    }

    std::uint64_t splitmix(std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Keeps the seeds of deepen()'s samples apart from those of the chance actions.
    constexpr std::uint64_t DEEP_SALT = 0x6a09e667f3bcc909ULL;
    constexpr std::uint64_t CHANCE_SALT = 0xbb67ae8584caa73bULL;
    constexpr std::uint64_t DEEP_DRAWS_SALT = 0x3c6ef372fe94f82bULL;

    // Ask for the parts of a state the encoder and the copy read first. A node is created long
    // before its turn in the queue comes, so its state has left the cache by then.
    void prefetchState(const BattleContext &bc) {
        auto lines = [](const void *p, std::size_t bytes) {
            const char *c = static_cast<const char *>(p);
            for (std::size_t i = 0; i < bytes; i += 64) {
                __builtin_prefetch(c + i);
            }
        };
        lines(&bc.player, sizeof(bc.player));
        lines(&bc.monsters, sizeof(bc.monsters));
        lines(&bc.cards, sizeof(bc.cards));
        lines(&bc.potions, sizeof(bc.potions));
    }

    // A key table cleared with more places than this gives its memory back (16 bytes a place):
    // a worker keeps 16 planners, and a Heart fight's cache grows to hundreds of thousands of keys.
    constexpr std::size_t KEEP_PLACES = 1 << 16;
}

TurnPlanner::TurnPlanner(const PlannerConfig &c) : cfg(c), innerCfg(c), farCfg(c) {}

void TurnPlanner::clearCache() {
    cache.clear(KEEP_PLACES);
    deepCache.clear(KEEP_PLACES);
    deepTurn = -1;
    mctsClear(true);
    if (inner) {
        inner->clearCache();
    }
}

float TurnPlanner::wonValue(const BattleContext &bc) const {
    float v = cfg.winValue + cfg.hpValue * static_cast<float>(bc.postBattleHealedHp())
              + cfg.potionValue * static_cast<float>(bc.potionCount);
    float penalty = 0.f;
    switch (bc.fledRewards()) {  // a Smoke Bomb escape: the rewards it gave up
        case 1: penalty = cfg.escapePenalty; break;
        case 2: penalty = cfg.escapeElitePenalty; break;
        case 3: penalty = cfg.escapeElitePenalty + cfg.escapeKeyPenalty; break;
        default: break;
    }
    if (penalty > 0.f) {
        // An escape keeps the player alive: never below a loss that kept every held potion, plus 1 (a loss
        // scores 0 here, and the network's values of lost states hold little more than their potions), and
        // never above the unpenalized value, so a zero penalty changes nothing.
        const float lossCeiling = cfg.potionValue * static_cast<float>(bc.potionCount) + 1.f;
        v = std::max(v - penalty, std::min(v, lossCeiling));
    }
    return v;
}

int TurnPlanner::nodeFor(BattleContext &state, int depth, int chanceDepth, bool &created) {
    const std::size_t h = search::hashBattleState(state);
    std::size_t i = h & tableMask;
    while (table[i].second != 0) {
        if (table[i].first == h && nodes[table[i].second - 1].state.equalForSearch(state)) {
            created = false;
            return table[i].second - 1;
        }
        i = (i + 1) & tableMask;
    }
    created = true;
    const int idx = static_cast<int>(nodes.size());
    nodes.emplace_back(std::move(state), depth, chanceDepth);
    nodes.back().hash = h;
    table[i] = {h, idx + 1};
    ++st.nodes;
    if (static_cast<std::size_t>(st.nodes) * 2 > table.size()) {
        // Grow the table (rare: sized for the budget up front).
        std::vector<std::pair<std::size_t, int>> old;
        old.swap(table);
        table.assign(old.size() * 2, {0, 0});
        tableMask = table.size() - 1;
        for (const auto &e : old) {
            if (e.second == 0) continue;
            std::size_t j = e.first & tableMask;
            while (table[j].second != 0) j = (j + 1) & tableMask;
            table[j] = e;
        }
    }
    return idx;
}

void TurnPlanner::RowSink::flush() {
    if (rows.n == 0) {
        return;
    }
    values.resize(static_cast<std::size_t>(flushed + rows.n));
    (*evaluate)(rows, values.data() + flushed);
    flushed += rows.n;
    rows.clear();
}

int TurnPlanner::netSlot(const BattleContext &bc, bool endingTurn) {
    if (sink != nullptr && sink->chunk > 0 && sink->rows.n == sink->chunk) {
        sink->flush();  // a full chunk is valued, and its room takes the next leaves
    }
    // Encode straight into the next row; a leaf whose value or row is known gives it back.
    EncodedBatch &rows = *rowsOut;
    const int row = rows.addRow();
    encodeBattle(bc, EncodeOptions{endingTurn}, rows, row);
    const std::uint64_t key = hashRow(rows, row);
    if (const int *known = slotByKey.find(key)) {
        rows.dropLastRow();
        return *known;
    }
    const int s = static_cast<int>(slots.size());
    Slot slot;
    slot.key = key;
    if (const float *value = cache.find(key)) {
        slot.value = *value;
        ++st.cacheHits;
        rows.dropLastRow();
    } else if (sink == nullptr) {
        slot.pendingRow = row - rowsBase;
        ++st.pending;
    } else {
        const auto [shared, fresh] = sink->rowByKey.tryEmplace(key, sink->flushed + row);
        if (fresh) {
            ++st.pending;
        } else {
            rows.dropLastRow();
        }
        slot.pendingRow = *shared;
    }
    slots.push_back(slot);
    slotByKey.tryEmplace(key, s);
    ++st.leaves;
    return s;
}

int TurnPlanner::exactSlot(const BattleContext &bc) {
    Slot slot;
    slot.value = bc.outcome == Outcome::PLAYER_VICTORY ? wonValue(bc) : 0.f;
    slot.exact = true;
    slots.push_back(slot);
    ++st.leaves;
    ++st.exact;
    return static_cast<int>(slots.size()) - 1;
}

int TurnPlanner::customSlot(int node, LeafHow how) {
    slots.emplace_back();   // valueLeaves() fills the value
    slotNode.push_back(node);
    slotHow.push_back(how);
    ++st.leaves;
    if (how == LEAF_EXACT) {
        ++st.exact;
    }
    return static_cast<int>(slots.size()) - 1;
}

int TurnPlanner::leafSlotFor(int node, LeafHow how) {
    if (cfg.customLeaves) {
        return customSlot(node, how);
    }
    if (how == LEAF_EXACT) {
        return exactSlot(nodes[static_cast<std::size_t>(node)].state);
    }
    return netSlot(nodes[static_cast<std::size_t>(node)].state, how == LEAF_END);
}

void TurnPlanner::valueLeaves(const LeafValue &f) {
    if (!cfg.customLeaves) {
        throw std::logic_error("TurnPlanner::valueLeaves: needs PlannerConfig::customLeaves");
    }
    for (std::size_t s = 0; s < slots.size(); ++s) {
        slots[s].value = f(slotNode[s], nodes[static_cast<std::size_t>(slotNode[s])].state, static_cast<LeafHow>(slotHow[s]));
    }
    backupRoot();
}

int TurnPlanner::bestChoice(int ni) const {
    constexpr int OFF = -3, LEAF = -2, END = -1;
    const Node &n = nodes[static_cast<std::size_t>(ni)];
    if (n.leafSlot >= 0) {
        return LEAF;
    }
    int pick = n.endSlot >= 0 ? END : OFF;
    float value = n.endSlot >= 0 ? slots[static_cast<std::size_t>(n.endSlot)].value : NEG_INF;
    for (int k = 0; k < n.edgeCount; ++k) {
        const Edge &e = edges[static_cast<std::size_t>(n.firstEdge + k)];
        float sum = 0.f;
        float weight = 0.f;
        for (int o = 0; o < e.outcomeCount; ++o) {
            const Branch &b = outcomes[static_cast<std::size_t>(e.firstOutcome + o)];
            sum += b.weight * nodes[static_cast<std::size_t>(b.node)].value;
            weight += b.weight;
        }
        if (weight > 0.f && (pick == OFF || sum / weight > value)) {
            pick = n.firstEdge + k;
            value = sum / weight;
        }
    }
    return pick == OFF ? LEAF : pick;
}

void TurnPlanner::bestLine(std::vector<std::pair<std::size_t, search::Action>> &out) const {
    out.clear();
    if (nodes.empty()) {
        return;
    }
    int ni = 0;
    for (std::size_t steps = 0; steps <= nodes.size(); ++steps) {
        const int c = bestChoice(ni);
        const BattleContext &state = nodes[static_cast<std::size_t>(ni)].state;
        if (c == -2) {
            return;                     // a leaf: an unexpanded state, a finished battle or a cut line
        }
        const std::size_t h = search::hashBattleState(state);
        if (c == -1) {
            out.emplace_back(h, search::Action(search::ActionType::END_TURN));
            return;
        }
        const Edge &e = edges[static_cast<std::size_t>(c)];
        out.emplace_back(h, e.action);
        if (e.outcomeCount != 1) {
            return;                     // a random move: the line forks after it
        }
        ni = outcomes[static_cast<std::size_t>(e.firstOutcome)].node;
    }
}

void TurnPlanner::strategyTerminals(std::vector<Terminal> &out) const {
    out.clear();
    if (nodes.empty()) {
        return;
    }
    const std::size_t count = nodes.size();
    // The best choice at each node, as backup() makes it: -2 a leaf, -1 ending the turn, else an edge.
    constexpr int OFF = -3, LEAF = -2, END = -1;
    auto best = [&](int ni) { return bestChoice(ni); };
    // The strategy's subgraph: choices, and how many strategy edges lead into each node.
    std::vector<int> choice(count, OFF);
    std::vector<int> indegree(count, 0);
    std::vector<int> stack{0};
    choice[0] = best(0);
    while (!stack.empty()) {
        const int ni = stack.back();
        stack.pop_back();
        if (choice[static_cast<std::size_t>(ni)] < 0) {
            continue;
        }
        const Edge &e = edges[static_cast<std::size_t>(choice[static_cast<std::size_t>(ni)])];
        for (int o = 0; o < e.outcomeCount; ++o) {
            const int child = outcomes[static_cast<std::size_t>(e.firstOutcome + o)].node;
            if (choice[static_cast<std::size_t>(child)] == OFF) {
                choice[static_cast<std::size_t>(child)] = best(child);
                stack.push_back(child);
            }
            ++indegree[static_cast<std::size_t>(child)];
        }
    }
    // Probabilities flow down in topological order (Kahn); a cycle (rare) keeps its mass and its
    // nodes become terminals as they are.
    std::vector<double> prob(count, 0.0);
    std::vector<char> done(count, 0);
    prob[0] = 1.0;
    std::vector<int> ready{0};
    while (!ready.empty()) {
        const int ni = ready.back();
        ready.pop_back();
        done[static_cast<std::size_t>(ni)] = 1;
        const int c = choice[static_cast<std::size_t>(ni)];
        if (c == LEAF) {
            const Node &n = nodes[static_cast<std::size_t>(ni)];
            const LeafHow how = cfg.customLeaves && n.leafSlot >= 0
                                    ? static_cast<LeafHow>(slotHow[static_cast<std::size_t>(n.leafSlot)])
                                    : (n.state.outcome != Outcome::UNDECIDED ? LEAF_EXACT : LEAF_CUT);
            out.push_back({ni, how, prob[static_cast<std::size_t>(ni)]});
            continue;
        }
        if (c == END) {
            out.push_back({ni, LEAF_END, prob[static_cast<std::size_t>(ni)]});
            continue;
        }
        const Edge &e = edges[static_cast<std::size_t>(c)];
        double weight = 0.0;
        for (int o = 0; o < e.outcomeCount; ++o) {
            weight += outcomes[static_cast<std::size_t>(e.firstOutcome + o)].weight;
        }
        for (int o = 0; o < e.outcomeCount; ++o) {
            const Branch &b = outcomes[static_cast<std::size_t>(e.firstOutcome + o)];
            prob[static_cast<std::size_t>(b.node)] += prob[static_cast<std::size_t>(ni)] * b.weight / weight;
            if (--indegree[static_cast<std::size_t>(b.node)] == 0) {
                ready.push_back(b.node);
            }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!done[i] && prob[i] > 0.0 && choice[i] != OFF) {
            out.push_back({static_cast<int>(i), LEAF_CUT, prob[i]});
        }
    }
}

void TurnPlanner::enumerate(const BattleContext &bc, bool potions, std::vector<search::Action> &out) const {
    out.clear();
    using search::Action;
    using search::ActionType;
    if (bc.inputState == InputState::CARD_SELECT) {
        for (const auto &a : Action::enumerateCardSelectActions(bc)) {
            out.push_back(a);
        }
        return;
    }
    if (bc.inputState != InputState::PLAYER_NORMAL) {
        return;
    }
    // Card plays, one per distinct card (copies of the same card lead to the same states).
    if (bc.isCardPlayAllowed()) {
        for (int h = 0; h < bc.cards.cardsInHand; ++h) {
            const auto &c = bc.cards.hand[h];
            if (!c.canUseOnAnyTarget(bc)) {
                continue;
            }
            bool duplicate = false;
            for (int k = 0; k < h && !duplicate; ++k) {
                duplicate = sameCardAction(c, bc.cards.hand[k]) && bc.cards.hand[k].canUseOnAnyTarget(bc);
            }
            if (duplicate) {
                continue;
            }
            if (c.requiresTarget()) {
                for (int t = 0; t < bc.monsters.monsterCount; ++t) {
                    if (bc.monsters.arr[t].isTargetable()) {
                        out.emplace_back(ActionType::CARD, h, t);
                    }
                }
            } else {
                out.emplace_back(ActionType::CARD, h);
            }
        }
    }
    // Potions. Discarding one in combat never helps here (making room is an out-of-combat
    // decision), Fairy in a Bottle fires on its own, and Smoke Bomb only when it can flee.
    if (potions) {
        const bool anyTarget = bc.monsters.getTargetableCount() > 0;
        for (int p = 0; p < bc.potionCapacity; ++p) {
            const Potion potion = bc.potions[p];
            if (potion == Potion::EMPTY_POTION_SLOT || potion == Potion::INVALID || potion == Potion::FAIRY_POTION) {
                continue;
            }
            if (potion == Potion::SMOKE_BOMB && bc.smokeBombEscapeBlocked()) {
                continue;
            }
            if (!potionRequiresTarget(potion)) {
                out.emplace_back(ActionType::POTION, p);
            } else if (anyTarget) {
                for (int t = 0; t < bc.monsters.monsterCount; ++t) {
                    if (bc.monsters.arr[t].isTargetable()) {
                        out.emplace_back(ActionType::POTION, p, t);
                    }
                }
            }
        }
    }
}

void TurnPlanner::expand(int nodeIdx, std::vector<int> &queue) {
    // Copy what we need: nodes may reallocate while children are added.
    const int depth = nodes[nodeIdx].depth;
    const int chanceDepth = nodes[nodeIdx].chanceDepth;
    if (nodes[nodeIdx].state.inputState == InputState::PLAYER_NORMAL) {
        nodes[nodeIdx].endSlot = leafSlotFor(nodeIdx, LEAF_END);
    }
    enumerate(nodes[nodeIdx].state, depth <= cfg.potionDepth, actionScratch);
    const std::vector<search::Action> acts = actionScratch;

    nodes[nodeIdx].firstEdge = static_cast<int>(edges.size());
    nodes[nodeIdx].edgeCount = static_cast<int>(acts.size());
    edges.resize(edges.size() + acts.size());

    for (std::size_t k = 0; k < acts.size(); ++k) {
        const int edgeIdx = nodes[nodeIdx].firstEdge + static_cast<int>(k);
        edges[edgeIdx].action = acts[k];
        edges[edgeIdx].firstOutcome = static_cast<int>(outcomes.size());
        if (cfg.chanceMode != 0) {
            addOutcomes(nodeIdx, edgeIdx, acts[k], static_cast<int>(k), queue);
            continue;
        }

        BattleContext &next = childScratch;
        next = nodes[nodeIdx].state;
        const Random preRng = next.rng;
        Random baseGen = preRng;
        const std::uint64_t base = splitmix(static_cast<std::uint64_t>(baseGen.randomLong()) ^ cfg.seed);
        next.rng = Random(static_cast<std::int64_t>(base));
        acts[k].execute(next);
        const bool random = next.rng.counter != 0;

        if (!random) {
            next.rng = preRng;
            addOutcome(edgeIdx, next, depth + 1, chanceDepth, 1.f, queue);
            continue;
        }
        ++st.chanceActions;
        edges[edgeIdx].random = true;
        addOutcome(edgeIdx, next, depth + 1, chanceDepth + 1, 1.f, queue);
        for (int sample = 1; sample < cfg.chanceSamples; ++sample) {
            next = nodes[nodeIdx].state;
            next.rng = Random(static_cast<std::int64_t>(base + static_cast<std::uint64_t>(sample)));
            acts[k].execute(next);
            addOutcome(edgeIdx, next, depth + 1, chanceDepth + 1, 1.f, queue);
        }
    }
}

void TurnPlanner::addOutcome(int edgeIdx, BattleContext &state, int depth, int chanceDepth, float weight,
                             std::vector<int> &queue) {
    bool created = false;
    const int child = nodeFor(state, depth, chanceDepth, created);
    if (created) {
        if (chanceDepth > cfg.maxChanceDepth) {
            nodes[child].cutChance = true;
        }
        queue.push_back(child);
    }
    for (int o = edges[edgeIdx].firstOutcome; o < static_cast<int>(outcomes.size()); ++o) {
        if (outcomes[o].node == child) {
            outcomes[o].weight += weight;
            return;
        }
    }
    outcomes.push_back({child, weight});
    ++edges[edgeIdx].outcomeCount;
}

void TurnPlanner::addOutcomes(int nodeIdx, int edgeIdx, const search::Action &action, int k,
                              std::vector<int> &queue) {
    const int depth = nodes[nodeIdx].depth;
    const int chanceDepth = nodes[nodeIdx].chanceDepth;
    // From what the player sees (the search hash leaves out the rng) and the action, never the rng.
    const std::uint64_t seed = splitmix(static_cast<std::uint64_t>(nodes[nodeIdx].hash) ^ chanceSeed
                                        ^ splitmix(static_cast<std::uint64_t>(k) + 1));
    // Outcomes the line goes on from are listed; those past maxChanceDepth are leaves, sampled.
    const int cd = chanceDepth + 1;
    OutcomeKind kind = OutcomeKind::SINGLE;
    chooser.setMultisetDraws(cfg.multisetDraws && !drawOrderMatters(nodes[nodeIdx].state));
    chooser.setGroupOutcomes(cfg.groupRolls);
    const int n = makeOutcomes(chooser, nodes[nodeIdx].state, action, seed, cd <= cfg.maxChanceDepth,
                               cfg.maxOutcomes, cfg.chanceSamples, outcomeStates, outcomeWeights, kind);
    if (kind == OutcomeKind::SINGLE || (kind == OutcomeKind::LISTED && n == 1)) {
        addOutcome(edgeIdx, outcomeStates[0], depth + 1, chanceDepth, 1.f, queue);
        if (kind == OutcomeKind::LISTED) {
            ++st.chanceActions;
        }
        return;
    }
    ++st.chanceActions;
    edges[edgeIdx].random = true;
    if (kind == OutcomeKind::LISTED) {
        ++st.listed;
        st.outcomes += n;
    }
    for (int i = 0; i < n; ++i) {
        addOutcome(edgeIdx, outcomeStates[static_cast<std::size_t>(i)], depth + 1, cd,
                   static_cast<float>(outcomeWeights[static_cast<std::size_t>(i)]), queue);
    }
}

int TurnPlanner::plan(const BattleContext &bc) {
    pendingRows.clear();
    build(bc, pendingRows, 0, nullptr);
    pendingCount = pendingRows.n;
    return pendingCount;
}

int TurnPlanner::planInto(const BattleContext &bc, EncodedBatch &rows) {
    pendingRows.clear();
    const int base = rows.n;
    build(bc, rows, base, nullptr);
    pendingCount = rows.n - base;
    return pendingCount;
}

void TurnPlanner::build(const BattleContext &bc, EncodedBatch &rows, int base, RowSink *shared) {
    rowsOut = &rows;
    rowsBase = base;
    sink = shared;
    nodes.clear();
    edges.clear();
    outcomes.clear();
    slots.clear();
    slotNode.clear();
    slotHow.clear();
    slotByKey.clear();
    rootActs.clear();
    rootVals.clear();
    rootVal = 0.f;
    st = PlanStats{};
    deepLines.clear();
    deepDraws.clear();
    deep.rows.clear();
    savedUsed = 0;
    dst = DeepStats{};
    tgt.clear();
    if (cache.size() > cfg.maxCache) {
        cache.clear(KEEP_PLACES);
    }
    std::size_t tableSize = 1024;
    while (tableSize < static_cast<std::size_t>(cfg.maxNodes) * 4) tableSize *= 2;
    table.assign(tableSize, {0, 0});
    tableMask = tableSize - 1;
    nodes.reserve(static_cast<std::size_t>(std::min(cfg.maxTotalNodes, 4 * cfg.maxNodes)) + 256);
    rootTurn = bc.turn;
    chanceSeed = splitmix(cfg.seed ^ CHANCE_SALT);

    std::vector<int> queue;
    bool created = false;
    childScratch = bc;
    queue.push_back(nodeFor(childScratch, 0, 0, created));

    for (std::size_t q = 0; q < queue.size(); ++q) {
        const int ni = queue[q];
        if (q + 1 < queue.size()) {
            prefetchState(nodes[queue[q + 1]].state);
        }
        Node &n = nodes[ni];
        if (n.state.outcome != Outcome::UNDECIDED) {
            n.leafSlot = leafSlotFor(ni, LEAF_EXACT);
        } else if (ni != 0 && n.state.turn != rootTurn) {
            n.leafSlot = leafSlotFor(ni, LEAF_CUT);
            ++st.nextTurn;
        } else if (ni != 0 && n.cutChance) {
            n.leafSlot = leafSlotFor(ni, LEAF_CUT);
            ++st.cutByChance;
        } else if (ni != 0 && (st.expanded >= cfg.maxNodes
                               || static_cast<int>(nodes.size()) >= cfg.maxTotalNodes)) {
            n.leafSlot = leafSlotFor(ni, LEAF_CUT);
            ++st.cutByBudget;
        } else {
            ++st.expanded;
            expand(ni, queue);
            if (nodes[ni].edgeCount == 0 && nodes[ni].endSlot < 0) {
                nodes[ni].leafSlot = leafSlotFor(ni, LEAF_CUT);
            }
        }
    }
}

template <class N>
float TurnPlanner::backup(std::vector<N> &nodes, const std::vector<Edge> &edges,
                          const std::vector<Branch> &outcomes, const std::vector<Slot> &slots, int ni,
                          float softMax) {
    // Iterative post-order walk: the graph can be deep (long chains of 0-cost cards).
    struct Frame { int node; int edge; };
    std::vector<Frame> stack{{ni, -1}};
    std::vector<float> choices;  // softMax: the values of a node's children
    while (!stack.empty()) {
        const std::size_t top = stack.size() - 1;
        N &n = nodes[stack[top].node];
        if (stack[top].edge == -1) {
            if (n.mark == 2) {
                stack.pop_back();
                continue;
            }
            n.mark = 1;
            if (n.leafSlot >= 0) {
                n.value = slots[n.leafSlot].value;
                n.mark = 2;
                stack.pop_back();
                continue;
            }
            stack[top].edge = 0;
        }
        // Descend into the first child not valued yet.
        int next = -1;
        while (next < 0 && stack[top].edge < n.edgeCount) {
            const Edge &e = edges[n.firstEdge + stack[top].edge];
            for (int o = 0; o < e.outcomeCount; ++o) {
                const int child = outcomes[e.firstOutcome + o].node;
                if (nodes[child].mark == 0) {
                    next = child;
                    break;
                }
            }
            if (next < 0) ++stack[top].edge;
        }
        if (next >= 0) {
            stack.push_back({next, -1});
            continue;
        }
        // All children done (or on the stack: a cycle, valued by what they have so far).
        float best = n.endSlot >= 0 ? slots[n.endSlot].value : NEG_INF;
        choices.clear();
        if (softMax > 0.f && n.endSlot >= 0) choices.push_back(best);
        for (int k = 0; k < n.edgeCount; ++k) {
            const Edge &e = edges[n.firstEdge + k];
            float sum = 0.f;
            float weight = 0.f;
            for (int o = 0; o < e.outcomeCount; ++o) {
                const Branch &oc = outcomes[e.firstOutcome + o];
                sum += oc.weight * (nodes[oc.node].mark == 2 ? nodes[oc.node].value : 0.f);
                weight += oc.weight;
            }
            if (weight > 0.f) {
                best = std::max(best, sum / weight);
                if (softMax > 0.f) choices.push_back(sum / weight);
            }
        }
        if (softMax > 0.f && !choices.empty()) {
            float sum = 0.f;
            float weight = 0.f;
            for (const float v : choices) {
                const float w = std::exp((v - best) / softMax);
                sum += w * v;
                weight += w;
            }
            best = sum / weight;
        }
        n.value = best == NEG_INF ? 0.f : best;
        n.mark = 2;
        stack.pop_back();
    }
    return nodes[ni].value;
}

// The MCTS (TurnMcts.cpp) backs up the plans it saved.
template float TurnPlanner::backup<TurnPlanner::SavedPlan::Lite>(
    std::vector<SavedPlan::Lite> &, const std::vector<Edge> &, const std::vector<Branch> &,
    const std::vector<Slot> &, int, float);

void TurnPlanner::setValues(const float *values, int n) {
    if (n != pendingCount) {
        throw std::invalid_argument("TurnPlanner::setValues: expected one value per pending row");
    }
    for (auto &s : slots) {
        if (s.pendingRow >= 0) {
            s.value = values[s.pendingRow];
            cache.set(s.key, s.value);
        }
    }
    backupRoot();
}

void TurnPlanner::backupRoot() {
    for (auto &node : nodes) {
        node.mark = 0;
    }
    rootVal = backup(nodes, edges, outcomes, slots, 0, cfg.softMax);

    rootActs.clear();
    rootVals.clear();
    const Node &root = nodes[0];
    if (root.endSlot >= 0) {
        rootActs.emplace_back(search::ActionType::END_TURN);
        rootVals.push_back(slots[root.endSlot].value);
    }
    for (int k = 0; k < root.edgeCount; ++k) {
        const Edge &e = edges[root.firstEdge + k];
        float sum = 0.f;
        float weight = 0.f;
        for (int o = 0; o < e.outcomeCount; ++o) {
            const Branch &oc = outcomes[e.firstOutcome + o];
            sum += oc.weight * nodes[oc.node].value;
            weight += oc.weight;
        }
        rootActs.push_back(e.action);
        rootVals.push_back(weight > 0.f ? sum / weight : 0.f);
    }
}

std::vector<std::pair<float, int>> TurnPlanner::bestEndNodes(int k) const {
    std::vector<std::pair<float, int>> cand;
    std::vector<std::uint8_t> taken(slots.size(), 0);
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        const int s = nodes[i].endSlot;
        if (s >= 0 && !taken[s]) {
            taken[s] = 1;
            cand.emplace_back(slots[s].value, i);
        }
    }
    k = std::min(k, static_cast<int>(cand.size()));
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](const auto &a, const auto &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    cand.resize(k);
    return cand;
}

std::vector<std::pair<float, BattleContext>> TurnPlanner::endStates(int k) const {
    const auto best = bestEndNodes(k);
    std::vector<std::pair<float, BattleContext>> out;
    out.reserve(best.size());
    for (const auto &[value, node] : best) {
        out.emplace_back(value, nodes[node].state);
    }
    return out;
}

std::vector<std::pair<int, BattleContext>> TurnPlanner::endNodes() const {
    std::vector<std::pair<int, BattleContext>> out;
    std::vector<std::uint8_t> taken(slots.size(), 0);
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        const int s = nodes[i].endSlot;
        if (s >= 0 && !taken[s]) {
            taken[s] = 1;
            out.emplace_back(i, nodes[i].state);
        }
    }
    return out;
}

std::vector<std::tuple<int, search::Action, BattleContext>> TurnPlanner::randomMoves() const {
    std::vector<std::tuple<int, search::Action, BattleContext>> out;
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        for (int e = nodes[i].firstEdge; e < nodes[i].firstEdge + nodes[i].edgeCount; ++e) {
            if (edges[e].random) {
                out.emplace_back(i, edges[e].action, nodes[i].state);
            }
        }
    }
    return out;
}

std::vector<search::Action> TurnPlanner::pathTo(int node) const {
    if (node < 0 || node >= static_cast<int>(nodes.size())) {
        throw std::invalid_argument("TurnPlanner::pathTo: no such node");
    }
    std::vector<int> parent(nodes.size(), -1), via(nodes.size(), -1);
    std::vector<std::uint8_t> seen(nodes.size(), 0);
    std::vector<int> queue{0};
    seen[0] = 1;
    for (std::size_t q = 0; q < queue.size() && !seen[node]; ++q) {
        const int n = queue[q];
        for (int e = nodes[n].firstEdge; e < nodes[n].firstEdge + nodes[n].edgeCount; ++e) {
            if (edges[e].random) {
                continue;
            }
            for (int o = edges[e].firstOutcome; o < edges[e].firstOutcome + edges[e].outcomeCount; ++o) {
                const int c = outcomes[o].node;
                if (!seen[c]) {
                    seen[c] = 1;
                    parent[c] = n;
                    via[c] = e;
                    queue.push_back(c);
                }
            }
        }
    }
    if (!seen[node]) {
        throw std::runtime_error("TurnPlanner::pathTo: no path along moves with one outcome");
    }
    std::vector<search::Action> path;
    for (int n = node; n != 0; n = parent[n]) {
        path.push_back(edges[via[n]].action);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

void TurnPlanner::setEndValues(const float *values, int n) {
    const auto best = bestEndNodes(n);
    if (static_cast<int>(best.size()) != n) {
        throw std::invalid_argument("TurnPlanner::setEndValues: more values than end-of-turn states");
    }
    std::vector<float> gaps;
    gaps.reserve(n);
    std::vector<std::uint8_t> given(slots.size(), 0);
    for (int i = 0; i < n; ++i) {
        const int s = nodes[best[i].second].endSlot;
        gaps.push_back(values[i] - slots[s].value);
        given[s] = 1;
        slots[s].value = values[i];
    }
    // The states not given a value move by the median gap to stay comparable, as in deepen().
    std::sort(gaps.begin(), gaps.end());
    const std::size_t m = gaps.size();
    const float shift = m % 2 ? gaps[m / 2] : 0.5f * (gaps[m / 2 - 1] + gaps[m / 2]);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        if (!given[s] && !slots[s].exact) {
            slots[s].value += shift;
        }
    }
    backupRoot();
}

int TurnPlanner::deepen(int lines, int draws) {
    deep.chunk = 0;
    deep.evaluate = nullptr;
    return deepenInto(lines, draws);
}

int TurnPlanner::deepenValued(int lines, int draws, int chunkRows, const RowValues &evaluate, bool targets,
                              bool rootEnd) {
    if (chunkRows <= 0) {
        throw std::invalid_argument("TurnPlanner::deepenValued: chunkRows must be positive");
    }
    deep.chunk = chunkRows;
    deep.evaluate = &evaluate;
    wantTargets = targets;
    const int n = deepenInto(lines, draws, rootEnd);
    wantTargets = false;
    deep.flush();
    deep.evaluate = nullptr;
    deepApplied = true;
    applyDeepValues(deep.values.data());
    return n;
}

int TurnPlanner::deepenInto(int lines, int draws, bool rootEnd) {
    deepLines.clear();
    deepDraws.clear();
    deep.rows.clear();
    deep.rowByKey.clear(KEEP_PLACES);
    deep.flushed = 0;
    deep.values.clear();
    savedRoots.clear();
    savedUsed = 0;
    deepApplied = false;
    dst = DeepStats{};
    tgt.clear();
    planLeaves.clear();
    planLeafRange.clear();
    if (nodes.empty() || lines <= 0 || draws <= 0) {
        return 0;
    }
    if (deepTurn != rootTurn) {
        // One set of seeds per turn, from what the player sees: the search hash leaves out the rng.
        deepTurn = rootTurn;
        deepSeed = splitmix(static_cast<std::uint64_t>(search::hashBattleState(nodes[0].state))
                            ^ splitmix(cfg.seed ^ DEEP_SALT));
        deepCache.clear(KEEP_PLACES);
    }
    // The distinct end-of-turn states (equal network inputs share a slot), best first.
    std::vector<std::pair<float, int>> cand;    // value, first node with that slot
    if (rootEnd) {
        if (nodes[0].endSlot < 0) {
            return 0;
        }
        cand.emplace_back(slots[nodes[0].endSlot].value, 0);
        lines = 1;
    } else {
        std::vector<std::uint8_t> taken(slots.size(), 0);
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
            const int s = nodes[i].endSlot;
            if (s >= 0 && !taken[s]) {
                taken[s] = 1;
                cand.emplace_back(slots[s].value, i);
            }
        }
        if (cand.size() < 2) {
            return 0;
        }
    }
    const int k = std::min(lines, static_cast<int>(cand.size()));
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](const auto &a, const auto &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (!inner) {
        inner = std::make_unique<TurnPlanner>(innerCfg);
    }
    inner->cfg = innerCfg;
    const float drawWeight = 1.f / static_cast<float>(draws);
    for (int c = 0; c < k; ++c) {
        const int ni = cand[c].second;
        const int li = static_cast<int>(deepLines.size());
        DeepLine line;
        line.slot = nodes[ni].endSlot;
        line.shallow = cand[c].first;
        ++dst.lines;
        tgt.lineKeys.push_back(slots[line.slot].key);
        if (const float *known = deepCache.find(slots[line.slot].key)) {
            line.cached = true;
            line.deep = *known;
            ++dst.cachedLines;
            deepLines.push_back(line);
            tgt.lineCached.push_back(1);
            continue;
        }
        tgt.lineCached.push_back(0);
        if (wantTargets) {
            addTarget(li, targetRow(nodes[ni].state, true), 0.f, DeepTargets::LINE);
        }
        line.firstDraw = static_cast<int>(deepDraws.size());
        line.drawCount = draws;
        if (cfg.chanceMode != 0) {
            // The same Latin hypercube for every line: draw d of each line takes the same quantiles
            // of its new cards and, apart from them, of the enemies' rolls.
            chooser.startSampling(splitmix(deepSeed ^ DEEP_DRAWS_SALT), draws);
        }
        for (int d = 0; d < draws; ++d) {
            // The end of the turn, the enemy turn and the next draw, on a copy with a fresh rng.
            BattleContext next = nodes[ni].state;
            next.rng = Random(deepSeed + static_cast<std::uint64_t>(d));
            if (cfg.chanceMode != 0) {
                chooser.beginSample(d);
                next.rng.chooser = &chooser;
            }
            search::Action(search::ActionType::END_TURN).execute(next);
            if (next.outcome == Outcome::UNDECIDED && next.inputState == InputState::CARD_SELECT
                && next.cardSelectInfo.cardSelectTask == CardSelectTask::CODEX) {
                // Nilry's Codex stops the end of the turn at a card for the draw pile. Skipped
                // here (alike for every line), or the second turn would be just that choice. The
                // enemy turn and the draw come after it, so the chooser stays set.
                search::Action(search::ActionType::SINGLE_CARD_SELECT, 3).execute(next);
            }
            next.rng.chooser = nullptr;
            ++dst.draws;
            DeepDraw draw;
            if (next.outcome != Outcome::UNDECIDED) {
                const bool won = next.outcome == Outcome::PLAYER_VICTORY;
                draw.exact = won ? wonValue(next) : 0.f;
                ++dst.exact;
                if (wantTargets) {
                    addTarget(li, targetRow(next, false), drawWeight,
                              won ? DeepTargets::WON : DeepTargets::LOST);
                }
            } else {
                draw.plan = planSecondTurn(std::move(next));
                if (wantTargets) {
                    const auto [first, count] = planLeafRange[draw.plan];
                    for (int i = first; i < first + count; ++i) {
                        const PlanLeaf &leaf = planLeaves[i];
                        addTarget(li, leaf.row, drawWeight * leaf.weight, leaf.kind);
                    }
                }
            }
            deepDraws.push_back(draw);
        }
        deepLines.push_back(line);
    }
    dst.pending = deep.flushed + deep.rows.n;
    return dst.pending;
}

int TurnPlanner::planSecondTurn(BattleContext &&state) {
    // Draws that give the same state (a small draw pile, no random rolls) share one plan.
    const std::size_t h = search::hashBattleState(state);
    for (int i = 0; i < savedUsed; ++i) {
        if (savedRoots[i].first == h && savedRoots[i].second.equalForSearch(state)) {
            ++dst.sharedPlans;
            return i;
        }
    }
    // The second turn's leaves get their rows in `deep`, shared with the earlier second turns.
    inner->build(state, deep.rows, 0, &deep);
    ++dst.plans;
    dst.nodes += inner->st.nodes;
    if (savedUsed == static_cast<int>(saved.size())) {
        saved.emplace_back();
    }
    SavedPlan &sp = saved[savedUsed];
    sp.nodes.resize(inner->nodes.size());
    for (std::size_t i = 0; i < inner->nodes.size(); ++i) {
        const Node &n = inner->nodes[i];
        sp.nodes[i] = SavedPlan::Lite{n.firstEdge, n.edgeCount, n.endSlot, n.leafSlot, 0.f, 0};
    }
    sp.edges.assign(inner->edges.begin(), inner->edges.end());
    sp.outcomes.assign(inner->outcomes.begin(), inner->outcomes.end());
    sp.slots.assign(inner->slots.begin(), inner->slots.end());
    savedRoots.emplace_back(h, std::move(state));
    const int p = savedUsed++;
    if (wantTargets) {
        // Value this plan's leaves now: its best line is found while the second planner still
        // holds its states.
        deep.flush();
        bestLineLeaves(p);
    }
    return p;
}

void TurnPlanner::bestLineLeaves(int plan) {
    TurnPlanner &q = *inner;
    for (auto &s : q.slots) {
        if (s.pendingRow >= 0) {
            s.value = deep.values[s.pendingRow];
        }
    }
    for (auto &n : q.nodes) {
        n.mark = 0;
    }
    backup(q.nodes, q.edges, q.outcomes, q.slots, 0);
    // From the root down the best choices, as backup() made them (the first of equal values), and
    // through a random action's sampled outcomes by their weights, to the leaves.
    struct Leaf {
        int slot;
        int node;
        bool ending;
        double weight;
    };
    std::vector<Leaf> leaves;
    std::vector<std::pair<int, double>> stack{{0, 1.0}};
    int steps = 4 * static_cast<int>(q.nodes.size()) + 16;  // a cycle of equal values ends here
    while (!stack.empty() && steps-- > 0) {
        const auto [ni, w] = stack.back();
        stack.pop_back();
        const Node &n = q.nodes[ni];
        int slot = n.leafSlot;
        bool ending = false;
        if (slot < 0) {
            float best = n.endSlot >= 0 ? q.slots[n.endSlot].value : NEG_INF;
            int choice = -1;
            for (int k = 0; k < n.edgeCount; ++k) {
                const Edge &e = q.edges[n.firstEdge + k];
                float sum = 0.f;
                int weight = 0;
                for (int o = 0; o < e.outcomeCount; ++o) {
                    const Branch &oc = q.outcomes[e.firstOutcome + o];
                    sum += static_cast<float>(oc.weight) * (q.nodes[oc.node].mark == 2 ? q.nodes[oc.node].value : 0.f);
                    weight += oc.weight;
                }
                if (weight > 0 && sum / static_cast<float>(weight) > best) {
                    best = sum / static_cast<float>(weight);
                    choice = k;
                }
            }
            if (choice >= 0) {
                const Edge &e = q.edges[n.firstEdge + choice];
                int total = 0;
                for (int o = 0; o < e.outcomeCount; ++o) {
                    total += q.outcomes[e.firstOutcome + o].weight;
                }
                for (int o = 0; o < e.outcomeCount; ++o) {
                    const Branch &oc = q.outcomes[e.firstOutcome + o];
                    stack.emplace_back(oc.node, w * oc.weight / total);
                }
                continue;
            }
            if (n.endSlot < 0) {
                continue;
            }
            slot = n.endSlot;
            ending = true;
        }
        auto same = std::find_if(leaves.begin(), leaves.end(), [slot](const Leaf &l) { return l.slot == slot; });
        if (same != leaves.end()) {
            same->weight += w;
        } else {
            leaves.push_back({slot, ni, ending, w});
        }
    }
    double total = 0.0;
    for (const auto &l : leaves) {
        total += l.weight;
    }
    const int first = static_cast<int>(planLeaves.size());
    for (const auto &l : leaves) {
        const BattleContext &state = q.nodes[l.node].state;
        std::uint8_t kind = DeepTargets::NET;
        if (q.slots[l.slot].exact) {
            kind = state.outcome == Outcome::PLAYER_VICTORY ? DeepTargets::WON : DeepTargets::LOST;
        }
        planLeaves.push_back({targetRow(state, l.ending),
                              total > 0.0 ? static_cast<float>(l.weight / total) : 0.f, kind});
    }
    if (static_cast<int>(planLeafRange.size()) != plan) {
        throw std::logic_error("TurnPlanner::bestLineLeaves: plans out of order");
    }
    planLeafRange.emplace_back(first, static_cast<int>(planLeaves.size()) - first);
}

int TurnPlanner::targetRow(const BattleContext &bc, bool endingTurn) {
    const int row = tgt.rows.addRow();
    encodeBattle(bc, EncodeOptions{endingTurn}, tgt.rows, row);
    return row;
}

void TurnPlanner::addTarget(int line, int row, float weight, std::uint8_t kind) {
    tgt.line.push_back(line);
    tgt.row.push_back(row);
    tgt.weight.push_back(weight);
    tgt.kind.push_back(kind);
}

void DeepTargets::clear() {
    rows.clear();
    line.clear();
    row.clear();
    weight.clear();
    kind.clear();
    lineKeys.clear();
    lineCached.clear();
}

std::optional<std::uint64_t> TurnPlanner::rootEndKey() const {
    if (nodes.empty() || nodes[0].endSlot < 0) {
        return std::nullopt;
    }
    return slots[nodes[0].endSlot].key;
}

void TurnPlanner::setDeepValues(const float *values, int n) {
    if (n != deep.rows.n || deep.chunk != 0) {
        throw std::invalid_argument("TurnPlanner::setDeepValues: expected one value per deep pending row");
    }
    if (deepApplied) {
        throw std::logic_error("TurnPlanner::setDeepValues: already applied; call deepen() first");
    }
    deepApplied = true;
    // The rows are valued: let their memory go. A Heart decision can have tens of thousands of them
    // (several hundred MB), and kept as capacity they stayed with the planner for the whole fight.
    deep.rows = EncodedBatch{};
    applyDeepValues(values);
}

void TurnPlanner::applyDeepValues(const float *values) {
    if (deepLines.empty()) {
        return;
    }
    for (int i = 0; i < savedUsed; ++i) {
        SavedPlan &sp = saved[i];
        for (auto &s : sp.slots) {
            if (s.pendingRow >= 0) {
                s.value = values[s.pendingRow];
                // Later second turns find them cached, and so does the real next turn when it
                // matches a sampled one.
                inner->cache.set(s.key, s.value);
                cache.set(s.key, s.value);
            }
        }
        for (auto &node : sp.nodes) {
            node.mark = 0;
        }
        sp.value = backup(sp.nodes, sp.edges, sp.outcomes, sp.slots, 0);
    }
    std::vector<float> gaps;
    gaps.reserve(deepLines.size());
    for (auto &line : deepLines) {
        if (!line.cached) {
            float sum = 0.f;
            for (int d = 0; d < line.drawCount; ++d) {
                const DeepDraw &draw = deepDraws[line.firstDraw + d];
                sum += draw.plan >= 0 ? saved[draw.plan].value : draw.exact;
            }
            line.deep = sum / static_cast<float>(line.drawCount);
            deepCache.set(slots[line.slot].key, line.deep);
        }
        gaps.push_back(line.deep - line.shallow);
    }
    // A second turn's value is a max over its lines, so it tends to come out above the network's
    // value of the same state. The leaves not deepened move by the median gap to stay comparable.
    std::sort(gaps.begin(), gaps.end());
    const std::size_t m = gaps.size();
    const float shift = m % 2 ? gaps[m / 2] : 0.5f * (gaps[m / 2 - 1] + gaps[m / 2]);
    dst.shift = shift;
    std::vector<std::uint8_t> deepened(slots.size(), 0);
    for (const auto &line : deepLines) {
        deepened[line.slot] = 1;
        slots[line.slot].value = line.deep;
    }
    for (std::size_t s = 0; s < slots.size(); ++s) {
        if (!deepened[s] && !slots[s].exact) {
            slots[s].value += shift;
        }
    }
    backupRoot();
}

std::vector<std::pair<float, float>> TurnPlanner::deepLineValues() const {
    std::vector<std::pair<float, float>> out;
    out.reserve(deepLines.size());
    for (const auto &line : deepLines) {
        out.emplace_back(line.shallow, line.deep);
    }
    return out;
}
