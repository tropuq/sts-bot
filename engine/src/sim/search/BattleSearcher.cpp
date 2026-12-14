//
// Created by keega on 9/18/2021.
//

#include <mutex>
#include "sim/search/BattleSearcher.h"
#include "sim/search/ExpertKnowledge.h"

#include <algorithm>
#include <stdexcept>
#include <numeric>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <string>
#include <memory>
#include <unordered_set>
#include <random>
#include <cmath>

using namespace sts;

std::int64_t simulationIdx = 0; // for debugging

// Telemetry category for a chance node's stochastic action: 0 = END_TURN (monster rolls +
// start-of-turn draws), 1 = card play, 2 = other (potions, card selects).
static int chanceCat(const search::Action &a) {
    switch (a.getActionType()) {
        case search::ActionType::END_TURN: return 0;
        case search::ActionType::CARD:     return 1;
        default:                           return 2;
    }
}


namespace sts::search {
    thread_local search::BattleSearcher *g_debug_scum_search;

    // Arbitrary nonzero seed for the state hash accumulator.
    constexpr std::uint64_t HASH_SEED = 14695981039346656037ULL;

    // Mix one whole word into the accumulator (MurmurHash3 x64 body, one 64-bit lane). This
    // touches the value in a handful of ops, with strong avalanche. The hash is used only to bucket
    // nodes in stateToNode -- collisions are resolved exactly by equalForSearch -- so a different
    // hash value changes only the bucketing performance, never the node graph or the search result.
    inline void hash_combine(std::uint64_t& hash, std::uint64_t value) {
        constexpr std::uint64_t c1 = 0x87c37b91114253d5ULL;
        constexpr std::uint64_t c2 = 0x4cf5ad432745937fULL;
        value *= c1;
        value = (value << 31) | (value >> 33);
        value *= c2;
        hash ^= value;
        hash = (hash << 27) | (hash >> 37);
        hash = hash * 5 + 0x52dce729ULL;
    }

    inline void hash_combine(std::uint64_t& hash, std::uint32_t value) {
        hash_combine(hash, static_cast<std::uint64_t>(value));
    }

    inline void hash_combine(std::uint64_t& hash, int value) {
        hash_combine(hash, static_cast<std::uint64_t>(static_cast<std::uint32_t>(value)));
    }

    inline void hash_combine(std::uint64_t& hash, bool value) {
        hash_combine(hash, static_cast<std::uint64_t>(value ? 1u : 0u));
    }

    // Hash BattleContext state for graph search deduplication
    // Only hashes observable game state, not internal RNG or debug counters
    std::size_t hashBattleState(const BattleContext& bc) {
        std::uint64_t hash = HASH_SEED;

        // Hash turn and outcome
        hash_combine(hash, bc.turn);
        hash_combine(hash, static_cast<int>(bc.outcome));
        hash_combine(hash, static_cast<int>(bc.inputState));

        // Hash player state
        const auto& p = bc.player;
        hash_combine(hash, p.curHp);
        hash_combine(hash, p.maxHp);
        hash_combine(hash, p.block);
        hash_combine(hash, p.energy);
        hash_combine(hash, p.cardsPlayedThisTurn);
        hash_combine(hash, p.statusBits0);
        hash_combine(hash, p.statusBits1);
        hash_combine(hash, p.strength);
        hash_combine(hash, p.dexterity);

        // Hash monsters
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto& m = bc.monsters.arr[i];
            hash_combine(hash, static_cast<int>(m.id));
            hash_combine(hash, m.curHp);
            hash_combine(hash, m.maxHp);
            hash_combine(hash, m.block);
            hash_combine(hash, m.statusBits);
            hash_combine(hash, static_cast<int>(m.moveHistory[0]));
            // Pending vs already-rolled intent are different information sets (Runic Dome).
            // The rollInputs snapshot is left to equalForSearch's exact comparison.
            hash_combine(hash, static_cast<int>(m.pendingMoveRolls));
        }

        // Hash the hand as a multiset: combine per-card hashes COMMUTATIVELY (sum) so
        // permutations hash identically without sorting a scratch copy (this is the hot path:
        // every getOrCreateNode hashes). equalForSearch compares the hand as a multiset to
        // match; extra cross-multiset collisions from the commutative fold are resolved there.
        hash_combine(hash, bc.cards.cardsInHand);
        {
            std::uint64_t handAcc = 0;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                const auto& c = bc.cards.hand[i];
                std::uint64_t ch = 0;
                hash_combine(ch, static_cast<int>(c.id));
                hash_combine(ch, c.cost);
                hash_combine(ch, c.costForTurn);
                hash_combine(ch, c.upgraded);
                handAcc += ch;
            }
            hash_combine(hash, handAcc);
        }

        // Hash draw pile with position (the sorted unknown region hashes canonically; the known
        // top/bottom stacks are position-significant). The known counts distinguish a known top
        // [A,B] from an unknown {A,B} — different information sets even with equal contents.
        hash_combine(hash, bc.cards.drawPile.knownCount());
        hash_combine(hash, bc.cards.drawPile.knownBottom());
        hash_combine(hash, static_cast<int>(bc.cards.drawPile.size()));
        for (int i = 0; i < static_cast<int>(bc.cards.drawPile.size()); ++i) {
            hash_combine(hash, i);
            hash_combine(hash, static_cast<int>(bc.cards.drawPile[i].id));
        }

        // Hash discard pile (including position for ordering)
        hash_combine(hash, static_cast<int>(bc.cards.discardPile.size()));
        int discardIdx = 0;
        for (const auto& c : bc.cards.discardPile) {
            hash_combine(hash, discardIdx++); // Position in discard
            hash_combine(hash, static_cast<int>(c.id));
        }

        // Hash exhaust pile contents (iteration order is order-sensitive via the accumulator)
        hash_combine(hash, static_cast<int>(bc.cards.exhaustPile.size()));
        for (const auto& c : bc.cards.exhaustPile) {
            hash_combine(hash, static_cast<int>(c.id));
        }

        // Hash potions
        hash_combine(hash, bc.potionCount);
        for (int i = 0; i < bc.potionCount; ++i) {
            hash_combine(hash, static_cast<int>(bc.potions[i]));
        }

        return hash;
    }

    // The search's dedup table's hash: the same information as hashBattleState in fewer mixing rounds (a card's fields,
    // a monster's, packed into one word). Only the table's bucketing sees it: a lookup compares states exactly, so the
    // node a state finds, and the search, are the same with any hash. hashBattleState itself stays: it also seeds the
    // turn planner's deeper search, TurnMcts and NextTurn, whose play its values decide.
    static std::size_t dedupHash(const BattleContext &bc) {
        std::uint64_t hash = HASH_SEED;
        const auto u16 = [](int v) { return static_cast<std::uint64_t>(static_cast<std::uint16_t>(v)); };
        const auto u32 = [](int v) { return static_cast<std::uint64_t>(static_cast<std::uint32_t>(v)); };
        const auto &p = bc.player;
        hash_combine(hash, u16(bc.turn) | u16(static_cast<int>(bc.outcome)) << 16
                           | u16(static_cast<int>(bc.inputState)) << 32 | u16(p.cardsPlayedThisTurn) << 48);
        hash_combine(hash, u16(p.curHp) | u16(p.maxHp) << 16 | u16(p.block) << 32 | u16(p.energy) << 48);
        hash_combine(hash, p.statusBits0);
        hash_combine(hash, static_cast<std::uint64_t>(p.statusBits1) | u16(p.strength) << 32 | u16(p.dexterity) << 48);
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            hash_combine(hash, u16(static_cast<int>(m.id)) | u16(m.curHp) << 16 | u16(m.maxHp) << 32 | u16(m.block) << 48);
            hash_combine(hash, static_cast<std::uint64_t>(m.statusBits) | u16(static_cast<int>(m.moveHistory[0])) << 32
                               | u16(static_cast<int>(m.pendingMoveRolls)) << 48);
        }
        // the hand as a multiset (a commutative sum), as equalForSearch compares it
        std::uint64_t handAcc = 0;
        for (int i = 0; i < bc.cards.cardsInHand; ++i) {
            const auto &c = bc.cards.hand[i];
            std::uint64_t ch = 0;
            hash_combine(ch, u16(static_cast<int>(c.id)) | u16(c.cost) << 16 | u16(c.costForTurn) << 32
                             | static_cast<std::uint64_t>(c.upgraded) << 48);
            handAcc += ch;
        }
        hash_combine(hash, handAcc + u32(bc.cards.cardsInHand));
        const auto &dp = bc.cards.drawPile;
        hash_combine(hash, u16(dp.knownCount()) | u16(dp.knownBottom()) << 16 | u32(dp.size()) << 32);
        for (int i = 0; i < dp.size(); ++i) {
            hash_combine(hash, u32(i) << 32 | u16(static_cast<int>(dp[i].id)));
        }
        hash_combine(hash, u32(bc.cards.discardPile.size()) << 32 | u32(bc.cards.exhaustPile.size()));
        for (const auto &c : bc.cards.discardPile) {
            hash_combine(hash, u16(static_cast<int>(c.id)) | std::uint64_t{1} << 16);
        }
        for (const auto &c : bc.cards.exhaustPile) {
            hash_combine(hash, u16(static_cast<int>(c.id)) | std::uint64_t{2} << 16);
        }
        std::uint64_t potions = static_cast<std::uint64_t>(bc.potionCount);
        for (int i = 0; i < bc.potionCount; ++i) {
            potions = potions * 131 + static_cast<std::uint64_t>(bc.potions[i]);
        }
        hash_combine(hash, potions);
        return hash;
    }
}



// The open-addressed dedup table's smallest size: 64k slots * 16B = 1 MB, which comfortably holds any sensible
// simulationCountBase while keeping the load factor low so probe chains stay short.
static constexpr std::size_t kDedupSlots = std::size_t(1) << 16;

// Nodes of the process's finished searchers, for its next searcher. Python builds a new searcher for every decision,
// so without this every node of every search is allocated, default-built and freed again. A recycled node is reset by
// allocNode and a decision node gets its state by copy or swap before anything reads it, so the search is the same
// either way. At most kNodeStashMax nodes stay: tm's 30k simulations at a boss make about 30k decision nodes and their
// chance nodes. A process keeps that memory anyway (after such a search glibc keeps the freed nodes' pages: RSS stayed
// at 492 MB, measured 2026-11-23).
// One stash for the process, not one a thread (until 2026-11-29): the games search in a pool thread (runner.run_games,
// cpu_threads) and Python drops the searcher in the main thread, so a thread's stash filled the main thread's, which
// never searches, while the search thread built every tree anew: about 0.4 GB of idle nodes a worker.
// Paired pool of recycled (nodes, state buffers) from finished searchers: up to kStashPoolMax slots so concurrent
// search threads each keep a warm pool without thrashing or independently swapping nodes vs states.
struct StashSlot {
    std::vector<std::unique_ptr<search::BattleSearcher::Node>> nodes;
    std::vector<std::unique_ptr<BattleContext>> states;
    std::uint64_t returned = 0;   // gStashUses when the slot came back
};
static std::mutex gStashMutex;
static std::uint64_t gStashUses = 0;   // searchers made so far
static std::vector<StashSlot> gStashPool;
static constexpr std::size_t kNodeStashMax = 65536;
static constexpr std::size_t kStashPoolMax = 4;
// A slot nobody took for this many searchers is freed (2026-12-03): a searcher that overlaps another one leaves a second
// slot behind, which a process that searches in one thread never takes again (about 0.25 GB after a hallway fight, 0.5 GB
// after a boss). That many decisions last a few fights, and threads that search at once each take a slot at every one.
static constexpr std::uint64_t kStashIdleMax = 256;

search::BattleSearcher::BattleSearcher(const BattleContext &bc, search::EvalFnc _evalFnc)
    : rootState(new BattleContext(bc)), evalFnc(std::move(_evalFnc)), randGen(bc.seed+bc.floorNum), rolloutAgent(true, bc.seed+bc.floorNum) {
    {
        std::lock_guard<std::mutex> lock(gStashMutex);
        ++gStashUses;
        if (!gStashPool.empty()) {
            // the largest slot: taking a small one that lies on top would grow it into a second large one
            auto largest = std::max_element(gStashPool.begin(), gStashPool.end(),
                [](const StashSlot &a, const StashSlot &b) {
                    if (a.nodes.size() != b.nodes.size()) {
                        return a.nodes.size() < b.nodes.size();
                    }
                    // Reuse the newest equal slot so a serial worker lets its other slots expire.
                    return a.returned < b.returned;
                });
            allNodes.swap(largest->nodes);
            freeStates.swap(largest->states);
            gStashPool.erase(largest);
        }
    }
    // The dedup table comes at its first use (ensureDedupCapacity, getOrCreateNode), not here: a searcher that only
    // values end states (the tuning's rollouts build hundreds a fight) never needs its 1 MB. Lookups compare states
    // exactly, so the search is the same either way.
    // Allocate the root + populate dedup state for one-off `BattleSearcher(bc); search(N);` callers
    // (test.cpp, pybind). playoutBattle's reuse-across-decisions path overrides via rerootAt later.
    resetForSearch();
}

search::BattleSearcher::~BattleSearcher() {
    if (allNodes.empty() && freeStates.empty()) {
        return;
    }
    if (allNodes.size() > kNodeStashMax) {
        allNodes.resize(kNodeStashMax);
    }
    if (freeStates.size() > kNodeStashMax) {
        freeStates.resize(kNodeStashMax);
    }
    std::vector<StashSlot> idle;   // freed after the lock is released
    std::lock_guard<std::mutex> lock(gStashMutex);
    for (auto it = gStashPool.begin(); it != gStashPool.end();) {
        if (gStashUses - it->returned > kStashIdleMax) {
            idle.push_back(std::move(*it));
            it = gStashPool.erase(it);
        } else {
            ++it;
        }
    }
    if (gStashPool.size() < kStashPoolMax) {
        gStashPool.push_back({std::move(allNodes), std::move(freeStates), gStashUses});
    } else {
        auto smallest = std::min_element(gStashPool.begin(), gStashPool.end(),
            [](const StashSlot &a, const StashSlot &b) { return a.nodes.size() < b.nodes.size(); });
        if (allNodes.size() > smallest->nodes.size()) {
            smallest->nodes.swap(allNodes);
            smallest->states.swap(freeStates);
            smallest->returned = gStashUses;
        }
    }
}

std::vector<std::array<std::size_t, 4>> search::searchStash() {
    std::lock_guard<std::mutex> lock(gStashMutex);
    std::vector<std::array<std::size_t, 4>> out;
    for (const auto &slot : gStashPool) {
        const auto held = std::count_if(slot.nodes.begin(), slot.nodes.end(), [](const auto &n) { return n->statePtr != nullptr; });
        std::size_t edges = 0;
        for (const auto &n : slot.nodes) {
            edges += n->edges.capacity();
        }
        out.push_back({slot.nodes.size(), static_cast<std::size_t>(held), slot.states.size(), edges * sizeof(search::BattleSearcher::Edge)});
    }
    return out;
}

void search::BattleSearcher::setRoot(const BattleContext &bc) {
    *rootState = bc;
    // Reseed exactly as the constructor does, so each decision's rollouts are independent of the
    // previous decision's -- matching the old behavior of constructing a fresh searcher per move.
    randGen.seed(bc.seed + bc.floorNum);
    rolloutAgent = SimpleAgent(true, bc.seed + bc.floorNum);
    resetForSearch();
}

void search::BattleSearcher::rerootAt(Node* newRoot) {
    // Tree reuse: leave the node pool + dedup table alone (the chosen subtree's cached visits and
    // evals serve as a head start for the new search). Just redirect root and reseed rng so the
    // new decision's rollouts behave the same as if we'd constructed a fresh searcher at this state.
    root = newRoot;
    *rootState = newRoot->state();
    evalSeen = false;
    {
        Random g = rootState->rng;
        rolloutSeedBase = static_cast<std::uint64_t>(g.randomLong()) ^ 0x9E3779B97F4A7C15ULL;
        rolloutCount = 0;
    }
    randGen.seed(rootState->seed + rootState->floorNum);
    rolloutAgent = SimpleAgent(true, rootState->seed + rootState->floorNum);
}

std::int64_t search::BattleSearcher::rerootAtAction(const Action &a) {
    if (root == nullptr || root->isRandomNode) {
        return -1;
    }
    for (const auto &e : root->edges) {
        if (!(e.action == a)) {
            continue;
        }
        Node *n = e.node;
        if (n == nullptr || n->isRandomNode || isTerminalState(n->state())) {
            return -1;
        }
        rerootAt(n);
        halvingPick = -1;
        forcedPath.clear();
        return n->simulationCount;
    }
    return -1;
}

// Claims a node from the pool: recycles allNodes[poolUsed] (resetting its bookkeeping but keeping
// its allocated state/edges storage) or grows the pool. Node addresses are stable because allNodes
// holds unique_ptrs, so edges may keep raw pointers across reallocations of the outer vector.
search::BattleSearcher::Node* search::BattleSearcher::allocNode(bool decision) {
    Node* n;
    if (poolUsed < allNodes.size()) {
        n = allNodes[poolUsed++].get();
        poolHigh = std::max(poolHigh, poolUsed);
        n->edges.clear();
        n->simulationCount = 0;
        n->evaluationSum = 0;
        n->evaluationSumSq = 0;
        n->isRandomNode = false;
        n->parent = nullptr;
        n->outcomesGenerated = 0;
        n->randomnessBase = 0;
        n->stochasticAction = Action{};
        n->value = 0;
        n->ownSum = 0;
        n->ownCount = 0;
        n->prior.clear();
        n->priorState = 0;
    } else {
        allNodes.push_back(std::make_unique<Node>());
        ++poolUsed;
        poolHigh = std::max(poolHigh, poolUsed);
        n = allNodes.back().get();
    }
    if (decision && n->statePtr == nullptr) {
        if (freeStates.empty()) {
            n->statePtr = std::make_unique<BattleContext>();
        } else {
            n->statePtr = std::move(freeStates.back());
            freeStates.pop_back();
        }
    } else if (!decision && n->statePtr != nullptr) {
        freeStates.push_back(std::move(n->statePtr));
    }
    return n;
}

void search::BattleSearcher::ensureDedupCapacity(std::size_t entries) {
    const std::size_t used = dedupUsed;
    if (!stateToNode.empty() && 2 * (used + entries) <= stateToNode.size()) {
        return;
    }
    std::size_t size = std::max(stateToNode.size(), kDedupSlots);
    while (size < 2 * (used + entries)) {
        size *= 2;
    }
    std::vector<DedupSlot> table(size, DedupSlot{0, nullptr});
    const std::size_t mask = size - 1;
    for (const auto &slot : stateToNode) {
        if (slot.node == nullptr) {
            continue;
        }
        std::size_t i = slot.hash & mask;
        while (table[i].node != nullptr) {
            i = (i + 1) & mask;
        }
        table[i] = slot;
    }
    stateToNode.swap(table);
    stateToNodeMask = mask;
}

// Copies `state` into the node when a new node is created; `state` is left intact either way,
// so callers may still read it.
search::BattleSearcher::Node* search::BattleSearcher::getOrCreateNode(BattleContext &&state) {
    const std::size_t hash = search::dedupHash(state);
    if (stateToNode.empty()) {
        ensureDedupCapacity(1);  // the table's first use (a lone step, without search's sizing)
    }

    // Linear probe the open-addressed table; equalForSearch resolves hash collisions exactly.
    std::size_t i = hash & stateToNodeMask;
    while (stateToNode[i].node != nullptr) {
        if (stateToNode[i].hash == hash && stateToNode[i].node->state().equalForSearch(state)) {
            lastNodeWasCreated = false;
            return stateToNode[i].node;
        }
        i = (i + 1) & stateToNodeMask;
    }

    Node* newNode = allocNode(true);
    // Copy rather than move-assign: the caller's scratch buffer keeps its pile vectors and their
    // capacity, and a recycled node's vectors take the cards into theirs, so the steady-state
    // expansion loop performs no heap allocation at all. Until 2026-12-09 a swap: three moves of
    // the state's ~1.6 KB of fields instead of one copy (the same node either way).
    newNode->state() = state;
    stateToNode[i] = {hash, newNode};
    ++dedupUsed;
    lastNodeWasCreated = true;
    ++stats.nodesCreated;
    return newNode;
}

bool search::BattleSearcher::resetForSearch() {
    g_debug_scum_search = this;

    // Recycle the pool rather than freeing it: reclaim every node for reuse and drop the dedup map.
    poolUsed = 0;
    if (!stateToNode.empty()) {
        std::memset(stateToNode.data(), 0, stateToNode.size() * sizeof(DedupSlot));
    }
    dedupUsed = 0;
    root = allocNode(true);
    root->state() = *rootState;
    evalSeen = false;
    {
        Random g = rootState->rng;
        rolloutSeedBase = static_cast<std::uint64_t>(g.randomLong()) ^ 0x9E3779B97F4A7C15ULL;
        rolloutCount = 0;
    }

    if (isTerminalState(root->state())) {
        root->evaluationSum = evaluateEndState(root->state());
        root->value = root->evaluationSum;
        root->simulationCount = 1;
        return false;
    }
    return true;
}

void search::BattleSearcher::search(int64_t simulations) {
    g_debug_scum_search = this;
    // Root setup (setRoot/rerootAt) has run; if root is already terminal we have nothing to do.
    if (isTerminalState(root->state())) return;
    if (mastWeight <= 0) {
        searchBody(simulations);
        return;
    }
    // MAST: the rollouts play by the search's own table, and the thread's comes back however the search ends.
    struct Restore {
        const PlayPolicy *policy;
        ~Restore() { threadPlayPolicy = policy; }
    } restore{threadPlayPolicy};
    mastStart();
    searchBody(simulations);
}

void search::BattleSearcher::mastStart() {
    if (threadPlayPolicy != nullptr) {
        mastPolicy = *threadPlayPolicy;
    } else {
        defaultPlayPriorities(mastPolicy.cardPlay);
        mastPolicy.blockOffset = 4;  // the agent's default without a table (STS_BLOCK_OFFSET)
        mastPolicy.calm = false;
    }
    std::copy_n(mastPolicy.cardPlay, 372, mastBase);
    std::copy_n(mastPolicy.cardPlayCalm, 372, mastBaseCalm);
    std::fill_n(mastSum, 372, 0.0);
    std::fill_n(mastCount, 372, 0);
    mastAllSum = 0;
    mastAllCount = 0;
    mastSince = 0;
    mastPlayed.clear();
    threadPlayPolicy = &mastPolicy;
}

void search::BattleSearcher::mastAdd(double value) {
    mastAllSum += value;
    ++mastAllCount;
    std::sort(mastPlayed.begin(), mastPlayed.end());
    mastPlayed.erase(std::unique(mastPlayed.begin(), mastPlayed.end()), mastPlayed.end());
    for (const int id : mastPlayed) {
        mastSum[id] += value;
        ++mastCount[id];
    }
    mastPlayed.clear();
    if (++mastSince < std::max(1, mastEvery)) {
        return;
    }
    mastSince = 0;
    const double all = mastAllSum / static_cast<double>(mastAllCount);
    for (int id = 0; id < 372; ++id) {
        const int shift = mastCount[id] >= mastMin
                ? static_cast<int>(std::lround(mastWeight * (mastSum[id] / mastCount[id] - all))) : 0;
        mastPolicy.cardPlay[id] = std::clamp(mastBase[id] - shift, 1, 4000);
        mastPolicy.cardPlayCalm[id] = std::clamp(mastBaseCalm[id] - shift, 1, 4000);
    }
}

void search::BattleSearcher::searchBody(int64_t simulations) {
    if (powerMean > 1 && leafFnc) {
        throw std::runtime_error("BattleSearcher: power_mean does not work with a leaf model");
    }
    // Nodes still waiting for the policy when the search ends go back to "not asked": a later search on the same
    // tree (reroot) asks again, and the pool may hand the nodes out anew.
    struct PendingReset {
        BattleSearcher &s;
        ~PendingReset() {
            for (Node *n : s.pendingPrior) {
                n->priorState = 0;
            }
            s.pendingPrior.clear();
            s.priorSince = 0;
        }
    } pendingReset{*this};
    // Each step adds at most one node to the dedup table.
    ensureDedupCapacity(static_cast<std::size_t>(std::max<std::int64_t>(simulations, 0)) + 16);

    if (turnHalving > 0) {
        std::vector<int> path;
        halvingPick = -1;
        halvingPick = halveAt(path, simulations);
        forcedPath.clear();
        flushLeaves();
        return;
    }
    if (rootHalving) {
        searchByHalving(simulations);
        flushLeaves();
        return;
    }

    constexpr std::int64_t checkEvery = 256;
    const std::int64_t ucbEvery = std::max(1, ucbStopEvery);
    const auto ucbFrom = static_cast<std::int64_t>(std::ceil(ucbStopMinShare * static_cast<double>(simulations)));
    for (std::int64_t simCount = 0; simCount < simulations; ++simCount) {
        step();
        if (ucbStopZ > 0 && (simCount + 1) % ucbEvery == 0 && simCount + 1 >= ucbFrom && root->edges.size() > 1
                && ucbSettled()) {
            break;
        }
        if (earlyStop && (simCount + 1) % checkEvery == 0 && root->edges.size() > 1) {
            std::int32_t first = 0, second = 0;
            for (const auto &e : root->edges) {
                if (e.visitCount > first) {
                    second = first;
                    first = e.visitCount;
                } else if (e.visitCount > second) {
                    second = e.visitCount;
                }
            }
            if (first - second > simulations - simCount - 1) {
                break;
            }
        }
    }
    flushLeaves();
}

void search::BattleSearcher::searchByHalving(int64_t simulations) {
    halvingPick = -1;
    if (simulations <= 0) return;
    step();  // lists the root's moves
    --simulations;
    const int moves = static_cast<int>(root->edges.size());
    if (moves < 2) {
        for (std::int64_t i = 0; i < simulations; ++i) step();
        return;
    }
    const auto value = [this](int i) {
        const Node *n = root->edges[i].node;
        return n == nullptr || n->simulationCount == 0 ? -std::numeric_limits<double>::infinity() : nodeValue(*n);
    };
    std::vector<int> alive(moves);
    std::iota(alive.begin(), alive.end(), 0);
    if (halvingTop > 0 && moves > halvingTop && (threadPlayPolicy || !rootPrior.empty()) && !root->isRandomNode
            && root->state().inputState == InputState::PLAYER_NORMAL) {
        // Gumbel top-k: the top halvingTop moves by prior + Gumbel noise are a sample without replacement from the
        // softmax of the prior. The prior: the policy head's logits when set (A1), else the card table's places.
        std::vector<double> place;
        if (rootPrior.empty()) {
            place = tablePlaces(*root);
        } else {
            double low = std::numeric_limits<double>::infinity();
            for (const auto &p : rootPrior) {
                low = std::min(low, p.second);
            }
            for (const auto &e : root->edges) {
                double v = low - 10.0;
                for (const auto &p : rootPrior) {
                    if (p.first == e.action.bits) {
                        v = p.second;
                        break;
                    }
                }
                place.push_back(v);
            }
        }
        std::mt19937_64 g(rolloutSeedBase ^ 0x6A09E667F3BCC909ULL);
        std::uniform_real_distribution<double> u(1e-12, 1.0);
        std::vector<double> score(moves);
        for (int i = 0; i < moves; ++i) {
            score[i] = halvingPrior * place[i] - std::log(-std::log(u(g)));
        }
        std::partial_sort(alive.begin(), alive.begin() + halvingTop, alive.end(),
                          [&](int a, int b) { return score[a] > score[b]; });
        alive.resize(halvingTop);
    }
    int rounds = 0;
    for (int n = static_cast<int>(alive.size()); n > 1; n = (n + 1) / 2) ++rounds;
    const std::int64_t perRound = simulations / rounds;
    const int stopEvery = std::max(1, halvingStopEvery);
    const auto stopFrom = static_cast<std::int64_t>(std::ceil(halvingStopMinShare * static_cast<double>(simulations)));
    std::int64_t spent = 0;  // simulations of the rounds so far (halvingStopMinShare)
    std::uint64_t round = 0;
    while (alive.size() > 1) {
        ++round;
        const std::int64_t each = std::max<std::int64_t>(1, perRound / static_cast<std::int64_t>(alive.size()));
        for (std::int64_t i = 0; i < each; ++i) {
            for (const int edge : alive) {
                if (halvingCommonDraws) {
                    // the i-th simulation of every move in this round: the same rollout rng and outcome picks
                    rolloutCount = (round << 32) + static_cast<std::uint64_t>(i);
                    std::uint64_t z = rolloutSeedBase + rolloutCount + 0x9E3779B97F4A7C15ULL;  // splitmix64
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    randGen.seed(static_cast<std::uint32_t>(z ^ (z >> 31)));
                }
                forcedPath.assign(1, edge);
                step();
            }
            spent += static_cast<std::int64_t>(alive.size());
            if (halvingStopZ > 0 && (i + 1) % stopEvery == 0 && spent >= stopFrom && halvingSettled(alive)) {
                forcedPath.clear();
                return;
            }
        }
        std::stable_sort(alive.begin(), alive.end(), [&](int a, int b) { return value(a) > value(b); });
        alive.resize((alive.size() + 1) / 2);
    }
    forcedPath.clear();
    halvingPick = alive[0];
}

bool search::BattleSearcher::ucbSettled() const {
    // The most visited root move (the first of equals, as getBestAction picks it) against every other root move.
    int lead = -1;
    std::int32_t most = -1;
    for (int e = 0; e < static_cast<int>(root->edges.size()); ++e) {
        if (root->edges[e].visitCount > most) {
            most = root->edges[e].visitCount;
            lead = e;
        }
    }
    const Node *leader = root->edges[lead].node;
    if (leader == nullptr || leader->simulationCount < 2) {
        return false;
    }
    const auto se2 = [](const Node &n) {
        const double c = static_cast<double>(n.simulationCount);
        const double m = n.evaluationSum / c;
        return std::max(0.0, n.evaluationSumSq / c - m * m) / c;
    };
    const double best = nodeValue(*leader);
    const double leaderSe2 = se2(*leader);
    for (int e = 0; e < static_cast<int>(root->edges.size()); ++e) {
        const Node *n = root->edges[e].node;
        if (e == lead || n == leader) {
            continue;  // two moves to one state are one move
        }
        if (n == nullptr || n->simulationCount < 2) {
            return false;
        }
        if (nodeValue(*n) - best + ucbStopZ * std::sqrt(leaderSe2 + se2(*n)) >= ucbStopEps) {
            return false;
        }
    }
    return true;
}

bool search::BattleSearcher::halvingSettled(const std::vector<int> &alive) {
    // The leader by value among the moves still in (the first of equals, as the halving's stable sort keeps them).
    int lead = -1;
    double best = -std::numeric_limits<double>::infinity();
    for (const int e : alive) {
        const Node *n = root->edges[e].node;
        if (n == nullptr || n->simulationCount < 2) {
            return false;
        }
        const double q = nodeValue(*n);
        if (q > best) {
            best = q;
            lead = e;
        }
    }
    // The squared standard error of a node's mean value.
    const auto se2 = [](const Node &n) {
        const double c = static_cast<double>(n.simulationCount);
        const double m = n.evaluationSum / c;
        return std::max(0.0, n.evaluationSumSq / c - m * m) / c;
    };
    const Node &leader = *root->edges[lead].node;
    const double leaderSe2 = se2(leader);
    for (const int e : alive) {
        const Node *n = root->edges[e].node;
        if (e == lead || n == &leader) {
            continue;  // two moves to one state are one move
        }
        if (nodeValue(*n) - best + halvingStopZ * std::sqrt(leaderSe2 + se2(*n)) >= halvingStopEps) {
            return false;
        }
    }
    halvingPick = lead;
    return true;
}

int search::BattleSearcher::halveAt(std::vector<int> &path, std::int64_t budget) {
    // The node at the end of the path, if the path still runs through decision nodes.
    const auto resolve = [&]() -> Node* {
        Node *n = root;
        for (const int i : path) {
            if (n == nullptr || n->isRandomNode || i >= static_cast<int>(n->edges.size())) return nullptr;
            n = n->edges[i].node;
        }
        return n;
    };
    const auto spend = [&](std::int64_t k) {
        for (; k > 0; --k) {
            forcedPath = path;
            step();
        }
    };
    Node *node = resolve();
    // A new node gets its moves listed at its second visit: the first creates it and rolls out from it.
    for (int i = 0; i < 2 && budget > 0 && (node == nullptr || (!node->isRandomNode && node->edges.empty()
                                                                 && !isTerminalState(node->state()))); ++i) {
        spend(1);
        --budget;
        node = resolve();
    }
    if (node == nullptr || node->isRandomNode || isTerminalState(node->state()) || node->edges.size() < 2
        || node->state().turn != root->state().turn) {
        spend(budget);
        return node != nullptr && !node->isRandomNode && node->edges.size() == 1 ? 0 : -1;
    }
    const auto value = [this, node](int i) {
        const Node *n = node->edges[i].node;
        return n == nullptr || n->simulationCount == 0 ? -std::numeric_limits<double>::infinity() : nodeValue(*n);
    };
    std::vector<int> alive(node->edges.size());
    std::iota(alive.begin(), alive.end(), 0);
    int rounds = 0;
    for (auto n = alive.size(); n > 1; n = (n + 1) / 2) ++rounds;
    const std::int64_t perRound = budget / rounds;
    while (alive.size() > 1) {
        const std::int64_t each = std::max<std::int64_t>(1, perRound / static_cast<std::int64_t>(alive.size()));
        for (const int e : alive) {
            path.push_back(e);
            const Node *child = node->edges[e].node;
            if (each >= turnHalving && (child == nullptr || !child->isRandomNode)) {
                halveAt(path, each);
            } else {
                spend(each);
            }
            path.pop_back();
        }
        std::stable_sort(alive.begin(), alive.end(), [&](int a, int b) { return value(a) > value(b); });
        alive.resize((alive.size() + 1) / 2);
    }
    return alive[0];
}

void search::BattleSearcher::searchForMicros(int64_t maxMicros) {
    g_debug_scum_search = this;
    if (isTerminalState(root->state())) return;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(maxMicros);

    // Amortize the clock read over a small batch of steps. A single step (one tree descent plus a
    // rollout to a terminal state) ranges from well under a microsecond to tens of microseconds, so
    // a batch this size keeps both the now() overhead and the overshoot past the deadline negligible
    // relative to any usable time budget. The leading check makes a zero/expired budget a no-op.
    constexpr int stepsPerTimeCheck = 16;
    while (std::chrono::steady_clock::now() < deadline) {
        ensureDedupCapacity(stepsPerTimeCheck + 16);
        for (int i = 0; i < stepsPerTimeCheck; ++i) {
            step();
        }
    }    flushLeaves();
}

void search::BattleSearcher::step() {
    ++stats.steps;
    if (priorFnc) {
        ++priorSince;
        if (!pendingPrior.empty() && (static_cast<int>(pendingPrior.size()) >= priorBatch || priorSince >= priorEvery)) {
            flushPriors();
        }
    }
    searchStack.clear();
    searchStack.push_back(root);
    actionStack.clear();
    rolloutTurnHp.clear();  // the HP discount: a line that ends in the tree has no rollout part

    // Cycle guard: is `n` already on the descent path? Linear scan; depth is small in practice.
    auto onPath = [&](Node* n) {
        return std::find(searchStack.begin(), searchStack.end(), n) != searchStack.end();
    };

    Node* cur = root;
    Edge* stagedOutcomeEdge = nullptr;  // outcome 0 of a chance node created this iteration, already executed
    int depth = 0;
    std::size_t forcedAt = 0;           // the next edge of forcedPath; a chance node on the way ends the path
    while (true) {
        // turn / cardsPlayedThisTurn are NOT globally monotonic -- potion use and card-select
        // actions advance neither -- so the transposition graph can genuinely cycle. The known
        // case is drinking Entropic Brew, which can re-roll itself: a stochastic action whose
        // outcome is gameplay-identical to the pre-action state (differing only in rng, which
        // equalForSearch ignores), deduping the outcome back onto the path. The onPath guards
        // below break such cycles by rolling out instead of descending into an on-path node; this
        // bound is only a backstop for any cycle they fail to catch.
        if (++depth > 5000) {
            throw std::runtime_error("BattleSearcher::step descent exceeded depth bound");
        }

        if (cur->isRandomNode) {
            forcedAt = forcedPath.size();
            // Chance node: resolve one outcome (staged at creation, or sampled/selected), descend into it.
            Edge* outcomeEdge;
            if (stagedOutcomeEdge != nullptr) {
                outcomeEdge = stagedOutcomeEdge;
                stagedOutcomeEdge = nullptr;
            } else {
                outcomeEdge = selectChanceOutcome(*cur);
            }
            ++outcomeEdge->visitCount;
            Node* child = outcomeEdge->node;

            if (onPath(child)) {
                // Outcome reproduces a state already on the path -> cycle. Roll out instead.
                playoutFrom(child->state());
                return;
            }

            searchStack.push_back(child);

            if (child->simulationCount == 0) {
                playoutFrom(child->state());
                return;
            }
            cur = child;
            continue;
        }

        if (isTerminalState(cur->state())) {
            updateFromPlayout(searchStack, actionStack, cur->state());
            return;
        }

        if (cur->edges.empty()) {
            ++simulationIdx;
            enumerateActionsForNode(*cur, cur->state());
            if (cur->edges.empty()) {
                // No legal actions but not terminal: nothing to do but evaluate.
                updateFromPlayout(searchStack, actionStack, cur->state());
                return;
            }
        }

        int selectIdx;
        if (forcedAt < forcedPath.size() && forcedPath[forcedAt] < static_cast<int>(cur->edges.size())) {
            selectIdx = forcedPath[forcedAt++];
        } else {
            forcedAt = forcedPath.size();
            if (priorFnc && priorWeight > 0 && cur != root && cur->priorState == 0
                    && cur->simulationCount >= priorMinVisits && cur->edges.size() >= 2
                    && cur->state().inputState == InputState::PLAYER_NORMAL) {
                cur->priorState = 1;  // its prior comes with the next priorFnc call
                pendingPrior.push_back(cur);
            }
            selectIdx = selectBestEdgeToSearch(*cur);
        }
        Edge &edge = cur->edges[selectIdx];
        ++edge.visitCount;

        if (edge.node != nullptr) {
            // Already expanded: descend (transposition or revisit).
            if (onPath(edge.node)) {
                // Descending would revisit an on-path node -> cycle. Roll out instead (a chance
                // node holds no state of its own, so never the model here).
                BattleContext &rollout = (rolloutScratch = edge.node->state());
                rolloutToEnd(rollout, actionStack);
                updateFromPlayout(searchStack, actionStack, rollout);
                return;
            }
            actionStack.push_back(edge.action);
            cur = edge.node;
            searchStack.push_back(cur);
            continue;
        }

        // First traversal of this action: execute on a copy of the current state. The rng is
        // pre-seeded to Random(base + 0) so that, if the action turns out to be stochastic,
        // this execution is exactly chance outcome 0 and can be kept rather than redone.
        BattleContext &next = (expandScratch = cur->state());
        const Random preActionRng = next.rng;
        Random baseGen = preActionRng;
        const auto randomnessBase = static_cast<std::uint64_t>(baseGen.randomLong());
        next.rng = Random(randomnessBase);
        edge.action.execute(next);
        actionStack.push_back(edge.action);
        const bool rngChanged = next.rng.counter != 0;

        if (rngChanged) {
            // Stochastic action: create a chance node that sources its pre-action state
            // from `cur` and resolves outcomes via Random(randomnessBase + N). `next` already
            // holds outcome 0; record it as the chance node's first edge and stage that edge
            // for the descent at the top of the next loop iteration.
            Node* chance = allocNode(false);
            chance->isRandomNode = true;
            chance->stochasticAction = edge.action;
            chance->parent = cur;
            chance->randomnessBase = randomnessBase;
            chance->outcomesGenerated = 1;
            edge.node = chance;

            ++stats.chanceOutcomesSampled;
            ++stats.wSampled[chanceCat(edge.action)];
            Edge outcomeEdge;
            outcomeEdge.action = Action{};
            outcomeEdge.node = getOrCreateNode(std::move(next));
            if (!lastNodeWasCreated) ++stats.chanceTranspositions;  // fresh chance node: no siblings yet
            outcomeEdge.rngAdvanceSteps = 0;
            outcomeEdge.samples = 1;
            chance->edges.push_back(outcomeEdge);
            stagedOutcomeEdge = &chance->edges.back();

            cur = chance;
            searchStack.push_back(cur);
            continue;  // staged outcome consumed at the top of the loop next iteration
        }

        // Deterministic action: the rng was never read, so undo the pre-seed, then deduplicate
        // into a decision node. Move `next` in: it is consumed only if a new node is created
        // (see getOrCreateNode), so the two reads of `next` below are safe -- each is reached
        // only when the node already existed and `next` was left intact.
        next.rng = preActionRng;
        Node* child = getOrCreateNode(std::move(next));
        if (!lastNodeWasCreated) ++stats.detTranspositions;
        edge.node = child;

        if (onPath(child)) {
            // Existing on-path node (a brand-new node is never on the path) -> next intact.
            // Deterministic action cycled back to an on-path node. Roll out instead.
            playoutFrom(next);
            return;
        }

        searchStack.push_back(child);

        if (child->simulationCount == 0) {
            // Brand-new node (only new nodes have simulationCount 0 here) -> next was moved into
            // child->state, which now holds exactly what next did (rng included).
            playoutFrom(child->state());
            return;
        }
        cur = child;  // transposed into an existing node: keep selecting downward
    }
}

void search::BattleSearcher::updateFromPlayout(const std::vector<Node *> &stack, const std::vector<Action> &actionStack, const BattleContext &endState) {
    // Every simulation ends here exactly once: record how deep it got in-tree and how many
    // chance nodes sat on its path (budget-fragmentation telemetry).
    stats.depthSum += static_cast<std::int64_t>(stack.size());
    for (const auto *n : stack) {
        if (n->isRandomNode) {
            ++stats.chanceDepthSum;
        }
    }
    ++endedCount;
    endedPotions += endState.potionCount;
    if (endState.outcome == Outcome::PLAYER_VICTORY) {
        endedWonValue += evalWeights.winBonus + endState.postBattleHealedHp();
    }
    const double value = evaluateEndState(endState, evalWeights.hpDiscount != 1.0 ? lineHpShift(stack, endState) : 0.0);
    backup(stack, value);
    if (mastWeight > 0) {
        mastAdd(value);
    }
}

void search::BattleSearcher::playoutFrom(const BattleContext &leaf) {
    if (!leafFnc || leafMix >= 1.0 || isTerminalState(leaf) || leaf.inputState != InputState::PLAYER_NORMAL) {
        BattleContext &rollout = (rolloutScratch = leaf);
        rolloutToEnd(rollout, actionStack);
        updateFromPlayout(searchStack, actionStack, rollout);
        return;
    }
    const BattleContext *valued = &leaf;
    if (leafRolloutTurns > 0) {
        BattleContext &rollout = (rolloutScratch = leaf);
        rolloutToEnd(rollout, actionStack, leafRolloutTurns);
        if (isTerminalState(rollout) || rollout.inputState != InputState::PLAYER_NORMAL) {
            updateFromPlayout(searchStack, actionStack, rollout);
            return;
        }
        valued = &rollout;
    }
    if (pendingUsed == pendingLeaves.size()) {
        pendingLeaves.emplace_back();
    }
    PendingLeaf &p = pendingLeaves[pendingUsed++];
    p.stack = searchStack;
    p.state = *valued;
    p.lossValue = evaluateEndState(*valued, evalWeights.hpDiscount != 1.0 ? lineHpShift(searchStack, *valued) : 0.0);
    stats.depthSum += static_cast<std::int64_t>(searchStack.size());
    for (auto *n : searchStack) {
        if (n->isRandomNode) {
            ++stats.chanceDepthSum;
        }
        ++n->simulationCount;           // the virtual loss, replaced by the model's value in flushLeaves
        n->evaluationSum += p.lossValue;
        n->evaluationSumSq += p.lossValue * p.lossValue;
    }
    if (leafMix > 0) {
        BattleContext &rollout = (rolloutScratch = leaf);
        rolloutToEnd(rollout, actionStack);
        p.rolloutValue = evaluateEndState(rollout, evalWeights.hpDiscount != 1.0 ? lineHpShift(searchStack, rollout) : 0.0);
    }
    if (pendingUsed >= static_cast<std::size_t>(std::max(1, leafBatch))) {
        flushLeaves();
    }
}

void search::BattleSearcher::flushLeaves() {
    if (pendingUsed == 0) {
        return;
    }
    leafStates.clear();
    for (std::size_t i = 0; i < pendingUsed; ++i) {
        leafStates.push_back(&pendingLeaves[i].state);
    }
    leafValues.clear();
    leafFnc(leafStates, leafValues);
    if (leafValues.size() != pendingUsed) {
        throw std::runtime_error("BattleSearcher: the leaf model gave a wrong number of values");
    }
    for (std::size_t i = 0; i < pendingUsed; ++i) {
        const PendingLeaf &p = pendingLeaves[i];
        const auto [winUtility, pWin] = leafValues[i];
        double evaluation = winUtility + (1.0 - pWin) * p.lossValue;
        if (leafMix > 0) {
            evaluation = (1.0 - leafMix) * evaluation + leafMix * p.rolloutValue;
        }
        for (auto *n : p.stack) {
            n->evaluationSum += evaluation - p.lossValue;
            n->evaluationSumSq += evaluation * evaluation - p.lossValue * p.lossValue;
        }
    }
    pendingUsed = 0;
}

void search::BattleSearcher::backup(const std::vector<Node *> &stack, double evaluation) {
    if (!evalSeen) {  // kept always (two comparisons): range_exploration reads it, a probe can too
        evalMin = evalMax = evaluation;
        evalSeen = true;
    } else {
        evalMin = std::min(evalMin, evaluation);
        evalMax = std::max(evalMax, evaluation);
    }
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        auto &node = *(*it);
        ++node.simulationCount;
        node.evaluationSum += evaluation;
        node.evaluationSumSq += evaluation * evaluation;
    }
    if (powerMean > 1 && !stack.empty()) {
        // The rollout started at the last node of the path; values are recomputed from the leaf up, so every node
        // reads its children's new values.
        stack.back()->ownSum += evaluation;
        ++stack.back()->ownCount;
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            recomputeValue(**it);
        }
    }
}

void search::BattleSearcher::recomputeValue(Node &n) const {
    double weight = static_cast<double>(n.ownCount);
    if (n.isRandomNode) {
        double sum = n.ownSum;
        for (const auto &e : n.edges) {
            if (e.node != nullptr && e.visitCount > 0 && e.node->simulationCount > 0) {
                sum += e.visitCount * e.node->value;
                weight += e.visitCount;
            }
        }
        n.value = weight > 0 ? sum / weight : 0.0;
        return;
    }
    double sum = n.ownCount > 0 ? n.ownCount * std::pow(std::max(0.0, n.ownSum / n.ownCount), powerMean) : 0.0;
    for (const auto &e : n.edges) {
        if (e.node != nullptr && e.visitCount > 0 && e.node->simulationCount > 0) {
            sum += e.visitCount * std::pow(std::max(0.0, e.node->value), powerMean);
            weight += e.visitCount;
        }
    }
    n.value = weight > 0 ? std::pow(sum / weight, 1.0 / powerMean) : 0.0;
}

bool search::BattleSearcher::isTerminalState(const BattleContext &bc) const { // maybe can optimize by making this evaluate directly if score cannot possibly be higher than best
    return bc.outcome != Outcome::UNDECIDED || (cutTurn >= 0 && bc.turn > cutTurn);   // cutTurn: F1's horizon
}

double search::BattleSearcher::evaluateEdge(const search::BattleSearcher::Node &parent, int edgeIdx, double logParentVisits) {

    const auto &edge = parent.edges[edgeIdx];

    // Explore actions not yet taken from THIS parent first (fpuMode: below the root, as the parent's mean less
    // fpuReduction, with the bonus of a move with no visits).
    if (edge.visitCount == 0 || edge.node == nullptr) {
        if (fpuMode > 0 && &parent != root && parent.simulationCount > 0
                && (fpuMode == 1 || edge.action.getActionType() == ActionType::POTION
                    || edge.action.getActionType() == ActionType::END_TURN)) {
            return nodeValue(parent) - fpuReduction + explorationParameter * std::sqrt(logParentVisits);
        }
        return std::numeric_limits<double>::infinity();
    }

    // Q-value uses the (possibly transposition-shared) child state estimate, but the exploration
    // term uses this edge's own visit count rather than the child's simulationCount. With node
    // sharing the two diverge, and using edge visits keeps UCB well-formed (Childs et al. 2008).
    const double qualityValue = nodeValue(*edge.node);
    const double exploration = &parent == root && rootExploration > 0 ? rootExploration
                             : edge.node->isRandomNode ? explorationParameterChance
                                                       : explorationParameter;
    const double explorationValue = exploration *
            std::sqrt(logParentVisits / (edge.visitCount + 1));

    return qualityValue + explorationValue;
}

void search::BattleSearcher::setRootPrior(const std::vector<std::uint32_t> &bits, const std::vector<double> &logits) {
    if (bits.size() != logits.size()) {
        throw std::invalid_argument("setRootPrior: one logit per move");
    }
    rootPrior.clear();
    for (std::size_t i = 0; i < bits.size(); ++i) {
        rootPrior.emplace_back(bits[i], logits[i]);
    }
}

std::vector<double> search::BattleSearcher::tablePlaces(const search::BattleSearcher::Node &cur) const {
    const auto priority = [&](const Edge &e) {
        const auto &c = cur.state().cards.hand[e.action.getSourceIdx()];
        return 2 * threadPlayPolicy->cardPlay[static_cast<int>(c.getId())] + (c.isUpgraded() ? -1 : 0);
    };
    int low = std::numeric_limits<int>::max();
    int high = std::numeric_limits<int>::min();
    for (const auto &e : cur.edges) {
        if (e.action.getActionType() == ActionType::CARD) {
            low = std::min(low, priority(e));
            high = std::max(high, priority(e));
        }
    }
    std::vector<double> place(cur.edges.size(), 0.5);
    for (std::size_t i = 0; i < cur.edges.size(); ++i) {
        if (cur.edges[i].action.getActionType() == ActionType::CARD && high > low) {
            place[i] = static_cast<double>(high - priority(cur.edges[i])) / (high - low);
        }
    }
    return place;
}

int search::BattleSearcher::selectByTable(const search::BattleSearcher::Node &cur, double logParentVisits) {
    const auto priority = [&](const Edge &e) {
        const auto &c = cur.state().cards.hand[e.action.getSourceIdx()];
        return 2 * threadPlayPolicy->cardPlay[static_cast<int>(c.getId())] + (c.isUpgraded() ? -1 : 0);
    };
    int low = std::numeric_limits<int>::max();
    int high = std::numeric_limits<int>::min();
    for (const auto &e : cur.edges) {
        if (e.action.getActionType() == ActionType::CARD) {
            low = std::min(low, priority(e));
            high = std::max(high, priority(e));
        }
    }
    int best = 0;
    bool bestNew = false;
    double bestValue = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(cur.edges.size()); ++i) {
        const auto &e = cur.edges[i];
        const double place = e.action.getActionType() == ActionType::CARD && high > low
                ? static_cast<double>(high - priority(e)) / (high - low) : 0.5;
        const bool isNew = e.visitCount == 0 || e.node == nullptr;
        if (bestNew && !isNew) {
            continue;
        }
        // New moves go first, as in evaluateEdge, and among them the table's first.
        const double value = isNew ? place : evaluateEdge(cur, i, logParentVisits) + tableHint * place / (e.visitCount + 1);
        if (value > bestValue || (isNew && !bestNew)) {
            best = i;
            bestValue = value;
            bestNew = isNew;
        }
    }
    return best;
}

int search::BattleSearcher::selectByPrior(const search::BattleSearcher::Node &cur, double logParentVisits) {
    int best = 0;
    bool bestNew = false;
    double bestValue = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(cur.edges.size()); ++i) {
        const auto &e = cur.edges[i];
        const double p = cur.prior[i];
        const bool isNew = e.visitCount == 0 || e.node == nullptr;
        if (bestNew && !isNew) {
            continue;
        }
        // New moves go first, as in evaluateEdge, and among them the policy's likeliest.
        const double value = isNew ? p : evaluateEdge(cur, i, logParentVisits) + priorWeight * p / (e.visitCount + 1);
        if (value > bestValue || (isNew && !bestNew)) {
            best = i;
            bestValue = value;
            bestNew = isNew;
        }
    }
    return best;
}

void search::BattleSearcher::flushPriors() {
    priorSince = 0;
    if (pendingPrior.empty()) {
        return;
    }
    std::vector<const BattleContext*> states;
    std::vector<std::vector<std::uint32_t>> bits;
    states.reserve(pendingPrior.size());
    bits.reserve(pendingPrior.size());
    for (const Node *n : pendingPrior) {
        states.push_back(&n->state());
        std::vector<std::uint32_t> b;
        b.reserve(n->edges.size());
        for (const auto &e : n->edges) {
            b.push_back(e.action.bits);
        }
        bits.push_back(std::move(b));
    }
    std::vector<std::vector<double>> logits;
    priorFnc(states, bits, logits);
    if (logits.size() != pendingPrior.size()) {
        throw std::runtime_error("BattleSearcher: priorFnc gave a wrong number of logit lists");
    }
    ++stats.priorBatches;
    stats.priorStates += static_cast<std::int64_t>(pendingPrior.size());
    for (std::size_t k = 0; k < pendingPrior.size(); ++k) {
        Node &n = *pendingPrior[k];
        const auto &l = logits[k];
        if (l.size() != n.edges.size()) {
            throw std::runtime_error("BattleSearcher: priorFnc gave a wrong number of logits");
        }
        double top = -std::numeric_limits<double>::infinity();
        for (const double v : l) {
            top = std::max(top, v);
        }
        n.prior.resize(l.size());
        double sum = 0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            const double p = std::exp((l[i] - top) / priorTemp);
            n.prior[i] = static_cast<float>(p);
            sum += p;
        }
        for (auto &p : n.prior) {
            p = static_cast<float>(p / sum);
        }
        n.priorState = 2;
    }
    pendingPrior.clear();
}

int search::BattleSearcher::selectBestEdgeToSearch(const search::BattleSearcher::Node &cur) {
    if (cur.edges.size() == 1) {
        return 0;
    }
    // log(parent visits) is the same for every edge, so compute it once for the whole comparison. A polynomial
    // bonus C * sqrt(log P) * (N / P)^power / sqrt(n) is the same term with log N replaced by log P * (N / P)^(2 power).
    const double power = &cur == root && rootExplorationPower > 0 ? rootExplorationPower : explorationPower;
    double logParentVisits;
    if (power > 0) {
        const double ratio = (cur.simulationCount + 1) / explorationPivot;
        const double powTerm = (power == 0.25) ? std::sqrt(ratio) : std::pow(ratio, 2 * power);
        logParentVisits = std::log(explorationPivot) * powTerm;
    } else {
        logParentVisits = std::log(cur.simulationCount + 1);
    }
    if (varianceExploration > 0) {
        // The term is C * sqrt(log N / n), so a factor on log N is the square of a factor on C. A
        // prior of 16 visits at the spread of a usual node keeps young nodes from zero exploration.
        const double n = static_cast<double>(cur.simulationCount);
        const double scatter = n > 0 ? std::max(0.0, cur.evaluationSumSq - cur.evaluationSum * cur.evaluationSum / n) : 0.0;
        const double variance = (scatter + 16 * 33.0 * 33.0) / (n + 16);
        logParentVisits *= varianceExploration * varianceExploration * variance / (explorationParameter * explorationParameter);
    }

    if (rangeExploration > 0 && evalSeen && evalMax > evalMin) {
        // Both constants scale with the factor; the term is C * sqrt(log N / n), so log N takes its square.
        const double f = rangeExploration * (evalMax - evalMin) / explorationParameter;
        logParentVisits *= f * f;
    }

    if (priorWeight > 0 && cur.priorState == 2) {
        return selectByPrior(cur, logParentVisits);
    }
    if (tableHint > 0 && threadPlayPolicy && !cur.isRandomNode && cur.state().inputState == InputState::PLAYER_NORMAL) {
        return selectByTable(cur, logParentVisits);
    }

    auto bestEdge = 0;
    auto bestEdgeValue = evaluateEdge(cur, bestEdge, logParentVisits);

    //std::cout << "  edges: " << bestEdgeValue;
    for (int i = 1; i < cur.edges.size(); ++i) {
        const auto value = evaluateEdge(cur, i, logParentVisits);
        //std::cout << ", " << value;
        if (value > bestEdgeValue) {
            bestEdge = i;
            bestEdgeValue = value;
        }
    }
    //std::cout << "\n";
    return bestEdge;
}

// STS_MAX_ROLLOUT_TURNS: if >0, cut the rollout short after that many turns from the start state
// and let evaluateEndState's non-terminal branch heuristic the result. Default 0 = original
// roll-to-terminal behavior.
static int rolloutMaxTurnsEnv() {
    static const int v = [](){
        if (const char *s = std::getenv("STS_MAX_ROLLOUT_TURNS")) return std::atoi(s);
        return 0;
    }();
    return v;
}

void search::BattleSearcher::rolloutToEnd(BattleContext &bc, std::vector<Action> &actionStack, int turns) {
    if (turns == 0) {
        bc.cards.drawPile.setUnsorted(true);
        bc.cards.discardPile.setUnsorted(true);
        bc.cards.exhaustPile.setUnsorted(true);
    }
    if (rolloutReseed) {
        bc.rng = Random(rolloutSeedBase + rolloutCount++);
    }
    mastPlayed.clear();
    const int maxTurns = turns > 0 ? turns : rolloutMaxTurnsEnv();
    const int startTurn = bc.turn;
    const bool trackHp = evalWeights.hpDiscount != 1.0;  // the HP discount: HP at each turn start on the way
    if (trackHp) {
        rolloutTurnHp.clear();
        rolloutTurnHp.emplace_back(bc.turn, bc.player.curHp);
    }
    while (!isTerminalState(bc)) {
        // turns: stop only at a player decision, so the model gets a state it knows
        if (maxTurns > 0 && bc.turn - startTurn >= maxTurns && (turns == 0 || bc.inputState == InputState::PLAYER_NORMAL)) break;
        ++simulationIdx;
        Action action;
        switch (bc.inputState) {
            case InputState::PLAYER_NORMAL:
                // Resolve any hidden (Runic Dome) intent with a sample roll before the rollout agent
                // decides, so it sees the real incoming damage and blocks sensibly. Each rollout's
                // rng samples a different move, so leaf values average to the true EV -- far better
                // than the flat 5*act guess, which made the agent under-block and die, leaving
                // card-play nodes underestimated and unexplored. Isolated to this rollout's scratch
                // bc; the tree still models the hidden intent honestly via its END_TURN chance node.
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    auto &m = bc.monsters.arr[i];
                    if (m.pendingMoveRolls > 0 && !m.isDeadOrEscaped()) {
                        m.materializePendingMove(bc);
                    }
                }
                if (rolloutPolicy && rolloutPolicy(bc, action)) {
                    break;      // another rollout policy (bot/PlannerRollout.h) decided
                }
                // Rollout potion policy (STS_ROLLOUT_POTION_MODE) gets first refusal; default
                // mode never drinks, leaving potion plays to the search tree.
                rolloutAgent.potionMode = evalWeights.rolloutPotionMode;
                if (!rolloutAgent.choosePotionAction(bc, action)) {
                    action = rolloutAgent.chooseBattleCardPlay(bc);
                }
                break;

            case InputState::CARD_SELECT:
                if (rolloutPolicy && rolloutPolicy(bc, action)) {
                    break;
                }
                action = rolloutAgent.chooseBattleCardSelect(bc);
                break;

            default:
#ifdef sts_asserts
                std::cerr << "rolloutToEnd: invalid input state: " << static_cast<int>(bc.inputState) << std::endl;
                assert(false);
#endif
                break;
        }

        if (mastWeight > 0 && action.getActionType() == ActionType::CARD) {
            mastPlayed.push_back(static_cast<int>(bc.cards.hand[action.getSourceIdx()].getId()));
        }
#ifdef sts_asserts
        actionStack.push_back(action);
#else
        (void)actionStack;
#endif
        action.execute(bc);
        if (trackHp && bc.turn != rolloutTurnHp.back().first) {
            rolloutTurnHp.emplace_back(bc.turn, bc.player.curHp);
        }
    }
}

double search::BattleSearcher::lineHpShift(const std::vector<Node*> &stack, const BattleContext &endState) const {
    // The line's turn starts in order: the root, the tree path's decision nodes (a chance node holds no state), then
    // the rollout's. Turn t's loss is the HP at its start minus the HP at the next turn's start (the enemy turn
    // between them included), the last turn's runs to the end state. A line's discounted HP is the root's HP minus
    // the sum of hpDiscount^t times turn t's loss, so it adds (1 - hpDiscount^t) times each loss to the end HP.
    const double g = evalWeights.hpDiscount;
    const int t0 = rootState->turn;
    int lastTurn = t0;
    int lastHp = rootState->player.curHp;
    double shift = 0.0;
    const auto turnStart = [&](int turn, int hp) {
        if (turn <= lastTurn) {
            return;
        }
        shift += (1.0 - std::pow(g, lastTurn - t0)) * (lastHp - hp);
        lastTurn = turn;
        lastHp = hp;
    };
    for (const Node *n : stack) {
        if (!n->isRandomNode) {
            turnStart(n->state().turn, n->state().player.curHp);
        }
    }
    for (const auto &[turn, hp] : rolloutTurnHp) {
        turnStart(turn, hp);
    }
    turnStart(endState.turn, endState.player.curHp);
    return shift + (1.0 - std::pow(g, lastTurn - t0)) * (lastHp - endState.player.curHp);
}

search::BattleSearcher::Edge* search::BattleSearcher::selectChanceOutcome(search::BattleSearcher::Node &chance) {
#ifdef sts_asserts
    assert(chance.isRandomNode);
    assert(chance.parent != nullptr);
#endif
    const int wcat = chanceCat(chance.stochasticAction);
    // Double Progressive Widening. Below the cap we draw a fresh i.i.d. outcome; at the cap we
    // reuse an existing one. This bounds the branching of high-entropy events so their children
    // accumulate visits and the tree deepens, while the visit-weighted average over outcomes
    // remains an unbiased estimate of the chance node's expectation.
    const std::int64_t n = chance.simulationCount;
    const double wc = wcat == 0 ? endTurnWideningC : chanceWideningC;
    const double wa = wcat == 0 ? endTurnWideningAlpha : chanceWideningAlpha;
    const double n1 = static_cast<double>(n + 1);
    const double powN = (wa == 0.5) ? std::sqrt(n1) : std::pow(n1, wa);
    const int cap = std::max(1, static_cast<int>(std::ceil(wc * powN)));

    if (static_cast<int>(chance.edges.size()) < cap) {
        // Widen: reseed from the canonical pre-action state, re-execute, dedup by state.
        // Sequential N gives i.i.d. samples because Random hashes its seed (murmurHash3).
        const std::uint64_t N = chance.outcomesGenerated++;
        BattleContext &out = (widenScratch = chance.parent->state());
        out.rng = Random(chance.randomnessBase + N);
        chance.stochasticAction.execute(out);

        ++stats.chanceOutcomesSampled;
        ++stats.wSampled[wcat];
        Node* child = getOrCreateNode(std::move(out));  // out unused afterward; safe to move
        for (auto &e : chance.edges) {
            if (e.node == child) {
                ++stats.chanceSiblingReuse;
                ++stats.wSibReuse[wcat];
                ++e.samples;
                return &e;  // resampled an outcome we already have
            }
        }
        if (!lastNodeWasCreated) ++stats.chanceTranspositions;

        Edge e;
        e.action = Action{};
        e.node = child;
        e.rngAdvanceSteps = static_cast<int>(N);
        e.samples = 1;
        chance.edges.push_back(std::move(e));
        return &chance.edges.back();
    }

    ++stats.wCapped[wcat];
    if (chanceCapPick == 1) {
        // M1 (a): every outcome alike
        std::uniform_int_distribution<std::size_t> pick(0, chance.edges.size() - 1);
        return &chance.edges[pick(randGen)];
    }
    if (chanceCapPick == 2) {
        // M1 (b): in proportion to how often each outcome was drawn, with no reinforcement from the visits
        std::int64_t totalSamples = 0;
        for (const auto &e : chance.edges) {
            totalSamples += e.samples;
        }
        if (totalSamples > 0) {
            std::uniform_int_distribution<std::int64_t> dist(0, totalSamples - 1);
            std::int64_t r = dist(randGen);
            for (auto &e : chance.edges) {
                r -= e.samples;
                if (r < 0) {
                    return &e;
                }
            }
        }
        return &chance.edges.back();
    }
    // Capped: re-select an existing outcome proportional to its visit count, so the realized
    // descent frequencies keep tracking the true outcome probabilities.
    std::int64_t totalVisits = 0;
    for (const auto &e : chance.edges) {
        totalVisits += e.visitCount;
    }
    if (totalVisits <= 0) {
        return &chance.edges[0];
    }
    std::uniform_int_distribution<std::int64_t> dist(0, totalVisits - 1);
    std::int64_t r = dist(randGen);
    for (auto &e : chance.edges) {
        r -= e.visitCount;
        if (r < 0) {
            return &e;
        }
    }
    return &chance.edges.back();
}

int search::BattleSearcher::rootMoveCount() {
    if (root == nullptr || isTerminalState(*rootState)) {
        return 0;
    }
    if (!root->edges.empty()) {
        return static_cast<int>(root->edges.size());
    }
    Node tmp;
    switch (rootState->inputState) {
        case InputState::PLAYER_NORMAL:
            if (!rootEndTurnOnly) {
                enumerateCardActions(tmp, *rootState);
                enumeratePotionActions(tmp, *rootState);
            }
            tmp.edges.push_back({Action(ActionType::END_TURN)});
            break;
        case InputState::CARD_SELECT:
            enumerateCardSelectActions(tmp, *rootState);
            break;
        default:
            break;
    }
    if (rootOnly) {
        std::erase_if(tmp.edges, [&](const Edge &e) { return !(e.action == rootOnlyAction); });
    }
    return static_cast<int>(tmp.edges.size());
}

void search::BattleSearcher::enumerateActionsForNode(search::BattleSearcher::Node &node,
                                                               const BattleContext &bc) {
    switch (bc.inputState) {
        case InputState::PLAYER_NORMAL:
            if (!rootEndTurnOnly || &node != root) {
                enumerateCardActions(node, bc);
                enumeratePotionActions(node, bc);
            }
            node.edges.push_back({Action(ActionType::END_TURN)});
            break;

        case InputState::CARD_SELECT:
            enumerateCardSelectActions(node, bc);
            break;

        default:
#ifdef sts_asserts
            std::cerr << "enumerateActionsForNode: invalid input state: " << static_cast<int>(bc.inputState) << std::endl;
            assert(false);
#endif
            break;
    }
    if (rootOnly && &node == root) {
        std::erase_if(node.edges, [&](const Edge &e) { return !(e.action == rootOnlyAction); });
        if (node.edges.empty()) {
            throw std::invalid_argument("BattleSearcher: root_only_action is not a move of the root");
        }
    }

#ifdef sts_print_debug
    std::cout << "{ (" << node.edges.size() << ") ";
    for (int i = 0; i < node.edges.size(); ++i) {
        node.edges[i].action.printDesc(std::cout, bc) << ", ";
    }
    std::cout << " }" << std::endl;
#endif
}

void search::BattleSearcher::enumerateCardActions(search::BattleSearcher::Node &node,
                                                            const BattleContext &bc) {
    if (!bc.isCardPlayAllowed()) {
        return;
    }

    fixed_list<std::pair<int,int>, 10> playableHandIdxs;
    for (int handIdx = 0; handIdx < bc.cards.cardsInHand; ++handIdx) {
        const auto &c = bc.cards.hand[handIdx];
        if (!c.canUseOnAnyTarget(bc)) {
            continue;
        }

        bool isUniqueAction = true;

        for (int prevIdx = handIdx - 1; prevIdx >= (uniqueCopies ? 0 : handIdx - 1) && prevIdx >= 0; --prevIdx) {
            const auto &lastCard = bc.cards.hand[prevIdx];

            bool isEqualToLastCard = c.id == lastCard.id &&
                    c.getUpgradeCount() == lastCard.getUpgradeCount() &&
                    // both should be less than deck size c.uniqueId < bc.cards.deck
                    c.costForTurn == lastCard.costForTurn &&
                    c.cost == lastCard.cost &&
                    c.freeToPlayOnce == lastCard.freeToPlayOnce &&
                    c.specialData == lastCard.specialData;

            if (isEqualToLastCard) {
                isUniqueAction = false;
            }
        }

        if (isUniqueAction) {
            playableHandIdxs.push_back( {handIdx, search::Expert::getPlayOrdering(c.getId())} );
        }
    }

    std::sort(playableHandIdxs.begin(), playableHandIdxs.end(), [](auto a, auto b) { return a.second < b.second; });

    for (auto pair : playableHandIdxs) {
        const auto handIdx = pair.first;
        const auto &c = bc.cards.hand[handIdx];

        if (c.requiresTarget()) {
            for (int tIdx = bc.monsters.monsterCount-1; tIdx >= 0; --tIdx) {
                if (!bc.monsters.arr[tIdx].isTargetable()) {
                    continue;
                }
                node.edges.push_back({Action(ActionType::CARD, handIdx, tIdx)});
            }
        } else {
            node.edges.push_back({Action(ActionType::CARD, handIdx)});
        }
    }

}

void search::BattleSearcher::enumeratePotionActions(search::BattleSearcher::Node &node,
                                                              const BattleContext &bc) {

    const auto hasValidTarget = bc.monsters.getTargetableCount() > 0;

    // Throwing a potion away is a move only when it makes room for another: an Entropic Brew in another slot fills
    // every empty slot (a fight gives a potion in no other way). Otherwise a potion that cannot be used now (a Fairy in
    // a Bottle, a Smoke Bomb that cannot flee, a targeted potion with nobody to target) is no move at all; it is kept.
    const auto brewInAnotherSlot = [&bc](int pIdx) {
        for (int i = 0; i < bc.potionCapacity; ++i) {
            if (i != pIdx && bc.potions[i] == Potion::ENTROPIC_BREW) {
                return true;
            }
        }
        return false;
    };

    for (int pIdx = 0; pIdx < bc.potionCapacity; ++pIdx) {

        const auto p = bc.potions[pIdx];
        if (p == Potion::EMPTY_POTION_SLOT) {
            continue;
        }

        const bool unusable = p == Potion::FAIRY_POTION
                // the search otherwise over-picks the high-value escape and the live game rejects the "use" command
                || (p == Potion::SMOKE_BOMB && bc.smokeBombEscapeBlocked())
                || (potionRequiresTarget(p) && !hasValidTarget);
        if (unusable) {
            if (discardMoves || brewInAnotherSlot(pIdx)) {
                node.edges.push_back({Action(ActionType::POTION, pIdx, -1)});
            }
            continue;
        }

        if (!potionRequiresTarget(p)) {
            node.edges.push_back({Action(ActionType::POTION, pIdx)});
            continue;
        }

        // there is a valid target
        for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {
            if (bc.monsters.arr[tIdx].isTargetable()) {
                node.edges.push_back({Action(ActionType::POTION, pIdx, tIdx)});
            }
        }
    }
}

void search::BattleSearcher::enumerateCardSelectActions(search::BattleSearcher::Node &node,
                                                                  const BattleContext &bc) {
    // Action::enumerateCardSelectActions is the single source of truth for which selects a
    // card-select screen offers; the search just wraps each one in an edge.
    for (const auto &a : Action::enumerateCardSelectActions(bc)) {
        node.edges.push_back({a});
    }
}

double getNonMinionMonsterCurHpRatio(const BattleContext &bc, bool awakenedPool = false) {
    int curHpTotal = 0;
    int maxHpTotal = 0;

    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.hasStatus<MS::MINION>() && m.id != sts::MonsterId::INVALID) {
            if (awakenedPool && m.id == MonsterId::AWAKENED_ONE) {
                // Both phases as one pool (EvalWeights::awakenedPool). The second phase has the first's max HP
                // (MonsterIds.h); miscInfo marks it (AWAKENED_ONE_REBIRTH), so before it, half dead included, the
                // whole second phase is still to take.
                curHpTotal += m.curHp + (m.miscInfo ? 0 : m.maxHp);
                maxHpTotal += 2 * m.maxHp;
                continue;
            }
            curHpTotal += m.curHp;
            maxHpTotal += m.maxHp;
        }
    }

    if (curHpTotal == 0 || maxHpTotal == 0) {
        return 0;
    }

    return (double)curHpTotal / maxHpTotal;
}

// The gold the player effectively holds in `bc`: their pocket plus any stolen gold a NOT-escaped
// Looter/Mugger still carries (exitBattle refunds it whether the thief is dead or merely present
// at the win). Gold on an ESCAPED thief is gone and excluded. Under Ectoplasm the refund never
// lands -- it arrives as a gold combat reward, which obtainGold silently drops -- so thief-held
// gold is unrecoverable the moment it is stolen and must not count as the player's (else the
// search pays a phantom bonus for killing the thief before it escapes).
static double effectiveGold(const BattleContext &bc) {
    double gold = bc.player.gold;
    if (bc.requiresStolenGoldCheck() && !bc.player.hasRelic<RelicId::ECTOPLASM>()) {
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            const bool thief = m.id == MonsterId::LOOTER || m.id == MonsterId::MUGGER;
            const bool escaped = m.curHp > 0 && (m.moveHistory[0] == MonsterMoveId::LOOTER_ESCAPE ||
                                                 m.moveHistory[0] == MonsterMoveId::MUGGER_ESCAPE);
            if (thief && !escaped) {
                gold += m.miscInfo;
            }
        }
    }
    return gold;
}

// postBattleHealedHp at another HP than the state's (the HP discount): the same rule, in doubles.
static double healedHpAt(const BattleContext &bc, double hp) {
    if (!bc.hasPostBattleHeal()) {
        return hp;
    }
    if (bc.asc(5)) {
        return std::min(hp + 0.75 * (bc.player.maxHp - hp), static_cast<double>(bc.player.maxHp));
    }
    return bc.player.maxHp;
}


namespace {
    // EvalWeights::relicCounterBonus for the counters the player's relics carry into the next fight. Pen Nib's
    // counter is -1 while its next attack is doubled; the game stores that as 9 (updateRelicsOnExit).
    double relicCounterBonus(const Player &p, const search::EvalWeights &w) {
        double sum = 0;
        const auto add = [&](int row, int counter) {
            if (counter >= 0 && counter < 10) {
                sum += w.relicCounterBonus[row][counter];
            }
        };
        if (p.hasRelic<RelicId::INCENSE_BURNER>()) add(0, p.incenseBurnerCounter);
        if (p.hasRelic<RelicId::HAPPY_FLOWER>()) add(1, p.happyFlowerCounter);
        if (p.hasRelic<RelicId::PEN_NIB>()) add(2, p.penNibCounter == -1 ? 9 : p.penNibCounter);
        if (p.hasRelic<RelicId::NUNCHAKU>()) add(3, p.nunchakuCounter);
        if (p.hasRelic<RelicId::INK_BOTTLE>()) add(4, p.inkBottleCounter);
        if (p.hasRelic<RelicId::SUNDIAL>()) add(5, p.sundialCounter);
        return sum;
    }
}

double search::BattleSearcher::evaluateEndState(const BattleContext &bc, double hpShift) const {
    return evaluateEndState(bc, *rootState, evalWeights, hpShift, cutTurn);
}

double search::BattleSearcher::evaluateEndState(const BattleContext &bc, const BattleContext &rootState,
                                                const EvalWeights &evalWeights, double hpShift, int cutTurn) {
    double potionScore = bc.potionCount * evalWeights.potionWeight;
    if (evalWeights.potionKinds) {
        double held = 0;
        for (int i = 0; i < bc.potionCapacity; ++i) {
            const auto p = bc.potions[i];
            if (p != Potion::EMPTY_POTION_SLOT && p != Potion::INVALID) {
                held += evalWeights.potionKindWeight[static_cast<int>(p)];
            }
        }
        potionScore = held * evalWeights.potionWeight;
    }
    // Credit held "cheat death" effects at the HP they would actually restore, so the search keeps
    // them rather than playing into lethal to burn them for a marginal heal (the search otherwise
    // prefers TRIGGERING the save -- revive, then win at low HP -- over ending the fight intact).
    // Mirror Player::wouldDie exactly: Fairy in a Bottle fires first and heals 30% max HP (60% with
    // Sacred Bark); Lizard Tail fires next and heals to 50% max HP; Mark of the Bloom disables all
    // healing so neither saves you. Holding both is two independent lives, so the values add.
    // Scaled at HP's ~1:1 weight (matches postBattleHealedHp / the loss-branch hp ratio).
    double fairySaveValue = 0.0, lizardSaveValue = 0.0;
    if (!bc.player.hasRelic<RelicId::MARK_OF_THE_BLOOM>()) {
        int fairyCount = 0;
        for (int i = 0; i < bc.potionCapacity; ++i) {
            if (bc.potions[i] == Potion::FAIRY_POTION) {
                ++fairyCount;
            }
        }
        if (fairyCount > 0) {
            fairySaveValue = fairyCount * bc.player.maxHp * (bc.player.hasRelic<RelicId::SACRED_BARK>() ? 0.6 : 0.3);
        }
        if (bc.player.hasRelic<RelicId::LIZARD_TAIL>()) {
            lizardSaveValue = 0.5 * bc.player.maxHp;
        }
    }
    const double deathSaveValue = fairySaveValue + lizardSaveValue;

    if (cutTurn >= 0 && bc.outcome == Outcome::UNDECIDED) {   // F1: came through the cut turn alive
        return evalWeights.winBonus + evalWeights.hpWeight * (bc.player.curHp + hpShift) + potionScore
               + evalWeights.deathSaveWeight * deathSaveValue;
    }
    if (bc.outcome == Outcome::PLAYER_VICTORY) {
        // postBattleHealedHp: HP after a boss victory reflects the act-transition heal, so the
        // search doesn't value preserving HP that the game is about to restore anyway.
        // hpShift (the HP discount, EvalWeights::hpDiscount): the line's discounted HP instead of the end HP
        double score;
        if (evalWeights.winTable) {
            // CRt: the win bonus, the HP, the start potions still held and a held Fairy's save from the networks' table
            // (raw HP: the table's networks see the act's heal themselves); a potion not among the start potions (one
            // made in the fight) counts as without the table
            const WinTable &t = *evalWeights.winTable;
            std::array<int, 64> left{};
            for (int i = 0; i < bc.potionCapacity; ++i) {
                const auto p = bc.potions[i];
                const int id = static_cast<int>(p);
                if (p != Potion::EMPTY_POTION_SLOT && p != Potion::INVALID && id >= 0 && id < 64) {
                    ++left[id];
                }
            }
            unsigned mask = 0;
            for (std::size_t i = 0; i < t.potions.size(); ++i) {
                const int id = t.potions[i];
                if (id >= 0 && id < 64 && left[id] > 0) {
                    mask |= 1u << i;
                    --left[id];
                }
            }
            double extra = 0;
            for (int id = 0; id < 64; ++id) {
                if (left[id] > 0) {
                    extra += left[id] * evalWeights.potionWeight * (evalWeights.potionKinds ? evalWeights.potionKindWeight[id] : 1.0);
                }
            }
            score = t.at(bc.player.curHp + hpShift, mask) + extra - (bc.turn * evalWeights.victoryTurnPenalty)
                    + evalWeights.deathSaveWeight * lizardSaveValue;
            // A win never scores below what any loss from here could, plus 1 (as the escape floor below): the
            // networks value a narrow win near 0 (the next fight likely kills), and the table's affine units then
            // put it under a lost rollout's damage credit, so the search would rather lose (CRt test, -8.5 points).
            const double lossCeiling = evalWeights.monsterDamageWeight + potionScore * evalWeights.lostPotionShare
                                       + std::min(bc.turn, 100) * evalWeights.turnSurvivalWeight
                                       + evalWeights.deathSaveWeight * deathSaveValue + 1;
            score = std::max(score, lossCeiling);
        } else {
            const double healed = hpShift == 0.0 ? bc.postBattleHealedHp() : healedHpAt(bc, bc.player.curHp + hpShift);
            score = evalWeights.winBonus + evalWeights.hpWeight * healed + potionScore - (bc.turn * evalWeights.victoryTurnPenalty) + evalWeights.deathSaveWeight * deathSaveValue;
        }
        double escapePenalty = 0;
        switch (bc.fledRewards()) {  // a Smoke Bomb escape: the rewards it gave up
            case 1: escapePenalty = evalWeights.escapePenalty; break;
            case 2: escapePenalty = evalWeights.escapeElitePenalty; break;
            case 3: escapePenalty = evalWeights.escapeElitePenalty + evalWeights.escapeKeyPenalty; break;
            default: break;
        }
        if (escapePenalty > 0) {
            // An escape keeps the player alive, so it never scores below what any loss from here could:
            // the loss branch's most (every monster's HP gone, the held potions, the turns survived so
            // far, the death saves) plus 1. A doomed fight still flees; the penalty only bites while
            // fighting on can win. Never above the unpenalized score, so a zero penalty changes nothing.
            const double lossCeiling = evalWeights.monsterDamageWeight + potionScore * evalWeights.lostPotionShare
                                       + std::min(bc.turn, 100) * evalWeights.turnSurvivalWeight
                                       + evalWeights.deathSaveWeight * deathSaveValue + 1;
            score = std::max(score - escapePenalty, std::min(score, lossCeiling));
        }
        if (evalWeights.goldWeight != 0) {
            // Effective gold delta vs the search root: values gold gained in combat (Hand of
            // Greed) and charges gold lost to an escaped thief at the same weight. Gold held by a
            // NON-escaped thief still counts as the player's -- kills refund it at exitBattle
            // (steal-then-kill nets the same as no steal); an escape drops it from the sum, so the
            // steal shows up as a plain negative delta. Root-baselined like maxHpWeight so the
            // term is a pure delta and cannot distort the victory/loss tradeoff.
            score += evalWeights.goldWeight * (effectiveGold(bc) - effectiveGold(rootState));
        }
        if (evalWeights.maxHpWeight != 0) {
            // Max HP gained during the battle (Feed, Darkstone Periapt); baselined at the search
            // root so the term is a pure delta and cannot distort the victory/loss tradeoff.
            score += evalWeights.maxHpWeight * (bc.player.maxHp - rootState.player.maxHp);
        }
        if (evalWeights.parasitePenalty != 0) {
            // Mirrors exitBattle: an implanted Writhing Mass adds a Parasite to the deck unless
            // a charged Omamori absorbs it.
            const auto &wm = bc.monsters.arr[0];
            if (wm.id == MonsterId::WRITHING_MASS && wm.miscInfo
                && (!bc.player.hasRelic<RelicId::OMAMORI>()
                    || (bc.gameContext != nullptr && bc.gameContext->relics.getRelicValue(RelicId::OMAMORI) == 0))) {
                score -= evalWeights.parasitePenalty;
            }
        }
        if (evalWeights.hasRelicCounterBonus) {
            score += relicCounterBonus(bc.player, evalWeights);
        }
        return score;
    } else {
        const bool couldHaveSpikers = bc.encounter == MonsterEncounter::THREE_SHAPES || bc.encounter == MonsterEncounter::FOUR_SHAPES;
        const double energyPenalty = bc.energyWasted * -evalWeights.energyWasteWeight * (couldHaveSpikers ? 0 : 1);
        const double drawBonus = bc.cardsDrawn * evalWeights.drawWeight;
        const double aliveScore = bc.monsters.monstersAlive * -evalWeights.aliveWeight;
        // Survival credit rewards dying later in a genuinely lost fight -- but the engine's
        // infinite-fight safety valve (executeActions: turn > 100 => PLAYER_LOSS) would earn
        // 1.5/turn * 100+, outscoring any victory, so the search deliberately stalls winnable
        // fights to the cap (observed live: a 103-turn Gremlin Gang). Zero the credit for
        // cap losses; real deaths always come far earlier and keep it.
        const double survivalScore = bc.turn > 100 ? 0 : bc.turn * evalWeights.turnSurvivalWeight;

        return (1 - getNonMinionMonsterCurHpRatio(bc, evalWeights.awakenedPool)) * evalWeights.monsterDamageWeight + aliveScore + energyPenalty + drawBonus + potionScore * evalWeights.lostPotionShare + survivalScore + evalWeights.deathSaveWeight * deathSaveValue;
    }
}

search::Action search::BattleSearcher::getBestAction() const {
    if (root->edges.empty()) {
        throw std::runtime_error("BattleSearcher::getBestAction() called with no available actions");
    }
    if (halvingPick >= 0 && halvingPick < static_cast<int>(root->edges.size())) {
        return root->edges[halvingPick].action;
    }

    int bestEdgeIdx = 0;
    std::int32_t maxVisits = root->edges[0].visitCount;

    for (int i = 1; i < root->edges.size(); ++i) {
        if (root->edges[i].visitCount > maxVisits) {
            maxVisits = root->edges[i].visitCount;
            bestEdgeIdx = i;
        }
    }

    if (lcbZ > 0) {
        double bestBound = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < root->edges.size(); ++i) {
            const auto &e = root->edges[i];
            if (e.node == nullptr || e.node->simulationCount == 0 || 10 * e.visitCount < maxVisits) {
                continue;
            }
            const double n = static_cast<double>(e.node->simulationCount);
            const double q = powerMean > 1 ? nodeValue(*e.node) : e.node->evaluationSum / n;
            const double variance = std::max(0.0, e.node->evaluationSumSq / n - q * q);
            const double bound = q - lcbZ * std::sqrt(variance / n);
            if (bound > bestBound) {
                bestBound = bound;
                bestEdgeIdx = i;
            }
        }
    }

    return root->edges[bestEdgeIdx].action;
}

// (edge, state-to-describe-the-action-in). Reads stored node state directly -- no replay.
typedef std::pair<const search::BattleSearcher::Edge*, const BattleContext*> EdgeInfo;

// Collect the edges of every node at the given depth (root == depth 1). An edge's action is
// described in its parent decision node's state; chance-node outcome edges carry dummy actions
// and borrow the chance node's parent state. Shared (transposed) nodes are printed once.
std::vector<EdgeInfo> getEdgesForLayer(const search::BattleSearcher &s, int layerNum) {
    if (layerNum <= 0) {
        return {};
    }

    std::vector<EdgeInfo> layerEdges;
    std::unordered_set<const search::BattleSearcher::Node*> seen;
    std::vector<std::pair<const search::BattleSearcher::Node*, int>> stack { {s.root, 1} };

    while (!stack.empty()) {
        const auto [node, depth] = stack.back();
        stack.pop_back();
        if (node == nullptr || !seen.insert(node).second) {
            continue;
        }

        const BattleContext* describeState =
                node->isRandomNode ? (node->parent ? &node->parent->state() : nullptr)
                                   : &node->state();

        if (depth == layerNum) {
            for (const auto &edge : node->edges) {
                layerEdges.emplace_back(&edge, describeState);
            }
            continue;
        }

        for (const auto &edge : node->edges) {
            if (edge.node != nullptr) {
                stack.push_back({edge.node, depth + 1});
            }
        }
    }

    return layerEdges;
}

void search::BattleSearcher::printSearchTree(std::ostream &os, int levels) {
    for (int depth = 1; depth <= levels; ++depth) {
        for (const auto &x : getEdgesForLayer(*this, depth)) {
            os << "(" << (x.first->node ? x.first->node->simulationCount : 0) << ")";
            if (x.second != nullptr) {
                x.first->action.printDesc(os, *x.second) << "\t";
            }
        }
        os << '\n';
    }
}

void search::BattleSearcher::printSearchStack(std::ostream &os, bool skipLast) {
    for (int i = 0; i < actionStack.size(); ++i) {
        const auto &a = actionStack[i];
        os << std::hex << a.bits << '\n';
    }

    os.flush();

//    BattleContext curBc = *rootState;
//    os << "explorationParameter: " << explorationParameter << '\n';
//    os << "bestActionValue: " << bestActionValue << '\n';
//    os << "minActionValue: " << minActionValue << '\n';
//    os << "outcomePlayerHp: " << outcomePlayerHp << '\n';
//    os << "root node:\n";
//    os << curBc << "\n";
//
//    for (int i = 0; i < actionStack.size(); ++i) {
//        if (i < searchStack.size()) {
//            const auto &n = searchStack[i];
//            os << i << " nodeSearched: " << n->simulationCount << " { ";
//            for (const auto &edge : n->edges) {
//                os << "(" << edge.node.simulationCount << ")";
//                edge.action.printDesc(os, curBc) << " ";
//            }
//            os << "}\n";
//        }
//
//        const auto &a = actionStack[i];
//        os << i << " actionTaken: ";
//        a.printDesc(os, curBc) << '\n';
//
//        if (skipLast && (i + 1 >= actionStack.size())) {
//            break;
//        }
//
//        a.execute(curBc);
//        os << curBc << '\n';
//    }
//
//    os.flush();
}

namespace sts::search {
    // F6: a copy of a node's state without what the play order leaves behind (see TwinStats in the header). Level 1:
    // the last card played and, unless the player is Surrounded, the last target, when nothing is queued. Level 2:
    // also the cards' unique ids; the discard and exhaust piles are rebuilt so that they stay sorted without them.
    static BattleContext twinKeyState(const BattleContext &s, int level) {
        BattleContext c = s;
        if (c.actionQueue.size == 0 && c.cardQueue.size == 0) {
            c.curCardQueueItem = CardQueueItem();
            if (!c.player.hasStatus<PS::SURROUNDED>()) {
                c.player.lastTargetedMonster = 1;
            }
        }
        if (level >= 2) {
            for (int i = 0; i < c.cards.cardsInHand; ++i) {
                c.cards.hand[i].uniqueId = 0;
            }
            c.cards.drawPile.mutateAll([](CardInstance &x) { x.uniqueId = 0; });
            for (CardPile *pile : {&c.cards.discardPile, &c.cards.exhaustPile}) {
                std::vector<CardInstance> cards(pile->begin(), pile->end());
                pile->clear();
                for (auto &x : cards) {
                    x.uniqueId = 0;
                    pile->add(x);
                }
            }
        }
        return c;
    }
}

search::TwinStats search::BattleSearcher::twinStats() const {
    TwinStats t;
    std::vector<const Node *> nodes;
    for (std::size_t i = 0; i < poolUsed; ++i) {
        const Node *n = allNodes[i].get();
        if (!n->isRandomNode && n->simulationCount > 0) {
            nodes.push_back(n);
        }
    }
    const auto endVisitsOf = [](const Node *n) {
        for (const auto &e : n->edges) {
            if (e.action.getActionType() == ActionType::END_TURN) {
                return static_cast<double>(e.visitCount);
            }
        }
        return 0.0;
    };
    t.nodes = static_cast<std::int64_t>(nodes.size());
    for (const Node *n : nodes) {
        t.visits += static_cast<double>(n->simulationCount);
        const double ev = endVisitsOf(n);
        if (ev > 0) {
            t.endVisits += ev;
            ++t.endNodes;
        }
    }

    for (int level = 1; level <= 2; ++level) {
        const int k = level - 1;
        std::vector<std::pair<std::size_t, const Node *>> keyed;
        keyed.reserve(nodes.size());
        for (const Node *n : nodes) {
            keyed.emplace_back(hashBattleState(twinKeyState(n->state(), level)), n);
        }
        std::sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (std::size_t i = 0; i < keyed.size();) {
            std::size_t j = i;
            while (j < keyed.size() && keyed[j].first == keyed[i].first) {
                ++j;
            }
            // one hash, possibly several states: classes by exact comparison of the level-k states
            std::vector<BattleContext> reps;
            std::vector<std::vector<const Node *>> classes;
            for (std::size_t m = i; m < j; ++m) {
                BattleContext ks = twinKeyState(keyed[m].second->state(), level);
                bool placed = false;
                for (std::size_t c = 0; c < reps.size() && !placed; ++c) {
                    if (reps[c].equalForSearch(ks)) {
                        classes[c].push_back(keyed[m].second);
                        placed = true;
                    }
                }
                if (!placed) {
                    reps.push_back(std::move(ks));
                    classes.push_back({keyed[m].second});
                }
            }
            for (const auto &cl : classes) {
                ++t.classes[k];
                double v = 0, vMax = 0, ev = 0, evMax = 0;
                int endMembers = 0;
                for (const Node *n : cl) {
                    const double nv = static_cast<double>(n->simulationCount);
                    v += nv;
                    vMax = std::max(vMax, nv);
                    const double e = endVisitsOf(n);
                    if (e > 0) {
                        ev += e;
                        evMax = std::max(evMax, e);
                        ++endMembers;
                    }
                }
                if (endMembers > 0) {
                    ++t.endClasses[k];
                }
                if (cl.size() > 1) {
                    t.twinVisits[k] += v;
                    t.extraVisits[k] += v - vMax;
                }
                if (endMembers > 1) {
                    t.endTwinVisits[k] += ev;
                    t.endExtraVisits[k] += ev - evMax;
                }
            }
            i = j;
        }
    }

    // F9: do the best lines of the two most visited root moves end the turn in the same state?
    if (root == nullptr) {
        return t;
    }
    std::vector<const Edge *> moves;
    for (const auto &e : root->edges) {
        if (e.visitCount > 0) {
            moves.push_back(&e);
        }
    }
    t.rootMoves = static_cast<int>(moves.size());
    if (moves.size() < 2) {
        return t;
    }
    std::partial_sort(moves.begin(), moves.begin() + 2, moves.end(),
                      [](const Edge *a, const Edge *b) { return a->visitCount > b->visitCount; });
    const int rootTurn = root->state().turn;
    // the node whose state ends the line's turn: the one that plays END_TURN, or a node where the fight is over;
    // nullptr when the line stops before (an unvisited node, or the turn changed without END_TURN)
    const auto lineEnd = [&](const Edge *first) -> const Node * {
        const Node *prev = root;
        const Edge *e = first;
        for (int depth = 0; depth < 64 && e != nullptr; ++depth) {
            if (e->action.getActionType() == ActionType::END_TURN) {
                return prev;
            }
            const Node *cur = e->node;
            if (cur == nullptr) {
                return nullptr;
            }
            if (cur->isRandomNode) {   // a draw or a random target within the turn: its most drawn outcome
                const Edge *best = nullptr;
                for (const auto &o : cur->edges) {
                    if (o.node != nullptr && (best == nullptr || o.visitCount > best->visitCount)) {
                        best = &o;
                    }
                }
                if (best == nullptr) {
                    return nullptr;
                }
                cur = best->node;
            }
            if (cur->state().outcome != Outcome::UNDECIDED) {
                return cur;
            }
            if (cur->state().turn != rootTurn) {
                return nullptr;
            }
            const Edge *best = nullptr;
            for (const auto &o : cur->edges) {
                if (o.visitCount > 0 && (best == nullptr || o.visitCount > best->visitCount)) {
                    best = &o;
                }
            }
            prev = cur;
            e = best;
        }
        return nullptr;
    };
    const Node *a = lineEnd(moves[0]);
    const Node *b = lineEnd(moves[1]);
    if (a != nullptr && b != nullptr) {
        t.topFinished = 1;
        t.topSame[0] = a == b;
        t.topSame[1] = twinKeyState(a->state(), 1).equalForSearch(twinKeyState(b->state(), 1));
        t.topSame[2] = twinKeyState(a->state(), 2).equalForSearch(twinKeyState(b->state(), 2));
    }
    return t;
}
