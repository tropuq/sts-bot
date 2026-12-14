// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// Turn planner (PLAN.md 5.1): expands every line of play from a battle state to the end of the
// player's turn and leaves the evaluation of the end states to a network.
//
//   plan(bc)          builds the graph of decision states reachable this turn. Leaves are states
//                     where the turn ends, states past the node budget or past the random-action
//                     depth, and finished battles. Leaves that need a network value are encoded
//                     into pending(), or with planInto(bc, rows) appended to rows that several
//                     planners fill (one network call for many fights).
//   setValues(v)      takes the network's values for pending() and backs them up: the best child
//                     at a decision, the weighted mean over sampled outcomes of a random action.
//   rootActions()     the choices at the root (END_TURN first) and their values.
//   deepen(k, d)      optional, after setValues: a second turn for the k best lines (see below).
//
// Honesty: actions that consume randomness are detected the way Ziegler's searcher does it
// (the rng counter moves). Their outcomes are re-sampled with fresh seeds derived from the
// pre-action rng through murmur hashing, so the samples carry no information about the real
// outcome. Equal states merge through the engine's search hash and equalForSearch.
//
// Listed outcomes (chanceMode 1, PLAN.md 5.1): instead of sampling, the planner lists the outcomes
// of a random action with their probabilities (OutcomeChooser, bot/Outcomes.h): drawing a card
// gives one outcome per distinct card of the pile, weighted by its copies. A line goes on after a
// listed action as after a sampled one (maxChanceDepth); an action with more than maxOutcomes
// outcome sequences, a call it cannot list or an action past maxChanceDepth (its outcomes are
// leaves) gets chanceSamples samples spread by a Latin hypercube instead. Everything random in such
// a plan is seeded from the search hash of the visible state, never from the rng, so the plan is
// the same whatever the real future draws are. deepen() then spreads its draws the same way, the
// new hand apart from the enemies' rolls.
//
// Deeper search (PLAN.md 5.1, 14.2): deepen() takes the end-of-turn states with the highest
// values and plays the end of the turn, the enemy turn and the next draw a few times on copies
// with fresh seeds. A second planner plans each next turn, and the network values its leaves
// (deepPending). setDeepValues() values each of those lines as the mean over its draws of the
// best second-turn line and backs this turn up again. The seeds come from the search hash of
// the visible state (which leaves out the rng) at the turn's first deepen(), never from the rng
// itself, and every line of the turn gets the same ones (common random numbers): lines are
// compared on the same draws and enemy rolls, and replanning after each action keeps them, so
// lines valued at an earlier decision of the turn are reused.
//
// Targets from the deeper search (PLAN.md 5.1, two speeds): deepenValued(..., targets = true)
// also tells, for every line it deepens anew, which states the line's value comes from: for each
// draw the end states of the best second-turn line (several, with weights, when that line passes
// a random action), or the finished fight when the enemy turn ends it. They come encoded, after
// the line's own end-of-turn state (deepTargets()), so the network's forecast of how the fight
// ends from them can teach it about the line's state. With rootEnd it deepens only the state of
// ending the turn at the root: the target of the end-of-turn state the player has chosen.
//
// Turn-level MCTS (PLAN.md 5.1, MCTS for bosses; TurnMcts.cpp): mctsValued(), after setValues(),
// is the deeper search grown into a tree whose moves are whole turns. The root's best end-of-turn
// states race in a sequential halving. Behind each end-of-turn state is a chance node: the end of
// the turn, the enemy turn and the next draw on copies with fresh seeds, more outcomes as it is
// visited more. Behind each outcome is a decision node: the next turn planned by the second
// planner, its leaves valued by the network, its best end-of-turn states the children it goes on
// from (picked by UCB), up to `depth` turns past the root's. A decision node is worth its plan
// backed up with the values of the children it has searched (the leaves not searched move by the
// median gap, as in deepen()); a chance node the weighted mean of its outcomes. A simulation plans
// at most one turn. The tree lives until the turn ends, so later decisions of the turn only add
// the simulations their candidates still lack. Seeds as in deepen(): from the visible state at the
// turn's first call, the same for every chance node at one depth.

#ifndef STS_BOT_TURNPLANNER_H
#define STS_BOT_TURNPLANNER_H

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "bot/BattleEncoder.h"
#include "bot/KeyMap.h"
#include "bot/Outcomes.h"
#include "sim/search/Action.h"

namespace sts::bot {

    struct PlannerConfig {
        int maxNodes = 2000;        // decision states expanded per plan
        int maxTotalNodes = 8000;   // distinct states kept, expanded or not: past it no node is expanded
        int chanceSamples = 3;      // outcomes sampled for an action that consumes randomness
        int maxChanceDepth = 1;     // random actions on one line before the line becomes a leaf
        int chanceMode = 0;         // 0: chanceSamples sampled outcomes (version 1); 1: listed outcomes
        int maxOutcomes = 16;       // chanceMode 1: the most outcome sequences listed for one action
        int potionDepth = 0;        // potions are drunk only this many actions deep (0 = root only)
        std::uint64_t seed = 0;     // mixed into the seeds of sampled outcomes
        // Exact value of a won battle, in the same units as the network's utility:
        // winValue + hpValue * HP after the fight (with the act heal after a boss) + potionValue * potions.
        float winValue = 53.f;
        float hpValue = 1.f;
        float potionValue = 11.f;
        // A Smoke Bomb escape is a won battle with no rewards (BattleContext::fledRewards); its value
        // loses these, but never below a loss that kept every potion (plus 1). Off by default, as
        // search::EvalWeights' escape penalties.
        float escapePenalty = 0.f;       // a hallway or event fight
        float escapeElitePenalty = 0.f;  // an elite
        float escapeKeyPenalty = 0.f;    // the burning elite without the Emerald Key, on top of the elite's
        // 0: a decision is worth its best child. Above 0: the mean of its children weighted by
        // exp(value / softMax), so a state gains less from having many children with noisy values.
        float softMax = 0.f;
        std::size_t maxCache = 400000;  // cached leaf values kept across plans of one battle
        // Custom leaf values (bot/NextTurn.h): no leaf is encoded for the network; valueLeaves()
        // values every leaf from its state and strategyTerminals() lists where the best strategy
        // ends. Off: the planner as always.
        bool customLeaves = false;
        // chanceMode 1: a draw of several cards is listed as a set of cards (OutcomeChooser multiset
        // draws), unless the player has Evolve or Fire Breathing. Off: every order listed.
        bool multisetDraws = false;
        // chanceMode 1: a monster's move roll inside the turn (a reaction to a hit) listed by the moves it
        // gives (OutcomeChooser grouped outcomes). Off: one outcome per raw roll.
        bool groupRolls = false;
    };

    struct PlanStats {
        int nodes = 0;              // distinct decision states
        int expanded = 0;
        int leaves = 0;             // leaf slots, network and exact
        int pending = 0;            // rows sent to the network
        int cacheHits = 0;
        int exact = 0;              // finished battles valued exactly
        int chanceActions = 0;      // actions that consumed randomness
        int cutByBudget = 0;
        int cutByChance = 0;
        int nextTurn = 0;           // lines that ended the turn on their own (e.g. Time Eater)
        int listed = 0;             // chanceMode 1: random actions with every outcome listed
        int outcomes = 0;           // the outcome sequences listed for them
    };

    struct DeepStats {
        int lines = 0;              // end-of-turn states deepened, cached ones included
        int cachedLines = 0;        // of them, valued at an earlier decision of this turn
        int draws = 0;              // sampled enemy turns and draws
        int exact = 0;              // of them, the fight ended during the enemy turn
        int plans = 0;              // second turns planned
        int sharedPlans = 0;        // draws that gave a second-turn state already planned
        int nodes = 0;              // states of the second-turn plans
        int pending = 0;            // rows sent to the network
        float shift = 0.f;          // added to the values of the leaves not deepened
    };

    // What the deepened lines' values come from (deepenValued with targets). Entries are grouped
    // by line: first the line's own end-of-turn state (LINE, weight 0), then the states of its
    // draws, whose weights add up to 1.
    struct DeepTargets {
        enum Kind : std::uint8_t { LINE = 0, NET = 1, WON = 2, LOST = 3 };
        EncodedBatch rows;
        std::vector<int> line;              // per entry: the line, in deepLineValues() order
        std::vector<int> row;               // its state's row in `rows`
        std::vector<float> weight;
        std::vector<std::uint8_t> kind;     // NET: a second-turn leaf; WON, LOST: the fight is over
        std::vector<std::uint64_t> lineKeys;    // per line: the key of its end-of-turn state
        std::vector<std::uint8_t> lineCached;   // per line: valued at an earlier decision, no entries
        void clear();
    };

    struct MctsConfig {
        int sims = 32;              // simulations per decision for the root's race; each plans one turn at most
        int candidates = 8;         // end-of-turn states of the root in the race
        int depth = 2;              // turns planned past the current one (1: the deeper search's second turn)
        int children = 4;           // end-of-turn states a decision node can go on from
        int draws = 8;              // samples (enemy turn and draw) a chance node takes at most
        float widen = 0.5f;         // a chance node visited N times has taken up to ceil(N^widen) samples
        float explore = 1.0f;       // UCB constant, on values scaled to 0..1 within a decision node
        double maxSeconds = 0.0;    // stop the race after this wall time (0: no limit; not reproducible)
        // Rollouts (PLAN.md 14.2, MCTS for bosses, "Co dalej" 2c): each end-of-turn state a decision
        // node can go on from is also played to the end of the fight this many times by Ziegler's
        // simple policy, on copies with fresh seeds, and its value before it is searched becomes
        // (1 - rolloutWeight) * the network's + rolloutWeight * the rollouts' mean (0: none).
        int rollouts = 0;
        float rolloutWeight = 0.5f;
    };

    struct MctsStats {
        int candidates = 0;         // root end-of-turn states in the race
        int sims = 0;               // simulations run by this call
        int plans = 0;              // turns planned by this call
        int nodes = 0;              // states of those plans
        int pending = 0;            // rows sent to the network
        int samples = 0;            // chance outcomes sampled by this call
        int exact = 0;              // of them, the fight ended during the enemy turn
        int maxDepth = 0;           // deepest turn planned so far this turn (1: the next one)
        int decisionNodes = 0;      // the tree this turn
        int chanceNodes = 0;
        float shift = 0.f;          // added at the root to the leaves the race did not value
        int rollouts = 0;           // rollouts played by this call
        bool timedOut = false;
    };

    class TurnPlanner {
    public:
        explicit TurnPlanner(const PlannerConfig &cfg = {});

        int plan(const BattleContext &bc);
        int planInto(const BattleContext &bc, EncodedBatch &rows);  // returns the rows it appended
        // The rows of the last plan(); after planInto() they are in the rows it was given.
        [[nodiscard]] const EncodedBatch &pending() const { return pendingRows; }
        [[nodiscard]] bool pendingElsewhere() const { return pendingCount != pendingRows.n; }
        void setValues(const float *values, int n);  // one value per row of the last plan, in order

        [[nodiscard]] const std::vector<search::Action> &rootActions() const { return rootActs; }
        // After setValues: the plan's k distinct end-of-turn states with the highest values, best
        // first (scripts/planner_dagger.py: what the planner's maximum would pick).
        [[nodiscard]] std::vector<std::pair<float, BattleContext>> endStates(int k) const;
        // Macro moves (PLAN.md 14.2, MCTS on macro moves): every end-of-turn node, one per end slot, as
        // (node, state); every random move of an expanded node as (node, action, state before it); and the
        // moves from the root to a node along moves with one outcome.
        [[nodiscard]] std::vector<std::pair<int, BattleContext>> endNodes() const;
        [[nodiscard]] std::vector<std::tuple<int, search::Action, BattleContext>> randomMoves() const;
        [[nodiscard]] std::vector<search::Action> pathTo(int node) const;
        // Other values for those states, in that order (scripts/planner_rerank.py): the other
        // states move by the median gap, as in deepen(), and the root is backed up again.
        void setEndValues(const float *values, int n);
        [[nodiscard]] const std::vector<float> &rootValues() const { return rootVals; }
        [[nodiscard]] float rootValue() const { return rootVal; }
        [[nodiscard]] const PlanStats &stats() const { return st; }
        [[nodiscard]] std::size_t cacheSize() const { return cache.size(); }
        // Forget cached values: a new battle or a new network.
        void clearCache();

        // Deeper search, after setValues(): `lines` end-of-turn states, `draws` samples of the
        // enemy turn and the next draw each. Returns the number of second-turn leaves that need
        // a network value (deepPending()); setDeepValues() takes them, even when there are none.
        // A turn with fewer than two end-of-turn states has nothing to compare: deepen() then
        // deepens nothing and setDeepValues() changes nothing.
        int deepen(int lines, int draws);
        [[nodiscard]] const EncodedBatch &deepPending() const { return deep.rows; }
        void setDeepValues(const float *values, int n);
        // deepen() and setDeepValues() in one: the second-turn leaves go to `evaluate` (which
        // writes one value per row) in chunks of chunkRows rows as they come, in the order
        // deepPending() would hold them, so only one chunk is ever in memory (a Heart decision has
        // up to 100 000 leaves). Returns the number of leaves valued. With `targets` each second
        // turn's leaves are valued as soon as it is planned (a smaller last chunk per plan), and
        // deepTargets() tells what the new lines' values come from. With `rootEnd` the only line
        // is ending the turn at the root, whatever its value.
        using RowValues = std::function<void(const EncodedBatch &rows, float *values)>;
        int deepenValued(int lines, int draws, int chunkRows, const RowValues &evaluate, bool targets = false,
                         bool rootEnd = false);
        [[nodiscard]] const DeepStats &deepStats() const { return dst; }
        // (value from the network, value from the second turn) of each deepened line.
        [[nodiscard]] std::vector<std::pair<float, float>> deepLineValues() const;
        [[nodiscard]] const DeepTargets &deepTargets() const { return tgt; }
        // The key of the root's end-of-turn state (as in DeepTargets::lineKeys), if the turn can
        // end there.
        [[nodiscard]] std::optional<std::uint64_t> rootEndKey() const;

        // Turn-level MCTS, after setValues() (see the top of this file): the leaves of each turn it
        // plans go to `evaluate` in chunks of chunkRows rows, and the root's end-of-turn states it
        // valued take the tree's values (the rest move by the median gap) before the root is backed
        // up again. Returns the number of rows valued. A turn with fewer than two end-of-turn states
        // has nothing to race: it then changes nothing and mctsStats().candidates is 0.
        int mctsValued(const MctsConfig &mc, int chunkRows, const RowValues &evaluate);
        [[nodiscard]] const MctsStats &mctsStats() const { return mst; }
        struct MctsRootLine {
            std::uint64_t key;      // of the end-of-turn state, as in DeepTargets::lineKeys
            float net;              // its value from the network
            float tree;             // its value from the tree (net when not visited)
            int visits;
        };
        // The root's candidates of the last mctsValued(), best first by the network.
        [[nodiscard]] const std::vector<MctsRootLine> &mctsRoot() const { return mRootLines; }

        // Value of a won battle state under the config's utility (also used by Python for
        // terminal states it sees outside the planner).
        [[nodiscard]] float wonValue(const BattleContext &bc) const;

        // Custom leaf values (cfg.customLeaves, bot/NextTurn.h). valueLeaves() gives every leaf its
        // value f(node, state, how) and backs the plan up: LEAF_END is ending the turn at a decision
        // state, LEAF_CUT a state not expanded (budget, chance depth, a turn that ended by itself,
        // no move), LEAF_EXACT a finished battle. strategyTerminals() then lists the leaves the
        // best strategy reaches: the best choice at each decision (ending the turn first on ties,
        // then the first move), every outcome of a random move with its weight; their
        // probabilities add up to 1.
        enum LeafHow : std::uint8_t { LEAF_END = 0, LEAF_CUT = 1, LEAF_EXACT = 2 };
        using LeafValue = std::function<float(int node, const BattleContext &state, LeafHow how)>;
        struct Terminal {
            int node;
            LeafHow how;
            double probability;
        };
        void valueLeaves(const LeafValue &f);
        void strategyTerminals(std::vector<Terminal> &out) const;
        // After valueLeaves: the best strategy's line from the root while it is one line: (the search hash of the state
        // the move is made in, the move), up to the end of the turn (END_TURN included), a random move (included: the
        // line forks after it) or a leaf the planner did not expand (bot/PlannerRollout.h follows it).
        void bestLine(std::vector<std::pair<std::size_t, search::Action>> &out) const;
        [[nodiscard]] const BattleContext &nodeState(int node) const { return nodes[static_cast<std::size_t>(node)].state; }
        [[nodiscard]] int nodeCount() const { return static_cast<int>(nodes.size()); }

        PlannerConfig cfg;
        PlannerConfig innerCfg;     // the second-turn planner of deepen(); cfg at construction
        PlannerConfig farCfg;       // MCTS: turns from the second past the current one; cfg at construction

    private:
        struct Node {
            Node(BattleContext &&s, int d, int cd) : state(std::move(s)), depth(d), chanceDepth(cd) {}
            BattleContext state;
            std::size_t hash = 0;       // search hash: no rng in it
            int depth = 0;
            int chanceDepth = 0;
            bool cutChance = false;     // reached through too many random actions: leaf
            int firstEdge = 0;
            int edgeCount = 0;
            int endSlot = -1;           // value of ending the turn here
            int leafSlot = -1;          // value when the node itself is a leaf
            float value = 0.f;
            std::uint8_t mark = 0;      // backup: 0 new, 1 on the stack, 2 done
        };
        struct Edge {
            search::Action action;
            int firstOutcome = 0;
            int outcomeCount = 0;
            bool random = false;        // more than one outcome (sampled or listed)
        };
        struct Branch {
            int node;
            float weight;               // sampled: how many samples; listed: the probability
        };
        struct Slot {
            float value = 0.f;
            int pendingRow = -1;        // row from the plan's first row, or -1 when the value is known
            std::uint64_t key = 0;
            bool exact = false;         // a finished battle, not a network value
        };
        // A finished plan without its states: enough to back it up once its leaves have values.
        struct SavedPlan {
            struct Lite {
                int firstEdge = 0;
                int edgeCount = 0;
                int endSlot = -1;
                int leafSlot = -1;
                float value = 0.f;
                std::uint8_t mark = 0;
            };
            std::vector<Lite> nodes;
            std::vector<Edge> edges;
            std::vector<Branch> outcomes;
            std::vector<Slot> slots;    // pendingRow: a row of the deepened decision's leaves
            float value = 0.f;
        };
        struct DeepLine {
            int slot = -1;              // the end-of-turn slot deepened
            float shallow = 0.f;        // its value from the network
            float deep = 0.f;           // mean over its draws of the second turn's value
            bool cached = false;
            int firstDraw = 0;
            int drawCount = 0;
        };
        struct DeepDraw {
            int plan = -1;              // saved second-turn plan, or -1: the fight ended
            float exact = 0.f;
        };
        // Where the second turns of a deepened decision put their leaves: the rows, from row
        // `flushed` of the decision on, with each key's row. With a chunk size every full chunk
        // goes to `evaluate` at once and only its values stay.
        struct RowSink {
            EncodedBatch rows;
            KeyMap<int> rowByKey;
            int flushed = 0;            // rows valued so far
            int chunk = 0;              // 0: keep every row (deepPending)
            const RowValues *evaluate = nullptr;
            std::vector<float> values;  // of the rows valued so far
            void flush();
        };

        // plan() into `rows`: the leaves that need a value get rows there, numbered from `base`.
        // With `sink` (the second turns of deepen(), rows being sink->rows), a leaf whose row is
        // there from an earlier second turn takes that row instead of a new one.
        void build(const BattleContext &bc, EncodedBatch &rows, int base, RowSink *sink);
        // The node of `state`, a new one (which takes the state over) or an equal one seen before.
        int nodeFor(BattleContext &state, int depth, int chanceDepth, bool &created);
        int netSlot(const BattleContext &bc, bool endingTurn);
        int exactSlot(const BattleContext &bc);
        int customSlot(int node, LeafHow how);  // cfg.customLeaves: a slot valueLeaves() fills
        int leafSlotFor(int node, LeafHow how); // netSlot, exactSlot or customSlot
        void expand(int nodeIdx, std::vector<int> &queue);
        int bestChoice(int nodeIdx) const;  // after a backup: -2 a leaf, -1 ending the turn, else the best edge
        void addOutcome(int edgeIdx, BattleContext &state, int depth, int chanceDepth, float weight,
                        std::vector<int> &queue);
        // chanceMode 1: the outcomes of action k at a node, listed or sampled.
        void addOutcomes(int nodeIdx, int edgeIdx, const search::Action &action, int k, std::vector<int> &queue);
        void enumerate(const BattleContext &bc, bool potions, std::vector<search::Action> &out) const;
        template <class N>
        static float backup(std::vector<N> &nodes, const std::vector<Edge> &edges,
                            const std::vector<Branch> &outcomes, const std::vector<Slot> &slots, int root,
                            float softMax = 0.f);
        void backupRoot();
        [[nodiscard]] std::vector<std::pair<float, int>> bestEndNodes(int k) const;
        int planSecondTurn(BattleContext &&state);
        int deepenInto(int lines, int draws, bool rootEnd = false);   // deepen() with the rows going to `deep`
        void applyDeepValues(const float *values);
        // Targets: the end states of the best line of the second turn just planned (saved[plan]).
        void bestLineLeaves(int plan);
        int targetRow(const BattleContext &bc, bool endingTurn);
        void addTarget(int line, int row, float weight, std::uint8_t kind);

        std::vector<Node> nodes;
        std::vector<Edge> edges;
        std::vector<Branch> outcomes;
        std::vector<Slot> slots;
        std::vector<int> slotNode;              // cfg.customLeaves: the node each slot values
        std::vector<std::uint8_t> slotHow;      // and how (LeafHow)
        KeyMap<int> slotByKey;                                  // dedup of leaves within a plan
        KeyMap<float> cache;                                    // leaf values across plans
        std::vector<std::pair<std::size_t, int>> table;         // open addressing: hash, node + 1
        std::size_t tableMask = 0;
        EncodedBatch pendingRows;
        int pendingCount = 0;                                   // rows the last plan asked values for
        EncodedBatch *rowsOut = &pendingRows;                  // where build() puts the rows
        int rowsBase = 0;                                       // row of rowsOut that is pending row 0
        RowSink *sink = nullptr;
        std::vector<search::Action> actionScratch;
        // Children are built here: assigning a state into it reuses its memory (card piles, the
        // status map), so a child equal to a state seen before, two in three of them, allocates nothing.
        BattleContext childScratch;
        // chanceMode 1: the outcomes of one action before they become nodes, and their weights.
        OutcomeChooser chooser;
        std::vector<BattleContext> outcomeStates;
        std::vector<double> outcomeWeights;
        std::uint64_t chanceSeed = 0;                           // cfg.seed mixed, for this plan

        int rootTurn = 0;
        std::vector<search::Action> rootActs;
        std::vector<float> rootVals;
        float rootVal = 0.f;
        PlanStats st;

        // deepen()
        std::unique_ptr<TurnPlanner> inner;                     // plans the second turns
        std::vector<SavedPlan> saved;                           // first savedUsed are this call's
        int savedUsed = 0;
        std::vector<std::pair<std::size_t, BattleContext>> savedRoots;  // search hash, root of saved[i]
        std::vector<DeepLine> deepLines;
        std::vector<DeepDraw> deepDraws;
        RowSink deep;                                           // the second turns' leaves
        KeyMap<float> deepCache;                                // values of lines deepened this turn
        int deepTurn = -1;          // turn the seeds and deepCache belong to
        std::uint64_t deepSeed = 0;
        bool deepApplied = false;
        DeepStats dst;
        // Targets (deepenValued with targets): each saved plan's best-line leaves, as rows of tgt.
        struct PlanLeaf {
            int row;
            float weight;
            std::uint8_t kind;
        };
        bool wantTargets = false;
        std::vector<PlanLeaf> planLeaves;
        std::vector<std::pair<int, int>> planLeafRange;     // per saved plan: first, count
        DeepTargets tgt;

        // Turn-level MCTS (TurnMcts.cpp); the tree lives until the turn changes.
        struct MctsChild {
            int slot = -1;              // its end-of-turn slot in the decision's plan
            float net = 0.f;            // the network's value of it
            float mixed = 0.f;          // with rollouts: mixed with their mean; else the network's
            bool rolled = false;        // mixed holds rollouts
            int chance = -1;            // its chance node, once visited
        };
        struct MctsDecision {
            BattleContext root;         // the state the turn is planned from
            std::size_t hash = 0;       // its search hash
            int depth = 1;              // turns past the root's
            int visits = 0;
            float value = 0.f;
            float shift = 0.f;          // added to the leaves not searched
            SavedPlan plan;
            std::vector<float> base;    // per slot: the network's value (or the exact one)
            std::vector<MctsChild> children;    // best first by the network
            std::vector<BattleContext> childStates;
        };
        struct MctsOutcome {
            int decision = -1;          // -1: the fight ended in the enemy turn
            float exact = 0.f;
            float weight = 0.f;         // samples that gave it
            int visits = 0;
        };
        struct MctsChance {
            BattleContext state;        // an end-of-turn state
            int depth = 1;              // its outcomes' turn past the root's
            int samples = 0;
            int visits = 0;
            float value = 0.f;
            std::vector<MctsOutcome> outcomes;
        };
        int mctsChance(const BattleContext &state, int depth);
        void mctsSimulate(int chance, const MctsConfig &mc);
        int mctsPlan(BattleContext &&state, int depth, const MctsConfig &mc);
        // The mean value of mc.rollouts rollouts from an end-of-turn state of turn `depth` past the root's.
        float mctsRollouts(const BattleContext &end, int depth, const MctsConfig &mc);
        // Its plan backed up with the searched children's values, the other leaves shifted.
        float mctsDecisionValue(MctsDecision &d);
        void mctsClear(bool release);   // release: give the memory back too (a new fight)

        std::vector<MctsDecision> mDecisions;
        std::vector<MctsChance> mChances;
        KeyMap<int> mRootChance;    // root end-of-turn key -> chance node, this turn
        int mTurn = -1;
        std::uint64_t mSeed = 0;
        MctsStats mst;
        std::vector<MctsRootLine> mRootLines;
    };
}

#endif
