//
// Created by keega on 9/17/2021.
//

#ifndef STS_LIGHTSPEED_BATTLESEARCHER_H
#define STS_LIGHTSPEED_BATTLESEARCHER_H

#include "sim/search/Action.h"

#include <array>
#include <functional>
#include <memory>
#include <random>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sim/search/SimpleAgent.h"

namespace sts::search {

    typedef std::function<double (const BattleContext&)> EvalFnc;
    // A learned model's view of battle states at player decisions: (utility of a win, P(win)) of
    // each, in order, the utility in evaluateEndState's victory units (53 + HP after the fight +
    // 11 * potions).
    typedef std::function<void (const std::vector<const BattleContext*>&,
                                std::vector<std::pair<double, double>>&)> LeafFnc;
    // A policy's view of player decisions in the tree (A1): the logits of each state's moves, given by their Action
    // bits in the node's edge order, one list per state.
    typedef std::function<void (const std::vector<const BattleContext*>&,
                                const std::vector<std::vector<std::uint32_t>>&,
                                std::vector<std::vector<double>>&)> PriorFnc;

    // CRt (PLAN.md 14.2, end of part 10; the user's decision of 2026-11-29 02:06): a won fight's value by the HP it
    // ends with and the potions of the fight's start it still holds, as the strategic networks value the state after
    // the fight (stsbot/strategy/fight_prices.py win_table), in evaluateEndState's victory units. It stands for the
    // win bonus, the (healed) HP's weight, the start potions' weight and a held Fairy's death save; gold, max HP,
    // the Parasite, the turn penalty, the escape penalties and Lizard Tail's save still count as without it.
    struct WinTable {
        std::vector<double> hp;          // the rows' raw HP after the fight, ascending (at least one row)
        std::vector<int> potions;        // the start potions (Potion ids, repeats allowed) the columns are subsets of
        std::vector<double> values;      // values[row * (1 << potions.size()) + mask]; mask bit i: potions[i] held
        // The value at raw HP `hp` of column `mask`: linear between rows, flat below the first, and above the last
        // along the last segment's slope (HP over the start's max HP, after Fruit Juice or Feed, counts as near it).
        double at(double h, unsigned mask) const {
            const std::size_t cols = std::size_t(1) << potions.size();
            const std::size_t n = this->hp.size();
            if (h <= this->hp[0] || n == 1) {
                return values[mask];
            }
            for (std::size_t r = 1; r < n; ++r) {
                if (h <= this->hp[r]) {
                    const double a = this->hp[r - 1], b = this->hp[r];
                    const double t = b > a ? (h - a) / (b - a) : 1.0;
                    return values[(r - 1) * cols + mask] * (1 - t) + values[r * cols + mask] * t;
                }
            }
            const double a = this->hp[n - 2], b = this->hp[n - 1];
            const double vb = values[(n - 1) * cols + mask];
            return vb + (h - b) * ((vb - values[(n - 2) * cols + mask]) / (b - a));
        }
    };

    // Tunable weights for evaluateEndState (the value backed up by the search).
    // Defaults are the tuned config (Optuna, validated best on 2000 states @5000).
    struct EvalWeights {
        double winBonus = 53.0;
        double hpWeight = 1.0;          // per healed HP after a win
        double deathSaveWeight = 1.0;   // on what a held Fairy in a Bottle or Lizard Tail would restore
        double potionWeight = 11.0;
        double lostPotionShare = 0.5;   // of potionWeight, for a potion held at the end of a lost fight
        // Off by default (a lost fight's progress is the share of non-minion HP taken, so Awakened One's rebirth at
        // full HP resets it to its second phase alone). On: Awakened One counts as one pool of both phases' HP, so
        // killing the first phase keeps half its credit (PLAN.md 14.2, "Search a fazy wroga: analiza", F2).
        bool awakenedPool = false;
        // The rollouts' potion policy (SimpleAgent::choosePotionAction): -1 (default) = STS_ROLLOUT_POTION_MODE, the
        // process's setting (0, never, unless set); 0-4 = that mode in this search. tm sets 3 at the Heart (Hlrp:
        // rollouts drink at an opportune moment; PLAN.md 14.2, "Wyniki Hearta, część 3").
        int rolloutPotionMode = -1;
        // Off by default (every potion counts potionWeight). On: a held potion counts potionWeight times its kind's
        // factor (PLAN.md 14.2, "Testy propozycji z przeglądu sieci walki": potion prices by kind).
        bool potionKinds = false;
        std::array<double, 64> potionKindWeight = [] { std::array<double, 64> a{}; a.fill(1.0); return a; }();
        // Per-turn cost subtracted from a victory's score. Must be large enough to break ties
        // toward finishing a winnable fight (otherwise the search banks micro-HP by stalling,
        // since end-of-fight HP is weighted ~1.0/HP and this term is the only pressure to close
        // out), but small enough not to trade real HP for speed. Sweepable live via comm.py's
        // STS_VICTORY_TURN_PENALTY env knob.
        double victoryTurnPenalty = 0.4;
        double monsterDamageWeight = 37.0;
        double aliveWeight = 3.4;
        double energyWasteWeight = 1.75;
        double drawWeight = 0.03;
        double turnSurvivalWeight = 1.5;
        // Outcome details visible only at battle end (victory branch). Defaults validated:
        // targeted slices (thief gold lost 27->4 per battle @~0.1 HP; Writhing Mass implant
        // 68%->24% free; +1.0 max HP per Feed-deck battle) + a 1000-seed paired deployment
        // gate (79.2% vs 77.8% control, no-harm bar). 100 gold == 25 HP per user calibration.
        // The unified goldWeight delta passed its own 600-seed matched no-harm gate (83.7% vs
        // 83.5% control, McNemar z=+0.22; heart1 iter_2575, A0, 1000 sims, 2026-07-03).
        double goldWeight = 0.25;     // per effective gold gained/lost vs the search root (Hand
                                      // of Greed kills, thief steals; gold held by a killed
                                      // thief refunds at exitBattle so only escapes stay lost)
        double maxHpWeight = 2.0;     // per point of max HP gained vs the search root (Feed, Darkstone)
        double parasitePenalty = 12;  // flat penalty when Writhing Mass's implant will add a Parasite
        // A Smoke Bomb escape ends the fight as a victory with no rewards (BattleContext::fledRewards).
        // Off by default (an escape scores as a win). On: subtracted from the escape's victory score, which never
        // goes below the most a loss from that state could score (so a doomed fight still flees). tm sets them
        // (stsbot/battle.py DEEP_NAMES; PLAN.md 14.2, "Ucieczka przez Smoke Bomb w `tm`").
        double escapePenalty = 0;       // fled a hallway or event fight: its card, gold and potion rewards
        double escapeElitePenalty = 0;  // fled an elite: also its relic
        double escapeKeyPenalty = 0;    // fled the burning elite without the Emerald Key: on top of the elite's
        // Off by default (1: a won fight's HP is its HP at the end). Below 1 (PLAN.md 14.2, part 10, the user's idea of
        // 2026-11-17 18:34): the HP the player loses in turn t of the simulated line, t counted from the search root's
        // turn (0), counts hpDiscount^t, so a loss early on the line, behind few draws, weighs more than one after many
        // draws; HP regained counts the same way. A won line's HP is then the root's HP minus the discounted losses,
        // through the same act-transition heal as postBattleHealedHp; a lost line has no HP term, so nothing changes.
        double hpDiscount = 1.0;
        // Off by default (null: the fixed weights above). CRt: a won fight's value from this table (WinTable).
        std::shared_ptr<const WinTable> winTable;
        // Off by default (false: zero change to search). A won fight's bonus, in HP, for the counter each relic
        // carries into the next fight: relicCounterBonus[row][counter], rows in RELIC_COUNTER_RELICS order
        // (Incense Burner, Happy Flower, Pen Nib, Nunchaku, Ink Bottle, Sundial). Never applied on a loss.
        bool hasRelicCounterBonus = false;
        std::array<std::array<double, 10>, 6> relicCounterBonus{};
    };

    // Deterministic search-graph telemetry: counts are exact properties of the search
    // (machine/thread independent), summable across searchers.
    struct SearchStats {
        std::int64_t steps = 0;                  // simulations run
        std::int64_t nodesCreated = 0;           // new nodes allocated via dedup misses
        std::int64_t detTranspositions = 0;      // deterministic-edge expansion hit an existing node
        std::int64_t chanceOutcomesSampled = 0;  // chance-node widening samples executed
        std::int64_t chanceSiblingReuse = 0;     // sampled outcome collided with an existing sibling
        std::int64_t chanceTranspositions = 0;   // sampled outcome dedup-hit a non-sibling node
        std::int64_t depthSum = 0;               // in-tree path length at each simulation's end
        std::int64_t chanceDepthSum = 0;         // chance nodes on the path at each simulation's end
        // Widening behavior split by the kind of stochastic action that spawned the chance node
        // (0 = END_TURN: monster rolls + start-of-turn draws; 1 = card play; 2 = other).
        // Per category: outcomes sampled (widen executes), sibling collisions among them, and
        // visits that arrived with the DPW cap already binding (no widen attempted).
        std::int64_t wSampled[3] = {};
        std::int64_t wSibReuse[3] = {};
        std::int64_t wCapped[3] = {};
        std::int64_t priorBatches = 0;           // calls of priorFnc
        std::int64_t priorStates = 0;            // states it valued
        void add(const SearchStats &o) {
            priorBatches += o.priorBatches; priorStates += o.priorStates;
            steps += o.steps; nodesCreated += o.nodesCreated; detTranspositions += o.detTranspositions;
            chanceOutcomesSampled += o.chanceOutcomesSampled; chanceSiblingReuse += o.chanceSiblingReuse;
            chanceTranspositions += o.chanceTranspositions;
            depthSum += o.depthSum; chanceDepthSum += o.chanceDepthSum;
            for (int i = 0; i < 3; ++i) {
                wSampled[i] += o.wSampled[i]; wSibReuse[i] += o.wSibReuse[i]; wCapped[i] += o.wCapped[i];
            }
        }
    };

    // F6 (PLAN.md 14.2, "Search a fazy wroga: analiza"): how much of a finished search went into nodes whose states
    // differ only by what the play order leaves behind. Level 1 forgets the last card played (curCardQueueItem stays
    // set after the card resolves) and, unless the player is Surrounded (Spire Shield and Spear: the last target is the
    // facing), the last target, both only when nothing is queued; the discard and exhaust piles are kept sorted already.
    // Level 2 also forgets the cards' unique ids (two Strikes are one card). A measurement read after the search: the
    // search itself is unchanged.
    struct TwinStats {
        std::int64_t nodes = 0;          // visited decision nodes
        std::int64_t classes[2] = {};    // their distinct states at levels 1 and 2
        double visits = 0;               // their summed simulation counts
        double twinVisits[2] = {};       // in nodes whose level-k state another node shares
        double extraVisits[2] = {};      // the same less each such class's most visited node
        std::int64_t endNodes = 0;       // visited decision nodes whose END_TURN edge has visits
        std::int64_t endClasses[2] = {};
        double endVisits = 0;            // END_TURN edge visits: the turn's end valued from that state
        double endTwinVisits[2] = {};
        double endExtraVisits[2] = {};
        int rootMoves = 0;               // root moves with a visit
        int topFinished = 0;             // 1: the best lines of the two most visited root moves both reach the turn's end
        int topSame[3] = {};             // ... and end it in the same node, the same level-1 state, the same level-2 state
    };

    // to find a solution to a battle with tree pruning
    struct BattleSearcher {
        class Edge;
        struct Node {
            std::int64_t simulationCount = 0;
            double evaluationSum = 0;
            double evaluationSumSq = 0;         // for the variance of the values, see lcbZ and varianceExploration
            std::vector<Edge> edges;
            // The game state at this node, held only by decision nodes: a chance node reads parent->state() and never
            // its own, so it holds none (a state is about 6.6 kB, and tm's big searches make tens of thousands of
            // chance nodes). allocNode gives a decision node a state buffer and takes a chance node's back.
            std::unique_ptr<BattleContext> statePtr;
            BattleContext &state() { return *statePtr; }
            const BattleContext &state() const { return *statePtr; }
            bool isRandomNode = false;
            Action stochasticAction;            // chance node: the action that consumed RNG
            Node* parent = nullptr;             // chance node: spawning decision node (source of pre-action state)
            int outcomesGenerated = 0;          // chance node: number of RNG outcomes sampled so far
            std::uint64_t randomnessBase = 0;   // chance node: RNG base, sampled from parent's pre-action RNG
            double value = 0;                   // powerMean > 1: the node's value from its own rollouts and its children
            double ownSum = 0;                  // powerMean > 1: values of the rollouts that started at this node
            std::int64_t ownCount = 0;
            std::vector<float> prior;           // priorFnc: the policy's probability of each edge (priorState 2)
            std::uint8_t priorState = 0;        // priorFnc: 0 not asked, 1 waiting in pendingPrior, 2 prior set
        };

        struct Edge {
            Action action;
            std::int32_t samples = 0;           // chance outcome edge: how often the outcome was drawn (chanceCapPick 2)
            Node* node = nullptr;               // child (shared across paths via transposition)
            int rngAdvanceSteps = 0;            // chance outcome edge: the N used for Random(base + N)
            std::int32_t visitCount = 0;        // times this edge was traversed (UCB / DPW reselection)
        };

        std::unique_ptr<BattleContext> rootState;
        Node* root = nullptr;   // points into allNodes; set by resetForSearch (fresh) or rerootAt (reuse)

        // Graph search: node pool and state deduplication.
        // stateToNode buckets by search-hash; collisions are resolved by equalForSearch,
        // so distinct states that happen to share a hash are never merged.
        // The pool persists across a battle's decisions: each search reuses allNodes[0..poolUsed)
        // and only grows the vector when it needs more, so nodes aren't freed and reallocated per move.
        std::vector<std::unique_ptr<Node>> allNodes;  // Pool of all created nodes
        std::size_t poolUsed = 0;                     // nodes claimed by the current search
        std::size_t poolHigh = 0;                     // most nodes this searcher has held at once (its own pool's size;
                                                      // allNodes may hold more, taken over from the process's earlier searchers)
        std::vector<std::unique_ptr<BattleContext>> freeStates;  // state buffers no node of this searcher holds (allocNode)

        // Open-addressed dedup table. Backed by a single vector and cleared with one memset per
        // search; replaces unordered_map<size_t, vector<Node*>> -- no per-bucket vector, no per-
        // entry heap node. Sized once at construction to comfortably hold any reasonable search;
        // hash collisions are resolved by linear probing + equalForSearch (the dedup invariant).
        struct DedupSlot { std::size_t hash; Node* node; };  // node == nullptr means empty
        std::vector<DedupSlot> stateToNode;
        std::size_t stateToNodeMask = 0;              // stateToNode.size() - 1 (power-of-two size)
        std::size_t dedupUsed = 0;                    // occupied slots of stateToNode

        EvalFnc evalFnc;
        EvalWeights evalWeights;
        // UCB exploration constants, split by edge type: deterministic edges (child is a
        // decision node) vs stochastic edges (child is a chance node, whose Q-estimate carries
        // outcome variance on top of policy variance and may need a different exploration level).
        double explorationParameter = 9.9;         // deterministic edges; tuned default
        double explorationParameterChance = 9.9;   // stochastic (chance-node) edges

        // Double Progressive Widening for chance nodes: after n visits a chance node may
        // hold at most ceil(chanceWideningC * (n+1)^chanceWideningAlpha) distinct outcomes.
        // END_TURN chance nodes (monster rolls + start-of-turn draws -- the high-entropy
        // category, where the cap genuinely binds) can take their own pair; the general pair
        // covers card-play/potion/select chance nodes.
        double chanceWideningC = 4.6;        // tuned default
        double chanceWideningAlpha = 0.37;   // tuned default
        double endTurnWideningC = 4.6;       // END_TURN pair; set equal to general for the joint behavior
        double endTurnWideningAlpha = 0.37;

        std::default_random_engine randGen;

        // Off by default (Ziegler's behavior): a rollout from a node reached by deterministic plays
        // keeps the root's rng, so every such rollout of one decision sees the same draws and enemy
        // rolls. On: each rollout gets an rng of its own, Random(rolloutSeedBase + k), where the
        // base comes from the root's rng (so the reseeded copy keeps the search fair).
        bool rolloutReseed = false;
        // Off by default: search(n) stops once the most visited root action can no longer be
        // overtaken by the simulations left, so the chosen action is the same (the visit counts
        // and values of the tree are not, which a vote on them would see).
        bool earlyStop = false;
        // Sequential Halving at the root: the budget goes in rounds, every move still in gets an equal share, the
        // worse half by value leaves after each round, and UCB still rules below the root. UCB alone gives a move it
        // has rejected visits by the log of the budget only, so a larger budget deepens the favourite and leaves the
        // others with a shallow value (PLAN.md 14.2, "Dlaczego większy budżet MCTS prawie nie pomaga"). earlyStop has
        // no effect then: all of the budget is spent.
        bool rootHalving = false;
        // 0 by default (halving starts from all of the root's moves). Above 0, with rootHalving and a card table for the
        // rollouts (threadPlayPolicy) at a normal player decision: halving starts from this many moves only, drawn as in
        // Gumbel AlphaZero (Danihelka et al. 2022): the top ones by halvingPrior * place + Gumbel noise, place being the
        // card's place in the table among the root's cards (1 the first, 0 the last, 0.5 for other moves). The noise
        // comes from rolloutSeedBase, so a reseeded copy keeps the search fair. Fewer moves get more simulations each,
        // which a small budget needs (halving from all moves gives nothing at 3000, PLAN.md 14.2).
        int halvingTop = 0;
        double halvingPrior = 3.0;
        // A1 (PLAN.md 14.2, "Czy polityka ma sens"): empty by default. Set (setRootPrior), it replaces the card table's
        // places in halvingTop's draw: a root move's prior is its logit here, by its Action bits (a move missing from
        // the list gets the lowest logit less 10), so halving starts from the policy head's top moves; it needs no
        // card table then.
        std::vector<std::pair<std::uint32_t, double>> rootPrior;
        void setRootPrior(const std::vector<std::uint32_t> &bits, const std::vector<double> &logits);
        // A1 in the tree (PLAN.md 14.2, "Czy polityka ma sens"): off by default (priorWeight 0 or no priorFnc). A
        // player decision below the root that reaches priorMinVisits simulations waits for the policy; every
        // priorBatch waiting nodes (or after priorEvery simulations with some waiting) go to priorFnc in one call, and
        // each node keeps the softmax of its logits at temperature priorTemp. From then on its moves get priorWeight
        // times their probability divided by the edge's visits + 1 on top of their UCB value (as tableHint does with
        // the card table), and moves with no visits go first by probability. The values still come from the rollouts.
        // A rollout policy other than SimpleAgent's (bot/PlannerRollout.h through sts.bot.set_planner_rollouts; PLAN.md
        // 14.2, part 10, rollouts): asked at every player decision of a rollout (PLAYER_NORMAL, CARD_SELECT); false
        // leaves that decision to SimpleAgent. Empty by default: the rollouts as always.
        std::function<bool(const BattleContext &, Action &)> rolloutPolicy;
        PriorFnc priorFnc;
        double priorWeight = 0;
        int priorMinVisits = 32;
        int priorBatch = 32;
        int priorEvery = 1024;
        double priorTemp = 1.0;
        // 0 by default (the halving spends all of the budget). Above 0, with rootHalving: the halving ends early once
        // picking the leader (the best value among the moves still in) costs, at halvingStopZ standard errors of the
        // difference, less than halvingStopEps against each of them: Q_k - Q_leader + z * se(Q_k - Q_leader) < eps for
        // every other move k still in. halvingStopEps above 0 also ends a decision whose moves are all about equal (every
        // rollout wins with the same HP, say). Checked every halvingStopEvery sweeps of a round, a sweep giving each move
        // still in one simulation (research/2026-11-12-walka-mcts-szybkosc-az.md, P5; PLAN.md 14.2, "Szybkość bota walki").
        double halvingStopZ = 0;
        double halvingStopEps = 0;
        int halvingStopEvery = 16;
        // 0 by default. Above 0: halvingStopZ's test only after this share of the budget is spent, so the values it
        // compares come from a deeper tree (they move as the tree under a move grows) and an early, noisy pass of the
        // test cannot end the decision (PLAN.md 14.2, "Ostrzejszy wcześniejszy koniec searcha").
        double halvingStopMinShare = 0;
        // 0 by default. Above 0, without halving (UCB at the root, as tm_fast and tm_ufast play): the search ends early
        // once the most visited root move is better by value than every other root move by ucbStopZ standard errors of
        // the difference less ucbStopEps: Q_k - Q_leader + z * se(Q_k - Q_leader) < eps for every other move k, each
        // with at least 2 simulations. Checked every ucbStopEvery simulations once ucbStopMinShare of the budget is
        // spent. The move is the most visited one either way; earlyStop's exact stop still applies.
        double ucbStopZ = 0;
        double ucbStopEps = 0;
        double ucbStopMinShare = 0;
        int ucbStopEvery = 64;
        bool ucbSettled() const;   // ucbStopZ's test
        // Off by default. On, with rootHalving: in a halving round the j-th simulation of every move still in gets the same
        // draws, its rollout's rng (with rolloutReseed) and the picks among capped chance nodes' outcomes, so the moves
        // are compared on the same futures (common random numbers; Veness, Lanctot and Bowling 2011; P4 of the same
        // analysis). The draws come from rolloutSeedBase, so a reseeded copy keeps the search fair.
        bool halvingCommonDraws = false;
        // M1 (research/2026-11-12-walka-mcts-szybkosc-az.md, 3.2): how a chance node at its cap of outcomes picks an
        // existing one. 0 by default (Ziegler's): in proportion to the outcomes' visits, a Pólya urn in which the early
        // outcomes gather ever more visits, so an end of turn rests on few futures. 1: every outcome alike. 2: in
        // proportion to how often the outcome was drawn (Edge::samples), the draws' own estimate of its chance, without
        // the urn's reinforcement.
        int chanceCapPick = 0;
        // M2 (3.3), 0 by default (a move with no visits is tried before any other). Above 0, below the root: such a move
        // is valued as its parent's mean value minus fpuReduction plus the bonus of a move with no visits (First Play
        // Urgency); 1 for every move, 2 for potions and the end of the turn only (cards are still tried once first).
        int fpuMode = 0;
        double fpuReduction = 0;
        // M3, 0 by default. Above 0: the rollouts learn within the search (MAST, Finnsson and Björnsson 2008). For each
        // card the search keeps the mean value of the rollouts that played it, and every mastEvery simulations the
        // rollouts' card table (this thread's, else the fixed one) moves each card with at least mastMin such rollouts by
        // mastWeight times its mean less the mean of all simulations, in the table's units (lower plays first).
        double mastWeight = 0;
        int mastEvery = 256;
        int mastMin = 16;
        // Off by default: two copies of a card count as one action only when they lie next to each
        // other in the hand. On: wherever they lie. Copies apart are two edges to one node, whose
        // visits are split, so the most visited move can be a worse one.
        bool uniqueCopies = false;
        // Off by default (the user's request 2026-12-04): throwing a potion away in a fight is a move only when an
        // Entropic Brew in another slot can refill the belt. On: also for a potion that cannot be used now (a Fairy in a
        // Bottle, a Smoke Bomb that cannot flee, a targeted potion with no target), as before that day.
        bool discardMoves = false;
        // Off by default. On: the root's only action is ending the turn, so the search values the
        // end of the turn at that state (scripts/planner_dagger.py).
        bool rootEndTurnOnly = false;
        // The root's only move is rootOnlyAction (macro moves: the value of one random move from a state).
        bool rootOnly = false;
        Action rootOnlyAction;
        // How the simulations ended, in the turn planner's currency (scripts/planner_rerank.py): a
        // win's bonus and healed HP, potions kept in any outcome, without the search's credit for
        // damage and survival in lost fights. Counts only simulations that reach the fight's end.
        double endedWonValue = 0;
        double endedPotions = 0;
        std::int64_t endedCount = 0;
        [[nodiscard]] double plannerValue() const {
            return endedCount ? (endedWonValue + evalWeights.potionWeight * endedPotions) / static_cast<double>(endedCount) : 0.0;
        }
        // 0 by default (the most visited move). Above 0: among the moves with at least a tenth of
        // the most visited move's visits, the one with the best Q - lcbZ * standard error (LCB).
        double lcbZ = 0;
        // 0 by default. Above 0: Sequential Halving in every decision node of the root's turn that gets at least this
        // many simulations per move in a round, recursively (SHOT, Cazenave 2014; H-MCTS, Pepels et al. 2014), and UCB
        // below them and after the turn's end. Implies rootHalving's pick at the root.
        int turnHalving = 0;
        // 0 by default. Above 0: the exploration constant of the root's moves, in place of explorationParameter, so
        // the root can look at its alternatives more without changing the search below it.
        double rootExploration = 0;
        // 0 by default (UCB1: C * sqrt(log N / n)). Above 0: a polynomial bonus, C * sqrt(log P) * (N / P)^power /
        // sqrt(n), equal to UCB1's at N = explorationPivot visits of the parent. Shah, Xie and Xu 2020 show the log
        // bonus is too small for the nested, drifting values of a tree; their bonus has power 1/4. rootExplorationPower
        // does the same for the root's moves only (0: as the rest of the tree).
        double explorationPower = 0;
        double rootExplorationPower = 0;
        double explorationPivot = 3000;
        std::vector<int> forcedPath;  // the edges the next step takes from the root, at decision nodes (halving)
        int halvingPick = -1;         // the move left after the last round (rootHalving, turnHalving)
        // 0 by default (a constant exploration). Above 0: the exploration of a node is this times
        // the standard deviation of its values, so it follows how much is at stake there.
        double varianceExploration = 0;
        // 0 by default (the UCB constants as set). Above 0: one scale of exploration for every search, as MuZero
        // normalizes values to [0, 1]: the constants are scaled so that the deterministic one is rangeExploration times
        // the spread of the values backed up in this search so far (largest minus smallest). A search with more at
        // stake (HP worth 1 at an elite, 0.25 after a boss) or less (every rollout won) explores in proportion
        // (PLAN.md 14.2, "Testy propozycji z przeglądu sieci walki").
        double rangeExploration = 0;
        double evalMin = 0;
        double evalMax = 0;
        bool evalSeen = false;
        // 0 by default (a node's value is the mean of its simulations). Above 1: a decision node's value is the power
        // mean, with this power, of its own rollouts and its children's values, weighted by visits and clamped at 0
        // from below (Power-UCT, Dam et al. 2019): between the mean (1) and the maximum (infinity). Chance nodes keep
        // the visit-weighted mean of their outcomes' values. Not with leafFnc.
        double powerMean = 0;
        [[nodiscard]] double nodeValue(const Node &n) const {
            return powerMean > 1 ? n.value : n.evaluationSum / static_cast<double>(n.simulationCount);
        }
        void recomputeValue(Node &n) const;
        // Above 0: moves in the tree lean on the rollouts' card table of this thread (threadPlayPolicy): a card gets
        // this times its place among the node's cards (1 the table's first, 0 its last, 0.5 for other moves) divided
        // by the edge's visits + 1, and the first visits go to the table's first cards. Off without a table.
        double tableHint = 0;
        std::uint64_t rolloutSeedBase = 0;
        std::uint64_t rolloutCount = 0;
        // mastWeight's state: the table the rollouts play by during the search, the one it started from, the cards of
        // the current rollout and the sums of values by card and over all simulations.
        PlayPolicy mastPolicy{};
        int mastBase[372] = {};
        int mastBaseCalm[372] = {};
        double mastSum[372] = {};
        std::int32_t mastCount[372] = {};
        double mastAllSum = 0;
        std::int64_t mastAllCount = 0;
        int mastSince = 0;
        std::vector<int> mastPlayed;
        void mastStart();                // the search's table from this thread's (or the fixed one); stats reset
        void mastAdd(double value);      // a simulation's value into the stats; the table moves every mastEvery
        void searchBody(std::int64_t simulations);

        // Off by default: with leafFnc set, a new leaf at a player decision is valued by the model,
        // u + (1 - P(win)) * the loss branch of evaluateEndState at the leaf, mixed with the
        // rollout's value as (1 - leafMix) * model + leafMix * rollout (AlphaGo's mixed leaf
        // evaluation; leafMix 0: no rollout at all, 1: Ziegler's rollouts only). Leaves go to the
        // model leafBatch at a time: until its values come back, each pending leaf's path counts
        // the visit at the value of a loss from that leaf (a virtual loss), so the simulations
        // of one batch spread over the tree.
        LeafFnc leafFnc;
        double leafMix = 1.0;
        int leafBatch = 1;
        // 0 by default. Above 0, with leafFnc: the rollout agent first plays this many turns from the new
        // leaf, and the model values the state where it stops (a short rollout, then the model: H5 in
        // PLAN.md 14.2); a fight over by then counts as it ended.
        int leafRolloutTurns = 0;
        // F1 (PLAN.md 14.2, "Search a fazy wroga: analiza"): -1 by default. At 0 or above the search ends at the start
        // of turn cutTurn + 1: states past it are terminal and score as a survival, like a win without the act's heal
        // (winBonus + HP + held potions), so the search plays to come through turn cutTurn with the most HP. A
        // measurement of what preparing for a known big turn is worth, not a way to play.
        int cutTurn = -1;
        struct PendingLeaf {
            std::vector<Node*> stack;
            BattleContext state;
            double lossValue = 0;       // evaluateEndState's loss branch at the leaf (the virtual loss)
            double rolloutValue = 0;
        };
        std::vector<PendingLeaf> pendingLeaves;   // reused: only the first pendingUsed are pending
        std::size_t pendingUsed = 0;
        std::vector<const BattleContext*> leafStates;
        std::vector<std::pair<double, double>> leafValues;
        void flushLeaves();                       // values the pending leaves and backs them up

        std::vector<Node*> searchStack;        // descent path; doubles as the cycle-guard set (linear scan, depth is small)
        std::vector<Action> actionStack;
        
        SimpleAgent rolloutAgent;
        BattleContext rolloutScratch;   // reused playout buffer: copy-assigning into it keeps the card-pile vector capacity, avoiding a fresh allocation per rollout
        // EvalWeights::hpDiscount < 1: (turn, player HP) at every turn start the last rollout passed through, its first
        // state included; cleared at each simulation's start, so a line that ends in the tree has none.
        std::vector<std::pair<int, int>> rolloutTurnHp;
        // What the discount adds to a line's HP at its end (EvalWeights::hpDiscount): the sum over turns t of
        // (1 - hpDiscount^t) times the HP lost in turn t, from the root's turn through the tree path to the rollout.
        double lineHpShift(const std::vector<Node*> &stack, const BattleContext &endState) const;
        // Same idiom for the two expansion paths: candidate states are built in persistent
        // scratch buffers, so duplicate outcomes (dedup hits, >half of chance samples) cost no
        // allocation. getOrCreateNode steals the buffers only when a node is actually created.
        BattleContext expandScratch;
        BattleContext widenScratch;

        explicit BattleSearcher(const BattleContext &bc, EvalFnc evalFnc=nullptr);
        ~BattleSearcher();

        // public methods
        void setRoot(const BattleContext &bc);      // fresh reset: clear pool/dedup, alloc new root, reseed rng
        void rerootAt(Node* newRoot);               // tree reuse: keep pool/dedup; root = newRoot; reseed rng
        // Tree reuse within a turn (P6): when the root's move a led to a decision node (a deterministic move: no chance
        // node, the fight not over), that node becomes the root with its subtree, and its simulations are returned.
        // Else -1 and nothing changes (a new root is needed: setRoot or a new searcher).
        std::int64_t rerootAtAction(const Action &a);
        void search(int64_t simulations);
        void searchByHalving(std::int64_t simulations);
        bool halvingSettled(const std::vector<int> &alive);   // halvingStopZ's test; on true, halvingPick is the leader
        std::vector<double> tablePlaces(const Node &cur) const;   // selectByTable's place of each edge
        int halveAt(std::vector<int> &path, std::int64_t budget);   // turnHalving's recursion; the node's pick
        void searchForMicros(int64_t maxMicros);   // run steps until the wall-clock budget (microseconds) is spent
        void step();
        int rootMoveCount();
        Action getBestAction() const;
        const std::vector<Edge>& getRootEdges() const { return root->edges; }
        [[nodiscard]] TwinStats twinStats() const;   // F6's counts over the finished search's graph

        // private helpers
        bool resetForSearch();   // reset node pool/root for a fresh search; returns false if the root is already terminal
        void updateFromPlayout(const std::vector<Node*> &stack, const std::vector<Action> &actionStack, const BattleContext &endState);
        void backup(const std::vector<Node*> &stack, double evaluation);
        void playoutFrom(const BattleContext &leaf);   // values a new leaf (rollout and/or leafFnc) and backs it up
        [[nodiscard]] bool isTerminalState(const BattleContext &bc) const;

        // claim a node from the pool (recycling a reset one, or growing the pool); a decision node gets a state buffer,
        // a chance node none
        Node* allocNode(bool decision);
        // Grow the dedup table (rehashing its entries) so that `entries` more nodes keep the load
        // factor at most 1/2. Lookups compare states exactly, so the search is the same at any size.
        void ensureDedupCapacity(std::size_t entries);

        // Graph search deduplication
        Node* getOrCreateNode(BattleContext &&state);
        bool lastNodeWasCreated = false;   // whether the last getOrCreateNode allocated a new node

        SearchStats stats;

        double evaluateEdge(const Node &parent, int edgeIdx, double logParentVisits);
        int selectByTable(const Node &cur, double logParentVisits);
        int selectByPrior(const Node &cur, double logParentVisits);   // priorFnc's rule at a node with its prior
        std::vector<Node*> pendingPrior;        // nodes waiting for priorFnc (priorState 1)
        std::int64_t priorSince = 0;            // simulations since the last priorFnc call
        void flushPriors();                     // the waiting nodes to priorFnc, their priors set
        int selectBestEdgeToSearch(const Node &cur);

        void rolloutToEnd(BattleContext &state, std::vector<Action> &actionStack, int turns = 0);

        void enumerateActionsForNode(Node &node, const BattleContext &bc);
        void enumerateCardActions(Node &node, const BattleContext &bc);
        void enumeratePotionActions(Node &node, const BattleContext &bc);
        void enumerateCardSelectActions(Node &node, const BattleContext &bc);
        Edge* selectChanceOutcome(Node &chance);
        double evaluateEndState(const BattleContext &bc, double hpShift = 0.0) const;  // hpShift: lineHpShift's, 0 without the discount
        static double evaluateEndState(const BattleContext &bc, const BattleContext &rootState,
                                       const EvalWeights &evalWeights, double hpShift = 0.0, int cutTurn = -1);

        void printSearchTree(std::ostream &os, int levels);
        void printSearchStack(std::ostream &os, bool skipLast=false);
    };

    extern thread_local BattleSearcher *g_debug_scum_search;

    // The memory kept between searches, per slot: nodes, state buffers (about 6.6 kB each) those nodes hold, free state buffers,
    // bytes of the nodes' edge lists.
    std::vector<std::array<std::size_t, 4>> searchStash();

}


#endif //STS_LIGHTSPEED_BATTLESEARCHER_H
