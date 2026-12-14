// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// Python bindings for the battle encoder, the turn planner and honest copies of a run: slaythespire.bot.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstring>
#include <optional>

#include "bot/BattleEncoder.h"
#include "bot/NextTurn.h"
#include "bot/Outcomes.h"
#include "bot/PlannerRollout.h"
#include "bot/PolicyPlayout.h"
#include "bot/Resample.h"
#include "bot/TurnPlanner.h"
#include "game/GameContext.h"
#include "sim/search/BattleSearcher.h"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace sts;
using namespace sts::bot;

namespace {

    template <class T>
    py::array_t<T> array(const T *data, std::vector<py::ssize_t> shape) {
        return py::array_t<T>(shape, data);  // copies
    }

    // An array over the rows' memory, without a copy; it keeps the memory alive.
    template <class T, int width>
    py::array_t<T> view(const RowArray<T, width> &rows, std::vector<py::ssize_t> shape) {
        auto *keep = new std::shared_ptr<T[]>(rows.memory());
        py::capsule owner(keep, [](void *k) { delete static_cast<std::shared_ptr<T[]> *>(k); });
        return py::array_t<T>(shape, rows.data(), owner);
    }

    py::dict toNumpy(const EncodedBatch &b) {
        const py::ssize_t n = b.n;
        return py::dict(
                "cards"_a = array(b.cards.data(), {n, MAX_CARDS, CARD_FIELDS}),
                "monster_ids"_a = array(b.monsterIds.data(), {n, MAX_MONSTERS, MONSTER_IDS}),
                "monster_floats"_a = array(b.monsterFloats.data(), {n, MAX_MONSTERS, MONSTER_FLOATS}),
                "relics"_a = array(b.relics.data(), {n, MAX_RELICS}),
                "potions"_a = array(b.potions.data(), {n, MAX_POTIONS}),
                "context"_a = array(b.context.data(), {n, CONTEXT_IDS}),
                "player_floats"_a = array(b.playerFloats.data(), {n, PLAYER_FLOATS}));
    }

    // The rows as arrays that share their memory, plus "cards_used" (cards in each row, which
    // the network input is trimmed by). Valid until the rows are changed; the memory itself lives
    // as long as the arrays do.
    py::dict views(const EncodedBatch &b) {
        if (b.n == 0) {
            py::dict d = toNumpy(b);
            d["cards_used"] = py::array_t<std::int16_t>(0);
            return d;
        }
        const py::ssize_t n = b.n;
        py::array_t<std::int16_t> used(n);
        auto u = used.mutable_unchecked<1>();
        for (int i = 0; i < b.n; ++i) {
            u(i) = static_cast<std::int16_t>(b.cardsUsed(i));
        }
        return py::dict(
                "cards"_a = view(b.cards, {n, MAX_CARDS, CARD_FIELDS}),
                "monster_ids"_a = view(b.monsterIds, {n, MAX_MONSTERS, MONSTER_IDS}),
                "monster_floats"_a = view(b.monsterFloats, {n, MAX_MONSTERS, MONSTER_FLOATS}),
                "relics"_a = view(b.relics, {n, MAX_RELICS}),
                "potions"_a = view(b.potions, {n, MAX_POTIONS}),
                "context"_a = view(b.context, {n, CONTEXT_IDS}),
                "player_floats"_a = view(b.playerFloats, {n, PLAYER_FLOATS}),
                "cards_used"_a = used);
    }

    py::dict layout() {
        return py::dict(
                "version"_a = ENCODER_VERSION,
                "max_cards"_a = MAX_CARDS, "card_fields"_a = CARD_FIELDS,
                "max_monsters"_a = MAX_MONSTERS, "monster_ids"_a = MONSTER_IDS,
                "monster_floats"_a = MONSTER_FLOATS, "max_relics"_a = MAX_RELICS,
                "max_potions"_a = MAX_POTIONS, "context_ids"_a = CONTEXT_IDS,
                "player_floats"_a = PLAYER_FLOATS,
                "card_vocab"_a = CARD_VOCAB, "monster_vocab"_a = MONSTER_VOCAB,
                "move_vocab"_a = MOVE_VOCAB, "move_unknown"_a = MOVE_UNKNOWN,
                "relic_vocab"_a = RELIC_VOCAB, "potion_vocab"_a = POTION_VOCAB,
                "encounter_vocab"_a = ENCOUNTER_VOCAB, "room_vocab"_a = ROOM_VOCAB,
                "pile_vocab"_a = static_cast<int>(Pile::STASIS) + 1,
                "player_float_names"_a = playerFloatNames(),
                "monster_float_names"_a = monsterFloatNames());
    }

    py::dict statsDict(const PlanStats &s) {
        return py::dict("nodes"_a = s.nodes, "expanded"_a = s.expanded, "leaves"_a = s.leaves,
                        "pending"_a = s.pending, "cache_hits"_a = s.cacheHits, "exact"_a = s.exact,
                        "chance_actions"_a = s.chanceActions, "cut_by_budget"_a = s.cutByBudget,
                        "cut_by_chance"_a = s.cutByChance, "next_turn"_a = s.nextTurn,
                        "listed"_a = s.listed, "outcomes"_a = s.outcomes);
    }

    py::dict deepStatsDict(const DeepStats &s) {
        return py::dict("lines"_a = s.lines, "cached_lines"_a = s.cachedLines, "draws"_a = s.draws,
                        "exact"_a = s.exact, "plans"_a = s.plans, "shared_plans"_a = s.sharedPlans,
                        "nodes"_a = s.nodes, "pending"_a = s.pending, "shift"_a = s.shift);
    }

    using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

    void checkVector(const FloatArray &v, const char *what) {
        if (v.ndim() != 1) throw std::invalid_argument(std::string(what) + ": expected a 1-d array");
    }
}

void registerBot(py::module_ &parent) {
    py::module_ m = parent.def_submodule("bot", "sts-bot battle encoder and turn planner");
    m.attr("ENCODER_VERSION") = ENCODER_VERSION;
    m.def("layout", &layout, "array shapes, vocabulary sizes and feature names of the encoder");

    m.def("encode", [](const BattleContext &bc, bool endingTurn) {
        EncodedBatch b;
        b.resize(1);
        encodeBattle(bc, EncodeOptions{endingTurn}, b, 0);
        return toNumpy(b);
    }, "bc"_a, "ending_turn"_a = false,
       "network input for one battle state, as arrays with a leading dimension of 1");

    py::class_<EncodedBatch>(m, "EncodedRows",
                             "network inputs that several planners append to (plan_into, encode_into), "
                             "for one network call over many fights")
        .def(py::init<>())
        .def_property_readonly("n", [](const EncodedBatch &b) { return b.n; })
        .def("clear", &EncodedBatch::clear, "drop every row (the memory stays for the next ones)")
        .def("truncate", [](EncodedBatch &b, int n) {
            if (n < 0 || n > b.n) throw std::invalid_argument("EncodedRows.truncate: past the rows there are");
            b.n = n;
        }, "n"_a, "keep only the first n rows")
        .def("arrays", &views,
             "the rows as arrays over their memory, without a copy, plus cards_used; valid until the "
             "rows change");

    m.def("encode_into", [](EncodedBatch &rows, const BattleContext &bc, bool endingTurn) {
        encodeBattle(bc, EncodeOptions{endingTurn}, rows, rows.addRow());
    }, "rows"_a, "bc"_a, "ending_turn"_a = false, "append bc's network input to rows");

    m.def("set_leaf_eval", [](search::BattleSearcher &s, const py::function &evaluate, double mix, int batch, int rolloutTurns) {
        auto rows = std::make_shared<EncodedBatch>();
        s.leafFnc = [evaluate, rows](const std::vector<const BattleContext*> &states,
                                     std::vector<std::pair<double, double>> &out) {
            rows->clear();
            for (const auto *bc : states) {
                encodeBattle(*bc, EncodeOptions{false}, *rows, rows->addRow());
            }
            py::gil_scoped_acquire gil;
            const py::tuple r = evaluate(views(*rows));
            const auto u = py::cast<FloatArray>(r[0]);
            const auto p = py::cast<FloatArray>(r[1]);
            if (u.ndim() != 1 || p.ndim() != 1 || u.shape(0) != rows->n || p.shape(0) != rows->n) {
                throw std::invalid_argument("set_leaf_eval: evaluate must give (utilities, P(win)), one per row");
            }
            out.resize(states.size());
            for (int i = 0; i < rows->n; ++i) {
                out[i] = {u.at(i), p.at(i)};
            }
        };
        s.leafMix = mix;
        s.leafBatch = std::max(1, batch);
        s.leafRolloutTurns = std::max(0, rolloutTurns);
    }, "searcher"_a, "evaluate"_a, "mix"_a, "batch"_a = 64, "rollout_turns"_a = 0,
       "Ziegler's search values its new leaves at player decisions by evaluate(arrays) -> (utility of "
       "a win, P(win)) of each row (BattleSearcher.leafFnc), batch leaves at a time, mixed with the "
       "rollout as (1 - mix) * model + mix * rollout (mix 0: no rollouts); with rollout_turns the rollout "
       "agent first plays that many turns from the leaf and the model values the state there; evaluate "
       "runs with the GIL");

    // Rollouts that plan every turn (bot/PlannerRollout.h; PLAN.md 14.2, part 10, rollouts).
    const auto plannerRolloutConfig = [](int maxNodes, int maxTotalNodes, int chanceSamples, int maxChanceDepth,
                                         bool potions, float lossWeight, float strengthWeight, float dexterityWeight,
                                         float powerWeight, bool criticalOnly, int winGate) {
        PlannerRolloutConfig cfg;
        cfg.maxNodes = maxNodes;
        cfg.maxTotalNodes = maxTotalNodes;
        cfg.chanceSamples = chanceSamples;
        cfg.maxChanceDepth = maxChanceDepth;
        cfg.potions = potions;
        cfg.lossWeight = lossWeight;
        cfg.strengthWeight = strengthWeight;
        cfg.dexterityWeight = dexterityWeight;
        cfg.powerWeight = powerWeight;
        cfg.criticalOnly = criticalOnly;
        cfg.winGate = winGate;
        return cfg;
    };
    m.def("set_planner_rollouts", [plannerRolloutConfig](search::BattleSearcher &s, int maxNodes, int maxTotalNodes,
                                                        int chanceSamples, int maxChanceDepth, bool potions,
                                                        float lossWeight, float strengthWeight, float dexterityWeight,
                                                        float powerWeight, bool criticalOnly, int winGate) {
        auto p = std::make_shared<PlannerRollout>(plannerRolloutConfig(maxNodes, maxTotalNodes, chanceSamples,
                                                                       maxChanceDepth, potions, lossWeight,
                                                                       strengthWeight, dexterityWeight, powerWeight,
                                                                       criticalOnly, winGate));
        s.rolloutPolicy = [p](const BattleContext &bc, search::Action &a) { return p->choose(bc, a); };
    }, "searcher"_a, "max_nodes"_a = 200, "max_total_nodes"_a = 1000, "chance_samples"_a = 1, "max_chance_depth"_a = 1,
       "potions"_a = false, "loss_weight"_a = 2.f, "strength_weight"_a = 4.f, "dexterity_weight"_a = 3.f,
       "power_weight"_a = 8.f, "critical_only"_a = false, "win_gate"_a = 40,
       "the searcher's rollouts plan every turn with the turn planner and play its best line (BattleSearcher."
       "rolloutPolicy, bot/PlannerRollout.h): a turn's end is worth the HP taken from the enemies minus loss_weight "
       "times the HP lost (with the enemy turn after it from the intents), plus strength_weight, dexterity_weight and "
       "power_weight for strength and dexterity gained and power cards played; a won fight 1000 + HP, a lost one -1000; "
       "critical_only: only in turns where the intents beat block + HP or the enemies' HP + block <= win_gate (then only a "
       "line that wins), else SimpleAgent");
    m.def("clear_rollout_policy", [](search::BattleSearcher &s) { s.rolloutPolicy = nullptr; }, "searcher"_a,
          "the searcher's rollouts by SimpleAgent again");

    m.def("policy_play", [plannerRolloutConfig](const BattleContext &bc, const std::string &policy, std::uint64_t seed,
                                               int maxNodes, int maxTotalNodes, int chanceSamples, int maxChanceDepth,
                                               bool potions, float lossWeight, float strengthWeight,
                                               float dexterityWeight, float powerWeight, bool criticalOnly,
                                               int winGate, int potionMode) {
        if (policy != "simple" && policy != "planner") {
            throw std::invalid_argument("policy_play: policy must be simple or planner");
        }
        BattleContext c = bc;
        c.rng = Random(seed);  // the fight's own future is not used: the play draws from this seed
        search::SimpleAgent agent(true, seed);
        std::optional<PlannerRollout> pr;
        if (policy == "planner") {
            pr.emplace(plannerRolloutConfig(maxNodes, maxTotalNodes, chanceSamples, maxChanceDepth, potions,
                                            lossWeight, strengthWeight, dexterityWeight, powerWeight, criticalOnly,
                                            winGate));
        }
        const auto t0 = std::chrono::steady_clock::now();
        int steps = 0;
        {
            py::gil_scoped_release release;
            while (c.outcome == Outcome::UNDECIDED && steps < 4000) {
                search::Action a;
                if (c.inputState == InputState::PLAYER_NORMAL) {
                    for (int i = 0; i < c.monsters.monsterCount; ++i) {  // hidden intents sampled, as in rollouts
                        auto &mo = c.monsters.arr[i];
                        if (mo.pendingMoveRolls > 0 && !mo.isDeadOrEscaped()) {
                            mo.materializePendingMove(c);
                        }
                    }
                    if (!(pr && pr->choose(c, a))) {
                        agent.potionMode = potionMode;  // as rolloutToEnd: the potion policy first (-1: the process's)
                        if (!agent.choosePotionAction(c, a)) {
                            a = agent.chooseBattleCardPlay(c);
                        }
                    }
                } else if (c.inputState == InputState::CARD_SELECT) {
                    if (!(pr && pr->choose(c, a))) {
                        a = agent.chooseBattleCardSelect(c);
                    }
                } else {
                    break;
                }
                a.execute(c);
                ++steps;
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        py::dict d;
        d["won"] = c.outcome == Outcome::PLAYER_VICTORY;
        d["hp"] = c.outcome == Outcome::PLAYER_VICTORY ? c.player.curHp : 0;
        d["turns"] = c.turn;
        d["steps"] = steps;
        d["seconds"] = seconds;
        d["plans"] = pr ? pr->stats().plans : 0LL;
        d["followed"] = pr ? pr->stats().followed : 0LL;
        d["nodes"] = pr ? pr->stats().nodes : 0LL;
        d["fallbacks"] = pr ? pr->stats().fallbacks : 0LL;
        d["critical"] = pr ? pr->stats().critical : 0LL;
        d["no_win"] = pr ? pr->stats().noWin : 0LL;
        return d;
    }, "bc"_a, "policy"_a = "planner", "seed"_a = 0, "max_nodes"_a = 200, "max_total_nodes"_a = 1000,
       "chance_samples"_a = 1, "max_chance_depth"_a = 1, "potions"_a = false, "loss_weight"_a = 2.f,
       "strength_weight"_a = 4.f, "dexterity_weight"_a = 3.f, "power_weight"_a = 8.f, "critical_only"_a = false,
       "win_gate"_a = 40, "potion_mode"_a = -1,
       "a whole fight from a copy of bc played by one rollout policy alone, no search (simple: SimpleAgent with the "
       "thread's card table; planner: bot/PlannerRollout.h), drawing from seed: won, hp, turns, steps, seconds, plans");

    m.def("battle_for_encounter", [](const GameContext &gc, MonsterEncounter encounter) {
        auto *bc = new BattleContext();
        bc->init(gc, encounter);
        return bc;
    }, py::return_value_policy::take_ownership, "gc"_a, "encounter"_a,
       "start a battle against a chosen encounter from this GameContext (deck, relics, HP, potions)");

    m.def("resampled_copy", [](const GameContext &gc, std::uint64_t seed) { return resampledCopy(gc, seed); },
          "gc"_a, "seed"_a,
          "a deep copy of the run (its own map) with everything the player cannot know drawn anew from seed: "
          "the run seed, the rng streams, the relic pools' order, the act's coming fights, the hidden second "
          "act-3 boss, a closed chest's contents, Dead Adventurer's rewards (PLAN.md 14.2)");

    m.def("action_outcomes", [](const BattleContext &bc, const search::Action &action, bool list, int maxRuns,
                                int samples, std::uint64_t seed) {
        OutcomeChooser chooser;
        std::vector<BattleContext> states;
        std::vector<double> weights;
        OutcomeKind kind = OutcomeKind::SINGLE;
        const int n = makeOutcomes(chooser, bc, action, seed, list, maxRuns, samples, states, weights, kind);
        py::list out;
        for (int i = 0; i < n; ++i) {
            out.append(py::make_tuple(states[static_cast<std::size_t>(i)], weights[static_cast<std::size_t>(i)]));
        }
        return py::make_tuple(kind == OutcomeKind::SINGLE ? "single" : kind == OutcomeKind::LISTED ? "listed" : "sampled",
                              out);
    }, "bc"_a, "action"_a, "list"_a = true, "max_runs"_a = 16, "samples"_a = 3, "seed"_a = 0,
       "tests: the outcomes of action from bc as the planner makes them with chance_mode 1: (kind, "
       "[(state, weight)]), kind single, listed (weights: probabilities) or sampled (Latin hypercube)");

    m.def("play_priorities", [] {
        std::vector<int> out(372);
        search::defaultPlayPriorities(out.data());
        return out;
    }, "the rollout agent's fixed table of play priorities, by card id (lower plays first)");

    m.def("set_rollout_boss_rules", [](int mask) {
        const int old = search::rolloutBossRulesMask();
        search::setRolloutBossRules(mask);
        return old;
    }, py::arg("mask"),
       "the rollout agent's rules for boss and act 4 elite powers, a bit mask (STS_BOSS_RULES; 1 Invincible, 2 Beat of "
       "Death, 4 Surrounded, 8 Curiosity; 0 the old play), for the whole process; returns the previous mask");

    m.def("set_play_policy", [](std::optional<std::vector<int>> table, int blockOffset, std::optional<std::vector<int>> calm) {
        static thread_local search::PlayPolicy policy;
        if (!table) {
            search::threadPlayPolicy = nullptr;
            return;
        }
        std::copy_n(table->begin(), 372, policy.cardPlay);
        policy.blockOffset = blockOffset;
        policy.calm = calm.has_value();
        if (calm) {
            std::copy_n(calm->begin(), 372, policy.cardPlayCalm);
        }
        search::threadPlayPolicy = &policy;
    }, "table"_a, "block_offset"_a = 4, "calm"_a = std::nullopt,
       "the rollouts of this thread play by this table (None: the fixed one), MCTS's rollouts too; with calm, a turn "
       "in which no enemy attacks plays by calm instead");

    m.def("next_turn_distribution", [](const BattleContext &bc, int maxRuns, int samples, int fallbackSamples,
                                       std::uint64_t seed, bool potions, int maxNodes, int maxOutcomes,
                                       int maxChanceDepth, int chanceSamples, int maxBlock, int maxDamage,
                                       int maxHpLoss, bool multiset, bool groupRolls, bool finishCut) {
        NextTurnConfig cfg;
        cfg.finishCut = finishCut;
        cfg.multisetDraws = multiset;
        cfg.groupRolls = groupRolls;
        cfg.maxRuns = maxRuns;
        cfg.samples = samples;
        cfg.fallbackSamples = fallbackSamples;
        cfg.seed = seed;
        cfg.potions = potions;
        cfg.maxNodes = maxNodes;
        cfg.maxTotalNodes = 4 * maxNodes;
        cfg.maxOutcomes = maxOutcomes;
        cfg.maxChanceDepth = maxChanceDepth;
        cfg.chanceSamples = chanceSamples;
        cfg.maxBlock = maxBlock;
        cfg.maxDamage = maxDamage;
        cfg.maxHpLoss = maxHpLoss;
        NextTurnResult r;
        {
            py::gil_scoped_release release;
            nextTurnDistribution(bc, cfg, r);
        }
        auto rows = [](const std::vector<double> &v, int width) {
            py::array_t<double> a({static_cast<py::ssize_t>(NT_OBJECTIVES), static_cast<py::ssize_t>(width)});
            std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
            return a;
        };
        auto vec = [](const std::vector<double> &v) {
            py::array_t<double> a(static_cast<py::ssize_t>(v.size()));
            std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
            return a;
        };
        py::dict d;
        d["block"] = rows(r.block, cfg.maxBlock + 1);
        d["damage"] = rows(r.damage, cfg.maxDamage + 1);
        d["hp_loss"] = rows(r.hpLoss, cfg.maxHpLoss + 1);
        d["energy"] = rows(r.energy, cfg.maxEnergy + 1);
        d["won"] = vec(r.won);
        d["lost"] = vec(r.lost);
        d["valid"] = r.valid;
        d["ended_won"] = r.endedWon;
        d["ended_lost"] = r.endedLost;
        d["runs"] = r.runs;
        d["listed"] = r.listed;
        d["starts"] = r.starts;
        d["plans"] = r.plans;
        d["nodes"] = r.nodes;
        d["leaves"] = r.leaves;
        d["terminals"] = r.terminals;
        d["cut"] = r.cut;
        d["cut_mass"] = r.cutMass;
        d["finished"] = r.finished;
        d["seconds"] = r.seconds;
        return d;
    }, "bc"_a, "max_runs"_a = 20000, "samples"_a = 0, "fallback_samples"_a = 256, "seed"_a = 0,
       "potions"_a = false, "max_nodes"_a = 4000, "max_outcomes"_a = 64, "max_chance_depth"_a = 3,
       "chance_samples"_a = 16, "max_block"_a = 100, "max_damage"_a = 200, "max_hp_loss"_a = 100,
       "multiset"_a = true, "group_rolls"_a = true, "finish_cut"_a = true,
       "the next turn as distributions from a state where the turn is about to end (bot/NextTurn.h): "
       "rows per objective (defend, attack, balanced) at a resolution of one point; ended_* is the "
       "fight ending before the next turn, which the rows leave out");

    m.def("next_turn_draws", [](const BattleContext &bc, int maxRuns, bool multiset, std::uint64_t seed, bool groupRolls) {
        // The listed outcomes of END_TURN only (tests): (weights, hands as lists of card ids, runs,
        // failed). With multiset, draws of several cards are listed as sets (OutcomeChooser).
        OutcomeChooser chooser;
        chooser.setMultisetDraws(multiset);
        chooser.setGroupOutcomes(groupRolls);
        const search::Action endTurn(search::ActionType::END_TURN);
        std::vector<double> weights;
        py::list hands;
        int runs = 0;
        chooser.startListing(maxRuns, 64);
        do {
            BattleContext c = bc;
            const Random parentRng = c.rng;
            c.rng = Random(seed);
            c.rng.chooser = &chooser;
            endTurn.execute(c);
            c.rng = parentRng;
            if (chooser.failed()) break;
            ++runs;
            const double p = chooser.probability();
            if (p <= 0.0) continue;
            py::list hand;
            for (int i = 0; i < c.cards.cardsInHand; ++i) {
                hand.append(static_cast<int>(c.cards.hand[i].id) * 2 + (c.cards.hand[i].upgraded ? 1 : 0));
            }
            for (int i = 0; i < c.monsters.monsterCount; ++i) {
                hand.append(-1000 - static_cast<int>(c.monsters.arr[i].moveHistory[0]));
            }
            weights.push_back(p);
            hands.append(hand);
        } while (chooser.nextRun());
        return py::make_tuple(weights, hands, runs, chooser.failed());
    }, "bc"_a, "max_runs"_a = 200000, "multiset"_a = true, "seed"_a = 1, "group_rolls"_a = true,
       "END_TURN's listed outcomes (tests of multiset draws and grouped rolls): weights, hands (id * 2 + upgraded, then -1000 - each monster's next move), runs, failed");

    m.def("policy_horizons", [](const BattleContext &bc, const std::vector<std::uint64_t> &seeds, const std::vector<int> &horizons, bool randomize, bool toEnd, bool endTurn) {
        // The turn ends, then the rollout agent plays on. For each seed and horizon h, how the fight looks at the
        // start of the h-th turn from now, and last at its end; a fight over by then stays as it ended. Columns:
        // result (1 won, -1 lost, 0 going on), HP, block, enemies' HP without minions, their block, enemies alive,
        // strength, potions, turn, incoming damage. Without to_end the rollout stops at the last horizon.
        search::EvalWeights ew;
        const auto n = static_cast<py::ssize_t>(seeds.size());
        const auto h = static_cast<py::ssize_t>(horizons.size());
        py::array_t<std::int16_t> rows({n, h + 1, static_cast<py::ssize_t>(10)});
        py::array_t<double> values(n);
        auto r = rows.mutable_unchecked<3>();
        auto v = values.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n; ++i) {
            BattleContext c = bc;
            c.rng = Random(seeds[i]);
            search::SimpleAgent agent(randomize, seeds[i]);
            const auto record = [&](py::ssize_t j) {
                int hp = 0, block = 0;
                for (int m = 0; m < c.monsters.monsterCount; ++m) {
                    const auto &mon = c.monsters.arr[m];
                    if (mon.id != MonsterId::INVALID && !mon.isDeadOrEscaped() && !mon.template hasStatus<MS::MINION>()) {
                        hp += mon.curHp;
                        block += mon.block;
                    }
                }
                const bool over = c.outcome != Outcome::UNDECIDED;
                r(i, j, 0) = c.outcome == Outcome::PLAYER_VICTORY ? 1 : c.outcome == Outcome::PLAYER_LOSS ? -1 : 0;
                r(i, j, 1) = c.outcome == Outcome::PLAYER_LOSS ? 0 : c.player.curHp;
                r(i, j, 2) = c.player.block;
                r(i, j, 3) = hp;
                r(i, j, 4) = block;
                r(i, j, 5) = c.monsters.monstersAlive;
                r(i, j, 6) = c.player.strength;
                r(i, j, 7) = c.potionCount;
                r(i, j, 8) = c.turn;
                r(i, j, 9) = over ? 0 : agent.getIncomingDamage(c);
            };
            const int start = c.turn;
            py::ssize_t next = 0;
            int steps = 0;
            while (next < h && horizons[next] <= 0) {  // 0: the state as it is
                record(next++);
            }
            if (endTurn && c.outcome == Outcome::UNDECIDED) {
                search::Action(search::ActionType::END_TURN).execute(c);
            }
            while (c.outcome == Outcome::UNDECIDED && steps++ < 4000 && (toEnd || next < h)) {
                search::Action action;
                if (c.inputState == InputState::CARD_SELECT) {
                    action = agent.chooseBattleCardSelect(c);
                } else {
                    for (int m = 0; m < c.monsters.monsterCount; ++m) {
                        auto &mon = c.monsters.arr[m];
                        if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                            mon.materializePendingMove(c);
                        }
                    }
                    while (next < h && c.turn - start >= horizons[next]) {
                        record(next++);
                    }
                    if (!toEnd && next >= h) {
                        break;
                    }
                    action = agent.chooseBattleCardPlay(c);
                }
                action.execute(c);
            }
            while (next <= h) {
                record(next++);
            }
            v(i) = search::BattleSearcher::evaluateEndState(c, bc, ew);
        }
        return py::make_tuple(rows, values);
    }, "bc"_a, "seeds"_a, "horizons"_a, "randomize"_a = true, "to_end"_a = true, "end_turn"_a = true,
       "how the fight looks some turns on under the rollout agent: for scripts/horizon_signal.py");

    m.def("policy_horizon_rows", [](const BattleContext &bc, const std::vector<std::uint64_t> &seeds, EncodedBatch &rows, int horizon, bool stable, bool randomize) {
        // The turn ends and the rollout agent plays on to `horizon` turns from now, with stable only to the first
        // turn from now with no attack coming. A rollout still going adds its state to rows. -> (per seed 1 won,
        // -1 lost, 0 a row; where the fight is over its value in the planner's currency)
        const auto n = static_cast<py::ssize_t>(seeds.size());
        py::array_t<std::int8_t> kinds(n);
        py::array_t<double> values(n);
        auto k = kinds.mutable_unchecked<1>();
        auto v = values.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n; ++i) {
            BattleContext c = bc;
            c.rng = Random(seeds[i]);
            search::SimpleAgent agent(randomize, seeds[i]);
            const int start = c.turn;
            int steps = 0;
            bool stopped = false;
            if (c.outcome == Outcome::UNDECIDED) {
                search::Action(search::ActionType::END_TURN).execute(c);
            }
            while (c.outcome == Outcome::UNDECIDED && steps++ < 4000) {
                search::Action action;
                if (c.inputState == InputState::CARD_SELECT) {
                    action = agent.chooseBattleCardSelect(c);
                } else {
                    for (int m = 0; m < c.monsters.monsterCount; ++m) {
                        auto &mon = c.monsters.arr[m];
                        if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                            mon.materializePendingMove(c);
                        }
                    }
                    const int turns = c.turn - start;
                    if (turns >= horizon || (stable && turns >= 1 && agent.getIncomingDamage(c) == 0)) {
                        stopped = true;
                        break;
                    }
                    if (!agent.choosePotionAction(c, action)) {
                        action = agent.chooseBattleCardPlay(c);
                    }
                }
                action.execute(c);
            }
            if (stopped) {
                encodeBattle(c, EncodeOptions{false}, rows, rows.addRow());
                k(i) = 0;
                v(i) = 0;
            } else {
                const bool won = c.outcome == Outcome::PLAYER_VICTORY;
                k(i) = won ? 1 : -1;
                v(i) = (won ? 53.0 + c.postBattleHealedHp() : 0.0) + 11.0 * c.potionCount;
            }
        }
        return py::make_tuple(kinds, values);
    }, "bc"_a, "seeds"_a, "rows"_a, "horizon"_a, "stable"_a = false, "randomize"_a = true,
       "short rollouts of the agent whose ends a network values: for scripts/planner_rerank.py");

    m.def("policy_choice", [](const BattleContext &bc, bool randomize, std::uint64_t seed) {
        BattleContext c = bc;
        c.rng = Random(seed);  // a hidden intent is rolled on the copy's own rng, never the fight's
        search::SimpleAgent agent(randomize, seed);
        if (c.inputState == InputState::CARD_SELECT) {
            return agent.chooseBattleCardSelect(c);
        }
        for (int m = 0; m < c.monsters.monsterCount; ++m) {
            auto &mon = c.monsters.arr[m];
            if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                mon.materializePendingMove(c);
            }
        }
        search::Action action;
        if (!agent.choosePotionAction(c, action)) {  // STS_ROLLOUT_POTION_MODE, as in the rollouts
            action = agent.chooseBattleCardPlay(c);
        }
        return action;
    }, "bc"_a, "randomize"_a = false, "seed"_a = 0,
       "the move the rollout agent makes at bc by this thread's table (set_play_policy; None: the fixed one): "
       "scripts/policy_head.py's baselines");

    m.attr("LINEAR_ROLLOUT_FEATURES") = search::LINEAR_ROLLOUT_FEATURES;
    m.def("set_linear_rollouts", [](std::optional<std::vector<float>> weights,
                                    std::optional<std::vector<std::vector<float>>> turnWeights,
                                    std::optional<std::vector<int>> turnFirst) {
        static search::LinearRolloutPolicy policy;
        if (!weights) {
            search::linearRolloutPolicy = nullptr;
            return;
        }
        // weights of an earlier layout (792 lr0, 9054 lr1) are its prefix: the later features get 0
        auto check = [](const std::vector<float> &w) {
            if (w.empty() || static_cast<int>(w.size()) > search::LINEAR_ROLLOUT_FEATURES) {
                throw std::invalid_argument("set_linear_rollouts: at most LINEAR_ROLLOUT_FEATURES weights");
            }
        };
        check(*weights);
        const std::size_t nb = turnWeights ? turnWeights->size() : 0;
        if (nb != (turnFirst ? turnFirst->size() : 0)) {
            throw std::invalid_argument("set_linear_rollouts: one first turn per turn table");
        }
        for (std::size_t b = 0; b < nb; ++b) {
            check((*turnWeights)[b]);
            if (b > 0 && (*turnFirst)[b] <= (*turnFirst)[b - 1]) {
                throw std::invalid_argument("set_linear_rollouts: first turns must ascend");
            }
        }
        search::linearRolloutPolicy = nullptr;
        policy.w = *weights;
        policy.w.resize(search::LINEAR_ROLLOUT_FEATURES, 0.f);
        policy.byTurn.assign(nb, {});
        policy.turnFirst.assign(nb, 0);
        for (std::size_t b = 0; b < nb; ++b) {
            policy.byTurn[b] = (*turnWeights)[b];
            policy.byTurn[b].resize(search::LINEAR_ROLLOUT_FEATURES, 0.f);
            policy.turnFirst[b] = (*turnFirst)[b];
        }
        search::linearRolloutPolicy = &policy;
    }, "weights"_a, "turn_weights"_a = py::none(), "turn_first"_a = py::none(),
       "the rollouts of every thread play the learnt linear policy with these weights (None: SimpleAgent's "
       "heuristic, the default); turn_weights[b] instead from turn turn_first[b] on (ascending; rollout_policy.py "
       "--per-turn); set it before searching, not while searches run");
    m.def("linear_rollout_rows", [](const BattleContext &bc, std::uint64_t seed) {
        BattleContext c = bc;
        c.rng = Random(seed);  // a hidden intent is rolled on the copy's own rng, never the fight's
        for (int m = 0; m < c.monsters.monsterCount; ++m) {
            auto &mon = c.monsters.arr[m];
            if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                mon.materializePendingMove(c);
            }
        }
        search::SimpleAgent agent(false, seed);
        const search::Action simple = agent.chooseBattleCardPlaySimple(c);
        fixed_list<int,11> cands;
        std::vector<search::LinearRow> rows;
        agent.linearRolloutRows(c, simple, cands, rows);
        py::list out;
        for (int k = 0; k < cands.size(); ++k) {
            py::list feats;
            for (const auto &[i, v] : rows[k]) feats.append(py::make_tuple(i, v));
            const int h = cands[k];
            const int id = h < 0 ? -1 : static_cast<int>(c.cards.hand[h].getId());
            const int up = h < 0 ? 0 : c.cards.hand[h].upgraded;
            out.append(py::make_tuple(h, id, up, feats));
        }
        return out;
    }, "bc"_a, "seed"_a = 0,
       "the linear rollout policy's candidates at a PLAYER_NORMAL decision by this thread's table "
       "(set_play_policy): (hand index or -1 for END_TURN, card id, upgrades, [(feature, value)]), "
       "SimpleAgent's own pick marked (scripts/rollout_policy.py)");

    m.def("policy_playouts", [](const BattleContext &bc, const std::vector<std::uint64_t> &seeds, bool randomize, bool endTurn, double lostPotion, int potionMode) {
        search::EvalWeights ew;
        ew.lostPotionShare = lostPotion;
        py::array_t<double> values(static_cast<py::ssize_t>(seeds.size()));
        py::array_t<bool> won(static_cast<py::ssize_t>(seeds.size()));
        py::array_t<int> hp(static_cast<py::ssize_t>(seeds.size()));
        auto v = values.mutable_unchecked<1>();
        auto w = won.mutable_unchecked<1>();
        auto h = hp.mutable_unchecked<1>();
        {
        py::gil_scoped_release release;  // other threads play on (full games give rollouts out as jobs)
        // One copy assigned anew for each playout: assignment keeps the piles' storage, where a copy built for each
        // playout allocated them and filled the empty queue slots (the tuning plays about 20k playouts a fight).
        BattleContext c;
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            c = bc;
            c.rng = Random(seeds[i]);
            search::SimpleAgent agent(randomize, seeds[i]);
            agent.potionMode = potionMode;
            if (endTurn && c.outcome == Outcome::UNDECIDED) {
                search::Action(search::ActionType::END_TURN).execute(c);
            }
            playPolicyToEnd(c, agent);
            v(i) = search::BattleSearcher::evaluateEndState(c, bc, ew);
            w(i) = c.outcome == Outcome::PLAYER_VICTORY;
            h(i) = c.outcome == Outcome::PLAYER_VICTORY ? c.player.curHp : 0;
        }
        }
        return py::make_tuple(values, won, hp);
    }, "bc"_a, "seeds"_a, "randomize"_a = true, "end_turn"_a = false, "lost_potion"_a = 0.5, "potion_mode"_a = -1,
       "the rollout agent plays the fight out on each seed, with end_turn from the end of this turn: "
       "(the search's value of the end, won, HP); potion_mode: its potion policy, -1 = STS_ROLLOUT_POTION_MODE "
       "(no potions unless set), 0-4 = that mode, as EvalWeights.rollout_potion_mode");

    m.def("tuning_values", [](const BattleContext &bc, const std::vector<std::array<int, 372>> &tables,
                              const std::vector<int> &offsets, const std::vector<std::uint64_t> &seeds, int potionMode) {
        if (tables.size() != offsets.size()) throw std::invalid_argument("one block offset per play table");
        std::vector<search::PlayPolicy> policies(tables.size());
        for (std::size_t i = 0; i < tables.size(); ++i) {
            std::copy(tables[i].begin(), tables[i].end(), policies[i].cardPlay);
            policies[i].blockOffset = offsets[i];
        }
        py::array_t<double> values({static_cast<py::ssize_t>(tables.size()), static_cast<py::ssize_t>(seeds.size())});
        double *out = values.mutable_data();
        {
            py::gil_scoped_release release;
            tuningValues(bc, policies, seeds, potionMode, out);
        }
        return values;
    }, "bc"_a, "tables"_a, "offsets"_a, "seeds"_a, "potion_mode"_a = -1,
       "The tuning score for each policy and seed, sharing the execution of identical move prefixes.");

    m.def("policy_playout_parts", [](const BattleContext &bc, const std::vector<std::uint64_t> &seeds, bool randomize, int potionMode) {
        // As policy_playouts (end_turn false), but each playout's end in parts, so the weights of a lost rollout's score
        // can be fitted offline (PLAN.md 14.2, part 10, the rollout error meter): per playout
        // [won, the search's value (default weights, awakened_pool on, lost_potion 0.5), potions held, share of the
        //  non-minion HP taken (Awakened One as one pool of both phases), monsters alive, turn, energy wasted, cards drawn].
        search::EvalWeights ew;
        ew.awakenedPool = true;
        constexpr int K = 8;
        py::array_t<double> out({static_cast<py::ssize_t>(seeds.size()), static_cast<py::ssize_t>(K)});
        auto o = out.mutable_unchecked<2>();
        {
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            BattleContext c = bc;
            c.rng = Random(seeds[i]);
            search::SimpleAgent agent(randomize, seeds[i]);
            agent.potionMode = potionMode;
            int steps = 0;
            while (c.outcome == Outcome::UNDECIDED && steps++ < 4000) {
                search::Action action;
                if (c.inputState == InputState::CARD_SELECT) {
                    action = agent.chooseBattleCardSelect(c);
                } else {
                    for (int m = 0; m < c.monsters.monsterCount; ++m) {
                        auto &mon = c.monsters.arr[m];
                        if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                            mon.materializePendingMove(c);
                        }
                    }
                    if (!agent.choosePotionAction(c, action)) {
                        action = agent.chooseBattleCardPlay(c);
                    }
                }
                action.execute(c);
            }
            int cur = 0, max = 0;
            for (int m = 0; m < c.monsters.monsterCount; ++m) {
                const auto &mon = c.monsters.arr[m];
                if (mon.id == MonsterId::INVALID || mon.template hasStatus<MS::MINION>()) {
                    continue;
                }
                if (mon.id == MonsterId::AWAKENED_ONE) {
                    cur += mon.curHp + (mon.miscInfo ? 0 : mon.maxHp);
                    max += 2 * mon.maxHp;
                } else {
                    cur += mon.curHp;
                    max += mon.maxHp;
                }
            }
            o(i, 0) = c.outcome == Outcome::PLAYER_VICTORY;
            o(i, 1) = search::BattleSearcher::evaluateEndState(c, bc, ew);
            o(i, 2) = c.potionCount;
            o(i, 3) = cur == 0 || max == 0 ? 1.0 : 1.0 - static_cast<double>(cur) / max;
            o(i, 4) = c.monsters.monstersAlive;
            o(i, 5) = c.turn;
            o(i, 6) = c.energyWasted;
            o(i, 7) = c.cardsDrawn;
        }
        }
        return out;
    }, "bc"_a, "seeds"_a, "randomize"_a = true, "potion_mode"_a = -1,
       "policy_playouts' playouts with each end in parts: [won, value, potions, HP share taken, alive, turn, energy "
       "wasted, cards drawn] per seed (the value with the default weights, awakened_pool on)");

    m.def("policy_turn_moves", [](const BattleContext &bc, const std::vector<std::uint64_t> &draws, const std::vector<std::uint64_t> &seeds, const std::vector<std::vector<int>> &tables, const std::vector<int> &blockOffsets, int rest, double lostPotion) {
        // A move is a whole turn played by one of a few simple players (Hierarchical Portfolio Search, PLAN.md 14.2).
        // On each draw seed the turn ends, so the next hand and the enemies' intents are known. Then on each rollout
        // seed each move plays that turn and the move `rest` plays the fight out. The moves of a draw share its
        // rollout seeds, mixed with the draw's seed so that the draws do not share them.
        // -> the search's value of the end [draw, move, seed]
        search::EvalWeights ew;
        ew.lostPotionShare = lostPotion;
        std::vector<search::PlayPolicy> moves(tables.size());
        for (std::size_t m = 0; m < tables.size(); ++m) {
            std::copy_n(tables[m].begin(), 372, moves[m].cardPlay);
            moves[m].blockOffset = blockOffsets[m];
        }
        const auto materialize = [](BattleContext &c) {
            for (int m = 0; m < c.monsters.monsterCount; ++m) {
                auto &mon = c.monsters.arr[m];
                if (mon.pendingMoveRolls > 0 && !mon.isDeadOrEscaped()) {
                    mon.materializePendingMove(c);
                }
            }
        };
        py::array_t<float> values({static_cast<py::ssize_t>(draws.size()), static_cast<py::ssize_t>(moves.size()), static_cast<py::ssize_t>(seeds.size())});
        auto v = values.mutable_unchecked<3>();
        const search::PlayPolicy *before = search::threadPlayPolicy;
        for (std::size_t d = 0; d < draws.size(); ++d) {
            BattleContext start = bc;
            start.rng = Random(draws[d]);
            search::SimpleAgent chooser(true, draws[d]);
            search::threadPlayPolicy = &moves[rest];
            if (start.outcome == Outcome::UNDECIDED) {
                search::Action(search::ActionType::END_TURN).execute(start);
            }
            for (int steps = 0; start.outcome == Outcome::UNDECIDED && start.inputState == InputState::CARD_SELECT && steps < 100; ++steps) {
                chooser.chooseBattleCardSelect(start).execute(start);
            }
            materialize(start);
            const int turn = start.turn;
            for (std::size_t m = 0; m < moves.size(); ++m) {
                for (std::size_t s = 0; s < seeds.size(); ++s) {
                    const std::uint64_t seed = (seeds[s] ^ (draws[d] * 0x9E3779B97F4A7C15ULL)) & ((1ULL << 62) - 1);
                    BattleContext c = start;
                    c.rng = Random(seed);
                    search::SimpleAgent agent(true, seed);
                    search::threadPlayPolicy = &moves[m];
                    int steps = 0;
                    while (c.outcome == Outcome::UNDECIDED && steps++ < 4000) {
                        search::Action action;
                        if (c.inputState == InputState::CARD_SELECT) {
                            action = agent.chooseBattleCardSelect(c);
                        } else {
                            materialize(c);
                            if (c.turn != turn) {
                                search::threadPlayPolicy = &moves[rest];
                            }
                            if (!agent.choosePotionAction(c, action)) {
                                action = agent.chooseBattleCardPlay(c);
                            }
                        }
                        action.execute(c);
                    }
                    v(static_cast<py::ssize_t>(d), static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(s)) = static_cast<float>(search::BattleSearcher::evaluateEndState(c, bc, ew));
                }
            }
        }
        search::threadPlayPolicy = before;
        return values;
    }, "bc"_a, "draws"_a, "seeds"_a, "tables"_a, "block_offsets"_a, "rest"_a = 0, "lost_potion"_a = 0.5,
       "the next turn played by each of a few simple players on sampled draws, then the fight played out by `rest`: "
       "scripts/planner_rerank.py, tree");

    m.def("set_rng_seed", [](BattleContext &bc, std::uint64_t seed) {
        bc.rng = Random(seed);
        bc.seed = static_cast<std::int64_t>(seed);
    },
          "bc"_a, "seed"_a,
          "give the battle a new rng and battle seed so BattleSearcher never reads the run's hidden seed");

    py::class_<PlannerConfig>(m, "PlannerConfig")
        .def(py::init<>())
        .def_readwrite("max_nodes", &PlannerConfig::maxNodes)
        .def_readwrite("max_total_nodes", &PlannerConfig::maxTotalNodes)
        .def_readwrite("chance_samples", &PlannerConfig::chanceSamples)
        .def_readwrite("max_chance_depth", &PlannerConfig::maxChanceDepth)
        .def_readwrite("chance_mode", &PlannerConfig::chanceMode,
                       "0: sampled outcomes of random actions (version 1); 1: listed with their probabilities")
        .def_readwrite("max_outcomes", &PlannerConfig::maxOutcomes,
                       "chance_mode 1: the most outcome sequences listed for one action")
        .def_readwrite("potion_depth", &PlannerConfig::potionDepth)
        .def_readwrite("seed", &PlannerConfig::seed)
        .def_readwrite("win_value", &PlannerConfig::winValue)
        .def_readwrite("hp_value", &PlannerConfig::hpValue)
        .def_readwrite("potion_value", &PlannerConfig::potionValue)
        .def_readwrite("escape_penalty", &PlannerConfig::escapePenalty, "taken off a won battle fled from a hallway or event fight")
        .def_readwrite("escape_elite_penalty", &PlannerConfig::escapeElitePenalty, "taken off a won battle fled from an elite")
        .def_readwrite("escape_key_penalty", &PlannerConfig::escapeKeyPenalty, "on top of the elite's, for the burning elite without the Emerald Key")
        .def_readwrite("soft_max", &PlannerConfig::softMax,
                       "0: a decision is worth its best child; above 0: the mean of its children weighted by "
                       "exp(value / soft_max)")
        .def_readwrite("max_cache", &PlannerConfig::maxCache);

    py::class_<MctsConfig>(m, "MctsConfig", "settings of the turn-level MCTS (PLAN.md 5.1, MCTS for bosses)")
        .def(py::init<>())
        .def_readwrite("sims", &MctsConfig::sims, "simulations per decision for the root's race")
        .def_readwrite("candidates", &MctsConfig::candidates, "end-of-turn states of the root in the race")
        .def_readwrite("depth", &MctsConfig::depth, "turns planned past the current one")
        .def_readwrite("children", &MctsConfig::children, "end-of-turn states a decision node can go on from")
        .def_readwrite("draws", &MctsConfig::draws, "samples a chance node takes at most")
        .def_readwrite("widen", &MctsConfig::widen, "a chance node visited N times takes up to ceil(N^widen) samples")
        .def_readwrite("explore", &MctsConfig::explore, "UCB constant")
        .def_readwrite("max_seconds", &MctsConfig::maxSeconds, "wall time limit (0: none)")
        .def_readwrite("rollouts", &MctsConfig::rollouts,
                       "rollouts to the end of the fight from each child of a decision node (0: none)")
        .def_readwrite("rollout_weight", &MctsConfig::rolloutWeight,
                       "weight of the rollouts' mean against the network's value");

    py::class_<TurnPlanner>(m, "TurnPlanner")
        .def(py::init<const PlannerConfig &>(), "config"_a = PlannerConfig{})
        .def_readwrite("config", &TurnPlanner::cfg)
        .def("plan", &TurnPlanner::plan, "bc"_a, py::call_guard<py::gil_scoped_release>(),
             "expand this turn from bc; returns the number of leaves that need a network value")
        .def("plan_into", &TurnPlanner::planInto, "bc"_a, "rows"_a, py::call_guard<py::gil_scoped_release>(),
             "plan(), with the leaves' network inputs appended to rows (EncodedRows); returns how many")
        .def("pending", [](const TurnPlanner &p) {
            if (p.pendingElsewhere()) throw std::logic_error("TurnPlanner.pending: plan_into put the rows elsewhere");
            return toNumpy(p.pending());
        }, "network inputs of the leaves that need a value, in the order set_values expects")
        .def("set_values", [](TurnPlanner &p, const FloatArray &v) {
            checkVector(v, "set_values");
            p.setValues(v.data(), static_cast<int>(v.shape(0)));
        }, "values"_a)
        .def("end_states", &TurnPlanner::endStates, "k"_a,
             "after set_values: the k end-of-turn states with the highest values, as (value, state)")
        .def("end_nodes", &TurnPlanner::endNodes,
             "after plan: every end-of-turn node, one per end slot, as (node, state)")
        .def("random_moves", &TurnPlanner::randomMoves,
             "after plan: every random move (more than one outcome) of an expanded node, as (node, action, state before it)")
        .def("path_to", &TurnPlanner::pathTo, "node"_a,
             "the moves from the plan's root to node along moves with one outcome")
        .def("set_end_values", [](TurnPlanner &p, const FloatArray &v) {
            checkVector(v, "set_end_values");
            p.setEndValues(v.data(), static_cast<int>(v.shape(0)));
        }, "values"_a, "after end_states(len(values)): other values for those states, in that order")
        .def("root_actions", [](const TurnPlanner &p) { return p.rootActions(); },
             "choices at the root, END_TURN first when the turn can end here")
        .def("root_values", [](const TurnPlanner &p) {
            const auto &v = p.rootValues();
            return py::array_t<float>(static_cast<py::ssize_t>(v.size()), v.data());
        })
        .def_property_readonly("root_value", &TurnPlanner::rootValue)
        .def("stats", [](const TurnPlanner &p) { return statsDict(p.stats()); })
        .def_property_readonly("cache_size", &TurnPlanner::cacheSize)
        .def("clear_cache", &TurnPlanner::clearCache, "forget cached leaf values (new battle or new network)")
        .def("won_value", &TurnPlanner::wonValue, "bc"_a,
             "exact value of a won battle under the planner's utility")
        // Deeper search (PLAN.md 5.1): a second turn for the best lines, after set_values.
        .def_readwrite("inner_config", &TurnPlanner::innerCfg, "settings of the second-turn planner")
        .def("deepen", &TurnPlanner::deepen, "lines"_a, "draws"_a, py::call_guard<py::gil_scoped_release>(),
             "after set_values: plan the next turn after `draws` sampled enemy turns and draws for each of "
             "the `lines` best end-of-turn states; returns the number of leaves that need a network value")
        .def("deep_pending", [](const TurnPlanner &p) { return toNumpy(p.deepPending()); },
             "network inputs of the second-turn leaves, in the order set_deep_values expects")
        .def("deep_rows", [](const TurnPlanner &p) { return views(p.deepPending()); },
             "deep_pending() without a copy (a Heart decision can have 100 000 rows), plus cards_used; "
             "the arrays keep the memory after set_deep_values lets it go")
        .def("deepen_valued", [](TurnPlanner &p, int lines, int draws, int chunkRows, const py::function &evaluate,
                                 bool targets, bool rootEnd) {
            const TurnPlanner::RowValues values = [&evaluate](const EncodedBatch &rows, float *out) {
                py::gil_scoped_acquire gil;
                const auto v = py::cast<FloatArray>(evaluate(views(rows)));
                if (v.ndim() != 1 || v.shape(0) != rows.n) {
                    throw std::invalid_argument("deepen_valued: evaluate must give one value per row");
                }
                std::memcpy(out, v.data(), sizeof(float) * static_cast<std::size_t>(rows.n));
            };
            py::gil_scoped_release nogil;
            return p.deepenValued(lines, draws, chunkRows, values, targets, rootEnd);
        }, "lines"_a, "draws"_a, "chunk_rows"_a, "evaluate"_a, "targets"_a = false, "root_end"_a = false,
           "after set_values: deepen() and set_deep_values() in one, the second-turn leaves going to "
           "evaluate(arrays) -> values in chunks of chunk_rows as they come (one chunk in memory at a "
           "time); returns the number of leaves valued. With targets, deep_targets() then tells what the "
           "values of the lines deepened anew come from; with root_end the one line is ending the turn at "
           "the root")
        .def("set_deep_values", [](TurnPlanner &p, const FloatArray &v) {
            checkVector(v, "set_deep_values");
            p.setDeepValues(v.data(), static_cast<int>(v.shape(0)));
        }, "values"_a, "values of deep_pending (even when it is empty); backs this turn up again")
        .def("deep_stats", [](const TurnPlanner &p) { return deepStatsDict(p.deepStats()); })
        .def("deep_lines", &TurnPlanner::deepLineValues,
             "(value from the network, value from the second turn) of each deepened line")
        .def("deep_targets", [](const TurnPlanner &p) {
            const DeepTargets &t = p.deepTargets();
            const auto m = static_cast<py::ssize_t>(t.line.size());
            std::vector<bool> cached(t.lineCached.begin(), t.lineCached.end());
            return py::dict("rows"_a = toNumpy(t.rows), "line"_a = array(t.line.data(), {m}),
                            "row"_a = array(t.row.data(), {m}), "weight"_a = array(t.weight.data(), {m}),
                            "kind"_a = array(t.kind.data(), {m}), "keys"_a = t.lineKeys, "cached"_a = cached);
        }, "after deepen_valued(..., targets=True): the states the deepened lines' values come from. "
           "rows: their network inputs; per entry: line (index into deep_lines()), row, weight and kind "
           "(0: the line's own end-of-turn state, weight 0; 1: a second-turn leaf; 2: won; 3: lost), "
           "a line's entries after its kind-0 one weighing 1 in all; per line: keys (of its end-of-turn "
           "state, as root_end_key) and cached (valued at an earlier decision of the turn: no entries)")
        .def("root_end_key", &TurnPlanner::rootEndKey,
             "the key of ending the turn at the root, as in deep_targets()['keys'], or None")
        // Turn-level MCTS (PLAN.md 5.1, MCTS for bosses), after set_values.
        .def_readwrite("far_config", &TurnPlanner::farCfg,
                       "settings of the MCTS's plans from the second turn past the current one")
        .def("mcts_valued", [](TurnPlanner &p, const MctsConfig &mc, int chunkRows, const py::function &evaluate) {
            const TurnPlanner::RowValues values = [&evaluate](const EncodedBatch &rows, float *out) {
                py::gil_scoped_acquire gil;
                const auto v = py::cast<FloatArray>(evaluate(views(rows)));
                if (v.ndim() != 1 || v.shape(0) != rows.n) {
                    throw std::invalid_argument("mcts_valued: evaluate must give one value per row");
                }
                std::memcpy(out, v.data(), sizeof(float) * static_cast<std::size_t>(rows.n));
            };
            py::gil_scoped_release nogil;
            return p.mctsValued(mc, chunkRows, values);
        }, "config"_a, "chunk_rows"_a, "evaluate"_a,
           "after set_values: the turn-level MCTS, the leaves of each turn it plans going to "
           "evaluate(arrays) -> values in chunks of chunk_rows; the root's end-of-turn states it valued "
           "take the tree's values and the root is backed up again. Returns the number of rows valued")
        .def("mcts_stats", [](const TurnPlanner &p) {
            const MctsStats &s = p.mctsStats();
            return py::dict("candidates"_a = s.candidates, "sims"_a = s.sims, "plans"_a = s.plans,
                            "nodes"_a = s.nodes, "pending"_a = s.pending, "samples"_a = s.samples,
                            "exact"_a = s.exact, "max_depth"_a = s.maxDepth, "decision_nodes"_a = s.decisionNodes,
                            "chance_nodes"_a = s.chanceNodes, "shift"_a = s.shift, "rollouts"_a = s.rollouts,
                            "timed_out"_a = s.timedOut);
        })
        .def("mcts_root", [](const TurnPlanner &p) {
            py::list out;
            for (const auto &l : p.mctsRoot()) {
                out.append(py::dict("key"_a = l.key, "net"_a = l.net, "tree"_a = l.tree, "visits"_a = l.visits));
            }
            return out;
        }, "the root's candidates of the last mcts_valued, best first by the network: key, net and tree "
           "values, visits");
}
