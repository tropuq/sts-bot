//
// Created by gamerpuppy on 7/8/2021.
//

#include <iostream>
#include <chrono>
#include <cstdint>
#include <thread>
#include <memory>
#include <mutex>
#include <fstream>
#include <sstream>
#include <random>
#include <vector>
#include <string>
#include <cmath>
#include <limits>

#include "data_structure/fixed_list.h"
#include "constants/Cards.h"
#include "constants/Events.h"
#include "constants/CardPools.h"
#include "game/Game.h"
#include "game/Map.h"
#include "game/Neow.h"
#include "game/SaveFile.h"
#include "combat/BattleContext.h"
#include "sim/ConsoleSimulator.h"
#include "sim/PrintHelpers.h"
#include "sim/RandomAgent.h"
#include "sim/search/SearchAgent.h"
#include "sim/search/SimpleAgent.h"

#include "sim/search/BattleSearcher.h"
#include "combat/Actions.h"
#include "constants/MonsterEncounters.h"

using namespace sts;

void printSizes() {
    std::cout << "sizeof Map:" << sizeof(Map) << '\n';
    std::cout << "sizeof Player: " << sizeof(Player) << '\n';
    std::cout << "sizeof Monster: " << sizeof(Monster) << '\n';
    std::cout << "sizeof MonsterGroup : " << sizeof(MonsterGroup) << '\n';
    std::cout << "sizeof CardInstance: " << sizeof(CardInstance) << '\n';
    std::cout << "sizeof CardManager : " << sizeof(CardManager) << '\n';
    std::cout << "sizeof Action : " << sizeof(Action) << '\n';
    std::cout << "sizeof ActionQueue<40> : " << sizeof(ActionQueue<40>) << '\n';
    std::cout << "sizeof BattleContext: " << sizeof(BattleContext) << '\n';

    std::cout << "sizeof GameContext: " << sizeof(GameContext) << '\n';
    std::cout << "sizeof Deck: " << sizeof(Deck) << '\n';
    std::cout << "sizeof Card: " << sizeof(Card) << '\n';
    std::cout << "sizeof SelectScreenCard: " << sizeof(SelectScreenCard) << '\n';
}

void playFromSaveFile(const std::string &fname, const std::string &actionFile) {
    CharacterClass cc;
    switch (tolower(fname[0])) {
        case 'i':
            cc = sts::CharacterClass::IRONCLAD;
        default:
            cc = sts::CharacterClass::IRONCLAD;
    }

    SaveFile saveFile = SaveFile::loadFromPath(fname, cc);

    ConsoleSimulator sim;
    sim.setupGameFromSaveFile(saveFile);
    SimulatorContext simContext;
    simContext.quitOnTestFailed = false;



    std::ifstream actionListInputStream(actionFile);

    sim.play(actionListInputStream, std::cout, simContext);
    actionListInputStream.close();

//    simContext.printFirstLine = true;
    simContext.quitCommandGiven = false;
    sim.play(std::cin, std::cout, simContext);
}

void replayActionFile(const GameContext &startState, const std::string &fname) {
    std::ifstream ifs(fname);
    GameContext gc(startState);
    BattleContext bc;


    bool inBattle = false;

    int lineNum = 0;
    std::uint32_t actionBits;
    while (true) {
        if (inBattle) {
            if (bc.outcome != sts::Outcome::UNDECIDED) {
                bc.exitBattle(gc);
                inBattle = false;

            } else {
                ++lineNum;
                ifs >> std::hex >> actionBits;
                search::Action a(actionBits);
                a.printDesc(std::cout, bc) << std::endl;
                a.execute(bc);
            }

        } else {
            if (gc.outcome != GameOutcome::UNDECIDED) {
                break;
            }
            if (gc.screenState == sts::ScreenState::BATTLE) {
                bc = {};
                bc.init(gc);
                inBattle = true;

            } else {
                ++lineNum;
                ifs >> std::hex >> actionBits;
                GameAction a(actionBits);
                a.printDesc(std::cout, gc) << std::endl;
                a.execute(gc);
            }
        }
    }
}

struct AgentMtInfo {
    std::mutex m;

    std::uint64_t curSeed;
    std::uint64_t seedStart;
    std::uint64_t seedEnd;

    std::int64_t winCount = 0;
    std::int64_t lossCount = 0;
    std::int64_t floorSum = 0;
    std::int64_t totalSimulations = 0;
    search::SearchStats stats;
};

static int g_searchAscension = 0;
static int g_simulationCount = 5;
static int g_print_level = 0;
static double g_explorationParameter = 25.0;   // honest-engine tuned default (see SearchAgent.h)
// NaN sentinel: follows g_explorationParameter unless explicitly set via explorationChance=.
static double g_explorationParameterChance = std::numeric_limits<double>::quiet_NaN();
static double g_chanceWideningC = 3.7028;
static double g_chanceWideningAlpha = 0.52389;
// NaN sentinels: follow the general widening pair unless endTurnWideningC/Alpha= is given.
static double g_endTurnWideningC = std::numeric_limits<double>::quiet_NaN();
static double g_endTurnWideningAlpha = std::numeric_limits<double>::quiet_NaN();
static double g_bossChanceWideningC = 3.7028;     // boss-specific widening; defaults = general
static double g_bossChanceWideningAlpha = 0.52389;
static std::int64_t g_searchTimeMicros = 0;    // >0: search by time budget (us) instead of rollout count
static search::EvalWeights g_evalWeights;

void agentMtRunner(AgentMtInfo *info) {
    std::uint64_t seed;
    {
        std::scoped_lock lock(info->m);
        seed = info->curSeed++;
    }

    while(true) {
        if (seed >= info->seedEnd) {
            break;
        }

        GameContext gc(CharacterClass::IRONCLAD, seed, g_searchAscension);
        search::SearchAgent agent;
        agent.simulationCountBase = g_simulationCount;
        agent.explorationParameter = g_explorationParameter;
        agent.explorationParameterChance = std::isnan(g_explorationParameterChance)
                ? g_explorationParameter : g_explorationParameterChance;
        agent.chanceWideningC = g_chanceWideningC;
        agent.chanceWideningAlpha = g_chanceWideningAlpha;
        agent.endTurnWideningC = std::isnan(g_endTurnWideningC) ? g_chanceWideningC : g_endTurnWideningC;
        agent.endTurnWideningAlpha = std::isnan(g_endTurnWideningAlpha) ? g_chanceWideningAlpha : g_endTurnWideningAlpha;
        agent.bossChanceWideningC = g_bossChanceWideningC;
        agent.bossChanceWideningAlpha = g_bossChanceWideningAlpha;
        agent.searchTimeMicros = g_searchTimeMicros;
        agent.evalWeights = g_evalWeights;
        agent.rng = std::default_random_engine(gc.seed);

        agent.printActions = g_print_level & 0x1;
        agent.verbosityLevel = (g_print_level & 0x2) ? 2 : 0;

        agent.playout(gc);

        printOutcome(std::cout, gc);

        {
            std::scoped_lock lock(info->m);
            info->stats.add(agent.searchStats);
            info->floorSum += gc.floorNum;
            if (gc.outcome == sts::GameOutcome::PLAYER_VICTORY) {
                ++info->winCount;
            } else {
                ++info->lossCount;
            }
            info->totalSimulations += agent.simulationCountTotal;

            seed = info->curSeed++;
        }
    }
}

void agentMt(int threadCount, std::uint64_t startSeed, int playoutCount) {
    auto startTime = std::chrono::high_resolution_clock::now();
    std::vector<std::unique_ptr<std::thread>> threads;

    AgentMtInfo info;
    info.curSeed = startSeed;
    info.seedStart = startSeed;
    info.seedEnd = startSeed + playoutCount;


    if (threadCount == 1) { // doing this for more consistency when benchmarking
        agentMtRunner(&info);

    } else {
        for (int tid = 0; tid < threadCount; ++tid) {
            threads.emplace_back(new std::thread(agentMtRunner, &info));
        }
    }

    for (int tid = 0; tid < threadCount; ++tid) {
        if (threadCount > 1) {
            threads[tid]->join();
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration<double>(endTime-startTime).count();

    std::cout << "w/l: (" << info.winCount  << ", " << info.lossCount << ")"
        << " percentWin: " << static_cast<double>(info.winCount) / playoutCount * 100 << "%"
        << " avgFloorReached: " << static_cast<double>(info.floorSum) / playoutCount << '\n'
        << " totalSimulations: " << info.totalSimulations
        << " avgPerFloor: " << (double)info.totalSimulations/info.floorSum << '\n';

    std::cout << "REROOT exact=" << search::g_rerootExact.load()
              << " permuted=" << search::g_rerootPermuted.load()
              << " miss=" << search::g_rerootMiss.load() << '\n';
    const auto &st = info.stats;
    std::cout << "STATS steps=" << st.steps
              << " nodesCreated=" << st.nodesCreated
              << " detTrans=" << st.detTranspositions
              << " chanceSampled=" << st.chanceOutcomesSampled
              << " sibReuse=" << st.chanceSiblingReuse
              << " chanceTrans=" << st.chanceTranspositions
              << " avgDepth=" << (st.steps ? (double)st.depthSum/st.steps : 0)
              << " avgChanceDepth=" << (st.steps ? (double)st.chanceDepthSum/st.steps : 0) << '\n';
    {
        static const char* wcats[3] = {"endTurn", "card", "other"};
        std::cout << "WIDEN";
        for (int i = 0; i < 3; ++i) {
            std::cout << ' ' << wcats[i] << "=" << st.wSampled[i]
                      << "/sib" << st.wSibReuse[i] << "/cap" << st.wCapped[i];
        }
        std::cout << '\n';
    }
    std::cout << "threads: " << threadCount
              << " playoutCount: " << playoutCount
              << " depth: " << g_simulationCount
        << " asc: " << g_searchAscension
        << " elapsed: " << duration
        << std::endl;
}

// Distribution checks for the canonical draw-pile representation: deferred randomness must
// induce the same draw-sequence distributions the legacy concrete-shuffle engine produced.
// For each seed: navigate to the first battle, then run per-trial scenarios from a fresh
// CardManager::init with an independent rng. Reports per-position chi^2 vs the exact uniform
// expectation plus deterministic invariants (innates first, Headbutt top exact).
namespace drawdist {

    // chi^2 acceptance threshold: mean df + 6 sigma (df, 2df) — loose single-test bound, we
    // only want to catch gross non-uniformity, not borderline noise.
    bool chi2Ok(double chi2, int df) {
        return chi2 <= df + 6.0 * std::sqrt(2.0 * df) + 1.0;
    }

    struct Tally {
        // counts[drawPosition][uniqueId]
        std::vector<std::vector<int>> counts;
        void record(int pos, int uid) {
            if (pos >= static_cast<int>(counts.size())) counts.resize(pos + 1);
            auto &row = counts[pos];
            if (uid >= static_cast<int>(row.size())) row.resize(uid + 1, 0);
            ++row[uid];
        }
    };

    // chi^2 of one position's empirical distribution vs uniform over `candidates` uids.
    double posChi2(const std::vector<int> &row, const std::vector<int> &candidates, int trials) {
        const double expect = static_cast<double>(trials) / candidates.size();
        double chi2 = 0;
        for (int uid : candidates) {
            const int obs = uid < static_cast<int>(row.size()) ? row[uid] : 0;
            chi2 += (obs - expect) * (obs - expect) / expect;
        }
        return chi2;
    }

    void run(std::uint64_t startSeed, int numSeeds, int trials) {
        int failures = 0;
        for (std::uint64_t seed = startSeed; seed < startSeed + numSeeds; ++seed) {
            GameContext gc(CharacterClass::IRONCLAD, seed, 0);
            search::SimpleAgent nav;
            while (gc.outcome == GameOutcome::UNDECIDED && gc.screenState != ScreenState::BATTLE) {
                nav.stepOutOfCombat(gc);
            }
            if (gc.outcome != GameOutcome::UNDECIDED) {
                continue;
            }
            BattleContext bc0;
            bc0.init(gc);

            // identify innates/bottled (they form the known top at init)
            std::vector<int> innateUids, normalUids;
            for (int deckIdx = 0; deckIdx < gc.deck.size(); ++deckIdx) {
                bool isBottled = std::find(gc.deck.bottleIdxs.begin(), gc.deck.bottleIdxs.end(), deckIdx)
                        != gc.deck.bottleIdxs.end();
                if (gc.deck.cards[deckIdx].isInnate() || isBottled) {
                    innateUids.push_back(deckIdx);
                } else {
                    normalUids.push_back(deckIdx);
                }
            }
            const int deckSize = gc.deck.size();
            const int innateCount = static_cast<int>(innateUids.size());

            Tally initTally, reshuffleTally;
            Tally woundTallies[2];  // [markerCount-1]: wound draw-position histograms
            Tally bareTally;        // shuffle-in with no prior knowledge (top-promotion path)
            bool headbuttExact = true, innatesFirst = true, woundNeverFirst = true;
            bool bottomExact = true;  // Forethought: bottom card drawn dead last
            int bottomWoundBelow = 0;  // shuffle-in landing below a known bottom (drawn after it)

            for (int t = 0; t < trials; ++t) {
                // scenario A: draw out the full pile from battle init
                BattleContext bc = bc0;
                bc.rng = Random(seed * 1000003ULL + t);
                bc.cards.clear();
                bc.cards.init(gc, bc);
                for (int pos = 0; pos < deckSize; ++pos) {
                    const auto c = bc.cards.popFromDrawPile(bc.rng);
                    initTally.record(pos, c.uniqueId);
                    if (pos < innateCount &&
                        std::find(innateUids.begin(), innateUids.end(), c.uniqueId) == innateUids.end()) {
                        innatesFirst = false;
                    }
                    bc.cards.moveToDiscardPile(c);
                }

                // scenario B: reshuffle the (sorted) discard back in, draw out again
                bc.cards.moveDiscardPileIntoToDrawPile(bc.rng);
                for (int pos = 0; pos < deckSize; ++pos) {
                    const auto c = bc.cards.popFromDrawPile(bc.rng);
                    reshuffleTally.record(pos, c.uniqueId);
                    bc.cards.moveToDiscardPile(c);
                }

                // scenarios C/D: known top of 1 or 2 cards (Headbutt-style) + shuffle-in.
                // Wound draw position must be uniform over [markerCount? no: 1, pileSize-1] —
                // exactly the legacy distribution (it can land between known cards but never
                // above the top one).
                for (int markerCount = 1; markerCount <= 2; ++markerCount) {
                    bc.cards.moveDiscardPileIntoToDrawPile(bc.rng);
                    std::int16_t topUid = -1;
                    for (int m = 0; m < markerCount; ++m) {
                        CardInstance marker(CardId::ANGER);
                        topUid = static_cast<std::int16_t>(deckSize + m);
                        marker.uniqueId = topUid;
                        bc.cards.moveToDrawPileTop(marker);
                    }
                    CardInstance wound(CardId::WOUND);
                    wound.uniqueId = static_cast<std::int16_t>(deckSize + 2);
                    bc.cards.shuffleIntoDrawPile(bc.rng, wound);
                    const int pileN = bc.cards.drawPile.size();
                    for (int pos = 0; pos < pileN; ++pos) {
                        const auto c = bc.cards.popFromDrawPile(bc.rng);
                        if (pos == 0 && c.uniqueId != topUid) {
                            headbuttExact = false;  // known top must pop first, deterministically
                        }
                        if (c.uniqueId == wound.uniqueId) {
                            woundTallies[markerCount - 1].record(pos, 0);
                            if (pos == 0) {
                                woundNeverFirst = false;  // legacy gaps exclude the very top
                            }
                        } else if (c.uniqueId < deckSize) {
                            bc.cards.moveToDiscardPile(c);  // markers/wound stay out of later rounds
                        }
                    }
                }

                // scenario F: shuffle-in with no prior order knowledge. Legacy never inserts at
                // the very top, so the wound is never the next draw; its position must be
                // uniform over [1, deck].
                {
                    bc.cards.moveDiscardPileIntoToDrawPile(bc.rng);
                    CardInstance wound(CardId::WOUND);
                    wound.uniqueId = static_cast<std::int16_t>(deckSize + 2);
                    bc.cards.shuffleIntoDrawPile(bc.rng, wound);
                    const int pileN = bc.cards.drawPile.size();
                    for (int pos = 0; pos < pileN; ++pos) {
                        const auto c = bc.cards.popFromDrawPile(bc.rng);
                        if (c.uniqueId == wound.uniqueId) {
                            bareTally.record(pos, 0);
                            if (pos == 0) {
                                woundNeverFirst = false;
                            }
                        } else if (c.uniqueId < deckSize) {
                            bc.cards.moveToDiscardPile(c);
                        }
                    }
                }

                // scenario E: known bottom (Forethought) + shuffle-in. The bottom marker is
                // drawn dead last, except when the shuffled-in wound lands below it (legacy
                // gap 0, prob 1/N) — then the wound is last and the marker second-to-last.
                {
                    bc.cards.moveDiscardPileIntoToDrawPile(bc.rng);
                    CardInstance marker(CardId::ANGER);
                    marker.uniqueId = static_cast<std::int16_t>(deckSize);
                    bc.cards.moveToDrawPileBottom(marker);
                    CardInstance wound(CardId::WOUND);
                    wound.uniqueId = static_cast<std::int16_t>(deckSize + 2);
                    bc.cards.shuffleIntoDrawPile(bc.rng, wound);
                    const int pileN = bc.cards.drawPile.size();
                    int markerPos = -1, woundPos = -1;
                    for (int pos = 0; pos < pileN; ++pos) {
                        const auto c = bc.cards.popFromDrawPile(bc.rng);
                        if (c.uniqueId == marker.uniqueId) markerPos = pos;
                        if (c.uniqueId == wound.uniqueId) woundPos = pos;
                        if (c.uniqueId < deckSize) {
                            bc.cards.moveToDiscardPile(c);
                        }
                    }
                    if (woundPos == pileN - 1) {
                        ++bottomWoundBelow;
                        if (markerPos != pileN - 2) bottomExact = false;
                    } else if (markerPos != pileN - 1) {
                        bottomExact = false;
                    }
                }
            }

            // evaluate: positions [innateCount, deckSize) uniform over normals (positions
            // [0, innateCount) are covered by the innatesFirst invariant)
            double maxChi2 = 0;
            const int df = static_cast<int>(normalUids.size()) - 1;
            for (int pos = innateCount; pos < deckSize; ++pos) {
                maxChi2 = std::max(maxChi2, posChi2(initTally.counts[pos], normalUids, trials));
            }
            double maxChi2Reshuffle = 0;
            std::vector<int> allUids(deckSize);
            for (int i = 0; i < deckSize; ++i) allUids[i] = i;
            for (int pos = 0; pos < deckSize; ++pos) {
                maxChi2Reshuffle = std::max(maxChi2Reshuffle,
                                            posChi2(reshuffleTally.counts[pos], allUids, trials));
            }

            // wound position must be uniform over [1, pileN-1] (legacy-exact), pileN = deck +
            // markers + wound
            double woundChi2[2];
            int woundDf[2];
            for (int m = 0; m < 2; ++m) {
                const int pileN = deckSize + (m + 1) + 1;
                const double expect = static_cast<double>(trials) / (pileN - 1);
                double chi2 = 0;
                for (int pos = 1; pos < pileN; ++pos) {
                    int obs = 0;
                    if (pos < static_cast<int>(woundTallies[m].counts.size())
                        && !woundTallies[m].counts[pos].empty()) {
                        obs = woundTallies[m].counts[pos][0];
                    }
                    chi2 += (obs - expect) * (obs - expect) / expect;
                }
                woundChi2[m] = chi2;
                woundDf[m] = pileN - 2;
            }

            const bool initOk = df < 1 || chi2Ok(maxChi2, df);
            const bool reshufOk = chi2Ok(maxChi2Reshuffle, deckSize - 1);
            const bool woundOk = chi2Ok(woundChi2[0], woundDf[0]) && chi2Ok(woundChi2[1], woundDf[1]);
            // scenario F: wound uniform over [1, deck] (pile = deck + wound; promoted top first)
            double bareChi2 = 0;
            {
                const double expect = static_cast<double>(trials) / deckSize;
                for (int pos = 1; pos <= deckSize; ++pos) {
                    int obs = 0;
                    if (pos < static_cast<int>(bareTally.counts.size()) && !bareTally.counts[pos].empty()) {
                        obs = bareTally.counts[pos][0];
                    }
                    bareChi2 += (obs - expect) * (obs - expect) / expect;
                }
            }
            const bool bareOk = chi2Ok(bareChi2, deckSize - 1);
            // wound-below-bottom = legacy gap 0 of the deck+1 pre-insert gaps: 5-sigma binomial
            const double pBelow = 1.0 / (deckSize + 1);
            const double belowSig = std::sqrt(trials * pBelow * (1 - pBelow));
            const bool bottomFreqOk = std::abs(bottomWoundBelow - trials * pBelow) < 5 * belowSig + 1;
            const bool ok = initOk && reshufOk && woundOk && bareOk && headbuttExact && innatesFirst
                    && woundNeverFirst && bottomExact && bottomFreqOk;
            if (!ok) ++failures;

            std::cout << "seed " << seed
                      << " deck=" << deckSize << " innate=" << innateCount
                      << " | initMaxChi2=" << maxChi2 << " (df " << df << (initOk ? " OK" : " FAIL") << ")"
                      << " reshufMaxChi2=" << maxChi2Reshuffle << " (df " << deckSize - 1 << (reshufOk ? " OK" : " FAIL") << ")"
                      << " woundChi2={" << woundChi2[0] << "," << woundChi2[1] << "}" << (woundOk ? " OK" : " FAIL")
                      << " bareChi2=" << bareChi2 << (bareOk ? " OK" : " FAIL")
                      << " innatesFirst=" << (innatesFirst ? "OK" : "FAIL")
                      << " headbuttTop=" << (headbuttExact ? "OK" : "FAIL")
                      << " woundNeverFirst=" << (woundNeverFirst ? "OK" : "FAIL")
                      << " bottomLast=" << (bottomExact ? "OK" : "FAIL")
                      << " woundBelowBottom=" << bottomWoundBelow << "/" << trials
                      << (bottomFreqOk ? " OK" : " FAIL")
                      << std::endl;
        }
        std::cout << (failures == 0 ? "ALL OK" : "FAILURES: " + std::to_string(failures)) << std::endl;
    }

}

namespace intentdist {

    // Exactness check for Runic Dome's deferred move rolls. For each monster whose roll reads
    // volatile state: defer a roll at state S1 (intentsHidden), mutate exactly that state, then
    // materialize with the rng reseeded to a known stream. The result must match an immediate
    // roll at S1 consuming the same stream, draw for draw (move, full history, miscInfo, and
    // number of rng draws). "power" counts how often an immediate roll at the mutated state
    // differs -- evidence the mutation matters and the test would catch a live (wrong) read.

    struct CaseResult { int mismatches = 0; int power = 0; };

    template <typename SetupF, typename MutateF>
    CaseResult runCase(std::uint64_t seed, MonsterEncounter enc, MonsterId monsterId,
                       SetupF setup, MutateF mutate, int trials, int pendingCount = 1) {
        GameContext gc(CharacterClass::IRONCLAD, seed, 0);
        BattleContext base;
        base.init(gc, enc);
        int mi = -1;
        for (int i = 0; i < base.monsters.monsterCount; ++i) {
            if (base.monsters.arr[i].id == monsterId) { mi = i; break; }
        }
        if (mi < 0) {
            std::cerr << "verify_intent: monster not found in encounter" << std::endl;
            std::exit(1);
        }
        setup(base, base.monsters.arr[mi]);

        CaseResult r;
        for (int t = 0; t < trials; ++t) {
            const Random stream(seed * 1000003ULL + t);

            BattleContext a = base;                    // immediate roll(s) at S1
            a.intentsHidden = false;
            a.rng = stream;
            for (int k = 0; k < pendingCount; ++k) {
                a.monsters.arr[mi].rollMove(a);
            }

            BattleContext b = base;                    // defer at S1, mutate, materialize
            b.intentsHidden = true;
            for (int k = 0; k < pendingCount; ++k) {
                b.monsters.arr[mi].rollMove(b);        // consumes no rng
            }
            mutate(b);
            b.rng = stream;
            b.monsters.arr[mi].materializePendingMove(b);

            BattleContext c = base;                    // immediate roll(s) at the mutated state
            c.intentsHidden = false;
            mutate(c);
            c.rng = stream;
            for (int k = 0; k < pendingCount; ++k) {
                c.monsters.arr[mi].rollMove(c);
            }

            const auto &ma = a.monsters.arr[mi];
            const auto &mb = b.monsters.arr[mi];
            if (ma.moveHistory[0] != mb.moveHistory[0] || ma.moveHistory[1] != mb.moveHistory[1]
                || ma.miscInfo != mb.miscInfo || a.rng.counter != b.rng.counter) {
                ++r.mismatches;
            }
            if (c.monsters.arr[mi].moveHistory[0] != ma.moveHistory[0]) {
                ++r.power;
            }
        }
        return r;
    }

    // Forced-override exactness (cancelPendingMove): vanilla evaluates the roll R and then the
    // override shifts it into moveHistory[1]; the deferred path discards R. Equivalence claim:
    // the next roll after the override is distributed identically (its slot-1 reads are masked
    // by the override move in slot 0), so we compare that roll draw-for-draw. "power" counts
    // trials where the two paths' moveHistory[1] actually differ going into the next roll --
    // i.e. an unmasked slot-1 read or roll-time miscInfo write would have been caught.
    CaseResult runOverrideCase(std::uint64_t seed, MonsterEncounter enc, MonsterId monsterId,
                               MMID overrideMove, int trials) {
        GameContext gc(CharacterClass::IRONCLAD, seed, 0);
        BattleContext base;
        base.init(gc, enc);
        int mi = -1;
        for (int i = 0; i < base.monsters.monsterCount; ++i) {
            if (base.monsters.arr[i].id == monsterId) { mi = i; break; }
        }
        if (mi < 0) {
            std::cerr << "verify_intent: monster not found in encounter" << std::endl;
            std::exit(1);
        }

        CaseResult r;
        for (int t = 0; t < trials; ++t) {
            const Random streamA(seed * 7777777ULL + t);
            const Random streamB(seed * 1000003ULL + t);

            BattleContext a = base;                    // vanilla: roll R, override, next roll
            a.intentsHidden = false;
            a.rng = streamA;
            a.monsters.arr[mi].rollMove(a);
            a.monsters.arr[mi].setMove(overrideMove);
            const auto aHist1 = a.monsters.arr[mi].moveHistory[1];  // == R
            a.rng = streamB;
            a.monsters.arr[mi].rollMove(a);

            BattleContext b = base;                    // deferred: defer, cancel at override, defer, materialize
            b.intentsHidden = true;
            b.monsters.arr[mi].rollMove(b);
            b.monsters.arr[mi].cancelPendingMove();
            b.monsters.arr[mi].setMove(overrideMove);
            const bool historiesDiffered = b.monsters.arr[mi].moveHistory[1] != aHist1;
            b.monsters.arr[mi].rollMove(b);
            b.rng = streamB;
            b.monsters.arr[mi].materializePendingMove(b);

            const auto &ma = a.monsters.arr[mi];
            const auto &mb = b.monsters.arr[mi];
            if (ma.moveHistory[0] != mb.moveHistory[0] || ma.miscInfo != mb.miscInfo
                || mb.pendingMoveRolls != 0 || a.rng.counter != b.rng.counter) {
                ++r.mismatches;
            }
            if (historiesDiffered) {
                ++r.power;
            }
        }
        return r;
    }

    void run(std::uint64_t seed, int trials) {
        int failures = 0;
        auto report = [&](const char *name, const CaseResult &r, bool expectPower) {
            const bool ok = r.mismatches == 0 && (!expectPower || r.power > 0);
            if (!ok) ++failures;
            std::cout << name << ": mismatches=" << r.mismatches << "/" << trials
                      << " power=" << r.power << "/" << trials
                      << (ok ? " OK" : " FAIL") << std::endl;
        };

        report("champ hp+turn", runCase(seed, ME::CHAMP, MonsterId::THE_CHAMP,
            [](BattleContext &bc, Monster &m) {
                m.setMove(MMID::THE_CHAMP_DEFENSIVE_STANCE);
                bc.turn = 2;  // (turnNumber+1) % 4 == 0 -> taunt branch live at S1
            },
            [](BattleContext &bc) {
                bc.turn = 3;
                auto &m = bc.monsters.arr[0];
                m.curHp = m.maxHp / 4;  // anger branch if read live
            }, trials), true);

        report("collector turnNumber", runCase(seed, ME::COLLECTOR, MonsterId::THE_COLLECTOR,
            [](BattleContext &bc, Monster &m) {
                m.setMove(MMID::THE_COLLECTOR_FIREBALL);
                bc.turn = 2;  // turnNumber == 3 -> mega debuff at S1
            },
            [](BattleContext &bc) { bc.turn = 5; }, trials), true);

        report("centurion allyAlive", runCase(seed, ME::CENTURION_AND_HEALER, MonsterId::CENTURION,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::CENTURION_SLASH); },
            [](BattleContext &bc) {
                bc.monsters.arr[1].curHp = 0;  // mystic dead if read live
                --bc.monsters.monstersAlive;
            }, trials), true);

        report("mystic knightHp", runCase(seed, ME::CENTURION_AND_HEALER, MonsterId::MYSTIC,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::MYSTIC_BUFF); },
            [](BattleContext &bc) { bc.monsters.arr[0].curHp = 1; }, trials), true);

        report("reptomancer spawnCap", runCase(seed, ME::REPTOMANCER, MonsterId::REPTOMANCER,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::REPTOMANCER_SNAKE_STRIKE); },
            [](BattleContext &bc) { bc.monsters.monstersAlive = 4; }, trials), true);

        report("spireGrowth constricted", runCase(seed, ME::SPIRE_GROWTH, MonsterId::SPIRE_GROWTH,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::SPIRE_GROWTH_QUICK_TACKLE); },
            [](BattleContext &bc) { bc.player.debuff<PS::CONSTRICTED>(10); }, trials), true);

        report("timeEater halfHp", runCase(seed, ME::TIME_EATER, MonsterId::TIME_EATER,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::TIME_EATER_REVERBERATE); },
            [](BattleContext &bc) {
                auto &m = bc.monsters.arr[0];
                m.curHp = m.maxHp / 4;
            }, trials), true);

        report("lagavulin wake", runCase(seed, ME::LAGAVULIN, MonsterId::LAGAVULIN,
            [](BattleContext &bc, Monster &m) { (void)bc; (void)m; },
            [](BattleContext &bc) { bc.monsters.arr[0].setHasStatus<MS::ASLEEP>(false); },
            trials), true);

        report("darkling halfDead", runCase(seed, ME::THREE_DARKLINGS, MonsterId::DARKLING,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::DARKLING_NIP); },
            [](BattleContext &bc) { bc.monsters.arr[0].halfDead = true; }, trials), true);

        // Chained rerolls (Writhing Mass REACTIVE): three deferred rolls replay through
        // history/miscInfo identically to three immediate ones. Its roll reads no volatile
        // state, so the (aggressive) mutation must have no effect: power is expected 0.
        report("writhingMass chain", runCase(seed, ME::WRITHING_MASS, MonsterId::WRITHING_MASS,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::WRITHING_MASS_FLAIL); },
            [](BattleContext &bc) {
                auto &m = bc.monsters.arr[0];
                m.curHp = m.maxHp / 4;
                bc.turn += 3;
            }, trials, 3), false);

        // Non-volatile control: Jaw Worm reads only history/ascension; mutation must not
        // matter for either path.
        report("jawWorm control", runCase(seed, ME::JAW_WORM, MonsterId::JAW_WORM,
            [](BattleContext &bc, Monster &m) { m.setMove(MMID::JAW_WORM_CHOMP); },
            [](BattleContext &bc) {
                auto &m = bc.monsters.arr[0];
                m.curHp = m.maxHp / 4;
                bc.turn += 3;
            }, trials), false);

        // Forced overrides: dropping the deferred roll must leave the post-override roll
        // distributed exactly as vanilla (which evaluated and then shadowed the roll).
        report("override shelledParasite stun", runOverrideCase(seed, ME::SHELL_PARASITE,
            MonsterId::SHELLED_PARASITE, MMID::SHELLED_PARASITE_STUNNED, trials), true);
        report("override byrd stun", runOverrideCase(seed, ME::THREE_BYRDS,
            MonsterId::BYRD, MMID::BYRD_STUNNED, trials), true);
        report("override awakened rebirth", runOverrideCase(seed, ME::AWAKENED_ONE,
            MonsterId::AWAKENED_ONE, MMID::AWAKENED_ONE_REBIRTH, trials), true);
        report("override darkling regrow", runOverrideCase(seed, ME::THREE_DARKLINGS,
            MonsterId::DARKLING, MMID::DARKLING_REGROW, trials), true);

        std::cout << (failures == 0 ? "ALL OK" : "FAILURES: " + std::to_string(failures)) << std::endl;
    }

}

int mcts(int argc, const char *argv[]) {
    const auto saveFilePath = argv[2];
    const auto simulationCount = std::stoll(argv[3]);

    SaveFile saveFile = SaveFile::loadFromPath(saveFilePath, sts::CharacterClass::IRONCLAD);
    GameContext gc;
    gc.initFromSave(saveFile);

    std::cout << SeedHelper::getString(gc.seed) << std::endl;

    BattleContext bc = BattleContext();
    bc.init(gc);

    search::BattleSearcher searcher(bc);

    auto startTime = std::chrono::high_resolution_clock::now();
    searcher.search(simulationCount);
    auto endTime = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration<double>(endTime-startTime).count();

    std::cout << "steps: " << simulationCount << " search time: " << duration << "s\n";

    try {
        auto bestAction = searcher.getBestAction();
        std::cout << "best action: ";
        bestAction.printDesc(std::cout, bc) << '\n';
        bestAction.execute(bc);
    } catch (const std::runtime_error& e) {
        std::cout << "No actions available: " << e.what() << std::endl;
        return 0;
    }

    std::cout << "player hp after action: " << bc.player.curHp << '\n';

    searcher.printSearchTree(std::cout, 3);

    std::cout.flush();
    return 0;
}

// ---- Pre-battle state collection + hyperparameter evaluation ----

struct GameStateRecord {
    int charInt;
    std::uint64_t seed;
    int ascension;
    std::vector<std::uint32_t> actions;
};

// Reconstruct the GameContext sitting right at the start of the target battle by
// replaying a recorded mixed GameAction/search::Action stream (no search). Mirrors
// replayActionFile, but the prefix ends exactly when the battle screen is reached.
static GameContext loadPreBattleState(const GameStateRecord &rec) {
    GameContext gc(static_cast<CharacterClass>(rec.charInt), rec.seed, rec.ascension);
    BattleContext bc;
    bool inBattle = false;
    std::size_t idx = 0;

    while (idx < rec.actions.size()) {
        if (inBattle) {
            if (bc.outcome != sts::Outcome::UNDECIDED) {
                bc.exitBattle(gc);
                inBattle = false;
            } else {
                // Engine changes can make a recorded run play out differently (e.g. Runic Dome
                // battles draw differently since deferred rolls); validate so divergence throws
                // instead of executing a stale action on a mismatched state.
                const search::Action a(rec.actions[idx++]);
                if (!a.isValidAction(bc)) {
                    throw std::runtime_error("loadPreBattleState: battle action diverged from prefix");
                }
                a.execute(bc);
            }
        } else {
            if (gc.outcome != GameOutcome::UNDECIDED) {
                throw std::runtime_error("loadPreBattleState: game ended before consuming prefix");
            }
            if (gc.screenState == ScreenState::BATTLE) {
                bc = {};
                bc.init(gc);
                inBattle = true;
            } else {
                const GameAction a(rec.actions[idx++]);
                if (!a.isValidAction(gc)) {
                    throw std::runtime_error("loadPreBattleState: game action diverged from prefix");
                }
                a.execute(gc);
            }
        }
    }

    if (inBattle) {
        throw std::runtime_error("loadPreBattleState: prefix ended mid-battle");
    }
    if (gc.screenState != ScreenState::BATTLE) {
        throw std::runtime_error("loadPreBattleState: prefix did not end at a battle");
    }
    return gc;
}

struct GenStatesInfo {
    std::mutex m;
    std::uint64_t curSeed = 0;
    std::uint64_t seedEnd = 0;
    int simBudget = 0;
    int ascension = 0;
    std::ofstream *out = nullptr;
    int recordsWritten = 0;
};

static void genStatesRunner(GenStatesInfo *info) {
    while (true) {
        std::uint64_t seed;
        {
            std::scoped_lock lock(info->m);
            if (info->curSeed >= info->seedEnd) {
                break;
            }
            seed = info->curSeed++;
        }

        GameContext gc(CharacterClass::IRONCLAD, seed, info->ascension);
        search::SearchAgent agent;
        agent.simulationCountBase = info->simBudget;
        agent.recordActions = true;
        agent.verbosityLevel = 0;
        agent.rng = std::default_random_engine(gc.seed);

        agent.playout(gc);

        if (agent.battleStartIndices.empty()) {
            continue;
        }

        std::mt19937_64 pickRng(gc.seed);
        std::uniform_int_distribution<std::size_t> dist(0, agent.battleStartIndices.size() - 1);
        const int prefixLen = agent.battleStartIndices[dist(pickRng)];

        std::ostringstream line;
        line << static_cast<int>(CharacterClass::IRONCLAD) << ' '
             << std::hex << seed << std::dec << ' '
             << info->ascension << ' '
             << prefixLen;
        for (int i = 0; i < prefixLen; ++i) {
            line << ' ' << std::hex << static_cast<std::uint32_t>(agent.gameActionHistory[i]) << std::dec;
        }
        line << '\n';

        {
            std::scoped_lock lock(info->m);
            (*info->out) << line.str();
            ++info->recordsWritten;
            std::cout << "\rrecords: " << info->recordsWritten << std::flush;
        }
    }
}

static int genStates(int argc, const char *argv[]) {
    const int threadCount = std::stoi(argv[2]);
    const std::uint64_t startSeed = std::stoull(argv[3]);
    const int gameCount = std::stoi(argv[4]);
    const int simBudget = std::stoi(argv[5]);
    const int ascension = std::stoi(argv[6]);
    const std::string outFile = argv[7];

    std::ofstream out(outFile);
    if (!out) {
        throw std::runtime_error("gen_states: cannot open output file: " + outFile);
    }

    GenStatesInfo info;
    info.curSeed = startSeed;
    info.seedEnd = startSeed + gameCount;
    info.simBudget = simBudget;
    info.ascension = ascension;
    info.out = &out;

    auto startTime = std::chrono::high_resolution_clock::now();
    std::vector<std::unique_ptr<std::thread>> threads;
    if (threadCount == 1) {
        genStatesRunner(&info);
    } else {
        for (int t = 0; t < threadCount; ++t) {
            threads.emplace_back(new std::thread(genStatesRunner, &info));
        }
        for (auto &th : threads) {
            th->join();
        }
    }
    out.flush();

    auto endTime = std::chrono::high_resolution_clock::now();
    const double duration = std::chrono::duration<double>(endTime - startTime).count();
    std::cout << "\ngen_states: wrote " << info.recordsWritten << " records in "
              << duration << "s" << std::endl;
    return 0;
}

static std::vector<GameStateRecord> loadRecords(const std::string &path, int limit) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("cannot open state file: " + path);
    }
    std::vector<GameStateRecord> records;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream iss(line);
        GameStateRecord rec;
        int n = 0;
        iss >> rec.charInt;
        iss >> std::hex >> rec.seed;
        iss >> std::dec >> rec.ascension >> n;
        rec.actions.resize(n);
        iss >> std::hex;
        for (int i = 0; i < n; ++i) {
            iss >> rec.actions[i];
        }
        records.push_back(std::move(rec));
        if (limit > 0 && static_cast<int>(records.size()) >= limit) {
            break;
        }
    }
    return records;
}

struct EvalStatesInfo {
    search::SearchStats stats;
    std::mutex m;
    const std::vector<GameStateRecord> *records = nullptr;
    std::size_t next = 0;

    double explorationParameter = 9.9;   // tuned default
    // NaN sentinel: follows explorationParameter unless explicitly set via explorationChance=.
    double explorationParameterChance = std::numeric_limits<double>::quiet_NaN();
    double chanceWideningC = 4.6;         // tuned default
    double chanceWideningAlpha = 0.37;    // tuned default
    // NaN sentinels: follow the general widening pair unless endTurnWideningC/Alpha= is given.
    double endTurnWideningC = std::numeric_limits<double>::quiet_NaN();
    double endTurnWideningAlpha = std::numeric_limits<double>::quiet_NaN();
    std::int64_t searchTimeMicros = 0;    // >0: search by time budget (us) instead of rollout count
    search::EvalWeights evalWeights;
    int simBudget = 0;
    bool forceIntentsHidden = false;      // hideIntents=1: Runic Dome blindness without the relic

    double scoreSum = 0;
    int winCount = 0;
    double hpSum = 0;
    int n = 0;
    // battle-end detail metrics (victims of the objective's blind spots)
    std::int64_t goldLostSum = 0;   // gold escaped with thieves
    int parasiteCount = 0;          // battles ending with a pending Parasite implant
    std::int64_t maxHpGainSum = 0;  // max HP delta vs battle start
    int skippedRecords = 0;         // prefixes that no longer replay on this engine
};

static void evalStatesRunner(EvalStatesInfo *info) {
    while (true) {
        std::size_t idx;
        {
            std::scoped_lock lock(info->m);
            if (info->next >= info->records->size()) {
                break;
            }
            idx = info->next++;
        }

        GameContext gc;
        try {
            gc = loadPreBattleState((*info->records)[idx]);
        } catch (const std::runtime_error &) {
            // Engine changes can invalidate recorded action prefixes (e.g. runs that picked
            // Runic Dome predate deferred rolls). Deterministic per record, so paired arms
            // skip identical subsets.
            std::scoped_lock lock(info->m);
            ++info->skippedRecords;
            continue;
        }
        BattleContext bc;
        bc.init(gc);
        if (info->forceIntentsHidden) {
            // Set after init: first-turn moves were already rolled (visible), matching a battle
            // where intents become hidden from the first decision onward is approximated by
            // hiding all subsequent rolls. Measures pure blindness; energy is unchanged.
            bc.intentsHidden = true;
        }
        const int startMaxHp = bc.player.maxHp;

        search::SearchAgent agent;
        agent.simulationCountBase = info->simBudget;
        agent.explorationParameter = info->explorationParameter;
        agent.explorationParameterChance = std::isnan(info->explorationParameterChance)
                ? info->explorationParameter : info->explorationParameterChance;
        agent.chanceWideningC = info->chanceWideningC;
        agent.chanceWideningAlpha = info->chanceWideningAlpha;
        // eval_states applies its widening args uniformly (incl. boss fights) so tuning on a
        // boss-only set controls boss-state behavior; overrides SearchAgent's baked-in boss default.
        agent.bossChanceWideningC = info->chanceWideningC;
        agent.bossChanceWideningAlpha = info->chanceWideningAlpha;
        agent.endTurnWideningC = std::isnan(info->endTurnWideningC)
                ? info->chanceWideningC : info->endTurnWideningC;
        agent.endTurnWideningAlpha = std::isnan(info->endTurnWideningAlpha)
                ? info->chanceWideningAlpha : info->endTurnWideningAlpha;
        agent.searchTimeMicros = info->searchTimeMicros;
        agent.evalWeights = info->evalWeights;
        agent.verbosityLevel = 0;
        agent.rng = std::default_random_engine(gc.seed);

        agent.playoutBattle(bc);

        const bool dead = (bc.outcome == sts::Outcome::PLAYER_LOSS);
        // postBattleHealedHp: boss victories are scored on post-act-transition-heal HP, matching
        // what the player actually carries forward.
        const double score = dead ? -200.0 : (bc.postBattleHealedHp() + 10.0 * bc.potionCount);

        std::int64_t goldLost = 0;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            const bool thief = m.id == MonsterId::LOOTER || m.id == MonsterId::MUGGER;
            const bool escaped = m.curHp > 0 && (m.moveHistory[0] == MonsterMoveId::LOOTER_ESCAPE ||
                                                 m.moveHistory[0] == MonsterMoveId::MUGGER_ESCAPE);
            if (thief && escaped) goldLost += m.miscInfo;
        }
        const bool pendingParasite = bc.monsters.arr[0].id == MonsterId::WRITHING_MASS
                && bc.monsters.arr[0].miscInfo
                && (!bc.player.hasRelic<RelicId::OMAMORI>()
                    || gc.relics.getRelicValue(RelicId::OMAMORI) == 0);

        {
            std::scoped_lock lock(info->m);
            info->stats.add(agent.searchStats);
            info->goldLostSum += goldLost;
            info->parasiteCount += pendingParasite ? 1 : 0;
            info->maxHpGainSum += bc.player.maxHp - startMaxHp;
            info->scoreSum += score;
            if (!dead) {
                ++info->winCount;
                info->hpSum += bc.player.curHp;
            }
            ++info->n;
        }
    }
}

// eval_states <threadCount> <stateFile> <simBudget> <stateLimit> [param=value ...]
// params: exploration, wideningC, wideningAlpha, time, winBonus, potionWeight, victoryTurnPenalty,
//         monsterDamage, aliveWeight, energyWaste, drawWeight, turnSurvival (unset -> default).
//   time=<us>: search by a per-decision wall-clock budget (microseconds) instead of <simBudget> rollouts.
static int evalStates(int argc, const char *argv[]) {
    const int threadCount = std::stoi(argv[2]);
    const std::string stateFile = argv[3];
    const int simBudget = std::stoi(argv[4]);
    const int stateLimit = std::stoi(argv[5]);

    EvalStatesInfo info;
    info.simBudget = simBudget;
    for (int i = 6; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("eval_states: expected key=value, got: " + arg);
        }
        const std::string key = arg.substr(0, eq);
        const double val = std::stod(arg.substr(eq + 1));
        if (key == "exploration") info.explorationParameter = val;
        else if (key == "explorationChance") info.explorationParameterChance = val;
        else if (key == "wideningC") info.chanceWideningC = val;
        else if (key == "wideningAlpha") info.chanceWideningAlpha = val;
        else if (key == "endTurnWideningC") info.endTurnWideningC = val;
        else if (key == "endTurnWideningAlpha") info.endTurnWideningAlpha = val;
        else if (key == "time") info.searchTimeMicros = static_cast<std::int64_t>(val);
        else if (key == "winBonus") info.evalWeights.winBonus = val;
        else if (key == "potionWeight") info.evalWeights.potionWeight = val;
        else if (key == "victoryTurnPenalty") info.evalWeights.victoryTurnPenalty = val;
        else if (key == "monsterDamage") info.evalWeights.monsterDamageWeight = val;
        else if (key == "aliveWeight") info.evalWeights.aliveWeight = val;
        else if (key == "energyWaste") info.evalWeights.energyWasteWeight = val;
        else if (key == "drawWeight") info.evalWeights.drawWeight = val;
        else if (key == "turnSurvival") info.evalWeights.turnSurvivalWeight = val;
        else if (key == "gold") info.evalWeights.goldWeight = val;
        else if (key == "maxHpWeight") info.evalWeights.maxHpWeight = val;
        else if (key == "parasitePenalty") info.evalWeights.parasitePenalty = val;
        else if (key == "hideIntents") info.forceIntentsHidden = val != 0;
        else throw std::runtime_error("eval_states: unknown param: " + key);
    }

    const std::vector<GameStateRecord> records = loadRecords(stateFile, stateLimit);
    info.records = &records;

    std::vector<std::unique_ptr<std::thread>> threads;
    if (threadCount == 1) {
        evalStatesRunner(&info);
    } else {
        for (int t = 0; t < threadCount; ++t) {
            threads.emplace_back(new std::thread(evalStatesRunner, &info));
        }
        for (auto &th : threads) {
            th->join();
        }
    }

    const double meanScore = info.n > 0 ? info.scoreSum / info.n : 0.0;
    const double winRate = info.n > 0 ? static_cast<double>(info.winCount) / info.n : 0.0;
    const double avgHp = info.winCount > 0 ? info.hpSum / info.winCount : 0.0;
    std::cout << "SCORE " << meanScore << ' ' << winRate << ' ' << avgHp << ' ' << info.n << std::endl;
    if (info.skippedRecords > 0) {
        std::cout << "SKIPPED " << info.skippedRecords << " unreplayable records" << std::endl;
    }
    std::cout << "DETAIL goldLost=" << (info.n ? (double)info.goldLostSum / info.n : 0)
              << " parasiteRate=" << (info.n ? (double)info.parasiteCount / info.n : 0)
              << " maxHpGain=" << (info.n ? (double)info.maxHpGainSum / info.n : 0) << '\n';
    const auto &st = info.stats;
    std::cout << "STATS steps=" << st.steps
              << " nodesCreated=" << st.nodesCreated
              << " detTrans=" << st.detTranspositions
              << " chanceSampled=" << st.chanceOutcomesSampled
              << " sibReuse=" << st.chanceSiblingReuse
              << " chanceTrans=" << st.chanceTranspositions
              << " avgDepth=" << (st.steps ? (double)st.depthSum/st.steps : 0)
              << " avgChanceDepth=" << (st.steps ? (double)st.chanceDepthSum/st.steps : 0) << '\n';
    {
        static const char* wcats[3] = {"endTurn", "card", "other"};
        std::cout << "WIDEN";
        for (int i = 0; i < 3; ++i) {
            std::cout << ' ' << wcats[i] << "=" << st.wSampled[i]
                      << "/sib" << st.wSibReuse[i] << "/cap" << st.wCapped[i];
        }
        std::cout << '\n';
    }
    return 0;
}

static int showStates(int argc, const char *argv[]) {
    const std::string stateFile = argv[2];
    const int count = std::stoi(argv[3]);
    const std::vector<GameStateRecord> records = loadRecords(stateFile, count);
    for (std::size_t i = 0; i < records.size(); ++i) {
        const GameContext gc = loadPreBattleState(records[i]);
        std::cout << "===== state " << i << "  seed=" << records[i].seed
                  << "  (prefix " << records[i].actions.size() << " actions) =====\n";
        std::cout << "  floor " << gc.floorNum << "  act " << gc.act
                  << "  asc " << gc.ascension
                  << "  | upcoming: " << monsterEncounterStrings[static_cast<int>(gc.info.encounter)] << "\n";
        std::cout << "  hp " << gc.curHp << "/" << gc.maxHp
                  << "  | gold " << gc.gold
                  << "  | potions " << gc.potionCount << "/" << gc.potionCapacity << "\n";
        std::cout << "  relics " << gc.relics << "\n";
        std::cout << "  deck " << gc.deck << "\n";
    }
    return 0;
}

// Parse one "key=value" arg into the global search-knob / eval-weight config.
static void applyGlobalParam(const std::string &arg) {
    const auto eq = arg.find('=');
    if (eq == std::string::npos) throw std::runtime_error("expected key=value, got: " + arg);
    const std::string key = arg.substr(0, eq);
    const double val = std::stod(arg.substr(eq + 1));
    if (key == "exploration") g_explorationParameter = val;
    else if (key == "explorationChance") g_explorationParameterChance = val;
    else if (key == "wideningC") g_chanceWideningC = val;
    else if (key == "wideningAlpha") g_chanceWideningAlpha = val;
    else if (key == "endTurnWideningC") g_endTurnWideningC = val;
    else if (key == "endTurnWideningAlpha") g_endTurnWideningAlpha = val;
    else if (key == "bossWideningC") g_bossChanceWideningC = val;
    else if (key == "bossWideningAlpha") g_bossChanceWideningAlpha = val;
    else if (key == "time") g_searchTimeMicros = static_cast<std::int64_t>(val);
    else if (key == "winBonus") g_evalWeights.winBonus = val;
    else if (key == "potionWeight") g_evalWeights.potionWeight = val;
    else if (key == "victoryTurnPenalty") g_evalWeights.victoryTurnPenalty = val;
    else if (key == "monsterDamage") g_evalWeights.monsterDamageWeight = val;
    else if (key == "aliveWeight") g_evalWeights.aliveWeight = val;
    else if (key == "energyWaste") g_evalWeights.energyWasteWeight = val;
    else if (key == "drawWeight") g_evalWeights.drawWeight = val;
    else if (key == "turnSurvival") g_evalWeights.turnSurvivalWeight = val;
    else if (key == "gold") g_evalWeights.goldWeight = val;
    else if (key == "maxHpWeight") g_evalWeights.maxHpWeight = val;
    else if (key == "parasitePenalty") g_evalWeights.parasitePenalty = val;
    else throw std::runtime_error("unknown param: " + key);
}

struct DumpInfo {
    std::mutex m;
    std::uint64_t curSeed = 0, seedEnd = 0;
    int simBudget = 0, ascension = 0;
    std::ofstream *out = nullptr;
    int gamesDone = 0;
};

static void dumpBattleOutcomesRunner(DumpInfo *info) {
    while (true) {
        std::uint64_t seed;
        {
            std::scoped_lock lock(info->m);
            if (info->curSeed >= info->seedEnd) break;
            seed = info->curSeed++;
        }
        GameContext gc(CharacterClass::IRONCLAD, seed, info->ascension);
        search::SearchAgent agent;
        agent.simulationCountBase = info->simBudget;
        agent.explorationParameter = g_explorationParameter;
        agent.explorationParameterChance = std::isnan(g_explorationParameterChance)
                ? g_explorationParameter : g_explorationParameterChance;
        agent.chanceWideningC = g_chanceWideningC;
        agent.chanceWideningAlpha = g_chanceWideningAlpha;
        agent.endTurnWideningC = std::isnan(g_endTurnWideningC) ? g_chanceWideningC : g_endTurnWideningC;
        agent.endTurnWideningAlpha = std::isnan(g_endTurnWideningAlpha) ? g_chanceWideningAlpha : g_endTurnWideningAlpha;
        agent.bossChanceWideningC = g_bossChanceWideningC;
        agent.bossChanceWideningAlpha = g_bossChanceWideningAlpha;
        agent.searchTimeMicros = g_searchTimeMicros;
        agent.evalWeights = g_evalWeights;
        agent.logBattleOutcomes = true;
        agent.verbosityLevel = 0;
        agent.rng = std::default_random_engine(gc.seed);

        agent.playout(gc);

        const int won = (gc.outcome == sts::GameOutcome::PLAYER_VICTORY) ? 1 : 0;
        const int finalFloor = gc.floorNum;
        std::ostringstream line;
        for (std::size_t b = 0; b < agent.battleLog.size(); ++b) {
            const auto &s = agent.battleLog[b];
            line << seed << ',' << b << ',' << s.floor << ',' << s.act << ',' << s.curHp << ','
                 << s.maxHp << ',' << s.potionCount << ',' << s.deckSize << ',' << s.encounter << ','
                 << won << ',' << finalFloor << '\n';
        }
        {
            std::scoped_lock lock(info->m);
            (*info->out) << line.str();
            ++info->gamesDone;
        }
    }
}

// dump_battle_outcomes <threads> <startSeed> <ngames> <simBudget> <ascension> <outFile> [param=value ...]
// Per battle in each full game: post-battle features + whether the game was eventually won.
static int dumpBattleOutcomes(int argc, const char *argv[]) {
    const int threadCount = std::stoi(argv[2]);
    const std::uint64_t startSeed = std::stoull(argv[3]);
    const int gameCount = std::stoi(argv[4]);
    const int simBudget = std::stoi(argv[5]);
    const int ascension = std::stoi(argv[6]);
    const std::string outFile = argv[7];
    for (int i = 8; i < argc; ++i) {
        applyGlobalParam(argv[i]);
    }

    std::ofstream out(outFile);
    if (!out) throw std::runtime_error("dump_battle_outcomes: cannot open " + outFile);
    out << "seed,battle_idx,floor,act,curHp,maxHp,potions,deckSize,encounter,game_won,final_floor\n";

    DumpInfo info;
    info.curSeed = startSeed;
    info.seedEnd = startSeed + gameCount;
    info.simBudget = simBudget;
    info.ascension = ascension;
    info.out = &out;

    std::vector<std::unique_ptr<std::thread>> threads;
    if (threadCount == 1) {
        dumpBattleOutcomesRunner(&info);
    } else {
        for (int t = 0; t < threadCount; ++t) threads.emplace_back(new std::thread(dumpBattleOutcomesRunner, &info));
        for (auto &th : threads) th->join();
    }
    out.flush();
    std::cout << "dump_battle_outcomes: " << info.gamesDone << " games written to " << outFile << std::endl;
    return 0;
}

// Filter pre-battle states to those that can trigger an in-combat multi-select (for the
// multi-select A/B): Gambling Chip / Gambler's Brew drive GAMBLE; Purity-in-deck / Elixir drive
// EXHAUST_MANY. Re-emits each matching record's line to stdout (genStates format) so the existing
// eval_states command can score the filtered subset under old vs new builds. Counts go to stderr.
static int filterTriggerStates(int argc, const char *argv[]) {
    const std::string stateFile = argv[2];
    const int limit = argc > 3 ? std::stoi(argv[3]) : 0;
    const auto records = loadRecords(stateFile, limit);

    int nGamble = 0, nExhaust = 0, nSkipped = 0, nKept = 0;
    for (const auto &rec : records) {
        GameContext gc;
        try {
            gc = loadPreBattleState(rec);
        } catch (const std::runtime_error &) {
            ++nSkipped;  // stale prefix that no longer replays on this engine
            continue;
        }
        bool gamble = gc.relics.has(RelicId::GAMBLING_CHIP);
        bool exhaustMany = false;
        for (const auto &p : gc.potions) {
            gamble |= (p == Potion::GAMBLERS_BREW);
            exhaustMany |= (p == Potion::ELIXIR_POTION);
        }
        for (const auto &c : gc.deck.cards) {
            if (c.getId() == CardId::PURITY) { exhaustMany = true; break; }
        }
        if (!gamble && !exhaustMany) {
            continue;
        }
        nGamble += gamble;
        nExhaust += exhaustMany;
        ++nKept;
        std::ostringstream line;
        line << rec.charInt << ' ' << std::hex << rec.seed << std::dec << ' '
             << rec.ascension << ' ' << rec.actions.size();
        for (auto a : rec.actions) {
            line << ' ' << std::hex << a << std::dec;
        }
        std::cout << line.str() << '\n';
    }
    std::cerr << "filter_trigger_states: kept " << nKept << "/" << records.size()
              << " (gamble=" << nGamble << " exhaustMany=" << nExhaust
              << " skipped=" << nSkipped << ")\n";
    return 0;
}

// A policy fork can copy a full ring. Both kinds of copy must still accept a push after a pop.
static bool verifyCardQueueCopy() {
    sts::CardQueue ring;
    ring.pushBack({});
    ring.popFront();  // the live entries will wrap around the end of the array
    for (int i = 0; i < ring.capacity; ++i) {
        sts::CardQueueItem item;
        item.card.setUniqueId(i);
        ring.pushBack(item);
    }
    sts::CardQueue constructed(ring), assigned;
    assigned = ring;
    for (auto *copy : {&ring, &constructed, &assigned}) {
        for (int i = 0; i < ring.capacity; ++i) {
            auto item = copy->popFront();
            if (item.card.getUniqueId() != i) return false;
            item.card.setUniqueId(i + ring.capacity);
            copy->pushBack(item);
        }
        for (int i = 0; i < ring.capacity; ++i) {
            if (copy->popFront().card.getUniqueId() != i + ring.capacity) return false;
        }
    }
    return true;
}

int main(int argc, const char* argv[]) {

    if (argc < 2) {
        std::cout << "incorrect arguments" << std::endl;
        return 0;
    }

    const std::string command(argv[1]);
    if (command == "verify_card_queue_copy") return verifyCardQueueCopy() ? 0 : 1;

    if (command == "replay") {
        const std::uint64_t seed = std::stoull(argv[2]);
        const int ascension = std::stoi(argv[3]);
        const std::string actionFile(argv[4]);
        replayActionFile(GameContext(sts::CharacterClass::IRONCLAD, seed, ascension), actionFile);

    } else if (command == "save") {
        playFromSaveFile(argv[2], argv[3]);

    } if (command == "agent_mt") { // actually doing tree search now
        const int threadCount(std::stoi(argv[2]));
        const int depthArg = std::stoi(argv[3]);
        const int ascensionIn = std::stoi(argv[4]);
        const std::uint64_t startSeedLong(std::stoull(argv[5]));
        const int playoutCount(std::stoi(argv[6]));
        const int printLevel = std::stoi(argv[7]);
        g_print_level = printLevel;
        g_searchAscension = ascensionIn;
        g_simulationCount = depthArg;

        agentMt(threadCount, startSeedLong, playoutCount);

    } if (command == "simple_agent_mt") { // actually doing tree search now
        const int threadCount(std::stoi(argv[2]));
        const std::uint64_t startSeedLong(std::stoull(argv[3]));
        const int playoutCount(std::stoi(argv[4]));

        bool print = false;
        if (argc > 5) {
            print = true;
        }

        search::SimpleAgent::runAgentsMt(threadCount, startSeedLong, playoutCount, print);

    } else if (command == "json") {
        const std::string saveFilePath(argv[2]);
        const std::string jsonOutPath(argv[3]);
        std::ofstream outFileStream(jsonOutPath);
        outFileStream << SaveFile::getJsonFromSaveFile(saveFilePath);
        outFileStream.close();

    } else if (command == "json_to_save") {
        const std::string jsonInPath(argv[2]);
        const std::string saveFileOutPath(argv[3]);

        std::ifstream jsonIfStream(jsonInPath);
        SaveFile::writeJsonToSaveFile(jsonIfStream, saveFileOutPath);

    }  else if (command == "scum_searcher") {
        const std::uint64_t startSeedLong(std::stoull(argv[2]));
        const int playoutCount(std::stoi(argv[3]));

        for (std::uint64_t seed = startSeedLong; seed < startSeedLong+playoutCount; ++seed) {
//            playRandom4(startSeedLong);
        }

    } else if (command == "mcts_save") {
        return mcts(argc, argv);
    } else if (command == "gen_states") {
        return genStates(argc, argv);
    } else if (command == "eval_states") {
        return evalStates(argc, argv);
    } else if (command == "filter_trigger_states") {
        return filterTriggerStates(argc, argv);
    } else if (command == "show_states") {
        return showStates(argc, argv);
    } else if (command == "dump_battle_outcomes") {
        return dumpBattleOutcomes(argc, argv);
    } else if (command == "winrate_mt") {
        // winrate_mt <threadCount> <startSeed> <playoutCount> <simBudget> <ascension> [param=value ...]
        // params: exploration, wideningC, wideningAlpha, winBonus, potionWeight, victoryTurnPenalty,
        //         monsterDamage, aliveWeight, energyWaste, drawWeight, turnSurvival.
        const int threadCount = std::stoi(argv[2]);
        const std::uint64_t startSeed = std::stoull(argv[3]);
        const int playoutCount = std::stoi(argv[4]);
        g_simulationCount = std::stoi(argv[5]);
        g_searchAscension = std::stoi(argv[6]);
        g_print_level = 0;
        for (int i = 7; i < argc; ++i) {
            applyGlobalParam(argv[i]);
        }
        agentMt(threadCount, startSeed, playoutCount);
    } else if (command == "verify_draw_dist") {
        // verify_draw_dist <startSeed> <numSeeds> <trialsPerSeed>
        drawdist::run(std::stoull(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
    } else if (command == "verify_intent") {
        // verify_intent <seed> <trials> -- deferred (Runic Dome) move-roll exactness checks
        intentdist::run(std::stoull(argv[2]), std::stoi(argv[3]));
    } else if (command == "playground") {
        Action a = Actions::MakeTempCardInHand(CardInstance(CardId::DEFEND_RED), 1);
        std::cout << a << '\n';
    }

    //    printSizes();
//    std::cout << SeedHelper::getString(77) << '\n';
//    playRandom();
//    std::cout << getSeedWithGuardian();
//    replayActionList(argv[1]);

    return 0;
}