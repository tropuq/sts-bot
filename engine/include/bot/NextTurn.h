// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// The next turn as a distribution (PLAN.md 14.2, "Wejście sieci walki z przeliczoną następną turą",
// the user's decisions of 2026-11-17 08:43-09:01): from a state where the player is about to end
// the turn, what the player can do in the next turn, exactly wherever it can be listed.
//
//   1. The end of this turn, the enemy turn and the next draw (one action, END_TURN) are listed
//      with the probability of every outcome sequence (OutcomeChooser, bot/Outcomes.h): the
//      enemies' rolls by the game's rules (a move the rules fix has one outcome), the draw from the
//      unknown region of the pile (CardPile keeps the player's information set: cards a known
//      effect put on top or at the bottom are known, the rest is drawn uniformly). Past maxRuns
//      sequences, at a call that cannot be listed, or with samples > 0, Latin hypercube samples
//      instead. Equal next-turn states merge (search hash, hand as a multiset).
//   2. Each distinct next-turn state is planned to the end of that turn (TurnPlanner, random moves
//      inside the turn listed with their probabilities: Pommel Strike, Battle Trance, Dark Embrace,
//      Havoc, True Grit...), with custom leaf values: for each objective the best adaptive
//      strategy (decide, see what was drawn, decide again with the energy left) and the
//      distribution of where it ends. Draws, the energy left after them and exhaust chains are
//      played by the engine itself: nothing goes through a card model.
//   3. The ends become histograms at a resolution of one point: block at the end of the turn,
//      damage dealt in the turn, HP lost in the turn and in the enemy turn after it, energy left,
//      and whether the fight is won or lost; one set per objective.
//
// Honesty: nothing reads the game's rng. Listing goes through every outcome; samples, and the
// enemy turn played after a line's end, take their seeds from the search hash of the visible state.

#ifndef STS_BOT_NEXTTURN_H
#define STS_BOT_NEXTTURN_H

#include <cstdint>
#include <vector>

#include "bot/TurnPlanner.h"
#include "combat/BattleContext.h"

namespace sts::bot {

    // The strategies the next turn is played by (leaf values, higher is better; a won fight is
    // worth 1000 plus the HP left, a lost one -1000):
    //   DEFEND    the least HP lost, in the turn and in the enemy turn after it (the enemies'
    //             intents against the block at the end of the turn), then the most damage;
    //   ATTACK    the most damage dealt in the turn;
    //   BALANCED  damage minus twice the HP lost.
    enum NextTurnObjective : int { NT_DEFEND = 0, NT_ATTACK = 1, NT_BALANCED = 2, NT_OBJECTIVES = 3 };

    struct NextTurnConfig {
        int maxRuns = 20000;        // END_TURN outcome sequences listed at most, else sampled
        int samples = 0;            // > 0: this many Latin hypercube samples instead of listing
        int fallbackSamples = 256;  // samples when listing gives up
        std::uint64_t seed = 0;     // mixed into every seed
        bool potions = false;       // may the next turn drink potions
        bool multisetDraws = true;  // draws of several cards listed as sets (OutcomeChooser), when the order does not matter
        bool groupRolls = true;     // monsters' move rolls listed by the moves they give (Monster::groupedRoll)
        // A state the planner did not expand (budget, chance depth) is finished to the end of the turn by
        // Ziegler's simple policy before it is valued and measured; off: valued as it is, mid-turn.
        bool finishCut = true;
        int maxNodes = 4000;        // the next turn's planner: decision states expanded
        int maxTotalNodes = 16000;
        int maxOutcomes = 64;       // outcome sequences listed for one random move in the turn
        int maxChanceDepth = 3;     // random moves on one line before the line becomes a leaf
        int chanceSamples = 16;     // samples for a random move past maxOutcomes
        int maxBlock = 100;         // histogram sizes: larger values go to the last bin
        int maxDamage = 200;
        int maxHpLoss = 100;
        int maxEnergy = 10;
    };

    struct NextTurnResult {
        // Per objective (rows of NT_OBJECTIVES), each row a distribution over values 0..max; the
        // mass of fights that end before the next turn starts is in endedWon / endedLost only, so
        // a row adds up to 1 - endedWon - endedLost.
        std::vector<double> block;      // NT_OBJECTIVES * (maxBlock + 1)
        std::vector<double> damage;     // NT_OBJECTIVES * (maxDamage + 1)
        std::vector<double> hpLoss;     // NT_OBJECTIVES * (maxHpLoss + 1): in the turn and the enemy turn after it
        std::vector<double> energy;     // NT_OBJECTIVES * (maxEnergy + 1): left at the end of the turn
        std::vector<double> won;        // NT_OBJECTIVES: won in the turn or in the enemy turn after it
        std::vector<double> lost;       // NT_OBJECTIVES
        double endedWon = 0.0;          // the fight ended in this turn's end or the enemy turn
        double endedLost = 0.0;
        // How it was made. valid is false for a state that is not about to end a turn (the fight is over,
        // or the player is in the middle of a choice): then nothing is computed and every row is 0.
        bool valid = true;
        // How it was made.
        int runs = 0;                   // outcome sequences listed, or samples
        bool listed = false;            // every outcome listed (else sampled)
        int starts = 0;                 // distinct next-turn states
        int plans = 0;
        long long nodes = 0;            // decision states of all plans
        long long leaves = 0;
        long long terminals = 0;        // strategy ends, summed over objectives
        long long cut = 0;              // of them, states the planner did not expand (budget, chance depth)
        double cutMass = 0.0;           // probability of ending in such a state, the mean over objectives
        long long finished = 0;         // unexpanded states finished by the simple policy
        double seconds = 0.0;
    };

    void nextTurnDistribution(const BattleContext &endState, const NextTurnConfig &cfg, NextTurnResult &out);

    // The damage the enemies' intents would deal to the player now, before block (as
    // search::SimpleAgent::getIncomingDamage; a deferred Runic Dome roll counts 5 per act).
    int incomingDamage(const BattleContext &bc);
}

#endif
