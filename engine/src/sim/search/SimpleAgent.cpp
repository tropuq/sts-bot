//
// Created by keega on 9/27/2021.
//

#include <sim/search/SimpleAgent.h>
#include <game/Game.h>
#include "sim/PrintHelpers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <array>
#include <bitset>
#include <thread>
#include <mutex>

using namespace sts;

// Rollout-policy knobs, read once from env so we can sweep without recompiling.
// STS_BLOCK_OFFSET: "we have enough block" check (default 4 = original).
// STS_AOE_MIN: minimum alive monsters to prefer AoE over single-target attack (default 2).
// STS_PRIO_MODE: category priority order in chooseBattleCardPlay (default 0):
//   0 = zeroCostNonAttacks -> nonZero -> zeroCostAttacks  (original)
//   1 = nonZero -> zeroCostNonAttacks -> zeroCostAttacks   (energy-first)
//   2 = zeroCostNonAttacks -> zeroCostAttacks -> nonZero   (cheap-first)
// STS_DEFENSIVE_HP: if 0 < curHp <= this, force defensive mode (skip block-sufficient short-circuit).
//   Default 0 = disabled.
// STS_TARGET_MODE: attack target selection (default 0):
//   0 = lowest-HP monster (original); 1 = highest-HP; 2 = randomize;
//   3 = lowest HP + block for attacks (a blocked monster is harder to kill; PLAN.md 14.2, part 10, rollouts).
//   4 = attacks at the lowest-HP monster that is not a minion while one is targetable (Collector's Torch Heads and
//       Automaton's Bronze Orbs are minions), else as mode 0; other cards as mode 0 (PLAN.md 14.2, part 10, b1).
static int policyEnvInt(const char *name, int def) {
    if (const char *v = std::getenv(name)) return std::atoi(v);
    return def;
}
static const int rolloutBlockOffset   = policyEnvInt("STS_BLOCK_OFFSET", 4);
static const int rolloutAoeMin        = policyEnvInt("STS_AOE_MIN", 2);
static const int rolloutPrioMode      = policyEnvInt("STS_PRIO_MODE", 0);
static const int rolloutDefensiveHp   = policyEnvInt("STS_DEFENSIVE_HP", 0);
static const int rolloutTargetMode    = policyEnvInt("STS_TARGET_MODE", 0);
// STS_TIME_WARP_MODE: the rollout against Time Eater's Time Warp, whose counter (visible) counts the cards played since
// it last fired, across turns, and on the 12th ends the player's turn and gives Time Eater +2 Strength for good
// (BattleContext::onAfterUseCard; PLAN.md 2.1, 2026-12-01: the old STS_TIME_WARP_STOP ended the turn at 11 and so
// never played again, the counter moving only when a card is played). Default 1 since the joint PGO rebuild after
// 2026-12-01 (tm on 1562 pairs of Time Eater starts: HP lost to him -1.22 +- 0.36, Hearts +0.90 +- 0.76 points);
// 0: the old play.
//   1 = clock budget: when the cut comes before the hand is played out, the energy goes first (a free card first only
//       while the slots after it still fit every affordable costed card) and the card that triggers the cut is the
//       costliest one playable, so the cut does not throw energy away.
//   2 = mode 1 and, once a card was played this turn and only free cards are left, no free card that would leave the
//       next turn fewer than STS_TIME_WARP_KEEP (default 4) plays without reaching the cut this turn.
static const int rolloutTimeWarpMode  = policyEnvInt("STS_TIME_WARP_MODE", 1);
static const int rolloutTimeWarpKeep  = policyEnvInt("STS_TIME_WARP_KEEP", 4);
// STS_RANDOM_POLICY=1: ignore all heuristics and just pick uniform-random over playable cards.
// Baseline to gauge whether the structured policy is doing anything useful under MCTS averaging.
static const int rolloutRandomPolicy  = policyEnvInt("STS_RANDOM_POLICY", 0);
// STS_END_TURN_ALWAYS=1: degenerate baseline that always ends the turn (zero card plays per rollout).
static const int rolloutEndTurnAlways = policyEnvInt("STS_END_TURN_ALWAYS", 0);
// STS_ROLLOUT_POTION_MODE: if/when MCTS rollouts (BattleSearcher::rolloutToEnd) drink the
// player's potions. The search tree always enumerates potion plays as actions; this only
// shapes the value estimates rollouts feed back.
//   0 = never (default): potions left to the search tree;
//   1 = dump all potions at the start of the rollout in boss fights only;
//   2 = always dump at the start of the rollout;
//   3 = heuristic opportune timing (block/intangible vs a big unblocked hit, fire/explosive as
//       kill-confirm, weak vs a big attack, fear/poison on a tanky target, blood when wounded;
//       buffs/utility drink immediately).
//   4 = as 3, but only in a turn that kills unless something changes: incoming >= HP + block.
static const int rolloutPotionMode    = policyEnvInt("STS_ROLLOUT_POTION_MODE", 0);
// STS_LIN_TEMP: the linear rollout policy (STS_LIN_ROLLOUTS) draws its card from the softmax of its scores at
// this temperature, with the agent's own generator (randomize mode, as in the search's rollouts), instead of
// playing the best score. 0 (default): the best score, the old play bit for bit (PLAN.md 14.2, part 10).
static float policyEnvFloat(const char *name, float def) {
    if (const char *v = std::getenv(name)) return static_cast<float>(std::atof(v));
    return def;
}
static const float rolloutLinearTemp  = policyEnvFloat("STS_LIN_TEMP", 0.0f);
// STS_BOSS_RULES (bit mask; default 0, the old play bit for bit; docs/todo.md 41, the user's request 2026-12-04 11:10):
// rules for four powers of bosses and the act 4 elite that the greedy policy did not know. The simple policy only (the
// linear rollout policy and the search tree are unchanged).
//   1 = INVINCIBLE (the Heart loses at most 200 HP a turn at A19+): once no targetable monster can lose more HP this
//       turn, attack cards are left out (they would deal nothing).
//   2 = BEAT_OF_DEATH (the Heart: every card played then deals its amount to the player, block first): the block
//       filter counts that damage for each card the turn can still play, and while HP + block is at or below it only
//       defensive cards are played.
//   4 = SURROUNDED (Spire Shield and Spire Spear: the monster the player does not face, i.e. not the last one
//       targeted, hits for 50% more): a targeted card aims at the monster whose intended attack is the biggest, so the
//       player ends the turn facing it; the usual target when no monster attacks or two tie.
//   8 = CURIOSITY (Awakened One's first phase: every power played gives it Strength, kept after its rebirth): power
//       cards are left out while a monster has it.
// sts.bot.set_rollout_boss_rules changes it for the process (set it before searches start, not during one).
static int rolloutBossRules           = policyEnvInt("STS_BOSS_RULES", 0);

void search::setRolloutBossRules(int mask) {
    rolloutBossRules = mask;
}

int search::rolloutBossRulesMask() {
    return rolloutBossRules;
}

thread_local const search::PlayPolicy *search::threadPlayPolicy = nullptr;
const search::LinearRolloutPolicy *search::linearRolloutPolicy = nullptr;

static std::once_flag gInitMapsFlag;
static int cardPriorityMap[372] {};
static int cardPlayMap[372] {};
static int bossRelicPriorityMap[200] {};
static std::bitset<372> isAoeCard;
static std::bitset<372> isDefensiveCard;
static std::map<CardId, int> *maxCopies;

static constexpr int mapWeights[3][6] = {
        {100,1000,100,10,1,0},
        {10,1000,10,100,1,0},
        {100,1000,100,1,10,0},
};


void initMaps();

bool shouldSkip(CardId id) {
    return cardPriorityMap[static_cast<int>(id)] > cardPriorityMap[static_cast<int>(CardId::ANGER)];
}

// A tie among the set bits of `ties` (indices in scan order): the lowest without randomize (the first one found, as
// before), else one uniform draw, and only when more than one is left. The same pick as the old list of ties and one
// draw from it (2026-12-09: the reservoir before it drew at every tie met, also at ones a better card then beat).
static inline int pickTie(std::uint32_t ties, bool randomize, search::FastRng &rng) {
    if (ties == 0) {
        return -1;
    }
    if (!randomize || (ties & (ties - 1)) == 0) {
        return __builtin_ctz(ties);
    }
    for (int k = rng.nextIndex(__builtin_popcount(ties)); k > 0; --k) {
        ties &= ties - 1;
    }
    return __builtin_ctz(ties);
}

int getHighHpMonster(const BattleContext &bc, bool randomize, search::FastRng &rng) {
    int highHp = -1;
    std::uint32_t ties = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        if (bc.monsters.arr[i].isTargetable()) {
            const int hp = bc.monsters.arr[i].curHp;
            if (hp > highHp) {
                highHp = hp;
                ties = 1u << i;
            } else if (hp == highHp) {
                ties |= 1u << i;
            }
        }
    }
    return pickTie(ties, randomize, rng);
}

// The targetable monster with the least HP + block (STS_TARGET_MODE=3).
int getLowEffectiveHpMonster(const BattleContext &bc, bool randomize, search::FastRng &rng) {
    int low = 1 << 30;
    std::uint32_t ties = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isTargetable()) {
            continue;
        }
        const int effective = m.curHp + m.block;
        if (effective < low) {
            low = effective;
            ties = 1u << i;
        } else if (effective == low) {
            ties |= 1u << i;
        }
    }
    return pickTie(ties, randomize, rng);
}

// The targetable monster with the least HP that is not a minion, while one is targetable; else the least HP of all
// (STS_TARGET_MODE=4).
int getLowHpMonster(const BattleContext &bc, bool randomize, search::FastRng &rng);
int getLowHpNonMinionMonster(const BattleContext &bc, bool randomize, search::FastRng &rng) {
    int lowHp = 1 << 30;
    std::uint32_t ties = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isTargetable() || m.hasStatus<MS::MINION>()) {
            continue;
        }
        if (m.curHp < lowHp) {
            lowHp = m.curHp;
            ties = 1u << i;
        } else if (m.curHp == lowHp) {
            ties |= 1u << i;
        }
    }
    if (ties == 0) {
        return getLowHpMonster(bc, randomize, rng);
    }
    return pickTie(ties, randomize, rng);
}

// Card plays left before Time Warp ends the player's turn (STS_TIME_WARP_MODE); a large number without Time Warp.
static int timeWarpLeft(const BattleContext &bc) {
    const auto &m = bc.monsters.arr[0];  // Time Eater is alone (BattleContext::onAfterUseCard reads slot 0)
    if (!m.hasStatus<MS::TIME_WARP>() || m.isDeadOrEscaped()) {
        return 1000;
    }
    return 12 - m.getStatus<MS::TIME_WARP>();
}

// The energy a playable card takes now (an X-cost card takes all of it).
static int energyUse(const BattleContext &bc, const CardInstance &c) {
    if (c.isXCost()) {
        return bc.player.energy;
    }
    if (c.isFreeToPlay(bc)) {
        return 0;
    }
    return std::max(0, static_cast<int>(c.costForTurn));
}

// How many of these costed cards the energy left pays for, cheapest first (draws and energy gains not counted).
static int affordableCount(const BattleContext &bc, const fixed_list<int,10> &handIdxs) {
    std::array<int, 10> costs{};
    int n = 0;
    for (auto i : handIdxs) {
        costs[n++] = energyUse(bc, bc.cards.hand[i]);
    }
    std::sort(costs.begin(), costs.begin() + n);
    int energy = bc.player.energy, count = 0;
    for (int j = 0; j < n && costs[j] <= energy; ++j) {
        energy -= costs[j];
        ++count;
    }
    return count;
}

// STS_BOSS_RULES=1: every targetable monster has used up its Invincible cap for this turn, so attacks deal nothing.
static bool attacksWasted(const BattleContext &bc) {
    bool any = false;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isTargetable()) {
            continue;
        }
        if (!m.hasStatus<MS::INVINCIBLE>() || m.getStatus<MS::INVINCIBLE>() > 0) {
            return false;
        }
        any = true;
    }
    return any;
}

// STS_BOSS_RULES=2: the damage each card played deals to the player (Beat of Death).
static int beatOfDeath(const BattleContext &bc) {
    int beat = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isDeadOrEscaped() && m.hasStatus<MS::BEAT_OF_DEATH>()) {
            beat += m.getStatus<MS::BEAT_OF_DEATH>();
        }
    }
    return beat;
}

// STS_BOSS_RULES=8: a monster gains Strength for each power played (Curiosity).
static bool powersFeedMonster(const BattleContext &bc) {
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isAlive() && m.hasStatus<MS::CURIOSITY>()) {
            return true;
        }
    }
    return false;
}

// STS_BOSS_RULES=4: while the player is Surrounded, the targetable monster with the biggest intended attack (its damage
// when faced: strength and weak, no back attack), so the turn ends facing it; -1 when none attacks or two tie.
static int surroundedTarget(const BattleContext &bc) {
    if (!bc.player.hasStatus<PlayerStatus::SURROUNDED>()) {
        return -1;
    }
    int best = -1, bestDamage = 0;
    bool tie = false;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isTargetable() || m.pendingMoveRolls > 0) {
            continue;
        }
        const DamageInfo d = m.getMoveBaseDamage(bc);
        if (d.damage <= 0 || d.attackCount <= 0) {
            continue;
        }
        int hit = d.damage + m.getStatus<MS::STRENGTH>();
        if (m.hasStatus<MS::WEAK>()) {
            hit = hit * 3 / 4;
        }
        const int damage = std::max(hit, 0) * d.attackCount;
        if (damage > bestDamage) {
            best = i;
            bestDamage = damage;
            tie = false;
        } else if (damage == bestDamage && damage > 0) {
            tie = true;
        }
    }
    return tie ? -1 : best;
}

int getLowHpMonster(const BattleContext &bc, bool randomize, search::FastRng &rng) {
    int lowHp = 10000;
    std::uint32_t ties = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        if (bc.monsters.arr[i].isTargetable()) {
            const int hp = bc.monsters.arr[i].curHp;
            if (hp < lowHp) {
                lowHp = hp;
                ties = 1u << i;
            } else if (hp == lowHp) {
                ties |= 1u << i;
            }
        }
    }
    return pickTie(ties, randomize, rng);
}

// Feed only grants its permanent max-HP on a kill, so the greedy rollout should play it only when it
// would be lethal -- otherwise it's just a weak 1-cost attack that wastes the card. Tests the lowest-HP
// targetable monster (the default attack target); cheap -- one scan + one damage calc.
bool feedWouldKill(const BattleContext &bc, const CardInstance &feed) {
    int lowHp = 10000, tgt = -1;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isTargetable() && m.curHp < lowHp) {
            lowHp = m.curHp;
            tgt = i;
        }
    }
    if (tgt < 0) {
        return false;
    }
    const int dmg = bc.calculateCardDamage(feed, tgt, feed.isUpgraded() ? 12 : 10);
    return dmg >= bc.monsters.arr[tgt].curHp + bc.monsters.arr[tgt].block;
}

static int getBestCardFromMask(const BattleContext &bc, std::uint16_t mask, bool randomize, search::FastRng &rng, const int *playMap) {
    int bestPriority = 10000;
    std::uint32_t ties = 0;
    while (mask) {
        const int idx = __builtin_ctz(mask);
        mask &= static_cast<std::uint16_t>(mask - 1);
        const auto &c = bc.cards.hand[idx];
        const int priority = 2 * playMap[static_cast<int>(c.getId())] + (c.isUpgraded() ? -1 : 0);
        if (priority < bestPriority) {
            bestPriority = priority;
            ties = 1u << idx;
        } else if (priority == bestPriority) {
            ties |= 1u << idx;
        }
    }
    return pickTie(ties, randomize, rng);
}

static int affordableCountMask(const BattleContext &bc, std::uint16_t mask) {
    int costs[10];
    int n = 0;
    while (mask) {
        const int idx = __builtin_ctz(mask);
        mask &= static_cast<std::uint16_t>(mask - 1);
        costs[n++] = energyUse(bc, bc.cards.hand[idx]);
    }
    std::sort(costs, costs + n);
    int left = bc.player.energy;
    int played = 0;
    for (int i = 0; i < n && costs[i] <= left; ++i) {
        left -= costs[i];
        ++played;
    }
    return played;
}

void sortCardOptions(const GameContext &gc, fixed_list<int,96> &sortedCardIdxs) {
    sortedCardIdxs.clear();
    for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
        sortedCardIdxs.push_back(i);
    }

    if (gc.info.selectScreenType == sts::CardSelectScreenType::UPGRADE ||
        gc.info.selectScreenType == sts::CardSelectScreenType::DUPLICATE)
    {
        std::sort(sortedCardIdxs.begin(), sortedCardIdxs.end(), [&](int a, int b) {
            auto ca = gc.info.toSelectCards[a].card;
            auto cb = gc.info.toSelectCards[b].card;
            auto pa = 2 * cardPriorityMap[static_cast<int>(ca.id)] + (ca.isUpgraded() ? -1 : 0);
            auto pb = 2 * cardPriorityMap[static_cast<int>(cb.id)] + (cb.isUpgraded() ? -1 : 0);
            return pa < pb;
        });

    } else {
        std::sort(sortedCardIdxs.begin(), sortedCardIdxs.end(), [&](int a, int b) {
            auto ca = gc.info.toSelectCards[a].card;
            auto cb = gc.info.toSelectCards[b].card;
            auto pa = 2 * cardPriorityMap[static_cast<int>(ca.id)] + (ca.isUpgraded() ? -1 : 0);
            auto pb = 2 * cardPriorityMap[static_cast<int>(cb.id)] + (cb.isUpgraded() ? -1 : 0);
            if (gc.info.selectScreenType == sts::CardSelectScreenType::TRANSFORM ||
                gc.info.selectScreenType == sts::CardSelectScreenType::TRANSFORM_UPGRADE) {
                if (ca.getType() == sts::CardType::CURSE) {
                    pa -= 1000;
                }
                if (cb.getType() == sts::CardType::CURSE) {
                    pb -= 1000;
                }
            }
            return  pa > pb;
        });
    }
}

//void sortCardOptions(const GameContext &gc, fixed_list<int,96> &sortedCardIdxs) {
//    sortedCardIdxs.clear();
//    for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
//        sortedCardIdxs.push_back(i);
//    }
//
//    if (gc.info.selectScreenType == sts::CardSelectScreenType::UPGRADE ||
//        gc.info.selectScreenType == sts::CardSelectScreenType::DUPLICATE)
//    {
//        std::sort(sortedCardIdxs.begin(), sortedCardIdxs.end(), [&](int a, int b) {
//            auto ca = gc.info.toSelectCards[a].card;
//            auto cb = gc.info.toSelectCards[b].card;
//            return cardPriorityMap[static_cast<int>(ca.id)] < cardPriorityMap[static_cast<int>(cb.id)];
//        });
//
//    } else {
//        std::sort(sortedCardIdxs.begin(), sortedCardIdxs.end(), [&](int a, int b) {
//            auto ca = gc.info.toSelectCards[a].card;
//            auto cb = gc.info.toSelectCards[b].card;
//            auto pa = cardPriorityMap[static_cast<int>(ca.id)];
//            auto pb = cardPriorityMap[static_cast<int>(cb.id)];
//            if (gc.info.selectScreenType == sts::CardSelectScreenType::TRANSFORM ||
//                gc.info.selectScreenType == sts::CardSelectScreenType::TRANSFORM_UPGRADE) {
//                if (ca.getType() == sts::CardType::CURSE) {
//                    pa -= 1000;
//                }
//                if (cb.getType() == sts::CardType::CURSE) {
//                    pb -= 1000;
//                }
//            }
//            return  pa > pb;
//        });
//    }
//}

int search::SimpleAgent::getIncomingDamage(const BattleContext &bc) const {
    int incomingDamage = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isDeadOrEscaped() || m.isHalfDead()) {
            continue;
        }

        DamageInfo dInfo;
        // Only fall back to a flat estimate while the move is genuinely unresolved (a deferred Runic
        // Dome roll not yet materialized). The rollout materializes pending moves before deciding, so
        // we normally read the real move here; keying on the per-monster pending state (not the
        // global intentsHidden flag) lets a sampled/materialized intent be read for real.
        if (m.pendingMoveRolls > 0) {
            dInfo = {5 * (bc.gameContext ? bc.gameContext->act : 1), 1};

        } else {
            dInfo = m.getMoveBaseDamage(bc);
            dInfo.damage = m.calculateDamageToPlayer(bc, dInfo.damage);
        }

        incomingDamage += dInfo.damage * dInfo.attackCount;
    }
    return incomingDamage;
}

struct Path {
    fixed_list<int,16> route;
    int weight= 0;
};

// weights length of 6 corresponding to room enum (shop, rest, event, elite, monster, treasure)
fixed_list<int,16> search::SimpleAgent::getBestMapPathForWeights(const Map &m, const int *weights) {
    Path paths1[7];
    Path paths2[7];

    for (int x = 0; x < 7; ++x) {
        const auto &node = m.getNode(x, 0);
        paths1[x] = Path();
        paths2[x] = Path();

        if (node.edgeCount > 0) {
            paths1[x].route.push_back(x);
            paths1[x].weight = weights[static_cast<int>(node.room)];
        }
    }

    Path *lastPaths = paths1;
    Path *nextPaths = paths2;

    for (int y = 0; y < 14; ++y) {

        for (int x = 0; x < 7; ++x) {
            const auto &node = m.getNode(x, y);
            if (node.edgeCount <= 0) {
                continue;
            }
            const auto &curPath = lastPaths[x];

            for (int i = 0; i < node.edgeCount; ++i) {
                const auto edge = node.edges[i];
                const int roomWeight = weights[static_cast<int>(m.getNode(edge, y+1).room)];
                auto &path = nextPaths[edge];

                if (path.route.size() < curPath.route.size() + 1 || path.weight < curPath.weight + roomWeight) {
                    // path is better
                    path = curPath;
                    path.weight += roomWeight;
                    path.route.push_back(edge);
                }
            }
        }

        std::swap(lastPaths, nextPaths);
    }

    int bestPathX;
    int bestPathWeight = 0;

    for (int x = 0; x < 7; ++x) {
        const auto &path = paths1[x];
        if (path.weight > bestPathWeight) {
            bestPathWeight = path.weight;
            bestPathX = x;
        }
    }

    paths1[bestPathX].route.push_back(0);
    return paths1[bestPathX].route;
}

static void printHelper(const BattleContext &bc, const search::Action &a) {
    std::cout << bc << std::endl;
    a.printDesc(std::cout, bc) << " ";
    std::cout
            << " turn: " << bc.turn
            << " energy: " << bc.player.energy
            << " cardsPlayedThisTurn: " << bc.player.cardsPlayedThisTurn
            << " state: " << (bc.inputState == InputState::PLAYER_NORMAL ? "normal" : " probably card select")
            << std::endl;
}

search::SimpleAgent::SimpleAgent() {
    initMaps();
}

search::SimpleAgent::SimpleAgent(bool randomizeMode, std::uint64_t seed) : randomize(randomizeMode) {
    initMaps();
    if (randomize) {
        rng.seed(seed);
    }
}

void search::SimpleAgent::takeAction(GameContext &gc, GameAction a) {
    actionHistory.emplace_back(a.bits);
    if (print) {
        std::cout << gc << '\n';
    }
    a.execute(gc);
}

void search::SimpleAgent::takeAction(BattleContext &bc, search::Action a) {
    actionHistory.emplace_back(a.bits);
    if (print) {
        printHelper(bc, a);
    }
    a.execute(bc);
}

void search::SimpleAgent::playout(GameContext &gc) {
    BattleContext bc;
    const auto seedStr = std::string(SeedHelper::getString(gc.seed));

    while (gc.outcome == GameOutcome::UNDECIDED) {
        if (gc.screenState == ScreenState::BATTLE) {
            bc = BattleContext();
            bc.init(gc);

            playoutBattle(bc);
            bc.exitBattle(gc);
            continue;
        }

        stepOutOfCombat(gc);
    }
}

// returns whether all potions have been tried
bool search::SimpleAgent::playPotion(BattleContext &bc) {
    bool usedAll = true;
    int i = 0;
    for (; i < bc.potionCapacity; ++i) {
        auto p = bc.potions[i];

        // An escape-blocked Smoke Bomb is an invalid action; drinking it here would trip the
        // isValidAction assert in Action::execute.
        bool canDrink = !(p == sts::Potion::FAIRY_POTION || p == sts::Potion::EMPTY_POTION_SLOT
                          || (p == sts::Potion::SMOKE_BOMB && bc.smokeBombEscapeBlocked()));

        if (canDrink) {
            int target = 0;
            if (potionRequiresTarget(bc.potions[i]) ) {
                if (bc.monsters.getTargetableCount() <= 0) {
                    continue;
                }
                target = getHighHpMonster(bc, randomize, rng);

            } else {

            }
            takeAction(bc, search::Action(search::ActionType::POTION, i, target));
            break;
        }
    }
    return i == bc.potionCapacity;
}

// "Dump" rollout potion policy: pick the first drinkable potion (high-HP target if one is
// required). Returns false when no potion can be drunk.
static bool chooseDumpPotionAction(const BattleContext &bc, bool randomize,
                                   search::FastRng &rng, search::Action &outAction) {
    for (int i = 0; i < bc.potionCapacity; ++i) {
        const Potion p = bc.potions[i];
        if (p == Potion::EMPTY_POTION_SLOT || p == Potion::FAIRY_POTION || p == Potion::INVALID
                || (p == Potion::SMOKE_BOMB && bc.smokeBombEscapeBlocked())) {
            // A rollout drinking an escape-blocked Smoke Bomb would falsely score the escape as
            // a survival.
            continue;
        }
        int target = 0;
        if (potionRequiresTarget(p)) {
            if (bc.monsters.getTargetableCount() <= 0) {
                continue;
            }
            target = getHighHpMonster(bc, randomize, rng);
        }
        outAction = search::Action(search::ActionType::POTION, i, target);
        return true;
    }
    return false;
}

// Heuristic "opportune moment" rollout potion policy (STS_ROLLOUT_POTION_MODE=3). Picks at most
// one held potion whose moment has arrived; consulted before every card-play decision, so
// block / incoming damage / monster HP are re-evaluated as the turn unfolds (e.g. Fire Potion
// fires only once attacks have brought a monster into kill range).
bool search::SimpleAgent::chooseOpportunePotionAction(const BattleContext &bc, Action &outAction) {
    const bool hasBark = bc.player.hasRelic<R::SACRED_BARK>();
    const int incoming = getIncomingDamage(bc);
    const int unblocked = std::max(0, incoming - bc.player.block);

    for (int i = 0; i < bc.potionCapacity; ++i) {
        const Potion p = bc.potions[i];
        if (p == Potion::EMPTY_POTION_SLOT || p == Potion::FAIRY_POTION || p == Potion::INVALID) {
            continue;
        }

        bool drink = false;
        int target = 0;

        switch (p) {
            // --- defensive: spend against a big unblocked hit ---
            case Potion::BLOCK_POTION:
                drink = unblocked >= (hasBark ? 24 : 12);   // fully converts to prevented damage
                break;
            case Potion::GHOST_IN_A_JAR:
                drink = unblocked >= 18;                     // intangible negates a big unblocked turn
                break;
            case Potion::WEAK_POTION:
                if (incoming >= 14) {
                    target = getHighHpMonster(bc, randomize, rng);
                    drink = target >= 0;
                }
                break;

            // --- offensive: kill-confirm / amplify a sustained target ---
            case Potion::FIRE_POTION: {
                const int dmg = hasBark ? 40 : 20;
                for (int m = 0; m < bc.monsters.monsterCount; ++m) {
                    const auto &mon = bc.monsters.arr[m];
                    if (mon.isTargetable() && mon.curHp > 0 && mon.curHp + mon.block <= dmg) {
                        target = m;
                        drink = true;
                        break;
                    }
                }
                break;
            }
            case Potion::EXPLOSIVE_POTION: {
                const int dmg = hasBark ? 20 : 10;
                int kills = 0, alive = 0;
                for (int m = 0; m < bc.monsters.monsterCount; ++m) {
                    const auto &mon = bc.monsters.arr[m];
                    if (!mon.isTargetable() || mon.curHp <= 0) continue;
                    ++alive;
                    if (mon.curHp + mon.block <= dmg) ++kills;
                }
                drink = kills >= 2 || (kills >= 1 && kills == alive);  // clears the board / finishes it
                break;
            }
            case Potion::FEAR_POTION:
                target = getHighHpMonster(bc, randomize, rng);
                drink = target >= 0 && bc.monsters.arr[target].curHp >= 40;  // worth amplifying
                break;
            case Potion::POISON_POTION:
                target = getHighHpMonster(bc, randomize, rng);
                drink = target >= 0 && bc.monsters.arr[target].curHp >= 30;  // ramp pays off; drink early
                break;

            // --- heal only when it won't overheal (and healing isn't blocked) ---
            case Potion::BLOOD_POTION: {
                if (!bc.player.hasRelic<R::MARK_OF_THE_BLOOM>()) {
                    const int heal = static_cast<int>(bc.player.maxHp * (hasBark ? 40 : 20) / 100.0f);
                    drink = (bc.player.maxHp - bc.player.curHp) >= static_cast<int>(heal * 0.8);
                }
                break;
            }

            // --- no opportune moment: take it now (earlier = more value) ---
            default:
                if (potionRequiresTarget(p)) {
                    target = getHighHpMonster(bc, randomize, rng);
                    drink = target >= 0;
                } else {
                    drink = true;
                }
                break;
        }

        if (drink) {
            // Skip a drink the game refuses: a Smoke Bomb where it cannot flee (the Heart, bosses) or
            // any potion while a card select is open. Executed anyway, it printed the whole battle
            // to the log on every rollout (asserts are off) and threw the Smoke Bomb away.
            const search::Action a(search::ActionType::POTION, i, target);
            if (!a.isValidAction(bc)) {
                continue;
            }
            outAction = a;
            return true;
        }
    }
    return false;
}

bool search::SimpleAgent::choosePotionAction(const BattleContext &bc, Action &outAction) {
    if (bc.potionCount <= 0) {
        return false;
    }
    switch (potionMode >= 0 ? potionMode : rolloutPotionMode) {
        case 1:
            return isBossEncounter(bc.encounter)
                   && chooseDumpPotionAction(bc, randomize, rng, outAction);
        case 2:
            return chooseDumpPotionAction(bc, randomize, rng, outAction);
        case 3:
            return chooseOpportunePotionAction(bc, outAction);
        case 4:
            return getIncomingDamage(bc) >= bc.player.curHp + bc.player.block
                   && chooseOpportunePotionAction(bc, outAction);
        default:
            return false;   // never: potions are left to the search tree
    }
}

void search::SimpleAgent::playoutBattle(BattleContext &bc) {
    // usedPotions starts false when this standalone playout should dump potions before playing
    // cards (boss fights). The MCTS rollout's potion policy lives in choosePotionAction instead.
    bool usedPotions = !isBossEncounter(bc.encounter);
    while (bc.outcome == Outcome::UNDECIDED) {
        if (bc.inputState == InputState::CARD_SELECT) {
            Action action = chooseBattleCardSelect(bc);
            takeAction(bc, action);
        } else if (bc.inputState == InputState::PLAYER_NORMAL) {
            if (usedPotions) {
                Action action = chooseBattleCardPlay(bc);
                takeAction(bc, action);
            } else {
                usedPotions = playPotion(bc);
            }
        } else {
            assert(false);
        }
    }
}

void search::defaultPlayPriorities(int out[372]) {
    SimpleAgent agent;  // its constructor fills the tables
    std::copy(cardPlayMap, cardPlayMap + 372, out);
}

namespace {
    // Feature layout of the linear rollout policy (scripts/rollout_policy.py mirrors it by name).
    constexpr int F_ID = 0;             // 372: the card's id
    constexpr int F_ID_UNSAFE = 372;    // 372: the card's id when the block does not cover the incoming damage
    constexpr int F_SIMPLE = 744;       // SimpleAgent's own pick
    constexpr int F_SIMPLE_UNSAFE = 745;
    constexpr int F_PRIO_REL = 746;     // -(priority - the best priority among the playable cards) / 20
    constexpr int F_CAT = 747;          // 3: zero-cost non-attack, other cost, zero-cost attack
    constexpr int F_TYPE_SAFE = 750;    // 6: attack, skill, other, times safe / unsafe
    constexpr int F_DEF_SAFE = 756;     // 2: a defensive card, safe / unsafe
    constexpr int F_EXH_SAFE = 758;     // 2: exhausts, safe / unsafe
    constexpr int F_COST_ENERGY = 760;  // 16: cost bin (0, 1, 2, 3+) times energy bin (0, 1, 2, 3+)
    constexpr int F_AOE_MULTI = 776;    // an AoE card with two monsters or more alive
    constexpr int F_UPG = 777;
    constexpr int F_TYPE_TURN1 = 778;   // 3: the card's type in the fight's first turn
    constexpr int F_END = 781;          // END_TURN's bias
    constexpr int F_END_ENERGY = 782;   // 4: energy bin
    constexpr int F_END_SAFE = 786;     // 2
    constexpr int F_END_NPLAY = 788;    // 4: playable cards 1, 2, 3, 4+
    // Second layout (lr1): the card's id crossed with its situation, pairs with the other cards in hand, powers.
    // Weights of the first layout padded with zeros play as before.
    constexpr int F_ID_CALM = 792;      // 372: the card's id when no monster attacks
    constexpr int F_ID_ENERGY = 1164;   // 4 x 372: the card's id times the energy bin
    constexpr int F_ID_TURN1 = 2652;    // 372: the card's id in the fight's first turn
    constexpr int F_ID_STR = 3024;      // 372: the card's id when the player has strength
    constexpr int F_ID_LOWHP = 3396;    // 372: the card's id when a targetable monster has 15 HP or less
    constexpr int F_ID_PLAYED = 3768;   // 3 x 372: the card's id times the cards played this turn (0, 1-2, 3+)
    constexpr int F_PAIR = 4884;        // 4096: hashed (card, another card in hand), once per other card
    constexpr int F_POWER = 8980;       // 14 powers x 4: attack, skill, other, exhausts while the power is on
    constexpr int F_END_X = 9036;       // 16: END_TURN's energy bin times playable cards bin
    constexpr int F_END_CALM = 9052;    // END_TURN when no monster attacks
    constexpr int F_END_TURN1 = 9053;   // END_TURN in the fight's first turn
    // Third layout (lr2, P2): the fight's phase, as seen from the boss (the biggest monster that is not a minion).
    // Weights of the earlier layouts padded with zeros play as before.
    constexpr int F_ID_BTURN = 9054;    // 7 x 372: the card's id times the turn bucket (0, 1, 2, 3, 4-5, 6-8, 9+)
    constexpr int F_ID_BHP = 11658;     // 4 x 372: the card's id times the boss's HP share (75%+, 50-75, 25-50, <25)
    constexpr int F_MOVE = 13146;       // 4096: hashed (card id, the boss's intended move); END_TURN as id 372
    constexpr int F_END_BTURN = 17242;  // 7: END_TURN times the turn bucket
    constexpr int F_END_BHP = 17249;    // 4: END_TURN times the boss's HP share
    static_assert(F_END_BHP + 4 == search::LINEAR_ROLLOUT_FEATURES);
    constexpr int N_PAIR = 4096;
    constexpr PlayerStatus ROLLOUT_POWERS[] = {
        PlayerStatus::CORRUPTION, PlayerStatus::DARK_EMBRACE, PlayerStatus::FEEL_NO_PAIN, PlayerStatus::BARRICADE,
        PlayerStatus::DEMON_FORM, PlayerStatus::JUGGERNAUT, PlayerStatus::RAGE, PlayerStatus::DOUBLE_TAP,
        PlayerStatus::FLAME_BARRIER, PlayerStatus::METALLICIZE, PlayerStatus::NO_DRAW, PlayerStatus::EVOLVE,
        PlayerStatus::FIRE_BREATHING, PlayerStatus::RUPTURE};
    static_assert(std::size(ROLLOUT_POWERS) * 4 == F_END_X - F_POWER);
    int bin4(int v) { return v <= 0 ? 0 : (v >= 3 ? 3 : v); }
    int turnBucket(int turn) { return turn <= 3 ? std::max(turn, 0) : (turn <= 5 ? 4 : (turn <= 8 ? 5 : 6)); }
    int moveFeature(int id, int move) {
        std::uint32_t h = static_cast<std::uint32_t>(id * 7919 + move + 1) * 2246822519u;
        return F_MOVE + static_cast<int>((h >> 15) % 4096);
    }
    // The boss: the monster with the most max HP that is not a minion and still in the fight; its HP share bin (Awakened
    // One as one pool of both phases) and intended move. -1 move without one.
    void bossPhase(const BattleContext &bc, int &hpBin, int &move) {
        int best = -1;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (m.isDeadOrEscaped() || m.hasStatus<MS::MINION>()) continue;
            if (best < 0 || m.maxHp > bc.monsters.arr[best].maxHp) best = i;
        }
        hpBin = 0;
        move = -1;
        if (best < 0) return;
        const auto &m = bc.monsters.arr[best];
        double share = m.maxHp > 0 ? static_cast<double>(m.curHp) / m.maxHp : 0;
        if (m.id == MonsterId::AWAKENED_ONE) share = (m.curHp + (m.miscInfo ? 0 : m.maxHp)) / (2.0 * std::max(m.maxHp, 1));
        hpBin = share >= 0.75 ? 0 : (share >= 0.5 ? 1 : (share >= 0.25 ? 2 : 3));
        move = static_cast<int>(m.moveHistory[0]);
    }
    int pairFeature(int a, int b) {
        std::uint32_t h = static_cast<std::uint32_t>(a * 373 + b) * 2654435761u;
        return F_PAIR + static_cast<int>((h >> 16) % N_PAIR);
    }
}

int search::SimpleAgent::cardTarget(const BattleContext &bc, int handIdx) {
    const auto &c = bc.cards.hand[handIdx];
    if (rolloutTargetMode == 1) {
        return getHighHpMonster(bc, randomize, rng);
    } else if (rolloutTargetMode == 2) {
        fixed_list<int,5> alive;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            if (bc.monsters.arr[i].isTargetable()) alive.push_back(i);
        }
        if (alive.empty()) return 0;
        return alive[rng.nextIndex(alive.size())];
    } else if (rolloutTargetMode == 3) {
        return c.getType() == CardType::ATTACK ? getLowEffectiveHpMonster(bc, randomize, rng)
                                               : getHighHpMonster(bc, randomize, rng);
    } else if (rolloutTargetMode == 4) {
        return c.getType() == CardType::ATTACK ? getLowHpNonMinionMonster(bc, randomize, rng)
                                               : getHighHpMonster(bc, randomize, rng);
    }
    return c.getType() == CardType::ATTACK ? getLowHpMonster(bc, randomize, rng)
                                           : getHighHpMonster(bc, randomize, rng);
}

template <class Emit>
void search::SimpleAgent::linearFeatures(BattleContext &bc, const Action &simple, fixed_list<int,11> &cands,
                                         Emit &&emit) {
    cands.clear();
    const int incomingDamage = getIncomingDamage(bc);
    const search::PlayPolicy *policy = search::threadPlayPolicy;
    const int *playMap = policy == nullptr ? cardPlayMap
                       : policy->calm && incomingDamage <= 0 ? policy->cardPlayCalm : policy->cardPlay;
    const int blockOffset = policy ? policy->blockOffset : rolloutBlockOffset;
    const bool forceDefensive = rolloutDefensiveHp > 0 && bc.player.curHp <= rolloutDefensiveHp;
    const bool safe = !forceDefensive && bc.player.block > (incomingDamage - (bc.gameContext ? bc.gameContext->act : 1) - blockOffset);
    const int simpleIdx = simple.getActionType() == ActionType::CARD ? simple.getSourceIdx() : -1;
    const bool simpleEnd = simple.getActionType() == ActionType::END_TURN;
    int bestPrio = 1 << 30;
    if (bc.isCardPlayAllowed() && bc.player.cardsPlayedThisTurn <= 1000) {
        for (int i = 0; i < bc.cards.cardsInHand; ++i) {
            const auto &c = bc.cards.hand[i];
            if (!c.canUseOnAnyTarget(bc)) continue;
            if (c.getId() == CardId::FEED && !randomize && !feedWouldKill(bc, c)) continue;
            if (cands.size() >= 10) break;
            cands.push_back(i);
            bestPrio = std::min(bestPrio, 2 * playMap[static_cast<int>(c.getId())] + (c.isUpgraded() ? -1 : 0));
        }
    }
    const int nPlay = cands.size();
    const int energy = bin4(bc.player.energy);
    const bool calm = incomingDamage <= 0;
    const bool turn1 = bc.turn <= 1;
    const bool strength = bc.player.getStatus<PlayerStatus::STRENGTH>() > 0;
    bool lowHp = false;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.isTargetable() && m.curHp <= 15) lowHp = true;
    }
    const int played = bc.player.cardsPlayedThisTurn <= 0 ? 0 : (bc.player.cardsPlayedThisTurn <= 2 ? 1 : 2);
    const int tb = turnBucket(bc.turn);
    int bossHp, bossMove;
    bossPhase(bc, bossHp, bossMove);
    fixed_list<int, 14> powers;
    for (int p = 0; p < static_cast<int>(std::size(ROLLOUT_POWERS)); ++p) {
        if (bc.player.hasStatusRuntime(ROLLOUT_POWERS[p])) powers.push_back(p);
    }
    for (int k = 0; k < nPlay; ++k) {
        const auto &c = bc.cards.hand[cands[k]];
        const int id = static_cast<int>(c.getId());
        const int prio = 2 * playMap[id] + (c.isUpgraded() ? -1 : 0);
        const int type = c.getType() == CardType::ATTACK ? 0 : c.getType() == CardType::SKILL ? 1 : 2;
        const int cost = (c.cost == 0 || c.costForTurn == 0) ? 0 : bin4(c.costForTurn);
        const int cat = cost == 0 ? (type == 0 ? 2 : 0) : 1;
        emit(k, F_ID + id, 1.f);
        if (!safe) emit(k, F_ID_UNSAFE + id, 1.f);
        if (cands[k] == simpleIdx) emit(k, safe ? F_SIMPLE : F_SIMPLE_UNSAFE, 1.f);
        emit(k, F_PRIO_REL, -static_cast<float>(prio - bestPrio) / 20.f);
        emit(k, F_CAT + cat, 1.f);
        emit(k, F_TYPE_SAFE + 2 * type + (safe ? 0 : 1), 1.f);
        if (isDefensiveCard.test(id)) emit(k, F_DEF_SAFE + (safe ? 0 : 1), 1.f);
        if (c.doesExhaust()) emit(k, F_EXH_SAFE + (safe ? 0 : 1), 1.f);
        emit(k, F_COST_ENERGY + 4 * cost + energy, 1.f);
        if (isAoeCard.test(id) && bc.monsters.monstersAlive >= 2) emit(k, F_AOE_MULTI, 1.f);
        if (c.isUpgraded()) emit(k, F_UPG, 1.f);
        if (bc.turn <= 1) emit(k, F_TYPE_TURN1 + type, 1.f);
        if (calm) emit(k, F_ID_CALM + id, 1.f);
        emit(k, F_ID_ENERGY + 372 * energy + id, 1.f);
        if (turn1) emit(k, F_ID_TURN1 + id, 1.f);
        if (strength) emit(k, F_ID_STR + id, 1.f);
        if (lowHp) emit(k, F_ID_LOWHP + id, 1.f);
        emit(k, F_ID_PLAYED + 372 * played + id, 1.f);
        for (int j = 0; j < bc.cards.cardsInHand; ++j) {
            if (j != cands[k]) {  // at most 18 + 9 + 2 x 14 + 3 = 58 entries per card
                emit(k, pairFeature(id, static_cast<int>(bc.cards.hand[j].getId())), 1.f);
            }
        }
        for (const int p : powers) {
            emit(k, F_POWER + 4 * p + type, 1.f);
            if (c.doesExhaust()) emit(k, F_POWER + 4 * p + 3, 1.f);
        }
        emit(k, F_ID_BTURN + 372 * tb + id, 1.f);
        emit(k, F_ID_BHP + 372 * bossHp + id, 1.f);
        if (bossMove >= 0) emit(k, moveFeature(id, bossMove), 1.f);
    }
    cands.push_back(-1);
    emit(nPlay, F_END, 1.f);
    emit(nPlay, F_END_ENERGY + energy, 1.f);
    emit(nPlay, F_END_SAFE + (safe ? 0 : 1), 1.f);
    if (nPlay > 0) emit(nPlay, F_END_NPLAY + std::min(nPlay, 4) - 1, 1.f);
    if (simpleEnd) emit(nPlay, safe ? F_SIMPLE : F_SIMPLE_UNSAFE, 1.f);
    emit(nPlay, F_END_X + 4 * energy + std::min(nPlay, 3), 1.f);
    if (calm) emit(nPlay, F_END_CALM, 1.f);
    if (turn1) emit(nPlay, F_END_TURN1, 1.f);
    emit(nPlay, F_END_BTURN + tb, 1.f);
    emit(nPlay, F_END_BHP + bossHp, 1.f);
    if (bossMove >= 0) emit(nPlay, moveFeature(372, bossMove), 1.f);
}

void search::SimpleAgent::linearRolloutRows(BattleContext &bc, const Action &simple, fixed_list<int,11> &cands,
                                            std::vector<LinearRow> &rows) {
    rows.assign(11, LinearRow());
    linearFeatures(bc, simple, cands, [&](int k, int f, float v) { rows[k].push_back({static_cast<short>(f), v}); });
    rows.resize(cands.size());
}

sts::search::Action search::SimpleAgent::chooseBattleCardPlay(BattleContext &bc) {
    const Action simple = chooseBattleCardPlaySimple(bc);
    const auto *lin = search::linearRolloutPolicy;
    if (lin == nullptr || rolloutEndTurnAlways || rolloutRandomPolicy) {
        return simple;
    }
    fixed_list<int,11> cands;
    std::array<float, 11> score{};  // summed in the order linearRolloutRows lists the features
    const float *w = lin->weightsAt(bc.turn);
    linearFeatures(bc, simple, cands, [&](int k, int f, float v) { score[k] += w[f] * v; });
    int best = -1;
    float bestScore = 0;
    for (int k = 0; k < cands.size(); ++k) {
        const float s = score[k];
        if (best < 0 || s > bestScore) {
            best = k;
            bestScore = s;
        }
    }
    if (rolloutLinearTemp > 0 && randomize && cands.size() > 1) {
        // A draw from the softmax of the scores (STS_LIN_TEMP), so rollouts from one state vary their lines.
        std::array<double, 11> p{};
        double sum = 0;
        for (int k = 0; k < cands.size(); ++k) {
            p[k] = std::exp((static_cast<double>(score[k]) - bestScore) / rolloutLinearTemp);
            sum += p[k];
        }
        double x = std::uniform_real_distribution<double>(0.0, sum)(rng);
        best = cands.size() - 1;
        for (int k = 0; k < cands.size(); ++k) {
            x -= p[k];
            if (x < 0) {
                best = k;
                break;
            }
        }
    }
    const int handIdx = cands[best];
    if (handIdx < 0) {
        return Action(ActionType::END_TURN);
    }
    if (simple.getActionType() == ActionType::CARD && simple.getSourceIdx() == handIdx) {
        return simple;  // the heuristic's own target
    }
    const auto &c = bc.cards.hand[handIdx];
    if (!c.requiresTarget()) {
        return Action(ActionType::CARD, handIdx);
    }
    return Action(ActionType::CARD, handIdx, cardTarget(bc, handIdx));
}

sts::search::Action search::SimpleAgent::chooseBattleCardPlaySimple(BattleContext &bc) {
    if (rolloutEndTurnAlways) {
        return Action(ActionType::END_TURN);
    }
    if (!bc.isCardPlayAllowed() || bc.player.cardsPlayedThisTurn > 1000) {
        return Action(ActionType::END_TURN);
    }

    // One pass over the hand: skip unplayable cards, categorize the rest as 10-bit masks.
    std::uint16_t playableMask = 0;
    std::uint16_t zeroAtkMask = 0;
    std::uint16_t zeroNonAtkMask = 0;
    std::uint16_t nonZeroMask = 0;
    std::uint16_t aoeMask = 0;
    std::uint16_t defMask = 0;
    std::uint16_t exhaustMask = 0;

    // STS_BOSS_RULES: cards that a boss or act 4 elite power makes useless or harmful now (see the knob).
    const bool skipAttacks = (rolloutBossRules & 1) && attacksWasted(bc);
    const int beat = (rolloutBossRules & 2) ? beatOfDeath(bc) : 0;
    const bool onlyDefensive = beat > 0 && bc.player.curHp + bc.player.block <= beat;
    const bool skipPowers = (rolloutBossRules & 8) && powersFeedMonster(bc);

    const CardUseContext use(bc);
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        if (!c.canUseOnAnyTargetWith(bc, use)) {
            continue;
        }
        const std::uint16_t bit = static_cast<std::uint16_t>(1u << i);
        playableMask |= bit;
        // Greedy policy plays Feed only when it's lethal; exploration (randomize / the random policy)
        // is exempt -- it still reaches Feed via playableMask. Leaving Feed out of the candidate
        // masks below means a non-lethal Feed is never the greedy pick (and won't block END_TURN).
        if (c.getId() == CardId::FEED && !randomize && !feedWouldKill(bc, c)) {
            continue;
        }
        const int cid = static_cast<int>(c.getId());
        const bool isDef = isDefensiveCard.test(cid);
        if ((skipAttacks && c.getType() == CardType::ATTACK) || (skipPowers && c.getType() == CardType::POWER) ||
            (onlyDefensive && !isDef)) {
            continue;  // left out as Feed is: with no other card the turn ends
        }
        if (isDef) {
            defMask |= bit;
        }
        if (isAoeCard.test(cid)) {
            aoeMask |= bit;
        }
        if (c.cost == 0 || c.costForTurn == 0) {
            if (c.getType() == CardType::ATTACK) {
                zeroAtkMask |= bit;
            } else {
                zeroNonAtkMask |= bit;
            }
        } else {
            nonZeroMask |= bit;
            if (c.doesExhaust()) {
                exhaustMask |= bit;
            }
        }
    }

    if (playableMask == 0) {
        return Action(ActionType::END_TURN);
    }

    if (rolloutRandomPolicy) {
        // Baseline: skip all heuristics, pick a uniform-random playable card + random target.
        int pick = rng.nextIndex(__builtin_popcount(playableMask));
        std::uint16_t m = playableMask;
        while (pick-- > 0) m &= static_cast<std::uint16_t>(m - 1);
        const int handIdx = __builtin_ctz(m);
        const auto &c = bc.cards.hand[handIdx];
        if (!c.requiresTarget()) {
            return Action(ActionType::CARD, handIdx);
        }
        fixed_list<int,5> alive;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            if (bc.monsters.arr[i].isTargetable()) alive.push_back(i);
        }
        const int tgt = alive.empty() ? 0 : alive[rng.nextIndex(alive.size())];
        return Action(ActionType::CARD, handIdx, tgt);
    }

    const search::PlayPolicy *policy = search::threadPlayPolicy;
    const bool forceDefensive = rolloutDefensiveHp > 0 && bc.player.curHp <= rolloutDefensiveHp;
    // The incoming damage decides only the calm table and the block filter below, and the filter changes nothing
    // without a defensive card among the nonzero-cost ones.
    const bool filterMatters = !forceDefensive && ((nonZeroMask & defMask) != 0);
    const int incomingDamage = filterMatters || (policy != nullptr && policy->calm) ? getIncomingDamage(bc) : 0;
    const int *playMap = policy == nullptr ? cardPlayMap
                       : policy->calm && incomingDamage <= 0 ? policy->cardPlayCalm : policy->cardPlay;
    const int blockOffset = search::threadPlayPolicy ? search::threadPlayPolicy->blockOffset : rolloutBlockOffset;
    // STS_BOSS_RULES=2: Beat of Death hits once for each card the turn can still play (free ones and the costed ones
    // the energy pays for), and the block takes it first.
    const int beatDamage = beat > 0 && filterMatters
            ? beat * (__builtin_popcount(static_cast<unsigned>(zeroAtkMask | zeroNonAtkMask)) +
                      affordableCountMask(bc, nonZeroMask))
            : 0;
    if (filterMatters && bc.player.block > (incomingDamage + beatDamage - (bc.gameContext ? bc.gameContext->act : 1) - blockOffset)) {
        const std::uint16_t offensiveMask = static_cast<std::uint16_t>(nonZeroMask & ~defMask);
        if (offensiveMask != 0) {
            nonZeroMask = offensiveMask;
        } else {
            nonZeroMask = static_cast<std::uint16_t>(nonZeroMask & ~exhaustMask);
        }
    }

    // Try the three categories in the configured priority order; AoE override only fires when
    // the chosen card came from nonZeroMask (the original behavior).
    std::uint16_t priority[3] = {zeroNonAtkMask, nonZeroMask, zeroAtkMask};
    int nonZeroSlot = 1;
    if (rolloutPrioMode == 1) {
        priority[0] = nonZeroMask;
        priority[1] = zeroNonAtkMask;
        nonZeroSlot = 0;
    } else if (rolloutPrioMode == 2) {
        priority[1] = zeroAtkMask;
        priority[2] = nonZeroMask;
        nonZeroSlot = 2;
    }

    int bestCardIdx = -1;
    bool chosenFromNonZero = false;
    const int warpLeft = rolloutTimeWarpMode > 0 ? timeWarpLeft(bc) : 1000;
    if (warpLeft < 1000) {  // Time Warp (STS_TIME_WARP_MODE): which cards the cut leaves room for
        const int freeCount = __builtin_popcount(static_cast<unsigned>(zeroNonAtkMask | zeroAtkMask));
        if (rolloutTimeWarpMode >= 2 && nonZeroMask == 0 && bc.player.cardsPlayedThisTurn > 0 &&
            freeCount < warpLeft && warpLeft - 1 < rolloutTimeWarpKeep) {
            return Action(ActionType::END_TURN);  // the free cards cannot reach the cut: keep the plays for next turn
        }
        const int costed = affordableCountMask(bc, nonZeroMask);
        if (nonZeroMask != 0 && warpLeft < costed + freeCount &&
            (zeroNonAtkMask == 0 || warpLeft - 1 < costed)) {
            chosenFromNonZero = true;
            if (warpLeft == 1) {  // this card triggers the cut: the costliest one, the energy is lost after it
                int most = -1;
                std::uint16_t costliestMask = 0;
                std::uint16_t m = nonZeroMask;
                while (m) {
                    const int i = __builtin_ctz(m);
                    m &= static_cast<std::uint16_t>(m - 1);
                    const int e = energyUse(bc, bc.cards.hand[i]);
                    if (e > most) {
                        most = e;
                        costliestMask = static_cast<std::uint16_t>(1u << i);
                    } else if (e == most) {
                        costliestMask |= static_cast<std::uint16_t>(1u << i);
                    }
                }
                bestCardIdx = getBestCardFromMask(bc, costliestMask, randomize, rng, playMap);
            } else {
                bestCardIdx = getBestCardFromMask(bc, nonZeroMask, randomize, rng, playMap);
            }
        }
    }
    for (int p = 0; p < 3 && bestCardIdx < 0; ++p) {
        if (priority[p] != 0) {
            bestCardIdx = getBestCardFromMask(bc, priority[p], randomize, rng, playMap);
            chosenFromNonZero = (p == nonZeroSlot);
            break;
        }
    }
    if (bestCardIdx < 0) {
        return Action(ActionType::END_TURN);
    }
    if (chosenFromNonZero && aoeMask != 0 &&
        bc.monsters.monstersAlive >= rolloutAoeMin &&
        bc.cards.hand[bestCardIdx].getType() == CardType::ATTACK) {
        bestCardIdx = getBestCardFromMask(bc, aoeMask, randomize, rng, playMap);
    }

    const auto &c = bc.cards.hand[bestCardIdx];
    if (!c.requiresTarget()) {
        return Action(ActionType::CARD, bestCardIdx);
    }

    int targetIdx;
    const int facedIdx = (rolloutBossRules & 4) ? surroundedTarget(bc) : -1;
    if (facedIdx >= 0) {
        targetIdx = facedIdx;  // STS_BOSS_RULES=4: end the turn facing the biggest attack
    } else if (rolloutTargetMode == 1) {
        targetIdx = getHighHpMonster(bc, randomize, rng);
    } else if (rolloutTargetMode == 2) {
        // mode 2: randomize across alive monsters
        fixed_list<int,5> alive;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            if (bc.monsters.arr[i].isTargetable()) alive.push_back(i);
        }
        targetIdx = alive.empty() ? 0 : alive[rng.nextIndex(alive.size())];
    } else if (rolloutTargetMode == 3) {
        targetIdx = (c.getType() == CardType::ATTACK)
                ? getLowEffectiveHpMonster(bc, randomize, rng)
                : getHighHpMonster(bc, randomize, rng);
    } else if (rolloutTargetMode == 4) {
        targetIdx = (c.getType() == CardType::ATTACK)
                ? getLowHpNonMinionMonster(bc, randomize, rng)
                : getHighHpMonster(bc, randomize, rng);
    } else {
        targetIdx = (c.getType() == CardType::ATTACK)
                ? getLowHpMonster(bc, randomize, rng)
                : getHighHpMonster(bc, randomize, rng);
    }
    return Action(ActionType::CARD, bestCardIdx, targetIdx);
}

template <typename ForwardIt>
void setupCardOptionsHelper(std::vector<std::pair<search::Action,CardInstance>> &actions, const ForwardIt begin, const ForwardIt end, const std::function<bool(const CardInstance &)> &p= nullptr) {
    for (int i = 0; begin+i != end; ++i) {
        const auto &c = begin[i];
        if (!p || (p(c))) {
            actions.emplace_back(std::make_pair(search::Action(search::ActionType::SINGLE_CARD_SELECT, i), c));
        }
    }
}





search::Action search::SimpleAgent::chooseBattleCardSelect(BattleContext &bc) {
    const auto task = bc.cardSelectInfo.cardSelectTask;
    if (task == CardSelectTask::EXHAUST_MANY || task == CardSelectTask::GAMBLE) {
        return search::Action(search::ActionType::MULTI_CARD_SELECT, bc.cardSelectInfo.selectedBits);
    }

    const bool pickWorst = (task == CardSelectTask::EXHAUST_ONE || task == CardSelectTask::RECYCLE);
    int bestIdx = 0;
    int bestPrio = pickWorst ? -100000 : 100000;
    int ties = 0;
    auto consider = [&](int idx, const CardInstance &c) {
        const int p = 2 * cardPriorityMap[static_cast<int>(c.id)] + (c.isUpgraded() ? -1 : 0);
        const bool better = pickWorst ? (p > bestPrio) : (p < bestPrio);
        if (better) {
            bestPrio = p;
            bestIdx = idx;
            ties = 1;
        } else if (randomize && p == bestPrio) {
            ++ties;
            if (rng.nextIndex(ties) == 0) {
                bestIdx = idx;
            }
        }
    };

    switch (task) {
        case CardSelectTask::ARMAMENTS:
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                if (bc.cards.hand[i].canUpgrade()) consider(i, bc.cards.hand[i]);
            }
            break;

        case CardSelectTask::CODEX:
        case CardSelectTask::DISCOVERY:
            for (int i = 0; i < 3; ++i) {
                consider(i, bc.cardSelectInfo.codexCards()[i]);
            }
            break;

        case CardSelectTask::DUAL_WIELD:
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                const auto t = bc.cards.hand[i].getType();
                if (t == CardType::POWER || t == CardType::ATTACK) consider(i, bc.cards.hand[i]);
            }
            break;

        case CardSelectTask::EXHUME:
            for (int i = 0; i < bc.cards.exhaustPile.size(); ++i) {
                if (bc.cards.exhaustPile[i].getId() != CardId::EXHUME) consider(i, bc.cards.exhaustPile[i]);
            }
            break;

        case CardSelectTask::EXHAUST_ONE:
        case CardSelectTask::FORETHOUGHT:
        case CardSelectTask::WARCRY:
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                consider(i, bc.cards.hand[i]);
            }
            break;

        case CardSelectTask::HEADBUTT:
        case CardSelectTask::LIQUID_MEMORIES_POTION:
            for (int i = 0; i < bc.cards.discardPile.size(); ++i) {
                consider(i, bc.cards.discardPile[i]);
            }
            break;

        case CardSelectTask::SECRET_TECHNIQUE:
            for (int i = 0; i < bc.cards.drawPile.size(); ++i) {
                if (bc.cards.drawPile[i].getType() == CardType::SKILL) consider(i, bc.cards.drawPile[i]);
            }
            break;

        case CardSelectTask::SECRET_WEAPON:
            for (int i = 0; i < bc.cards.drawPile.size(); ++i) {
                if (bc.cards.drawPile[i].getType() == CardType::ATTACK) consider(i, bc.cards.drawPile[i]);
            }
            break;

        default:
#ifdef sts_asserts
            assert(false);
#endif
            break;
    }
    return search::Action(search::ActionType::SINGLE_CARD_SELECT, bestIdx);
}

void search::SimpleAgent::stepOutOfCombat(GameContext &gc) {
    switch (gc.screenState) {

        case ScreenState::EVENT_SCREEN:
            stepEventScreen(gc);
            break;

        case ScreenState::REWARDS:
            stepRewardsScreen(gc);
            break;

        case ScreenState::BOSS_RELIC_REWARDS: {
            int bestIdx;
            int bestPriority = 1000;
            fixed_list<int, 3> bestIdxs;

            for (int i = 0; i < 3; ++i) {
                const auto priority = bossRelicPriorityMap[static_cast<int>(gc.info.bossRelics[i])];
                if (priority < bestPriority) {
                    bestPriority = priority;
                    bestIdxs.clear();
                    bestIdxs.push_back(i);
                    bestIdx = i;
                } else if (randomize && priority == bestPriority) {
                    bestIdxs.push_back(i);
                }
            }

            if (randomize && bestIdxs.size() > 1) {
                bestIdx = bestIdxs[rng.nextIndex(bestIdxs.size())];
            }

            takeAction(gc, {GameAction::RewardsActionType::RELIC, bestIdx});
            break;
        }

        case ScreenState::CARD_SELECT: {
            fixed_list<int,96> sortedCardIdxs;
            sortCardOptions(gc, sortedCardIdxs);
            takeAction(gc, sortedCardIdxs[0]);
            break;
        }

        case ScreenState::MAP_SCREEN: {
            if (gc.act == 4) {
                takeAction(gc, 3);
            }

            if (gc.curMapNodeY < 0) {
                mapPath = getBestMapPathForWeights(*gc.map, mapWeights[gc.act-1]);
            }

            takeAction(gc, mapPath[gc.curMapNodeY+1]);
            break;
        }

        case ScreenState::TREASURE_ROOM:
            takeAction(gc, 0);
            break;

        case ScreenState::REST_ROOM:
            stepRestScreen(gc);
            break;

        case ScreenState::SHOP_ROOM:
            stepShopScreen(gc);
            break;

        case ScreenState::BATTLE:
        case ScreenState::INVALID:
        default:
#ifdef sts_asserts
            assert(false);
#endif
            break;
    }
}

void search::SimpleAgent::stepEventScreen(GameContext &gc) {
    switch (gc.curEvent) {
        case Event::THE_SSSSSERPENT:
        case Event::GHOSTS:
        case Event::GOLDEN_IDOL:
        case Event::MASKED_BANDITS:
        case Event::THE_LIBRARY:
            takeAction(gc, 1);
            break;

        case Event::AUGMENTER:
        case Event::VAMPIRES:
            takeAction(gc, 2);
            break;

        case Event::KNOWING_SKULL:
            takeAction(gc, 3);
            break;

        case Event::NEOW:
            takeAction(gc, 0);
            break;

        default: {
            auto actions = GameAction::getAllActionsInState(gc);
            takeAction(gc, actions[0]);
        }
    }
}

void search::SimpleAgent::stepRestScreen(GameContext &gc) {
    auto vec = GameAction::getAllActionsInState(gc);
    const bool canRest = !gc.hasRelic(RelicId::COFFEE_DRIPPER);
    const bool canSmith = !gc.relics.has(RelicId::FUSION_HAMMER) && gc.deck.getUpgradeableCount() > 0;
    const bool canLift = gc.relics.has(RelicId::GIRYA) && gc.relics.getRelicValue(RelicId::GIRYA) != 3;
    const bool canDig = gc.relics.has(RelicId::SHOVEL);
    const bool canRemove = gc.relics.has(RelicId::PEACE_PIPE);
    const bool canTakeKey = !gc.hasKey(Key::RUBY_KEY);

    if (canRest &&
        (gc.curHp < gc.maxHp / 2 || (gc.act != 1 && gc.floorNum % 17 == 15 && gc.curHp < gc.maxHp * 0.9))) {
        takeAction(gc, 0);
    } else if (canSmith) {
        takeAction(gc, 1);
    } else if (canLift) {
        takeAction(gc, 3);
    } else if (canDig) {
        takeAction(gc, 5);
    } else if (canRemove){
        takeAction(gc, 4);
    } else if (canRest) {
        takeAction(gc, 0);
    } else if (canTakeKey) {
        takeAction(gc, 2);
    } else {
        takeAction(gc, 6);
    }
}

void search::SimpleAgent::stepRewardsScreen(GameContext &gc) {
    auto &r = gc.info.rewardsContainer;

    if (r.potionCount > 0 && gc.potionCount < gc.potionCapacity) {
        takeAction(gc, {GameAction::RewardsActionType::POTION, 0});
    } else if (r.relicCount > 0) {
        takeAction(gc, {GameAction::RewardsActionType::RELIC, 0});
    } else if (r.sapphireKey || r.emeraldKey) {
        takeAction(gc, {GameAction::RewardsActionType::KEY});
    } if (r.cardRewardCount > 0) {
        stepCardReward(gc);
    } else {
        takeAction(gc, {GameAction::RewardsActionType::SKIP});
    }
}

void search::SimpleAgent::stepCardReward(GameContext &gc) {
    // assume card reward count > 0 here
    const int lastRewardIdx = gc.info.rewardsContainer.cardRewardCount-1;
    auto lastCardReward = gc.info.rewardsContainer.cardRewards[lastRewardIdx];

    std::unordered_map<CardId, int> deckCounts;
    for (auto c : lastCardReward) {
        if (deckCounts.find(c.id) == deckCounts.end()) {
            deckCounts.insert({c.id, 1});
        } else {
            deckCounts[c.id] += 1;
        }
    }

    std::vector<Card> pickableCards;
    for (auto c : lastCardReward) {
        if (maxCopies->find(c.id) == maxCopies->end() || deckCounts.at(c.id) < maxCopies->at(c.id)) {
            pickableCards.emplace_back(c);
        }
    }

    if (pickableCards.empty()) {
        takeAction(gc, GameAction(GameAction::RewardsActionType::CARD, lastRewardIdx, 5) );
        return;
    }

    int bestIdx = 10000;
    Card bestCard;
    for (auto c : pickableCards) {
        int pickIdx = 2*cardPriorityMap[static_cast<int>(c.id)] + (c.isUpgraded() ? -1 : 0);
        if (pickIdx < bestIdx) {
            bestCard = c;
            bestIdx = pickIdx;
        }
    }

    for (int i = 0; i < lastCardReward.size(); ++i) {
        if (bestCard == lastCardReward[i]) {
            takeAction(gc, GameAction(GameAction::RewardsActionType::CARD, lastRewardIdx, i));
            break;
        }
    }
}

void search::SimpleAgent::stepShopScreen(GameContext &gc) {
    auto &s = gc.info.shop;

    if (s.removeCost != -1 && gc.gold >= s.removeCost) {
        takeAction(gc, {GameAction::RewardsActionType::CARD_REMOVE});
        return;
    }

    for (int i = 0; i < 7; ++i) {
        if (s.cardPrice(i) == -1 ||
            gc.gold < s.cardPrice(i) ||
            shouldSkip(s.cards[i].getId()))
        {
            continue;
        }
        takeAction(gc, GameAction(GameAction::RewardsActionType::CARD, i));
        return;
    }

    for (int i = 0; i < 3; ++i) {
        if (s.relicPrice(i) == -1 ||
            gc.gold < s.relicPrice(i))
        {
            continue;
        }
        takeAction(gc, GameAction(GameAction::RewardsActionType::RELIC, i));
        return;
    }

    takeAction(gc, GameAction(GameAction::RewardsActionType::SKIP));
}

constexpr std::array<CardId,133> cardsPriorities = {
        CardId::APOTHEOSIS,
        CardId::GHOSTLY_ARMOR,
        CardId::PERFECTED_STRIKE,
        CardId::WHIRLWIND,
        CardId::BATTLE_TRANCE,
        CardId::DEMON_FORM,
        CardId::RAGE,
        CardId::OFFERING,
        CardId::IMPERVIOUS,
        CardId::IMMOLATE,
        CardId::LIMIT_BREAK,
        CardId::FLAME_BARRIER,
        CardId::MASTER_OF_STRATEGY,
        CardId::INFLAME,
        CardId::DISARM,
        CardId::SHRUG_IT_OFF,
        CardId::DOUBLE_TAP,
        CardId::THUNDERCLAP,
        CardId::METALLICIZE,
        CardId::POMMEL_STRIKE,
        CardId::SHOCKWAVE,
        CardId::UPPERCUT,
        CardId::JAX,
        CardId::PANIC_BUTTON,
        CardId::FLASH_OF_STEEL,
        CardId::FLEX,
        CardId::ANGER,
        CardId::SECRET_WEAPON,
        CardId::FINESSE,
        CardId::MAYHEM,
        CardId::PANACHE,
        CardId::SECRET_TECHNIQUE,
        CardId::METAMORPHOSIS,
        CardId::THINKING_AHEAD,
        CardId::MADNESS,
        CardId::DISCOVERY,
        CardId::CHRYSALIS,
        CardId::DEEP_BREATH,
        CardId::TRIP,
        CardId::ENLIGHTENMENT,
        CardId::HEAVY_BLADE,
        CardId::FEED,
        CardId::FIEND_FIRE,
        CardId::TWIN_STRIKE,
        CardId::HEADBUTT,
        CardId::SEEING_RED,
        CardId::COMBUST,
        CardId::CLASH,
        CardId::DARK_SHACKLES,
        CardId::SWORD_BOOMERANG,
        CardId::DRAMATIC_ENTRANCE,
        CardId::BLUDGEON,
        CardId::HAND_OF_GREED,
        CardId::EVOLVE,
        CardId::VIOLENCE,
        CardId::BITE,
        CardId::CARNAGE,
        CardId::CLOTHESLINE,
        CardId::BASH,
        CardId::BANDAGE_UP,
        CardId::PANACEA,
        CardId::RECKLESS_CHARGE,
        CardId::INFERNAL_BLADE,
        CardId::SPOT_WEAKNESS,
        CardId::STRIKE_RED,
        CardId::SHIV,
        CardId::HAVOC,
        CardId::RITUAL_DAGGER,
        CardId::DROPKICK,
        CardId::FEEL_NO_PAIN,
        CardId::SWIFT_STRIKE,
        CardId::CORRUPTION,
        CardId::MAGNETISM,
        CardId::BLOODLETTING,
        CardId::IRON_WAVE,
        CardId::ARMAMENTS,
        CardId::MIND_BLAST,
        CardId::ASCENDERS_BANE,
        CardId::DAZED,
        CardId::VOID,
        CardId::RAMPAGE,
        CardId::GHOSTLY_ARMOR,
        CardId::TRUE_GRIT,
        CardId::BLIND,
        CardId::GOOD_INSTINCTS,
        CardId::PUMMEL,
        CardId::HEMOKINESIS,
        CardId::EXHUME,
        CardId::REAPER,
        CardId::CLEAVE,
        CardId::WARCRY,
        CardId::PURITY,
        CardId::DUAL_WIELD,
        CardId::WILD_STRIKE,
        CardId::DEFEND_RED,
        CardId::BODY_SLAM,
        CardId::SEVER_SOUL,
        CardId::BURNING_PACT,
        CardId::BRUTALITY,
        CardId::BARRICADE,
        CardId::INTIMIDATE,
        CardId::JUGGERNAUT,
        CardId::SADISTIC_NATURE,
        CardId::DARK_EMBRACE,
        CardId::POWER_THROUGH,
        CardId::TRANSMUTATION,
        CardId::SENTINEL,
        CardId::RUPTURE,
        CardId::SLIMED,
        CardId::FIRE_BREATHING,
        CardId::SECOND_WIND,
        CardId::IMPATIENCE,
        CardId::THE_BOMB,
        CardId::JACK_OF_ALL_TRADES,
        CardId::SEARING_BLOW,
        CardId::BLOOD_FOR_BLOOD,
        CardId::BERSERK,
        CardId::ENTRENCH,
        CardId::FORETHOUGHT,
        CardId::CLUMSY,
        CardId::PARASITE,
        CardId::SHAME,
        CardId::INJURY,
        CardId::WOUND,
        CardId::WRITHE,
        CardId::DOUBT,
        CardId::BURN,
        CardId::DECAY,
        CardId::REGRET,
        CardId::NECRONOMICURSE,
        CardId::PAIN,
        CardId::NORMALITY,
        CardId::PRIDE,
};

constexpr std::array<CardId,133> cardPlayPriorities = {
        CardId::APOTHEOSIS,
        CardId::OFFERING,
        CardId::DEMON_FORM,
        CardId::INFLAME,
        CardId::METALLICIZE,
        CardId::DISARM,
        CardId::SHOCKWAVE,
        CardId::GHOSTLY_ARMOR,
        CardId::LIMIT_BREAK,
        CardId::DOUBLE_TAP,
        CardId::THUNDERCLAP,
        CardId::IMMOLATE,
        CardId::UPPERCUT,
        CardId::FLAME_BARRIER,
        CardId::SHRUG_IT_OFF,
        CardId::IMPERVIOUS,
        CardId::MADNESS,
        CardId::PERFECTED_STRIKE,
        CardId::BATTLE_TRANCE,
        CardId::RAGE,
        CardId::MASTER_OF_STRATEGY,
        CardId::POMMEL_STRIKE,
        CardId::JAX,
        CardId::FLASH_OF_STEEL,
        CardId::FLEX,
        CardId::ANGER,
        CardId::DEFEND_RED,
        CardId::BASH,
        CardId::WHIRLWIND,
        CardId::PANIC_BUTTON,
        CardId::SECRET_WEAPON,
        CardId::FINESSE,
        CardId::MAYHEM,
        CardId::PANACHE,
        CardId::SECRET_TECHNIQUE,
        CardId::METAMORPHOSIS,
        CardId::THINKING_AHEAD,
        CardId::DISCOVERY,
        CardId::CHRYSALIS,
        CardId::DEEP_BREATH,
        CardId::TRIP,
        CardId::ENLIGHTENMENT,
        CardId::HEAVY_BLADE,
        CardId::FEED,
        CardId::FIEND_FIRE,
        CardId::TWIN_STRIKE,
        CardId::HEADBUTT,
        CardId::SEEING_RED,
        CardId::COMBUST,
        CardId::CLASH,
        CardId::DARK_SHACKLES,
        CardId::SWORD_BOOMERANG,
        CardId::DRAMATIC_ENTRANCE,
        CardId::BLUDGEON,
        CardId::HAND_OF_GREED,
        CardId::EVOLVE,
        CardId::VIOLENCE,
        CardId::BITE,
        CardId::CARNAGE,
        CardId::CLOTHESLINE,
        CardId::BANDAGE_UP,
        CardId::PANACEA,
        CardId::RECKLESS_CHARGE,
        CardId::INFERNAL_BLADE,
        CardId::STRIKE_RED,
        CardId::SPOT_WEAKNESS,
        CardId::SHIV,
        CardId::HAVOC,
        CardId::RITUAL_DAGGER,
        CardId::DROPKICK,
        CardId::FEEL_NO_PAIN,
        CardId::SWIFT_STRIKE,
        CardId::CORRUPTION,
        CardId::MAGNETISM,
        CardId::BLOODLETTING,
        CardId::IRON_WAVE,
        CardId::ARMAMENTS,
        CardId::MIND_BLAST,
        CardId::ASCENDERS_BANE,
        CardId::DAZED,
        CardId::VOID,
        CardId::RAMPAGE,
        CardId::GHOSTLY_ARMOR,
        CardId::TRUE_GRIT,
        CardId::BLIND,
        CardId::GOOD_INSTINCTS,
        CardId::PUMMEL,
        CardId::HEMOKINESIS,
        CardId::EXHUME,
        CardId::REAPER,
        CardId::CLEAVE,
        CardId::WARCRY,
        CardId::PURITY,
        CardId::DUAL_WIELD,
        CardId::WILD_STRIKE,
        CardId::BODY_SLAM,
        CardId::SEVER_SOUL,
        CardId::BURNING_PACT,
        CardId::BRUTALITY,
        CardId::BARRICADE,
        CardId::INTIMIDATE,
        CardId::JUGGERNAUT,
        CardId::SADISTIC_NATURE,
        CardId::DARK_EMBRACE,
        CardId::POWER_THROUGH,
        CardId::TRANSMUTATION,
        CardId::SENTINEL,
        CardId::RUPTURE,
        CardId::SLIMED,
        CardId::FIRE_BREATHING,
        CardId::SECOND_WIND,
        CardId::IMPATIENCE,
        CardId::THE_BOMB,
        CardId::JACK_OF_ALL_TRADES,
        CardId::SEARING_BLOW,
        CardId::BLOOD_FOR_BLOOD,
        CardId::BERSERK,
        CardId::ENTRENCH,
        CardId::FORETHOUGHT,
        CardId::CLUMSY,
        CardId::PARASITE,
        CardId::SHAME,
        CardId::INJURY,
        CardId::WOUND,
        CardId::WRITHE,
        CardId::DOUBT,
        CardId::BURN,
        CardId::DECAY,
        CardId::REGRET,
        CardId::NECRONOMICURSE,
        CardId::PAIN,
        CardId::NORMALITY,
        CardId::PRIDE,
};

constexpr std::array<CardId,13>  defensiveCards = {
        CardId::POWER_THROUGH,
        CardId::TRUE_GRIT,
        CardId::IMPERVIOUS,
        CardId::SHRUG_IT_OFF,
        CardId::FLAME_BARRIER,
        CardId::ENTRENCH,
        CardId::DEFEND_RED,
        CardId::SENTINEL,
        CardId::SECOND_WIND,
        CardId::GHOSTLY_ARMOR,
        CardId::DARK_SHACKLES,
        CardId::PANIC_BUTTON,
        CardId::RAGE,
};

constexpr std::array<RelicId,24> bossRelicPriorities = {
        R::SOZU,
        R::SNECKO_EYE,
        R::PHILOSOPHERS_STONE,
        R::RUNIC_DOME,
        R::CURSED_KEY,
        R::FUSION_HAMMER,
        R::VELVET_CHOKER,
        R::ECTOPLASM,
        R::MARK_OF_PAIN,
        R::BUSTED_CROWN,
        R::EMPTY_CAGE,
        R::ASTROLABE,
        R::RUNIC_PYRAMID,
        R::LIZARD_TAIL,
        R::ETERNAL_FEATHER,
        R::COFFEE_DRIPPER,
        R::BLACK_BLOOD,
        R::TINY_HOUSE,
        R::BLACK_STAR,
        R::ORRERY,
        R::RUNIC_CUBE,
        R::PANDORAS_BOX,
        R::WHITE_BEAST_STATUE,
        R::CALLING_BELL,
};


static void initMapsImpl();

void initMaps() {
    std::call_once(gInitMapsFlag, initMapsImpl);
}

static void initMapsImpl() {
    for (int i = 0; i < cardPlayPriorities.size(); ++i) {
        CardId c = cardPlayPriorities[i];
        cardPlayMap[static_cast<int>(c)] = i + 1;
    }

    for (int i = 0; i < cardsPriorities.size(); ++i) {
        CardId c = cardsPriorities[i];
        cardPriorityMap[static_cast<int>(c)] = i + 1;
    }

    // STS_DUMP_CARDPLAY=path: dump the default cardPlayMap (after the priorities-array init, before
    // any user override) so an external tuner can see the starting point.
    if (const char *path = std::getenv("STS_DUMP_CARDPLAY")) {
        std::ofstream f(path);
        for (int i = 0; i < 372; ++i) {
            f << i << " " << cardPlayMap[i] << "\n";
        }
    }

    // STS_CARDPLAY_OVERRIDE=path: optional per-card cardPlayMap overrides. File format is
    // whitespace-separated "<int_card_id> <int_priority>" pairs (lower priority = play first).
    // Lines with unrecognized id (>=372) are ignored. Lets us autotune without recompiling.
    if (const char *path = std::getenv("STS_CARDPLAY_OVERRIDE")) {
        std::ifstream f(path);
        int id, prio;
        while (f >> id >> prio) {
            if (id >= 0 && id < 372) cardPlayMap[id] = prio;
        }
    }

    for (int i = 0; i < bossRelicPriorities.size(); ++i) {
        RelicId r = bossRelicPriorities[i];
        bossRelicPriorityMap[static_cast<int>(r)] = i + 1;
    }

    maxCopies = new std::map<CardId, int>({
        {CardId::OFFERING, 1},
        {CardId::IMPERVIOUS, 99},
        {CardId::APOTHEOSIS, 1},
        {CardId::GHOSTLY_ARMOR, 99},
        {CardId::PERFECTED_STRIKE, 99},
        {CardId::WHIRLWIND, 2},
        {CardId::BATTLE_TRANCE, 2},
        {CardId::DEMON_FORM, 1},
        {CardId::IMMOLATE, 1},
        {CardId::RAGE, 2},
        {CardId::LIMIT_BREAK, 3},
        {CardId::FLAME_BARRIER, 2},
        {CardId::MASTER_OF_STRATEGY, 99},
        {CardId::INFLAME, 1},
        {CardId::DISARM, 2},
        {CardId::SHRUG_IT_OFF, 3},
        {CardId::DOUBLE_TAP, 1},
        {CardId::THUNDERCLAP, 1},
        {CardId::METALLICIZE, 1},
        {CardId::POMMEL_STRIKE, 1},
        {CardId::SHOCKWAVE, 1},
        {CardId::UPPERCUT, 1},
        {CardId::JAX, 1},
        {CardId::PANIC_BUTTON, 1},
        {CardId::FLASH_OF_STEEL, 99},
        {CardId::FLEX, 1}
    });

    for (auto c : defensiveCards) {
        isDefensiveCard.set(static_cast<int>(c));
    }

    isAoeCard.set(static_cast<int>(CardId::CLEAVE));
    isAoeCard.set(static_cast<int>(CardId::IMMOLATE));
    isAoeCard.set(static_cast<int>(CardId::THUNDERCLAP));
    isAoeCard.set(static_cast<int>(CardId::WHIRLWIND));
}

struct SimpleAgentInfo {
    bool shouldPrint;
    std::uint64_t seedStart;
    std::uint64_t seedEnd;

    std::mutex m;
    std::uint64_t curSeed;
    std::int64_t winCount = 0;
    std::int64_t lossCount = 0;
    std::int64_t floorSum = 0;
};

void agentMtRunner(SimpleAgentInfo *info) {
    std::uint64_t seed;
    {
        std::scoped_lock lock(info->m);
        seed = info->curSeed++;
    }

    while(true) {
        if (seed >= info->seedEnd) {
            break;
        }

        GameContext gc(CharacterClass::IRONCLAD, seed, 0);

//        gc.obtainRelic(sts::RelicId::NEOWS_LAMENT);
//        gc.playerIncreaseMaxHp(100);

        search::SimpleAgent agent;
        agent.print = info->shouldPrint;
        agent.playout(gc);


//        printOutcome(std::cout, gc);
        {
            std::scoped_lock lock(info->m);
            info->floorSum += gc.floorNum;
            if (gc.outcome == sts::GameOutcome::PLAYER_VICTORY) {
                ++info->winCount;

            } else {
                ++info->lossCount;
            }
            seed = info->curSeed++;
        }
    }
}

void search::SimpleAgent::runAgentsMt(int threadCount, std::uint64_t startSeed, int playoutCount, bool print) {
    auto startTime = std::chrono::high_resolution_clock::now();

    std::vector<std::unique_ptr<std::thread>> threads;

    SimpleAgentInfo info;
    info.curSeed = startSeed;
    info.seedStart = startSeed;
    info.seedEnd = startSeed + playoutCount;
    info.shouldPrint = print;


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
              << " avgFloorReached: " << static_cast<double>(info.floorSum) / playoutCount << '\n';

    std::cout << "threads: " << threadCount
              << " playoutCount: " << playoutCount
              << " elapsed: " << duration
              << std::endl;
}
