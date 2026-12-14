//
// Created by gamerpuppy on 7/5/2021.
//

#include "combat/Monster.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "game/Random.h"
#include "combat/BattleContext.h"
#include "game/GameContext.h"

using namespace sts;

void Monster::setRandomHp(Random &hpRng, StrengthLevel higherHp) {
    const auto &base = monsterHpRange[static_cast<int>(id)][0];
    const auto &raised = monsterHpRange[static_cast<int>(id)][1];
    curHp = hpRng.random(higherHp(raised[0], base[0]), higherHp(raised[1], base[1]));
    maxHp = curHp;
}

void Monster::applyStartOfTurnPowers(BattleContext &bc) {
    if (!hasStatus<MS::BARRICADE>()) {
        block = 0;
    }

    if (hasStatus<MS::CHOKED>()) {
        setHasStatus<MS::CHOKED>(false);
    }

    if (hasStatus<MS::FLIGHT>()) {
        setStatus<MS::FLIGHT>(bc.asc(17) ? 4 : 3);
    }

    if (hasStatus<MS::INVINCIBLE>()) {
        setStatus<MS::INVINCIBLE>(bc.asc(19) ? 200 : 300);
    }

    if (hasStatus<MS::POISON>() && !bc.monsters.areMonstersBasicallyDead()) {
        bc.addToBot(Actions::PoisonLoseHpAction());
    }
}

void Monster::applyEndOfTurnTriggers(BattleContext &bc) {
    // Monster Powers atEndOfTurnPreEndTurnCards and atEndOfTurn
    if (hasStatus<MS::METALLICIZE>()) {
        addBlock(getStatus<MS::METALLICIZE>());
    }

    if (hasStatus<MS::MALLEABLE>()) {
        setStatus<MS::MALLEABLE>(3);
    }

    if (hasStatus<MS::PLATED_ARMOR>()) {
        addBlock(getStatus<MS::PLATED_ARMOR>());
    }

    if (hasStatus<MS::INTANGIBLE>()) {
        decrementStatus<MS::INTANGIBLE>();
    }

    if (hasStatus<MS::REGEN>()) {
        heal(getStatus<MS::REGEN>());
    }

    if (hasStatus<MS::SHACKLED>()) {
        buff<MS::STRENGTH>(getStatus<MS::SHACKLED>());
        removeStatus<MS::SHACKLED>();
    }
}

void Monster::applyEndOfRoundPowers(BattleContext &bc) {
    // Monster Powers atEndOfRound
    if (hasStatus<MS::RITUAL>()) { // sort of a hack, RitualPower contains a skipFirst boolean
        if (wasJustApplied<MS::RITUAL>()) {
            setJustApplied<MS::RITUAL>(false);
        } else {
            buff<MS::STRENGTH>(getStatus<MS::RITUAL>());
        }
    }

    if (hasStatus<MS::SLOW>()) {
        setStatus<MS::SLOW>(0);
    }

    if (hasStatus<MS::LOCK_ON>()) {
        decrementStatus<MS::LOCK_ON>();
    }

    if (hasStatus<MS::WEAK>()) {
        if (wasJustApplied<MS::WEAK>()) {
            setJustApplied<MS::WEAK>(false);
        } else {
            decrementStatus<MS::WEAK>();
        }
    }

    if (hasStatus<MS::VULNERABLE>()) {
        if (wasJustApplied<MS::VULNERABLE>()) {
            setJustApplied<MS::VULNERABLE>(false);
        } else {
            decrementStatus<MS::VULNERABLE>();
        }
    }

    if (hasStatus<MS::GENERIC_STRENGTH_UP>()) {
        buff<MS::STRENGTH>(getStatus<MS::GENERIC_STRENGTH_UP>());
    }

}

void Monster::construct(BattleContext &bc, MonsterId monsterId, int monsterIdx) {
    this->id = monsterId;
    this->idx = monsterIdx;
    initHp(bc);

    const auto asc2 = bc.strengthLevel(2);
    switch (id) {
        case MonsterId::GREEN_LOUSE:
        case MonsterId::RED_LOUSE:
            miscInfo = bc.rng.random(asc2(6, 5), asc2(8, 7));
            break;

        case MonsterId::DARKLING:
            // miscInfo holds the full nip per-hit damage, read directly by DARKLING_NIP; the asc>=2
            // +2 is folded in here so takeTurn / getMoveBaseDamage need no ascension branch (and a
            // mid-fight reconstruction can restore miscInfo straight from the live intent damage).
            // The game rolls 9..13 and adds 2 at A2+: one draw, the same as rolling 11..15.
            miscInfo = bc.rng.random(asc2(11, 7), asc2(15, 11));
            break;

        default:
            break;
    }
}

const char *Monster::getName() const {
    return monsterIdStrings[static_cast<int>(id)];
}

bool Monster::hasStatusInternal(MonsterStatus s) const {
    return statusBits & (1ULL << (int)s);
}

int Monster::getStatusInternal(MonsterStatus s) const {
    if (s == MS::STRENGTH) {
        return strength;
    }

    if (!hasStatusInternal(s)) {
        return 0;
    }

    switch (s) {
        case MS::ARTIFACT:
            return artifact;

        case MS::BLOCK_RETURN:
            return blockReturn;

        case MS::CHOKED:
            return choked;

        case MS::CORPSE_EXPLOSION:
            return corpseExplosion;

        case MS::LOCK_ON:
            return lockOn;

        case MS::MARK:
            return mark;

        case MS::METALLICIZE:
            return metallicize;

        case MS::PLATED_ARMOR:
            return platedArmor;

        case MS::POISON:
            return poison;

        case MS::REGEN:
            return regen;

        case MS::SHACKLED:
            return shackled;

        case MS::VULNERABLE:
            return vulnerable;

        case MS::WEAK:
            return weak;

        case MS::ANGRY:
        case MS::BEAT_OF_DEATH:
        case MS::CURIOSITY:
        case MS::CURL_UP:
        case MS::ENRAGE:
        case MS::FADING:
        case MS::FLIGHT:
        case MS::GENERIC_STRENGTH_UP:
        case MS::INTANGIBLE:
        case MS::MALLEABLE:
        case MS::MODE_SHIFT:
        case MS::RITUAL:
        case MS::SLOW:
        case MS::SPORE_CLOUD:
        case MS::THIEVERY:
        case MS::THORNS:
        case MS::TIME_WARP:
            return uniquePower0;

        case MS::INVINCIBLE:
        case MS::REACTIVE:
        case MS::SHARP_HIDE:
            return uniquePower1;

        // boolean powers
        case MS::ASLEEP:
        case MS::BARRICADE:
        case MS::MINION:
        case MS::MINION_LEADER:
        case MS::PAINFUL_STABS:
        case MS::REGROW:
        case MS::SHIFTING:
        case MS::STASIS:
            return true; // already did status check above

        default:
#ifdef sts_asserts
            assert(false);
#endif
            return 0;
    }
}

void Monster::setHasStatus(MonsterStatus s, bool value) {
    if (s == MS::STRENGTH) {
        return; // should not be called
    }
    if (value) {
        statusBits |= (1ULL << (int)s);
    } else {
        statusBits &= ~(1ULL << (int)s);
    }
}

void Monster::setStatus(MonsterStatus s, int amount) {
    if (isBooleanPower(s)) {
        setHasStatus(s, amount);
        return;
    }

    switch (s) {
        case MonsterStatus::ARTIFACT:
            artifact = amount;
            return;

        case MonsterStatus::BLOCK_RETURN:
            blockReturn = amount;
            return;

        case MonsterStatus::CHOKED:
            choked = amount;
            return;

        case MonsterStatus::CORPSE_EXPLOSION:
            corpseExplosion = amount;
            return;

        case MonsterStatus::LOCK_ON:
            lockOn = amount;
            return;

        case MonsterStatus::MARK:
            mark = amount;
            return;

        case MonsterStatus::METALLICIZE:
            metallicize = amount;
            return;

        case MonsterStatus::PLATED_ARMOR:
            platedArmor = amount;
            return;

        case MonsterStatus::POISON:
            poison = amount;
            return;

        case MonsterStatus::REGEN:
            regen = amount;
            return;

        case MonsterStatus::SHACKLED:
            shackled = amount;
            return;

        case MonsterStatus::STRENGTH:
            strength = amount;
            return;

        case MonsterStatus::VULNERABLE:
            vulnerable = amount;
            return;

        case MonsterStatus::WEAK:
            weak = amount;
            return;

        case MonsterStatus::ANGRY:
        case MonsterStatus::BEAT_OF_DEATH:
        case MonsterStatus::CURIOSITY:
        case MonsterStatus::CURL_UP:
        case MonsterStatus::ENRAGE:
        case MonsterStatus::FADING:
        case MonsterStatus::FLIGHT:
        case MonsterStatus::GENERIC_STRENGTH_UP:
        case MonsterStatus::INTANGIBLE:
        case MonsterStatus::MALLEABLE:
        case MonsterStatus::MODE_SHIFT:
        case MonsterStatus::RITUAL:
        case MonsterStatus::SLOW:
        case MonsterStatus::SPORE_CLOUD:
        case MonsterStatus::THIEVERY:
        case MonsterStatus::THORNS:
        case MonsterStatus::TIME_WARP:
            uniquePower0 = amount;
            return;

        case MonsterStatus::INVINCIBLE:
        case MonsterStatus::REACTIVE:
        case MonsterStatus::SHARP_HIDE:
            uniquePower1 = amount;
            return;
    }
}

void Monster::setJustApplied(MonsterStatus s, bool value) {
    std::uint64_t mask;
    if (s == MonsterStatus::VULNERABLE) {
        mask = 0x1ULL << 63;
    } else if (s == MonsterStatus::WEAK) {
        mask = 0x1ULL << 62;
    } else if (s == MonsterStatus::RITUAL) {
        mask = 0x1ULL << 61;
    }

    if (value) {
        statusBits |= mask;
    } else {
        statusBits &= ~mask;
    }
}

bool Monster::wasJustApplied(MonsterStatus s) const {
    std::uint64_t mask;
    if (s == MonsterStatus::VULNERABLE) {
        mask = 0x1ULL << 63;
    } else if (s == MonsterStatus::WEAK) {
        mask = 0x1ULL << 62;
    } else if (s == MonsterStatus::RITUAL) {
        mask = 0x1ULL << 61;
    }
    return statusBits & mask;
}

bool Monster::isAlive() const {
    return curHp > 0;
}

bool Monster::isTargetable() const {
    return !isDeadOrEscaped();
}

bool Monster::isDying() const {
    return curHp <= 0;
}

bool Monster::isEscaping() const {
    return isEscapingB;
}

bool Monster::isDeadOrEscaped() const {
    return isDying() || isHalfDead() || isEscaping();
}

bool Monster::isHalfDead() const {
    return halfDead;
}

bool Monster::doesEscapeNext() const {
    return escapeNext;
}

bool Monster::isAttacking() const {
    return isMoveAttack(moveHistory[0]);
}

void Monster::heal(int amount) {
#ifdef sts_asserts
    if (amount < 0) {
        assert (false);
    }
#endif

    curHp = std::min(maxHp, curHp + amount);
}

void Monster::addBlock(int amount) {
    block += amount;
}

void Monster::die(BattleContext &bc) {
    --bc.monsters.monstersAlive;

    if (id == MonsterId::AWAKENED_ONE && !miscInfo) { // is awakened one stage 1 // todo change to status
        halfDead = true;
        removeDebuffs();
        removeStatus<MS::CURIOSITY>();
        cancelPendingMove();
        setMove(MonsterMoveId::AWAKENED_ONE_REBIRTH);
        bc.cardQueue.clear();

    } else {
        // A half-dead Awakened One is about to rebirth, so killing the last OTHER monster must not
        // end the fight (live areMonstersDead treats halfDead as not dead). Darklings still end at
        // monstersAlive == 0: their fight is over exactly when the last one goes down half-dead.
        const bool rebirthPending =
                bc.monsters.monstersAlive == 0 && bc.monsters.hasHalfDeadAwakenedOne();
        if ((bc.monsters.monstersAlive == 0 && !rebirthPending) || hasStatus<MS::MINION_LEADER>()) {
//            bc.cleanCardQueue(); // todo should this really return like this?
            bc.outcome = Outcome::PLAYER_VICTORY;
            return;
        }
    }

    if (hasStatus<MS::SPORE_CLOUD>()) {
        // spore cloud always has a value of 2 in game
        bc.addToTop( Actions::DebuffPlayer(PS::VULNERABLE, 2, bc.turnHasEnded) );

    } else if (hasStatus<MS::REGROW>()) {
        resetAllStatusEffects();
        cancelPendingMove();
        setMove(MMID::DARKLING_REGROW);
        halfDead = true;

    } else if (hasStatus<MS::STASIS>()) {
        returnStasisCard(bc);
    }

    // Spire Shield + Spire Spear surround the player together; killing EITHER drops Surrounded (you
    // can now face the survivor). That both stops the back-attack 1.5x (calculateDamageToPlayer) and
    // re-enables escape, so Smoke Bomb becomes usable -- matching the live game.
    if (id == MonsterId::SPIRE_SHIELD || id == MonsterId::SPIRE_SPEAR) {
        bc.player.removeStatus<PS::SURROUNDED>();
    }

    if (hasStatus<MS::CORPSE_EXPLOSION>()) {
        int damage = maxHp * getStatus<MS::CORPSE_EXPLOSION>();
        bc.addToBot( Actions::DamageAllEnemy(damage) );
    }

    if (bc.player.hasRelic<RelicId::GREMLIN_HORN>()) {
        bc.addToBot( Actions::GainEnergy(1) );
        bc.addToBot( Actions::DrawCards(1) );
    }

    if (bc.player.hasRelic<RelicId::THE_SPECIMEN>()) {
        bc.addToBot( Actions::SetState(InputState::SELECT_ENEMY_THE_SPECIMEN_APPLY_POISON) );
    }
}

void Monster::suicideAction(BattleContext &bc) {
    if (!isAlive()) {
        return;
    }

    --bc.monsters.monstersAlive;
    curHp = 0;
    if (bc.monsters.monstersAlive == 0 && !bc.monsters.hasHalfDeadAwakenedOne()) {
        bc.outcome = Outcome::PLAYER_VICTORY;
    }
}

void Monster::attackedUnblockedHelper(BattleContext &bc, int damage) { // todo, is this supposed to be only damage > 0 ????
    if (bc.player.hasRelic<RelicId::THE_BOOT>() && damage > 0 && damage < 5) {
        damage = 5;
    }

    if (bc.player.hasStatus<PS::ENVENOM>()) {
        bc.addToTop( Actions::DebuffEnemy(MS::POISON, this->idx, bc.player.getStatus<PS::ENVENOM>()) );
    }

    if (hasStatus<MS::INVINCIBLE>()) {
        damage = std::min(damage, getStatus<MS::INVINCIBLE>());
        setStatus<MS::INVINCIBLE>(getStatus<MS::INVINCIBLE>() - damage);

    } else if (hasStatus<MS::PLATED_ARMOR>()) {
        decrementStatus<MS::PLATED_ARMOR>();
        if(!hasStatus<MS::PLATED_ARMOR>() && id == MonsterId::SHELLED_PARASITE) {
            cancelPendingMove();
            setMove(MMID::SHELLED_PARASITE_STUNNED);
        }

    } else if (hasStatus<MS::CURL_UP>()) {
        bc.addToBot(Actions::MonsterGainBlock(this->idx, getStatus<MS::CURL_UP>()) );
        setHasStatus<MS::CURL_UP>(false);

    } else if (hasStatus<MS::FLIGHT>() && damage > 0) {
        auto flight = getStatus<MS::FLIGHT>();
        if (flight == 1) {
            cancelPendingMove();
            setMove(MMID::BYRD_STUNNED);
            setHasStatus<MS::FLIGHT>(false);
        }
        setStatus<MS::FLIGHT>(flight-1);

    } else if (hasStatus<MS::MALLEABLE>() || hasStatus<MS::REACTIVE>()) {
        if (hasStatus<MS::MALLEABLE>()) {
            const auto malleable = getStatus<MS::MALLEABLE>();
            bc.addToBot( Actions::MonsterGainBlock(this->idx, malleable) );
            setStatus<MS::MALLEABLE>(malleable+1);
        }
        if (hasStatus<MS::REACTIVE>()) {
            if (getStatus<MS::REACTIVE>() == 0) {
                setStatus<MS::REACTIVE>(1);
                bc.addToBot( Actions::ReactiveRollMove() );

            } else {
                setStatus<MS::REACTIVE>(getStatus<MS::REACTIVE>()+1);
            }
        }

    } else if (hasStatus<MS::THORNS>()) {
        bc.addToTop( Actions::DamagePlayer(getStatus<MS::THORNS>()) );

    } else if (hasStatus<MS::ASLEEP>()) {
        // lagavulin
        setHasStatus<MS::ASLEEP>(false);
        decrementStatus<MS::METALLICIZE>(8);

    } else if (hasStatus<MS::SHIFTING>()) {
        addDebuff<MS::STRENGTH>(-damage);
        buff<MS::SHACKLED>(damage);
    }

    curHp -= damage;
    if (curHp <= 0) {
        curHp = 0;
        die(bc);
    } else {
        onHpLost(bc, damage);
    }
}

void Monster::attacked(BattleContext &bc, int damage) {
    if (isDeadOrEscaped()) { // these probably shouldn't happen
        std::cerr << bc.seed << " was dead when attacked" << idx << "\n" << bc;
        assert(false);
        return;
    }

    if (damage < 0) {// these probably shouldn't happen
        damage = 0;
    }

    if (hasStatus<MS::INTANGIBLE>()) {
        if (damage > 0) {
            damage = 1;
        }
    }

    if (hasStatus<MS::ANGRY>()) { // onAttacked
        buff<MS::STRENGTH>(getStatus<MS::ANGRY>());
    }

    const bool hadBlock = block > 0;
    const int tempDamage = damage;
    damage -= block;
    block = std::max(0, block - tempDamage);

    if (hadBlock && block == 0 && bc.player.hasRelic<RelicId::HAND_DRILL>()) {
        bc.addToBot(Actions::DebuffEnemy(MS::VULNERABLE, idx, 2, false) );
    }

    if (damage > 0) { // todo can damage be zero???
        attackedUnblockedHelper(bc, damage);
    }
}

void Monster::damageUnblockedHelper(BattleContext &bc, int damage) {

    if (hasStatus<MS::INVINCIBLE>()) {
        damage = std::min(damage, getStatus<MS::INVINCIBLE>());
        setStatus<MS::INVINCIBLE>(getStatus<MS::INVINCIBLE>() - damage);
    }
        if (hasStatus<MS::ASLEEP>()) {
        // lagavulin
        setHasStatus<MS::ASLEEP>(false);
        decrementStatus<MS::METALLICIZE>(8);
    }
    if (hasStatus<MS::SHIFTING>()) {
        addDebuff<MS::STRENGTH>(-damage);
        buff<MS::SHACKLED>(damage);
    }

    curHp = std::max(0, curHp-damage);
    if (curHp == 0) {
        die(bc);
    } else {
        onHpLost(bc, damage);
    }
}

void Monster::damage(BattleContext &bc, int damage) {
    if (isDeadOrEscaped()) { // these probably shouldn't happen
        std::cerr << bc.seed << " was dead when damaged" << idx << "\n" << bc;
        assert(false);
        return;
    }

    if (damage < 0) {
        damage = 0;
    }

    if (hasStatus<MS::INTANGIBLE>()) { // this is probably wrong with potions
        if (damage > 0) {
            damage = 1;
        }
    }

    const bool hadBlock = block > 0;
    const int tempDamage = damage;
    damage -= block;
    block = std::max(0, block-tempDamage);

    if (hadBlock && block == 0 && bc.player.hasRelic<RelicId::HAND_DRILL>()) {
        bc.addToBot(Actions::DebuffEnemy(MS::VULNERABLE, idx, 2, false) );
    }

    if (damage > 0) {
        damageUnblockedHelper(bc, damage);
    } else {
        return;
    }
}

void Monster::onHpLost(BattleContext &bc, int amount) {
    const bool atOrBelowHalf = curHp <= maxHp/2;
    // The forced move overrides below discard any deferred roll (see cancelPendingMove).
    switch (id) {
        case MonsterId::ACID_SLIME_L:
            if (atOrBelowHalf) {
                cancelPendingMove();
                moveHistory[0] = MMID::ACID_SLIME_L_SPLIT;
            }
            break;

        case MonsterId::SLIME_BOSS:
            if (atOrBelowHalf) {
                cancelPendingMove();
                moveHistory[0] = MMID::SLIME_BOSS_SPLIT;
            }
            break;

        case MonsterId::SPIKE_SLIME_L:
            if (atOrBelowHalf) {
                cancelPendingMove();
                moveHistory[0] = MMID::SPIKE_SLIME_L_SPLIT;
            }
            break;

        case MonsterId::THE_GUARDIAN:
            if (hasStatus<MS::MODE_SHIFT>()) {
                const int newModeShiftAmount = getStatus<MS::MODE_SHIFT>() - amount;
                if (newModeShiftAmount <= 0) {
                    removeStatus<MS::MODE_SHIFT>();
                    cancelPendingMove();
                    setMove(MMID::THE_GUARDIAN_DEFENSIVE_MODE);
                    bc.addToBot( Actions::MonsterGainBlock(idx, 20) );
                } else {
                    setStatus<MS::MODE_SHIFT>(newModeShiftAmount);
                }
            }
            break;

        default:
            break;
    }
}

void Monster::removeDebuffs() {
    if (getStatus<MS::STRENGTH>() < 0) {
        setStatus<MS::STRENGTH>(0);
    }

    removeStatus<MS::BLOCK_RETURN>();
    removeStatus<MS::CHOKED>();
    removeStatus<MS::CORPSE_EXPLOSION>();
    removeStatus<MS::LOCK_ON>();
    removeStatus<MS::MARK>();
    removeStatus<MS::POISON>();
    removeStatus<MS::SHACKLED>();
    removeStatus<MS::VULNERABLE>();
    removeStatus<MS::WEAK>();
}

void Monster::resetAllStatusEffects() {
    statusBits = 0;
    setStatus<MS::STRENGTH>(0);
    block = 0;
}

// this is calculated at the player when the damage occurs in game, consider testing whether there are any scenarios when it can't be done before
int Monster::calculateDamageToPlayer(const BattleContext &bc, int baseDamage) const {
    const auto &p = bc.player;
    auto damage = static_cast<float>(baseDamage + getStatus<MS::STRENGTH>());

    if (p.hasStatus<PS::SURROUNDED>()) { // todo this is probably wrong
        const bool facingSelf = p.lastTargetedMonster == idx || bc.monsters.arr[p.lastTargetedMonster].isDeadOrEscaped();
        if (!facingSelf) {
            damage *= 1.5;
        }
    }

    if (hasStatus<MS::WEAK>()) {
        if (p.hasRelic<RelicId::PAPER_KRANE>()) {
            damage *= 0.6f;
        } else {
            damage *= 0.75f;
        }
    }

    if (p.hasStatus<PS::VULNERABLE>()) {
        if (p.hasRelic<RelicId::ODD_MUSHROOM>()) {
            damage *= 1.25f;
        } else {
            damage *= 1.5f;
        }
    }

    if (p.stance == Stance::WRATH) {
        damage *= 2;
    }

    // apply backIdx attack for spire guard elites

    if (p.hasStatus<PS::INTANGIBLE>()) {
        damage = std::min(damage, static_cast<float>(1));
    }

    return std::max(static_cast<int>(std::floor(damage)), 0);
}

void Monster::attackPlayerHelper(BattleContext &bc, int baseDamage, int times) {
    const int damage = calculateDamageToPlayer(bc, baseDamage);

    if (times > 30) {
        std::cout << "attack times was " << times << ", limiting to 30\n";
        times = 30;
    }

    for (int i = 0; i < times; i++) {
        bc.addToBot(Actions::AttackPlayer(idx, damage));
    }
}

bool Monster::firstTurn() const {
    return moveHistory[0] == MMID::INVALID;
}

bool Monster::lastMove(MMID moveId) const {
    return moveHistory[0] == moveId;
}

bool Monster::lastMoveBefore(MMID moveId) const {
    return moveHistory[1] == moveId;
}

bool Monster::lastTwoMoves(MMID moveId) const {
    return moveHistory[0] == moveId && moveHistory[1] == moveId;
}

bool Monster::eitherLastTwo(MonsterMoveId moveId) const {
    return moveHistory[0] == moveId || moveHistory[1] == moveId;
}

void Monster::rollMove(BattleContext &bc) {
    // Runic Dome: the player can't see intents, so the roll's rng draws are deferred until the
    // move first becomes observable (materializePendingMove). The volatile inputs are captured
    // now, at the real game's roll time, which keeps the deferred roll's distribution exactly
    // equal to an immediate one.
    if (bc.intentsHidden) {
        rollInputs = captureRollInputs(*this, bc);
        if (pendingMoveRolls < 255) {
            ++pendingMoveRolls;
        }
        return;
    }
    rollMoveFromInputs(bc, captureRollInputs(*this, bc));
}

namespace {
    // sts-bot (exact solver): lists every sequence of outcomes of the random calls a move choice
    // makes after its roll (Jaw Worm's coin, say), with their probabilities.
    struct MoveProbe final : RandomChooser {
        struct Call {
            int chosen;
            int count;
        };
        std::vector<Call> path;
        int depth = 0;
        double prob = 1.0;
        bool failed = false;

        void start() {
            path.clear();
            depth = 0;
            prob = 1.0;
            failed = false;
        }
        // The option of the current call (of `count`, option i with probability w(i)).
        template <class W>
        int take(int count, W &&w) {
            if (count <= 1) {
                return 0;
            }
            if (depth == static_cast<int>(path.size())) {
                path.push_back(Call{0, count});
            } else if (path[static_cast<std::size_t>(depth)].count != count) {
                failed = true;
            }
            const int i = std::min(path[static_cast<std::size_t>(depth)].chosen, count - 1);
            ++depth;
            prob *= w(i);
            return i;
        }
        bool next() {
            path.resize(static_cast<std::size_t>(depth));
            while (!path.empty() && path.back().chosen + 1 >= path.back().count) {
                path.pop_back();
            }
            if (path.empty()) {
                return false;
            }
            ++path.back().chosen;
            depth = 0;
            prob = 1.0;
            return true;
        }
        int choose(int n) override {
            return take(n, [n](int) { return 1.0 / n; });
        }
        int chooseCard(const CardInstance *, int n) override {
            return choose(n);
        }
        bool chooseBool(float chance) override {
            const double c = std::clamp(static_cast<double>(chance), 0.0, 1.0);
            return take(2, [c](int i) { return i == 0 ? c : 1.0 - c; }) == 0;
        }
        void unlisted() override {
            failed = true;
        }
    };

    struct MoveOutcome {
        double prob;
        MMID move;
        int data;
        bool operator==(const MoveOutcome &) const = default;
    };

    // The groups of one roll, cached by everything the move choice can read: the monster, its
    // roll inputs and the fight's modifiers. Empty `first`: the choice cannot be listed.
    struct RollGroups {
        std::vector<int> first;
        std::vector<double> weight;
    };
    struct RollKey {
        std::uint64_t a, b;
        bool operator==(const RollKey &) const = default;
    };
    struct RollKeyHash {
        std::size_t operator()(const RollKey &k) const { return static_cast<std::size_t>(k.a); }
    };

    template <class T>
    void hashBytes(std::uint64_t &a, std::uint64_t &b, const T &obj) {
        T copy = obj;
#if defined(__has_builtin)
#if __has_builtin(__builtin_clear_padding)
        __builtin_clear_padding(&copy);    // equal monsters hash alike (else only cache misses)
#endif
#endif
        const auto *p = reinterpret_cast<const unsigned char *>(&copy);
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            a = (a ^ p[i]) * 0x100000001b3ULL;
            b = (b + p[i]) * 0x9e3779b97f4a7c15ULL;
            b ^= b >> 31;
        }
    }
}

int Monster::groupedRoll(BattleContext &bc, const MonsterRollInputs &in) const {
    // sts-bot (exact solver, bot/ExactSolver.h): the 100 rolls grouped by what they lead to, so
    // the chooser lists a few groups instead of 100 values. A roll leads to the moves its choice
    // gives, with their probabilities over the choice's own random calls (listed by MoveProbe with
    // the solver's chooser off); rolls that lead to the same are one group, and the chooser then
    // lists the representative roll's own calls as usual. A choice whose calls cannot be listed
    // is rolled as usual.
    constexpr int MAX_PROBE_RUNS = 256;
    thread_local std::unordered_map<RollKey, RollGroups, RollKeyHash> cache;
    RollKey key{0xcbf29ce484222325ULL, 0x84222325cbf29ce4ULL};
    hashBytes(key.a, key.b, *this);
    hashBytes(key.a, key.b, in);
    hashBytes(key.a, key.b, bc.ascensionFlags);
    hashBytes(key.a, key.b, bc.enemyStrength);
    if (const auto it = cache.find(key); it != cache.end()) {
        if (it->second.first.empty()) {
            return bc.rng.random(99);
        }
        ++bc.rng.counter;
        const auto &w = it->second.weight;
        return it->second.first[static_cast<std::size_t>(bc.rng.chooser->chooseWeighted(w.data(), static_cast<int>(w.size())))];
    }
    if (cache.size() > 200000) {
        cache.clear();
    }
    std::vector<std::vector<MoveOutcome>> groups;
    std::vector<int> first;
    std::vector<double> weight;
    MoveProbe probe;
    std::vector<MoveOutcome> sig;
    for (int r = 0; r < 100; ++r) {
        sig.clear();
        probe.start();
        do {
            const Random saved = bc.rng;
            bc.rng.chooser = &probe;
            int misc = in.miscInfo;
            const MMID m = getMoveForRoll(bc, in, misc, r);
            bc.rng = saved;
            sig.push_back(MoveOutcome{probe.prob, m, misc});
        } while (!probe.failed && static_cast<int>(sig.size()) <= MAX_PROBE_RUNS && probe.next());
        if (probe.failed || static_cast<int>(sig.size()) > MAX_PROBE_RUNS) {
            cache.emplace(key, RollGroups{});
            return bc.rng.random(99);
        }
        // The roll leads to each move with the summed probability of the runs that give it.
        std::sort(sig.begin(), sig.end(), [](const MoveOutcome &x, const MoveOutcome &y) {
            return x.move != y.move ? x.move < y.move : x.data < y.data;
        });
        std::size_t n = 0;
        for (std::size_t i = 0; i < sig.size(); ++i) {
            if (n > 0 && sig[n - 1].move == sig[i].move && sig[n - 1].data == sig[i].data) {
                sig[n - 1].prob += sig[i].prob;
            } else {
                sig[n++] = sig[i];
            }
        }
        sig.resize(n);
        for (auto &o : sig) {
            o.prob = std::round(o.prob * 1e9) / 1e9;    // sums in another order must still match
        }
        std::size_t g = 0;
        while (g < groups.size() && groups[g] != sig) {
            ++g;
        }
        if (g == groups.size()) {
            groups.push_back(sig);
            first.push_back(r);
            weight.push_back(0.0);
        }
        weight[g] += 0.01;
    }
    ++bc.rng.counter;
    const int g = bc.rng.chooser->chooseWeighted(weight.data(), static_cast<int>(weight.size()));
    const int roll = first[static_cast<std::size_t>(g)];
    cache.emplace(key, RollGroups{std::move(first), std::move(weight)});
    return roll;
}

void Monster::rollMoveFromInputs(BattleContext &bc, const MonsterRollInputs &in) {
    auto miscInfoCopy = in.miscInfo;

    const int roll = bc.rng.chooser != nullptr && bc.rng.chooser->groupsOutcomes() ? groupedRoll(bc, in)
                                                                                   : bc.rng.random(99);
    const auto move = getMoveForRoll(bc, in, miscInfoCopy, roll);

    miscInfo = miscInfoCopy;
    setMove(move);
}

void Monster::materializePendingMove(BattleContext &bc) {
    // Replays deferred rolls in order; moveHistory and miscInfo evolve through the chain exactly
    // as immediate rolls would have. Consumes rng, so inside the search this point becomes the
    // chance event for the hidden intent.
    int n = pendingMoveRolls;
    pendingMoveRolls = 0;
    MonsterRollInputs in = rollInputs;
    rollInputs = MonsterRollInputs{};
    for (int i = 0; i < n; ++i) {
        rollMoveFromInputs(bc, in);
        in.miscInfo = miscInfo;  // later chained rolls see the evolved value
    }
}

void Monster::cancelPendingMove() {
    // A forced move override (stun, slime split, Guardian mode shift, rebirth/regrow) discards
    // any deferred roll rather than evaluating it. This matches the real game exactly because
    // the overridden roll is unobservable there: splits overwrite the move without shifting and
    // remove the monster; for setMove overrides the rolled move would sit in moveHistory[1] for
    // exactly one subsequent roll, and every slot-1 read those monsters make (lastTwoMoves) is
    // masked by the override move occupying slot 0. No override-able monster's roll mutates
    // miscInfo (only Book of Stabbing / Gremlin Wizard / Champ do). verify_intent's override
    // cases test this; revisit if an override-able monster gains a lastMoveBefore/eitherLastTwo
    // check or a roll-time miscInfo write.
    pendingMoveRolls = 0;
    rollInputs = MonsterRollInputs{};
}

MonsterRollInputs Monster::captureRollInputs(const Monster &m, const BattleContext &bc) {
    MonsterRollInputs in;
    in.curHp = static_cast<std::int16_t>(m.curHp);
    in.maxHp = static_cast<std::int16_t>(m.maxHp);
    in.miscInfo = m.miscInfo;
    const auto &knight = bc.monsters.arr[0];
    in.knightCurHp = static_cast<std::int16_t>(knight.curHp);
    in.knightMaxHp = static_cast<std::int16_t>(knight.maxHp);
    in.knightAlive = knight.isAlive();
    in.monsterTurnNumber = static_cast<std::int16_t>(bc.getMonsterTurnNumber());
    in.aliveCount = static_cast<std::int8_t>(bc.monsters.getAliveCount());
    in.monstersAlive = static_cast<std::int8_t>(bc.monsters.monstersAlive);
    in.playerConstricted = bc.player.hasStatus<PS::CONSTRICTED>();
    in.asleep = m.hasStatus<MS::ASLEEP>();
    in.halfDead = m.halfDead;
    return in;
}

void Monster::setMove(MMID moveId) {
    moveHistory[1] = moveHistory[0];
    moveHistory[0] = moveId;
}

bool Monster::operator==(const Monster &rhs) const {
    return idx == rhs.idx &&
           id == rhs.id &&
           curHp == rhs.curHp &&
           maxHp == rhs.maxHp &&
           block == rhs.block &&
           statusBits == rhs.statusBits &&
           strength == rhs.strength &&
           artifact == rhs.artifact &&
           blockReturn == rhs.blockReturn &&
           choked == rhs.choked &&
           corpseExplosion == rhs.corpseExplosion &&
           lockOn == rhs.lockOn &&
           mark == rhs.mark &&
           metallicize == rhs.metallicize &&
           platedArmor == rhs.platedArmor &&
           poison == rhs.poison &&
           regen == rhs.regen &&
           shackled == rhs.shackled &&
           vulnerable == rhs.vulnerable &&
           weak == rhs.weak &&
           uniquePower0 == rhs.uniquePower0 &&
           uniquePower1 == rhs.uniquePower1 &&
           halfDead == rhs.halfDead &&
           escapeNext == rhs.escapeNext &&
           isEscapingB == rhs.isEscapingB &&
           moveHistory[0] == rhs.moveHistory[0] &&
           moveHistory[1] == rhs.moveHistory[1] &&
           pendingMoveRolls == rhs.pendingMoveRolls &&
           rollInputs == rhs.rollInputs &&
           miscInfo == rhs.miscInfo;
}

namespace sts {

    std::ostream& printIfHaveStatus(std::ostream &os, const Monster &m, MonsterStatus s, bool &havePrint) {
        if (!m.getStatusInternal(s)) {
            return os;
        }

        if (havePrint) {
            os << ", ";
        }
        havePrint = true;

        os << '(' << enemyStatusStrings[(int)s];
        if (!isBooleanPower(s)) {
            os << "," << m.getStatusInternal(s);
        }
        os << ")";
        return os;
    }



    std::ostream &operator<<(std::ostream &os, const Monster &m) {
        os << "{";
        os << m.idx << " " << sts::monsterIdStrings[(int) m.id]
           << " hp:(" << m.curHp << "/" << m.maxHp << ")"
           << " block:(" << m.block << ") statusEffects:{";

        bool havePrint = false;
        printIfHaveStatus(os, m, MS::STRENGTH, havePrint);
        for (int i = static_cast<int>(MS::ARTIFACT); i <= static_cast<int>(MS::STASIS); ++i) {
            auto s = static_cast<MS>(i);
            if (s != MonsterStatus::STRENGTH) {
                printIfHaveStatus(os, m, s, havePrint);
            }
        }
        os << "}";

        os << " halfDead: " << m.halfDead
           << ", moveHistory: { " << monsterMoveStrings[(int) m.moveHistory[0]] << ", " << monsterMoveStrings[(int) m.moveHistory[1]] << "}"
           << " miscInfo: " << m.miscInfo << " uniquePower0: " << m.uniquePower0 << " uniquePower1: " << m.uniquePower1
            << "}";
        return os;
    }

}
