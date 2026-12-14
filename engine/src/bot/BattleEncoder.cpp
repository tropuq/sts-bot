// sts-bot code, not part of Ziegler's fork (see NOTICE.md).

#include "bot/BattleEncoder.h"

#include <algorithm>
#include <bit>
#include <cstring>

#include "constants/Rooms.h"
#include "game/GameContext.h"

using namespace sts;
using namespace sts::bot;

namespace {

    constexpr int N_PLAYER_STATUS = static_cast<int>(PlayerStatus::THE_BOMB) + 1;
    constexpr int N_MONSTER_STATUS = static_cast<int>(MonsterStatus::INVALID);

    // Player floats, section by section (offsets into the row).
    constexpr int PF_BASE = 0;                                // 10
    constexpr int PF_STATUS = PF_BASE + 10;                   // one per PlayerStatus
    constexpr int PF_COUNTERS = PF_STATUS + N_PLAYER_STATUS;  // 20
    constexpr int PF_BATTLE = PF_COUNTERS + 20;               // 12
    constexpr int PF_FLAGS = PF_BATTLE + 12;                  // 7
    constexpr int PF_ASC = PF_FLAGS + 7;                      // 20
    constexpr int PF_ROOM = PF_ASC + 20;                      // 4
    static_assert(PF_ROOM + 4 == PLAYER_FLOATS, "player float layout");

    constexpr int MF_STATUS = 18;
    static_assert(MF_STATUS + N_MONSTER_STATUS == MONSTER_FLOATS, "monster float layout");

    constexpr int N_RELICS = static_cast<int>(RelicId::INVALID);
    static_assert(N_RELICS > 128 && N_RELICS <= 192, "relic id layout");

    // The player's statuses into a zeroed row. Four of them are fields. The others are set bits:
    // boolean powers only there, valued ones also in the map. Only the set bits are visited.
    void encodePlayerStatuses(const Player &p, float *out) {
        static_assert(N_PLAYER_STATUS > 64 && N_PLAYER_STATUS <= 96, "player status bit layout");
        std::uint64_t words[2] = {p.statusBits0 & ~1ULL,  // status 0 is INVALID
                                  p.statusBits1 & ((1ULL << (N_PLAYER_STATUS - 64)) - 1)};
        for (const auto [s, value] : {std::pair{PS::ARTIFACT, p.artifact}, std::pair{PS::DEXTERITY, p.dexterity},
                                      std::pair{PS::FOCUS, p.focus}, std::pair{PS::STRENGTH, p.strength}}) {
            const int i = static_cast<int>(s);
            out[i] = static_cast<float>(value);
            words[i / 64] &= ~(1ULL << (i % 64));
        }
        for (int w = 0; w < 2; ++w) {
            for (std::uint64_t bits = words[w]; bits; bits &= bits - 1) {
                const int i = 64 * w + std::countr_zero(bits);
                const auto st = static_cast<PlayerStatus>(i);
                out[i] = p.statusMap.contains(st) ? static_cast<float>(p.statusMap.at(st)) : 1.f;
            }
        }
    }

    struct CardWriter {
        std::int16_t *out;
        int count = 0;
        int dropped = 0;

        void put(const CardInstance &c, Pile pile, int position, bool inHand) {
            if (c.id == CardId::INVALID) {
                return;
            }
            if (count >= MAX_CARDS) {
                ++dropped;
                return;
            }
            std::int16_t *f = out + count * CARD_FIELDS;
            const int cost = inHand ? c.costForTurn : c.cost;
            f[0] = static_cast<std::int16_t>(c.id);
            f[1] = static_cast<std::int16_t>(std::clamp(c.getUpgradeCount(), 0, 99));
            f[2] = static_cast<std::int16_t>(pile);
            f[3] = static_cast<std::int16_t>(std::clamp(cost + 2, 0, 15));
            f[4] = static_cast<std::int16_t>((c.retain ? 1 : 0) | (c.freeToPlayOnce ? 2 : 0) | (c.isEthereal() ? 4 : 0));
            f[5] = c.specialData;
            f[6] = static_cast<std::int16_t>(position);
            ++count;
        }
    };

    void encodeCards(const BattleContext &bc, std::int16_t *out) {
        CardWriter w{out};
        const auto &cm = bc.cards;
        for (int i = 0; i < cm.cardsInHand; ++i) {
            w.put(cm.hand[i], Pile::HAND, 0, true);
        }
        for (const auto &c : cm.stasisCards) {
            w.put(c, Pile::STASIS, 0, false);
        }
        // Draw pile: [0, B) known bottom (index 0 drawn last), [B, size - K) unknown, [size - K, size)
        // known top (back drawn first). Positions count from the end they are drawn from.
        const auto &draw = cm.drawPile;
        const int size = draw.size();
        const int top = draw.knownCount();
        const int bottom = draw.knownBottom();
        for (int i = size - 1; i >= size - top; --i) {
            w.put(draw[i], Pile::DRAW_TOP, size - i, false);
        }
        for (int i = 0; i < bottom; ++i) {
            w.put(draw[i], Pile::DRAW_BOTTOM, i + 1, false);
        }
        for (int i = bottom; i < size - top; ++i) {
            w.put(draw[i], Pile::DRAW_UNKNOWN, 0, false);
        }
        for (const auto &c : cm.discardPile) {
            w.put(c, Pile::DISCARD, 0, false);
        }
        for (const auto &c : cm.exhaustPile) {
            w.put(c, Pile::EXHAUST, 0, false);
        }
    }

    bool intentKnown(const BattleContext &bc, const Monster &m) {
        return !bc.intentsHidden && m.pendingMoveRolls == 0;
    }

    // Damage the intent shows in game: per hit after the monster's and the player's modifiers.
    DamageInfo shownDamage(const BattleContext &bc, const Monster &m) {
        if (m.isDeadOrEscaped() || !intentKnown(bc, m) || !m.isAttacking()) {
            return {0, 0};
        }
        const DamageInfo base = m.getMoveBaseDamage(bc);
        if (base.damage <= 0 || base.attackCount <= 0) {
            return {0, 0};
        }
        return {std::max(0, m.calculateDamageToPlayer(bc, base.damage)), base.attackCount};
    }

    std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
        v *= 0x87c37b91114253d5ULL;
        v = (v << 31) | (v >> 33);
        v *= 0x4cf5ad432745937fULL;
        h ^= v;
        h = (h << 27) | (h >> 37);
        return h * 5 + 0x52dce729ULL;
    }

    // Four lanes, each taking every fourth 8-byte word, so their multiplications overlap; folded
    // at the end, then the last words, the tail bytes and the length.
    std::uint64_t hashBytes(std::uint64_t h, const void *data, std::size_t len) {
        const auto *p = static_cast<const unsigned char *>(data);
        std::uint64_t l1 = h ^ 0x6a09e667f3bcc909ULL, l2 = h ^ 0xbb67ae8584caa73bULL, l3 = h ^ 0x3c6ef372fe94f82bULL;
        std::size_t i = 0;
        for (; i + 32 <= len; i += 32) {
            std::uint64_t v[4];
            std::memcpy(v, p + i, 32);
            h = mix(h, v[0]);
            l1 = mix(l1, v[1]);
            l2 = mix(l2, v[2]);
            l3 = mix(l3, v[3]);
        }
        h = mix(mix(mix(h, l1), l2), l3);
        for (; i + 8 <= len; i += 8) {
            std::uint64_t v;
            std::memcpy(&v, p + i, 8);
            h = mix(h, v);
        }
        std::uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        return mix(h, tail ^ (static_cast<std::uint64_t>(len) << 56));
    }

    std::vector<std::string> makePlayerNames() {
        std::vector<std::string> n = {"hp", "max_hp", "hp_frac", "block", "energy", "energy_per_turn",
                                      "draw_per_turn", "strength", "dexterity", "artifact"};
        for (int s = 0; s < N_PLAYER_STATUS; ++s) {
            n.emplace_back(std::string("status:") + playerStatusEnumStrings[s]);
        }
        for (const char *x : {"pen_nib", "nunchaku", "incense_burner", "happy_flower", "ink_bottle",
                              "inserter", "sundial", "necronomicon_used", "combust_hp_loss",
                              "cards_played_turn", "attacks_played_turn", "skills_played_turn",
                              "cards_discarded_turn", "times_damaged", "bomb1", "bomb2", "bomb3",
                              "pellets_attack", "pellets_skill", "pellets_power"}) {
            n.emplace_back(x);
        }
        for (const char *x : {"turn", "potion_count", "potion_capacity", "hand_size", "draw_size",
                              "draw_unknown", "discard_size", "exhaust_size", "incoming_damage",
                              "unblocked_damage", "monsters_alive", "monster_turn"}) {
            n.emplace_back(x);
        }
        for (const char *x : {"ending_turn", "card_select", "intents_hidden", "act", "floor",
                              "ascension", "alpha"}) {
            n.emplace_back(x);
        }
        for (int a = 1; a <= 20; ++a) {
            n.emplace_back("asc_" + std::to_string(a));
        }
        for (const char *x : {"room_monster", "room_elite", "room_boss", "room_event"}) {
            n.emplace_back(x);
        }
        return n;
    }

    std::vector<std::string> makeMonsterNames() {
        std::vector<std::string> n = {"present", "alive", "hp", "max_hp", "hp_frac", "block",
                                      "intent_damage", "intent_hits", "intent_total", "attacking",
                                      "intent_known", "escaping", "half_dead", "targetable", "dying",
                                      "misc", "unique0", "unique1"};
        for (int s = 0; s < N_MONSTER_STATUS; ++s) {
            n.emplace_back(std::string("status:") + enemyStatusStrings[s]);
        }
        return n;
    }
}

void EncodedBatch::reserve(int rows) {
    if (rows <= capacity) {
        return;
    }
    cards.grow(n, rows);
    monsterIds.grow(n, rows);
    monsterFloats.grow(n, rows);
    relics.grow(n, rows);
    potions.grow(n, rows);
    context.grow(n, rows);
    playerFloats.grow(n, rows);
    capacity = rows;
}

void EncodedBatch::resize(int rows) {
    reserve(rows);
    n = rows;
    const auto r = static_cast<std::size_t>(rows);
    std::fill_n(cards.data(), r * MAX_CARDS * CARD_FIELDS, 0);
    std::fill_n(monsterIds.data(), r * MAX_MONSTERS * MONSTER_IDS, 0);
    std::fill_n(monsterFloats.data(), r * MAX_MONSTERS * MONSTER_FLOATS, 0.f);
    std::fill_n(relics.data(), r * MAX_RELICS, 0);
    std::fill_n(potions.data(), r * MAX_POTIONS, 0);
    std::fill_n(context.data(), r * CONTEXT_IDS, 0);
    std::fill_n(playerFloats.data(), r * PLAYER_FLOATS, 0.f);
}

int EncodedBatch::addRow() {
    if (n == capacity) {
        reserve(std::max(64, 2 * capacity));
    }
    return n++;
}

int EncodedBatch::cardsUsed(int row) const {
    const std::int16_t *c = cards.data() + static_cast<std::size_t>(row) * MAX_CARDS * CARD_FIELDS;
    int used = 0;
    while (used < MAX_CARDS && c[used * CARD_FIELDS] != 0) {
        ++used;
    }
    return used;
}

void sts::bot::encodeBattle(const BattleContext &bc, const EncodeOptions &opt, EncodedBatch &out, int row) {
    std::int16_t *cards = out.cards.data() + static_cast<std::size_t>(row) * MAX_CARDS * CARD_FIELDS;
    std::int16_t *mids = out.monsterIds.data() + static_cast<std::size_t>(row) * MAX_MONSTERS * MONSTER_IDS;
    float *mf = out.monsterFloats.data() + static_cast<std::size_t>(row) * MAX_MONSTERS * MONSTER_FLOATS;
    std::int16_t *relics = out.relics.data() + static_cast<std::size_t>(row) * MAX_RELICS;
    std::int16_t *potions = out.potions.data() + static_cast<std::size_t>(row) * MAX_POTIONS;
    std::int16_t *ctx = out.context.data() + static_cast<std::size_t>(row) * CONTEXT_IDS;
    float *pf = out.playerFloats.data() + static_cast<std::size_t>(row) * PLAYER_FLOATS;

    std::fill(cards, cards + MAX_CARDS * CARD_FIELDS, 0);
    std::fill(mids, mids + MAX_MONSTERS * MONSTER_IDS, 0);
    std::fill(mf, mf + MAX_MONSTERS * MONSTER_FLOATS, 0.f);
    std::fill(relics, relics + MAX_RELICS, 0);
    std::fill(potions, potions + MAX_POTIONS, 0);
    std::fill(ctx, ctx + CONTEXT_IDS, 0);
    std::fill(pf, pf + PLAYER_FLOATS, 0.f);

    encodeCards(bc, cards);

    // Monsters.
    int incoming = 0;
    int alive = 0;
    for (int i = 0; i < std::min(bc.monsters.monsterCount, MAX_MONSTERS); ++i) {
        const Monster &m = bc.monsters.arr[i];
        if (m.id == MonsterId::INVALID) {
            continue;
        }
        const bool dead = m.isDeadOrEscaped();
        const bool known = intentKnown(bc, m);
        const DamageInfo dmg = shownDamage(bc, m);
        std::int16_t *id = mids + i * MONSTER_IDS;
        id[0] = static_cast<std::int16_t>(m.id);
        id[1] = static_cast<std::int16_t>(dead ? 0 : (known ? static_cast<int>(m.moveHistory[0]) : MOVE_UNKNOWN));
        id[2] = static_cast<std::int16_t>(m.moveHistory[1]);
        float *f = mf + i * MONSTER_FLOATS;
        f[0] = 1.f;
        f[1] = dead ? 0.f : 1.f;
        f[2] = static_cast<float>(m.curHp);
        f[3] = static_cast<float>(m.maxHp);
        f[4] = m.maxHp > 0 ? static_cast<float>(m.curHp) / static_cast<float>(m.maxHp) : 0.f;
        f[5] = static_cast<float>(m.block);
        f[6] = static_cast<float>(dmg.damage);
        f[7] = static_cast<float>(dmg.attackCount);
        f[8] = static_cast<float>(dmg.damage * dmg.attackCount);
        f[9] = (!dead && known && m.isAttacking()) ? 1.f : 0.f;
        f[10] = known ? 1.f : 0.f;
        f[11] = (m.isEscaping() || m.doesEscapeNext()) ? 1.f : 0.f;
        f[12] = m.isHalfDead() ? 1.f : 0.f;
        f[13] = m.isTargetable() ? 1.f : 0.f;
        f[14] = m.isDying() ? 1.f : 0.f;
        f[15] = static_cast<float>(m.miscInfo);
        f[16] = static_cast<float>(m.uniquePower0);
        f[17] = static_cast<float>(m.uniquePower1);
        // Strength is a field; the other statuses are 0 unless their bit is set.
        constexpr int strength = static_cast<int>(MonsterStatus::STRENGTH);
        f[MF_STATUS + strength] = static_cast<float>(m.strength);
        for (std::uint64_t bits = m.statusBits & ((1ULL << N_MONSTER_STATUS) - 1) & ~(1ULL << strength);
             bits; bits &= bits - 1) {
            const int st = std::countr_zero(bits);
            f[MF_STATUS + st] = static_cast<float>(m.getStatusInternal(static_cast<MonsterStatus>(st)));
        }
        if (!dead) {
            ++alive;
            incoming += dmg.damage * dmg.attackCount;
        }
    }

    // Relics the player holds, as ids + 1, in id order: those a battle keeps (ids below 128,
    // relicBits0 and relicBits1) and the others from the run (relicBits2 of the GameContext).
    // Version 1 asked hasRelicRuntime for every id up to INVALID, which for an id from 128 on
    // shifts by id - 64 >= 64: x86 takes the shift modulo 64, so relic id - 64 showed up a second
    // time as id, and the relics from 128 on never did. A version-1 network loads with the two
    // embedding rows of such a relic added up (stsbot.nn.battle_net, PLAN.md 14.2).
    int nr = 0;
    const GameContext *gc = bc.gameContext;
    const std::uint64_t relicWords[3] = {bc.player.relicBits0, bc.player.relicBits1,
                                         gc ? gc->relics.relicBits2 & ((1ULL << (N_RELICS - 128)) - 1) : 0};
    for (int w = 0; w < 3 && nr < MAX_RELICS; ++w) {
        for (std::uint64_t bits = relicWords[w]; bits && nr < MAX_RELICS; bits &= bits - 1) {
            relics[nr++] = static_cast<std::int16_t>(64 * w + std::countr_zero(bits) + 1);
        }
    }

    // Potion slots: the raw Potion value (EMPTY_POTION_SLOT for an empty slot), 0 past capacity.
    for (int i = 0; i < std::min(bc.potionCapacity, MAX_POTIONS); ++i) {
        potions[i] = static_cast<std::int16_t>(bc.potions[i]);
    }

    const Room room = gc ? gc->curRoom : Room::INVALID;
    ctx[0] = static_cast<std::int16_t>(bc.encounter);
    ctx[1] = static_cast<std::int16_t>(static_cast<int>(room) + 1);
    ctx[2] = static_cast<std::int16_t>(gc ? gc->act : 0);

    const Player &p = bc.player;
    pf[PF_BASE + 0] = static_cast<float>(p.curHp);
    pf[PF_BASE + 1] = static_cast<float>(p.maxHp);
    pf[PF_BASE + 2] = p.maxHp > 0 ? static_cast<float>(p.curHp) / static_cast<float>(p.maxHp) : 0.f;
    pf[PF_BASE + 3] = static_cast<float>(p.block);
    pf[PF_BASE + 4] = static_cast<float>(p.energy);
    pf[PF_BASE + 5] = static_cast<float>(p.energyPerTurn);
    pf[PF_BASE + 6] = static_cast<float>(p.cardDrawPerTurn);
    pf[PF_BASE + 7] = static_cast<float>(p.strength);
    pf[PF_BASE + 8] = static_cast<float>(p.dexterity);
    pf[PF_BASE + 9] = static_cast<float>(p.artifact);
    encodePlayerStatuses(p, pf + PF_STATUS);
    const float counters[20] = {
            static_cast<float>(p.penNibCounter), static_cast<float>(p.nunchakuCounter),
            static_cast<float>(p.incenseBurnerCounter), static_cast<float>(p.happyFlowerCounter),
            static_cast<float>(p.inkBottleCounter), static_cast<float>(p.inserterCounter),
            static_cast<float>(p.sundialCounter), p.haveUsedNecronomiconThisTurn ? 1.f : 0.f,
            static_cast<float>(p.combustHpLoss), static_cast<float>(p.cardsPlayedThisTurn),
            static_cast<float>(p.attacksPlayedThisTurn), static_cast<float>(p.skillsPlayedThisTurn),
            static_cast<float>(p.cardsDiscardedThisTurn), static_cast<float>(p.timesDamagedThisCombat),
            static_cast<float>(p.bomb1), static_cast<float>(p.bomb2), static_cast<float>(p.bomb3),
            p.orangePelletsCardTypesPlayed.test(0) ? 1.f : 0.f,
            p.orangePelletsCardTypesPlayed.test(1) ? 1.f : 0.f,
            p.orangePelletsCardTypesPlayed.test(2) ? 1.f : 0.f,
    };
    std::copy(counters, counters + 20, pf + PF_COUNTERS);

    const auto &draw = bc.cards.drawPile;
    const float battle[12] = {
            static_cast<float>(bc.turn), static_cast<float>(bc.potionCount),
            static_cast<float>(bc.potionCapacity), static_cast<float>(bc.cards.cardsInHand),
            static_cast<float>(draw.size()),
            static_cast<float>(draw.size() - draw.knownCount() - draw.knownBottom()),
            static_cast<float>(bc.cards.discardPile.size()), static_cast<float>(bc.cards.exhaustPile.size()),
            static_cast<float>(incoming), static_cast<float>(std::max(0, incoming - p.block)),
            static_cast<float>(alive), static_cast<float>(bc.getMonsterTurnNumber()),
    };
    std::copy(battle, battle + 12, pf + PF_BATTLE);

    pf[PF_FLAGS + 0] = opt.endingTurn ? 1.f : 0.f;
    pf[PF_FLAGS + 1] = bc.inputState == InputState::CARD_SELECT ? 1.f : 0.f;
    pf[PF_FLAGS + 2] = bc.intentsHidden ? 1.f : 0.f;
    pf[PF_FLAGS + 3] = static_cast<float>(gc ? gc->act : 0);
    pf[PF_FLAGS + 4] = static_cast<float>(bc.floorNum);
    pf[PF_FLAGS + 5] = static_cast<float>(bc.ascension);
    pf[PF_FLAGS + 6] = static_cast<float>(bc.enemyStrength);
    for (int a = 1; a <= 20; ++a) {
        pf[PF_ASC + a - 1] = bc.ascension >= a ? 1.f : 0.f;
    }
    pf[PF_ROOM + 0] = room == Room::MONSTER ? 1.f : 0.f;
    pf[PF_ROOM + 1] = room == Room::ELITE ? 1.f : 0.f;
    pf[PF_ROOM + 2] = room == Room::BOSS ? 1.f : 0.f;
    pf[PF_ROOM + 3] = room == Room::EVENT ? 1.f : 0.f;
}

std::uint64_t sts::bot::hashRow(const EncodedBatch &b, int row) {
    // The encoder zeroes the row before it writes, packs the cards at the front (a card id is never
    // 0) and writes a monster slot only for a monster (id never 0). So the cards up to the first
    // empty slot and the slots with a monster, with their counts and places, are the whole row,
    // and the zeros after them need no hashing.
    const auto r = static_cast<std::size_t>(row);
    const std::int16_t *cards = b.cards.data() + r * MAX_CARDS * CARD_FIELDS;
    const int used = b.cardsUsed(row);
    std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(used);
    h = hashBytes(h, cards, sizeof(std::int16_t) * CARD_FIELDS * static_cast<std::size_t>(used));
    const std::int16_t *mids = b.monsterIds.data() + r * MAX_MONSTERS * MONSTER_IDS;
    const float *mf = b.monsterFloats.data() + r * MAX_MONSTERS * MONSTER_FLOATS;
    for (int i = 0; i < MAX_MONSTERS; ++i) {
        if (mids[i * MONSTER_IDS] != 0) {
            h = mix(h, static_cast<std::uint64_t>(i));
            h = hashBytes(h, mids + i * MONSTER_IDS, sizeof(std::int16_t) * MONSTER_IDS);
            h = hashBytes(h, mf + i * MONSTER_FLOATS, sizeof(float) * MONSTER_FLOATS);
        }
    }
    h = hashBytes(h, b.relics.data() + r * MAX_RELICS, sizeof(std::int16_t) * MAX_RELICS);
    h = hashBytes(h, b.potions.data() + r * MAX_POTIONS, sizeof(std::int16_t) * MAX_POTIONS);
    h = hashBytes(h, b.context.data() + r * CONTEXT_IDS, sizeof(std::int16_t) * CONTEXT_IDS);
    h = hashBytes(h, b.playerFloats.data() + r * PLAYER_FLOATS, sizeof(float) * PLAYER_FLOATS);
    return h;
}

const std::vector<std::string> &sts::bot::playerFloatNames() {
    static const std::vector<std::string> names = makePlayerNames();
    return names;
}

const std::vector<std::string> &sts::bot::monsterFloatNames() {
    static const std::vector<std::string> names = makeMonsterNames();
    return names;
}
