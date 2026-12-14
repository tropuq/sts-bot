// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// Network input for one battle state, in fixed-size arrays. It holds only what the player can
// see: the draw pile is the engine's information set (known top/bottom cards in order, the rest
// as an unordered bag), and intents hidden by Runic Dome are encoded as unknown.

#ifndef STS_BOT_BATTLEENCODER_H
#define STS_BOT_BATTLEENCODER_H

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "combat/BattleContext.h"
#include "constants/Rooms.h"

namespace sts::bot {

    // Bump when the meaning of any slot changes: a checkpoint stores the version it was trained
    // with and refuses to load against another one (version 1 loads converted, see BattleEncoder.cpp).
    // 2: relics without the copies of version 1, and the relics from id 128 on.
    constexpr int ENCODER_VERSION = 2;

    constexpr int MAX_CARDS = 128;
    constexpr int CARD_FIELDS = 7;      // id, upgrades, pile, cost + 2, flags, special data, position
    constexpr int MAX_MONSTERS = 5;
    constexpr int MONSTER_IDS = 3;      // monster id, intent move, previous move
    constexpr int MONSTER_FLOATS = 60;
    constexpr int MAX_RELICS = 48;
    constexpr int MAX_POTIONS = 5;
    constexpr int CONTEXT_IDS = 3;      // encounter, room + 1, act
    constexpr int PLAYER_FLOATS = 160;

    // Vocabulary sizes for the embeddings (largest id + 1).
    constexpr int CARD_VOCAB = static_cast<int>(CardId::ZAP) + 1;
    constexpr int MONSTER_VOCAB = static_cast<int>(MonsterId::WRITHING_MASS) + 1;
    constexpr int MOVE_UNKNOWN = static_cast<int>(MonsterMoveId::WRITHING_MASS_STRONG_STRIKE) + 1;
    constexpr int MOVE_VOCAB = MOVE_UNKNOWN + 1;
    constexpr int RELIC_VOCAB = static_cast<int>(RelicId::INVALID) + 1;   // relic id + 1; 0 = none
    constexpr int POTION_VOCAB = static_cast<int>(Potion::WEAK_POTION) + 1;
    constexpr int ENCOUNTER_VOCAB = static_cast<int>(MonsterEncounter::MYSTERIOUS_SPHERE_EVENT) + 1;
    constexpr int ROOM_VOCAB = static_cast<int>(Room::INVALID) + 2;

    enum class Pile : std::int16_t {
        NONE = 0, HAND, DRAW_UNKNOWN, DRAW_TOP, DRAW_BOTTOM, DISCARD, EXHAUST, STASIS,
    };

    struct EncodeOptions {
        bool endingTurn = false;    // the player ends the turn in this state (a planner leaf)
    };

    // Rows of `width` values. Room past the rows in use is left uninitialized, so a batch grows
    // without touching memory it does not use. The memory is shared: numpy views of it keep it
    // alive after the batch has grown or gone.
    template <class T, int width>
    class RowArray {
    public:
        [[nodiscard]] T *data() { return buf.get(); }
        [[nodiscard]] const T *data() const { return buf.get(); }
        [[nodiscard]] const std::shared_ptr<T[]> &memory() const { return buf; }
        void grow(int rows, int capacity) {     // keeps the first `rows` rows
            std::shared_ptr<T[]> next(new T[static_cast<std::size_t>(capacity) * width]);
            if (rows > 0) {
                std::memcpy(next.get(), buf.get(), sizeof(T) * static_cast<std::size_t>(rows) * width);
            }
            buf = std::move(next);
        }

    private:
        std::shared_ptr<T[]> buf;
    };

    // Struct of arrays: row i of every array belongs to state i, for i < n.
    struct EncodedBatch {
        int n = 0;
        int capacity = 0;
        RowArray<std::int16_t, MAX_CARDS * CARD_FIELDS> cards;
        RowArray<std::int16_t, MAX_MONSTERS * MONSTER_IDS> monsterIds;
        RowArray<float, MAX_MONSTERS * MONSTER_FLOATS> monsterFloats;
        RowArray<std::int16_t, MAX_RELICS> relics;
        RowArray<std::int16_t, MAX_POTIONS> potions;
        RowArray<std::int16_t, CONTEXT_IDS> context;
        RowArray<float, PLAYER_FLOATS> playerFloats;

        void clear() { n = 0; }                 // keeps the memory
        void resize(int rows);                  // n = rows, all of them zeroed
        void reserve(int rows);
        int addRow();                           // appends a row, contents unspecified (encodeBattle writes all of it)
        void dropLastRow() { --n; }
        // Cards in row i: encodeBattle packs them at the front.
        [[nodiscard]] int cardsUsed(int row) const;
    };

    void encodeBattle(const BattleContext &bc, const EncodeOptions &opt, EncodedBatch &out, int row);

    // Hash of one row written by encodeBattle. Equal rows give equal network outputs, so the
    // planner caches values under this key.
    std::uint64_t hashRow(const EncodedBatch &b, int row);

    const std::vector<std::string> &playerFloatNames();
    const std::vector<std::string> &monsterFloatNames();
}

#endif
