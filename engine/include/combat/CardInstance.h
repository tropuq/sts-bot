//
// Created by gamerpuppy on 7/4/2021.
//

#ifndef STS_LIGHTSPEED_CARDINSTANCE_H
#define STS_LIGHTSPEED_CARDINSTANCE_H

#include <iostream>
#include <vector>
#include <string>
#include <array>
#include <compare>
#include <cstdint>
#include <cstring>

#include "constants/Cards.h"

namespace sts {

    class BattleContext;
    class Card;
    struct CardUseContext;

    struct CardInstance  {
        // bytes
        // 2*2
        // 3*1
        // bitset 1 byte
        // total bytes: 8

        CardId id = CardId::INVALID;
        std::int16_t uniqueId = -1;
        std::int16_t specialData = 0;
        std::int8_t cost = 0;
        std::int8_t costForTurn = 0;

        // todo dont need all of these, also put in bitset
        bool upgraded = false;
        bool freeToPlayOnce = false;
        bool retain = false;

        CardInstance() = default;
        CardInstance(CardId id, bool upgraded=false);
        CardInstance(const Card &card);

        [[nodiscard]] CardId getId() const;
        [[nodiscard]] CardType getType() const;
        [[nodiscard]] const char *getName() const;
        [[nodiscard]] std::int16_t getUniqueId() const;
        [[nodiscard]] bool isUpgraded() const;
        [[nodiscard]] int getUpgradeCount() const;
        [[nodiscard]] bool canUpgrade() const;

        [[nodiscard]] bool isEthereal() const;
        [[nodiscard]] bool isStrikeCard() const;
        [[nodiscard]] bool doesExhaust() const;
        [[nodiscard]] bool hasSelfRetain() const;
        [[nodiscard]] bool requiresTarget() const;
        [[nodiscard]] bool isXCost() const;
        [[nodiscard]] bool isBloodCard() const;
        [[nodiscard]] bool usesSpecialData() const;

        // *****  *****
        void upgradeBaseCost(int newBaseCost); // Blood for Blood when upgraded
        void updateCost(int amount);
//        void modifyCostForCombat(int amount);

        void setCostForCombat(int cost);
        void setCostForTurn(int newCost);
        void setUniqueId(int uniqueId);
        void upgrade();
        void tookDamage(); // only call this on "Masterful Stab" and "Blood for Blood"

        std::ostream& printSimpleDesc(std::ostream &o) const;

        void triggerOnExhaust(BattleContext &bc);
        void triggerOnManualDiscard(BattleContext &bc);
        void triggerWhenDrawn(BattleContext &bc, int myHandIdx);


        [[nodiscard]] bool isFreeToPlay(const BattleContext &bc) const;

        [[nodiscard]] bool canUseOnAnyTarget(const BattleContext &bc) const; // not for use in critical path
        [[nodiscard]] bool canUse(const BattleContext &bc, int target, bool inAutoplay) const;
        // canUseOnAnyTarget(bc) with the battle's part read once (CardUseContext) for many cards: the rollouts ask it
        // of every card in hand at every decision.
        [[nodiscard]] bool canUseOnAnyTargetWith(const BattleContext &bc, const CardUseContext &u) const;
        
        // Field by field in declaration order, as a defaulted <=> would, but on the fields themselves: piles are
        // kept sorted (CardPile), so every insert and reshuffle compares cards, and the id or the unique id
        // decides nearly every comparison.
        bool operator<(const CardInstance &rhs) const {
            if (id != rhs.id) return id < rhs.id;
            if (uniqueId != rhs.uniqueId) return uniqueId < rhs.uniqueId;
            if (specialData != rhs.specialData) return specialData < rhs.specialData;
            if (cost != rhs.cost) return cost < rhs.cost;
            if (costForTurn != rhs.costForTurn) return costForTurn < rhs.costForTurn;
            if (upgraded != rhs.upgraded) return upgraded < rhs.upgraded;
            if (freeToPlayOnce != rhs.freeToPlayOnce) return freeToPlayOnce < rhs.freeToPlayOnce;
            return retain < rhs.retain;
        }
        std::weak_ordering operator<=>(const CardInstance &rhs) const {
            return *this < rhs ? std::weak_ordering::less
                 : rhs < *this ? std::weak_ordering::greater : std::weak_ordering::equivalent;
        }
        // All fields equal: the struct's 12 bytes, the padding byte included (always 0, see below), so a state
        // compare (the planner's and the search's dedup) compares cards as two words.
        bool operator==(const CardInstance &rhs) const {
            return std::memcmp(this, &rhs, sizeof(CardInstance)) == 0;
        }

        // The struct's last byte, otherwise padding: named and always 0, so that every byte of a card is defined
        // and equal cards are equal bytes (operator==, CardPile's compare).
        std::uint8_t padding_ = 0;
    };

    static_assert(sizeof(CardInstance) == 12, "CardInstance's bytes are its fields and padding_");

    // What CardInstance::canUse reads from the battle besides the card itself, for canUseOnAnyTargetWith.
    struct CardUseContext {
        int firstTargetable = -1;
        bool monstersDead = false;
        bool entangled = false;
        bool blueCandle = false;
        bool medicalKit = false;
        bool freeAttack = false;
        int energy = 0;
        explicit CardUseContext(const BattleContext &bc);
    };

    std::ostream& operator <<(std::ostream &os, const CardInstance &c);

    typedef CardInstance CI;


}


#endif //STS_LIGHTSPEED_CARDINSTANCE_H
