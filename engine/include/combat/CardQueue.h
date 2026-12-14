//
// Created by gamerpuppy on 7/4/2021.
//

#ifndef STS_LIGHTSPEED_CARDQUEUE_H
#define STS_LIGHTSPEED_CARDQUEUE_H

#include <array>
#include <cassert>

#include "combat/CardInstance.h"

namespace sts {

    struct CardQueueItem {
        CardInstance card; // todo taking a copy is is incorrect because the card needs to be read from hand I believe in some scenarios, not sure
//        int cardIdx;
        int target = 0;

        // special data
        bool isEndTurn = false;
        bool triggerOnUse = true;
        bool ignoreEnergyTotal = false;
        int energyOnUse = 0;
        bool freeToPlay = false;
        bool randomTarget = false;
        bool autoplay = false;
        int regretCardCount = 0; // maybe use to indicate triggerOnUse too?

        bool purgeOnUse = false;
        bool exhaustOnUse = false;

        CardQueueItem() = default;
        CardQueueItem(const CardInstance &card, int target, int energyOnUse) : card(card), target(target), energyOnUse(energyOnUse) {}

        static CardQueueItem endTurnItem() {
            CardQueueItem ret;
            ret.isEndTurn = true;
            return ret;
        }
        
        bool operator==(const CardQueueItem &rhs) const;
        bool operator!=(const CardQueueItem &rhs) const { return !(*this == rhs); }
    };

    struct CardQueue {
        // Headroom for deep search lines that queue many card-plays before they execute (mirrors
        // ActionQueue<64>). At 10 a rare high-sim line overflows and the pushFront assert aborts.
        static constexpr int capacity = 64;
        int size = 0;
        int backIdx = 0;
        int frontIdx = 0;
        std::array<CardQueueItem, capacity> arr;

        // Copy only the live ring segment: the rest of arr is stale and never read, and this
        // queue rides along on every BattleContext copy (operator== already compares the live
        // segment only, so normalizing front to 0 is invisible).
        // A full copied ring ends at its front. After a pop, pushBack must reuse slot zero.
        CardQueue() = default;
        CardQueue(const CardQueue &rhs) : size(rhs.size), backIdx(rhs.size % capacity), frontIdx(0) {
            for (int i = 0; i < rhs.size; ++i) {
                arr[i] = rhs.arr[(rhs.frontIdx + i) % capacity];
            }
        }
        CardQueue &operator=(const CardQueue &rhs) {
            size = rhs.size;
            backIdx = rhs.size % capacity;
            frontIdx = 0;
            for (int i = 0; i < rhs.size; ++i) {
                arr[i] = rhs.arr[(rhs.frontIdx + i) % capacity];
            }
            return *this;
        }

        void clear();
        void pushFront(CardQueueItem item);
        void pushBack(CardQueueItem item);
        [[nodiscard]] bool isEmpty() const;
        [[nodiscard]] bool containsCardWithId(int uniqueId) const;

        CardQueueItem popFront();
        CardQueueItem popBack();
        CardQueueItem &front();

        bool operator==(const CardQueue &rhs) const;
    };

}


#endif //STS_LIGHTSPEED_CARDQUEUE_H
