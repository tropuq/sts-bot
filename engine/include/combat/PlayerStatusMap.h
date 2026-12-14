#ifndef STS_LIGHTSPEED_PLAYERSTATUSMAP_H
#define STS_LIGHTSPEED_PLAYERSTATUSMAP_H

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "constants/PlayerStatusEffects.h"

namespace sts {

    // The amounts of the player's statuses kept outside Player's own fields. It behaves as the
    // std::map<PlayerStatus, std::int16_t> it replaces: operator[] makes an entry (amount 0) that
    // stays for good, even at amount 0, and counts in ==; at() throws for a status with no entry;
    // iteration goes by status in increasing order and, as a map's iterator, sees an entry made
    // during the loop when its status comes after the current one. The search copies a Player with
    // every state it keeps and every rollout: a flat array copies without allocating.
    class PlayerStatusMap {
    public:
        static constexpr int kSlots = 128;
        static_assert(static_cast<int>(PlayerStatus::THE_BOMB) < kSlots);

        using value_type = std::pair<PlayerStatus, std::int16_t>;

        class const_iterator {
            const PlayerStatusMap *map = nullptr;
            int idx = kSlots;
        public:
            const_iterator() = default;
            const_iterator(const PlayerStatusMap *m, int i) : map(m), idx(i) {}
            value_type operator*() const { return {static_cast<PlayerStatus>(idx), map->amounts[idx]}; }
            const_iterator &operator++() { idx = map->nextPresent(idx + 1); return *this; }
            bool operator==(const const_iterator &rhs) const { return idx == rhs.idx; }
            bool operator!=(const const_iterator &rhs) const { return idx != rhs.idx; }
        };

        std::int16_t &operator[](PlayerStatus s) {
            const int i = static_cast<int>(s);
            present[i >> 6] |= std::uint64_t(1) << (i & 63);
            return amounts[i];
        }
        std::int16_t &at(PlayerStatus s) {
            check(s);
            return amounts[static_cast<int>(s)];
        }
        [[nodiscard]] const std::int16_t &at(PlayerStatus s) const {
            check(s);
            return amounts[static_cast<int>(s)];
        }
        [[nodiscard]] bool contains(PlayerStatus s) const {
            const int i = static_cast<int>(s);
            return (present[i >> 6] >> (i & 63)) & 1;
        }

        [[nodiscard]] const_iterator begin() const { return {this, nextPresent(0)}; }
        [[nodiscard]] const_iterator end() const { return {this, kSlots}; }

        // An amount is written only through operator[], which makes the entry, so a status with no
        // entry has amount 0 and the arrays compare whole.
        bool operator==(const PlayerStatusMap &rhs) const {
            return present[0] == rhs.present[0] && present[1] == rhs.present[1]
                   && std::memcmp(amounts.data(), rhs.amounts.data(), sizeof(amounts)) == 0;
        }

    private:
        std::array<std::int16_t, kSlots> amounts{};
        std::uint64_t present[2] = {};

        void check(PlayerStatus s) const {
            if (!contains(s)) {
                throw std::out_of_range("PlayerStatusMap::at");
            }
        }
        // The first status with an entry at index i or later, kSlots if none.
        [[nodiscard]] int nextPresent(int i) const {
            while (i < kSlots) {
                const std::uint64_t word = present[i >> 6] >> (i & 63);
                if (word) {
                    return i + std::countr_zero(word);
                }
                i = (i | 63) + 1;
            }
            return kSlots;
        }
    };

}

#endif //STS_LIGHTSPEED_PLAYERSTATUSMAP_H
