// sts-bot code, not part of Ziegler's fork (see NOTICE.md).
//
// A hash table for the planner's leaf keys (hashes of encoded rows), with open addressing: no
// allocation per entry like std::unordered_map, which allocated and freed one node for every
// leaf of every plan. The keys are hashes already, so their low bits pick the place.

#ifndef STS_BOT_KEYMAP_H
#define STS_BOT_KEYMAP_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace sts::bot {

    template <class V>
    class KeyMap {
    public:
        // The value of key, or nullptr.
        [[nodiscard]] V *find(std::uint64_t key) {
            if (key == EMPTY) {
                return hasEmptyKey ? &emptyKeyValue : nullptr;
            }
            if (table.empty()) {
                return nullptr;
            }
            for (std::size_t i = key & mask;; i = (i + 1) & mask) {
                if (table[i].key == key) {
                    return &table[i].value;
                }
                if (table[i].key == EMPTY) {
                    return nullptr;
                }
            }
        }

        // (the value of key, true when it was not there and got `value`).
        std::pair<V *, bool> tryEmplace(std::uint64_t key, V value) {
            if (key == EMPTY) {
                const bool fresh = !hasEmptyKey;
                if (fresh) {
                    hasEmptyKey = true;
                    emptyKeyValue = value;
                }
                return {&emptyKeyValue, fresh};
            }
            if ((count + 1) * 2 > table.size()) {
                rehash(table.empty() ? MIN_SIZE : table.size() * 2);
            }
            std::size_t i = key & mask;
            for (; table[i].key != EMPTY; i = (i + 1) & mask) {
                if (table[i].key == key) {
                    return {&table[i].value, false};
                }
            }
            table[i] = {key, value};
            ++count;
            return {&table[i].value, true};
        }

        void set(std::uint64_t key, V value) {
            *tryEmplace(key, value).first = value;
        }

        [[nodiscard]] std::size_t size() const { return count + (hasEmptyKey ? 1 : 0); }

        // Forget every key. A table past `keepEntries` places also gives its memory back.
        void clear(std::size_t keepEntries = static_cast<std::size_t>(-1)) {
            if (table.size() > keepEntries) {
                table = {};
                mask = 0;
            } else if (count > 0) {
                std::fill(table.begin(), table.end(), Entry{});
            }
            count = 0;
            hasEmptyKey = false;
        }

    private:
        struct Entry {
            std::uint64_t key = EMPTY;
            V value{};
        };
        static constexpr std::uint64_t EMPTY = 0;
        static constexpr std::size_t MIN_SIZE = 1024;

        void rehash(std::size_t size) {
            std::vector<Entry> old(size);
            old.swap(table);
            mask = size - 1;
            for (const Entry &e : old) {
                if (e.key != EMPTY) {
                    std::size_t i = e.key & mask;
                    while (table[i].key != EMPTY) {
                        i = (i + 1) & mask;
                    }
                    table[i] = e;
                }
            }
        }

        std::vector<Entry> table;   // a power of two places, at most half of them used
        std::size_t mask = 0;
        std::size_t count = 0;
        bool hasEmptyKey = false;   // key 0 marks a free place, so it is kept aside
        V emptyKeyValue{};
    };
}

#endif
