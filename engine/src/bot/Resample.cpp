// sts-bot code, not part of Ziegler's fork (see NOTICE.md).

#include "bot/Resample.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "constants/MonsterEncounters.h"
#include "game/Game.h"

using namespace sts;

namespace {

    // A stream with a new seed that has been used as often as the old one: some rules read the
    // counter (the card rng jumps to 250, 500 or 750 at a new act).
    Random fresh(Random &src, const Random &old, bool keepCounter = true) {
        Random r(src.nextLong());
        if (keepCounter) {
            r.setCounter(old.counter);
        }
        return r;
    }

    template <class It>
    void shuffle(It begin, It end, Random &src) {
        if (end - begin > 1) {
            java::Collections::shuffle(begin, end, java::Random(src.nextLong()));
        }
    }

    // The act's hallway fights after the ones already met, drawn with the game's own rules
    // (GameContext::generateWeakMonsters and generateStrongMonsters): weak fights first, the first
    // strong fight with its exceptions, no fight equal to one of the two before it.
    void resampleMonsters(GameContext &gc) {
        namespace pool = MonsterEncounterPool;
        const int a = gc.act - 1;
        const int weakN = gc.act == 1 ? 3 : 2;
        const int size = gc.monsterList.size();
        const int met = std::min(gc.monsterListOffset, size);
        if (size == 0 || met == size) {
            return;
        }
        fixed_list<MonsterEncounter, 16> before;
        for (int i = 0; i < met; ++i) {
            before.push_back(gc.monsterList[i]);
        }
        gc.monsterList.clear();
        for (int i = 0; i < met; ++i) {
            gc.monsterList.push_back(before[i]);
        }
        if (size >= weakN && met < weakN) {
            gc.populateMonsterList(pool::weakEnemies[a], pool::weakWeights[a], pool::weakCount[a], weakN - met);
        }
        if (size > weakN && gc.monsterList.size() == weakN) {
            gc.populateFirstStrongEnemy(pool::strongEnemies[a], pool::strongWeights[a], pool::strongCount[a]);
        }
        if (gc.monsterList.size() < size) {
            gc.populateMonsterList(pool::strongEnemies[a], pool::strongWeights[a], pool::strongCount[a],
                                   size - gc.monsterList.size());
        }
    }

    // The coming elites, as GameContext::generateElites draws them: no elite twice in a row.
    void resampleElites(GameContext &gc) {
        const int a = gc.act - 1;
        const int size = gc.eliteMonsterList.size();
        const int met = std::min(gc.eliteMonsterListOffset, size);
        if (size == 0 || met == size) {
            return;
        }
        fixed_list<MonsterEncounter, 10> before;
        for (int i = 0; i < met; ++i) {
            before.push_back(gc.eliteMonsterList[i]);
        }
        gc.eliteMonsterList.clear();
        for (int i = 0; i < met; ++i) {
            gc.eliteMonsterList.push_back(before[i]);
        }
        while (gc.eliteMonsterList.size() < size) {
            const float roll = gc.monsterRng.random();
            const int idx = roll < 1.0f / 3 ? 0 : roll < 2.0f / 3 ? 1 : 2;
            const auto e = MonsterEncounterPool::elites[a][idx];
            if (gc.eliteMonsterList.empty() || e != gc.eliteMonsterList.back()) {
                gc.eliteMonsterList.push_back(e);
            }
        }
    }

}

void bot::resampleHidden(GameContext &gc, std::uint64_t seed, bool keepCounters) {
    Random src(seed ^ 0x9E3779B97F4A7C15ULL);
    gc.seed = static_cast<std::int64_t>(src.nextLong() >> 1);

    gc.rng = fresh(src, gc.rng, keepCounters);
    gc.cardRng = fresh(src, gc.cardRng, keepCounters);
    gc.eventRng = fresh(src, gc.eventRng, keepCounters);
    gc.mathUtilRng = fresh(src, gc.mathUtilRng, keepCounters);
    gc.merchantRng = fresh(src, gc.merchantRng, keepCounters);
    gc.monsterRng = fresh(src, gc.monsterRng, keepCounters);
    gc.neowRng = fresh(src, gc.neowRng, keepCounters);
    gc.relicRng = fresh(src, gc.relicRng, keepCounters);
    gc.treasureRng = fresh(src, gc.treasureRng, keepCounters);

    // The pools hold the relics not seen yet; a relic is taken from the front, so their order is
    // what decides the next relic of each tier.
    shuffle(gc.commonRelicPool.begin(), gc.commonRelicPool.end(), src);
    shuffle(gc.uncommonRelicPool.begin(), gc.uncommonRelicPool.end(), src);
    shuffle(gc.rareRelicPool.begin(), gc.rareRelicPool.end(), src);
    shuffle(gc.shopRelicPool.begin(), gc.shopRelicPool.end(), src);
    shuffle(gc.bossRelicPool.begin(), gc.bossRelicPool.end(), src);

    if (gc.act >= 1 && gc.act <= 3) {
        resampleMonsters(gc);
        resampleElites(gc);
    }

    // At A20 the second act-3 boss shows only when the first one is beaten.
    if (gc.act == 3 && gc.asc(20) && gc.secondBoss != MonsterEncounter::INVALID && gc.curMapNodeY < 15) {
        static const MonsterEncounter bosses[3] = {
                MonsterEncounter::AWAKENED_ONE, MonsterEncounter::TIME_EATER, MonsterEncounter::DONU_AND_DECA};
        MonsterEncounter others[2];
        int n = 0;
        for (auto b : bosses) {
            if (b != gc.boss && n < 2) {
                others[n++] = b;
            }
        }
        if (n == 2) {
            gc.secondBoss = others[src.nextLong(2)];
        }
    }

    // A closed chest shows its size; its gold and relic tier come from one hidden roll.
    if (gc.screenState == ScreenState::TREASURE_ROOM) {
        const auto size = gc.info.chestSize;
        for (int tries = 0; tries < 64; ++tries) {
            gc.setupTreasureRoom();
            if (gc.info.chestSize == size) {
                break;
            }
        }
        gc.info.chestSize = size;
    }

    // Dead Adventurer: the player does not know which reward each search still holds (the fight
    // itself shows in the event's text, so it stays).
    if (gc.screenState == ScreenState::EVENT_SCREEN && gc.curEvent == Event::DEAD_ADVENTURER) {
        const int phase = std::clamp(gc.info.phase, 0, 3);
        shuffle(gc.info.rewards.begin() + phase, gc.info.rewards.end(), src);
    }

    // Match and Keep: never-flipped slots (deckIdx == -1) are completely hidden. Re-roll any
    // pair whose neither card has been flipped yet from the resampled cardRng, keep the hidden
    // partner of any already-seen unmatched card (deckIdx == 1), and shuffle all hidden slots.
    if (gc.screenState == ScreenState::EVENT_SCREEN && gc.curEvent == Event::MATCH_AND_KEEP
        && gc.info.toSelectCards.size() == 12) {
        std::vector<int> hiddenIdx;
        hiddenIdx.reserve(12);
        std::vector<CardId> seenUnmatched;
        for (int i = 0; i < 12; ++i) {
            const auto &sc = gc.info.toSelectCards[i];
            if (sc.deckIdx == -1) {
                hiddenIdx.push_back(i);
            } else if (sc.deckIdx == 1) {
                seenUnmatched.push_back(sc.card.id);
            }
        }
        if (hiddenIdx.size() > 1) {
            std::vector<Card> hiddenCards;
            hiddenCards.reserve(hiddenIdx.size());
            // Track hidden cards waiting for their pair so completely unseen pairs are re-rolled together.
            std::vector<Card> unseenHalf;
            for (int idx : hiddenIdx) {
                const Card c = gc.info.toSelectCards[idx].card;
                auto seenIt = std::find(seenUnmatched.begin(), seenUnmatched.end(), c.id);
                if (seenIt != seenUnmatched.end()) {
                    seenUnmatched.erase(seenIt);
                    hiddenCards.push_back(c);
                    continue;
                }
                auto halfIt = std::find_if(unseenHalf.begin(), unseenHalf.end(),
                                           [&](const Card &u) { return u.id == c.id; });
                if (halfIt != unseenHalf.end()) {
                    unseenHalf.erase(halfIt);
                    Card freshCard = c;
                    const CardRarity rar = c.getRarity();
                    if (rar == CardRarity::CURSE) {
                        freshCard = Card(getRandomCurse(gc.cardRng));
                    } else if (getCardColor(c.id) == CardColor::COLORLESS) {
                        freshCard = gc.previewObtainCard(gc.returnColorlessCard(CardRarity::UNCOMMON));
                    } else if (rar == CardRarity::COMMON || rar == CardRarity::UNCOMMON || rar == CardRarity::RARE) {
                        freshCard = gc.previewObtainCard(getRandomClassCardOfRarity(gc.cardRng, gc.cc, rar));
                    }
                    hiddenCards.push_back(freshCard);
                    hiddenCards.push_back(freshCard);
                } else {
                    unseenHalf.push_back(c);
                }
            }
            for (const Card &rem : unseenHalf) {
                hiddenCards.push_back(rem);
            }
            shuffle(hiddenCards.begin(), hiddenCards.end(), src);
            for (std::size_t k = 0; k < hiddenIdx.size(); ++k) {
                gc.info.toSelectCards[hiddenIdx[k]] = {hiddenCards[k], -1};
            }
        }
    }
}

GameContext bot::resampledCopy(const GameContext &gc, std::uint64_t seed) {
    GameContext c(gc);
    if (gc.map) {
        c.map = std::make_shared<Map>(*gc.map);
    }
    c.placeSeed = 0;  // a copy never knows a measurement's seeds by place (GameContext.h)
    resampleHidden(c, seed);
    return c;
}
