//
// Created by keega on 9/22/2021.
//

#include <cassert>
#include <bitset>

#include "game/GameAction.h"

#include "game/GameContext.h"
#include "sim/PrintHelpers.h"

using namespace sts;

GameAction::GameAction(std::uint32_t bits) : bits(bits) {}
GameAction::GameAction(int idx1, int idx2) : bits( (idx2 & 0xFF) << 8 | (idx1 & 0xFF) ) {}

GameAction::GameAction(GameAction::RewardsActionType type, int idx1, int idx2)
    : bits( static_cast<int>(type) <<  27 | (idx2 & 0xFF) << 8 | (idx1 & 0xFF) ) {}

bool GameAction::isPotionAction() const {
    return bits & 0x80000000U;
}

GameAction GameAction::drinkPotion(int idx) {
    assert(idx >= 0 && idx < 5);
    return GameAction(0x80000000U | idx);
}

bool GameAction::isPotionDiscard() const {
    return bits & 0x40000000U;
}

GameAction GameAction::discardPotion(int idx) {
    assert(idx >= 0 && idx < 5);
    return GameAction(0xC0000000U | idx);
}

GameAction::RewardsActionType GameAction::getRewardsActionType() const {
    return static_cast<RewardsActionType>((bits >> 27) & 0x7);
}

int GameAction::getIdx1() const {
    return static_cast<int>(bits & 0xFF);
}

int GameAction::getIdx2() const {
    return static_cast<int>((bits >> 8) & 0xFF);
}

int GameAction::getIdx3() const {
    return static_cast<int>((bits >> 16) & 0xFF);
}

std::ostream &GameAction::printDesc(std::ostream &os, const GameContext &gc) const {
    if (isPotionAction()) {
        if (isPotionDiscard()) {
            return os << "discard potion " << getIdx1();
        } else {
            return os << "drink potion " << getIdx1();
        }
    }

    switch (gc.screenState) {
        case ScreenState::EVENT_SCREEN:
            if (gc.curEvent == sts::Event::MATCH_AND_KEEP) {
                return os << "match and keep " << getIdx1() << " " << getIdx2();
            } else {
                return os << "event option " << getIdx1();
            }

        case ScreenState::REWARDS:
            switch (getRewardsActionType()) {
                case GameAction::RewardsActionType::CARD:
                    return os << "card reward " << getIdx1() << " " << getIdx2();

                case GameAction::RewardsActionType::GOLD:
                    return os << "gold reward " << getIdx1();

                case GameAction::RewardsActionType::KEY:
                    return os << "key reward";

                case GameAction::RewardsActionType::POTION:
                    return os << "potion reward " << getIdx1();

                case GameAction::RewardsActionType::RELIC:
                    return os << "relic reward " << getIdx1();

                case GameAction::RewardsActionType::SKIP:
                    return os << "skip reward";

                default:
                    return os << "invalid reward action";
            }

        case ScreenState::BOSS_RELIC_REWARDS:
            switch (getRewardsActionType()) {
                case GameAction::RewardsActionType::RELIC:
                    return os << "boss relic reward " << getIdx1();
                case GameAction::RewardsActionType::SKIP:
                    return os << "skip boss relic reward";
                default:
                    return os << "invalid boss relic reward action " << std::hex << bits;
            }

        case ScreenState::CARD_SELECT:
            return os << "card select " << getIdx1();

        case ScreenState::MAP_SCREEN:
            return os << "map node " << getIdx1();

        case ScreenState::TREASURE_ROOM:
            if (getIdx1() == 0) {
                return os << "open treasure room chest";
            } else {
                return os << "skip treasure room";
            }

        case ScreenState::REST_ROOM:
            switch (getIdx1()) {
                case 0:
                    return os << "rest";
                case 1:
                    return os << "smith";
                case 2:
                    return os << "recall";
                case 3:
                    return os << "lift";
                case 4:
                    return os << "toke";
                case 5:
                    return os << "dig";
                case 6:
                    return os << "skip rest";
                default:
                    return os << "invalid rest action";
            }

        case ScreenState::SHOP_ROOM:
            switch (getRewardsActionType()) {
                case GameAction::RewardsActionType::CARD:
                    return os << "buy card " << getIdx1();
                case GameAction::RewardsActionType::POTION:
                    return os << "buy potion " << getIdx1();
                case GameAction::RewardsActionType::RELIC:
                    return os << "buy relic " << getIdx1();
                case GameAction::RewardsActionType::CARD_REMOVE:
                    return os << "buy card remove";
                case GameAction::RewardsActionType::SKIP:
                    return os << "skip shop";
                default:
                    return os << "invalid shop action";
            }

        case ScreenState::BATTLE:
            return os << "battle action";
        case ScreenState::INVALID:
        default:
            return os << "invalid action";
    }

}

bool isValidMatchAndKeepEventAction(const GameContext &gc, const GameAction a) {
    // Two distinct in-range grid slots holding real cards (mirrors chooseMatchAndKeepCards' guard).
    // A tight check matters so a divergent replay prefix is rejected here rather than asserting.
    const int idx1 = a.getIdx1();
    const int idx2 = a.getIdx2();
    const auto &cards = gc.info.toSelectCards;
    const int n = static_cast<int>(cards.size());
    return idx1 >= 0 && idx1 < n && idx2 >= 0 && idx2 < n && idx1 != idx2
        && cards[idx1].card.id != CardId::INVALID && cards[idx1].deckIdx != 0
        && cards[idx2].card.id != CardId::INVALID && cards[idx2].deckIdx != 0;
}

bool isValidDesignerInSpireEventAction(const GameContext &gc, const GameAction a) {
    const bool unfavorable = gc.asc(15);
    const bool upgradeOne = gc.info.upgradeOne;
    const bool cleanUpIsRemoveCard = gc.info.cleanUpIsRemoveCard;
    const auto select = a.getIdx1();

    const auto goldCost0 = unfavorable ? 50 : 40;
    if (gc.gold >= goldCost0 && gc.deck.getUpgradeableCount() > 0) {
        if (upgradeOne) {
            if (select == 0) {
                return true;
            }
        } else {
            if (select == 1) {
                return true;
            }
        }
    }

    const auto goldCost1 = unfavorable ? 75 : 60;
    if (gc.gold >= goldCost1) {
        if (cleanUpIsRemoveCard) {
            if (gc.deck.getTransformableCount(1) >= 1) {
                if (select == 2) {
                    return true;
                }
            }
        } else {
            if (gc.deck.getTransformableCount(2) >= 2) {
                if (select == 3) {
                    return true;
                }
            }
        }
    }

    const auto goldCost2= unfavorable ? 110 : 90;
    if (gc.gold >= goldCost2) {
        if (gc.deck.getTransformableCount(1) >= 1) {
            if (select == 4) {
                return true;
            }
        }
    }
    return select == 5;
}

bool isValidRestAction(const GameContext &gc, const GameAction a) {
    if (a.getIdx1() < 0 || a.getIdx1() > 6) {
        return false;
    }
    std::bitset<7> bits;

    if (!gc.relics.has(RelicId::COFFEE_DRIPPER)) {
        bits.set(0);
    }

    if (!gc.relics.has(RelicId::FUSION_HAMMER) && gc.deck.getUpgradeableCount() > 0) {
        bits.set(1);
    }

    if (!gc.hasKey(Key::RUBY_KEY)) {
        bits.set(2);
    }

    if (gc.relics.has(RelicId::GIRYA) && gc.relics.getRelicValue(RelicId::GIRYA) != 3) {
        bits.set(3);
    }

    if (gc.relics.has(RelicId::PEACE_PIPE)) { // assume we have card to remove
        bits.set(4);
    }

    if (gc.relics.has(RelicId::SHOVEL)) { // assume we have card to remove
        bits.set(5);
    }

    if (bits.none()) {
        bits.set(6);
    }

    return bits.test(a.getIdx1());
}

bool isValidEventScreenAction(const GameContext &gc, const GameAction a) {
    // do not handle match and keep

    auto bits = GameAction::getValidEventSelectBits(gc);
    int curIdx = 0;

    while (bits) {
        if (bits & 0x1 && curIdx == a.getIdx1()) {
            return true;
        }
        ++curIdx;
        bits >>= 1;
    }
    return false;
}

bool isValidMapAction(const GameContext &gc, const GameAction a) {
    const auto select = a.getIdx1();
    if (select > 6) {
        return false;
    }

    if (gc.curMapNodeY == 14) {
        return select == 0;
    }

    if (gc.curMapNodeY == -1) {
        return gc.map->getNode(select, 0).edgeCount > 0;
    }

    const auto &curNode = gc.map->getNode(gc.curMapNodeX, gc.curMapNodeY);

    // Check if selected room is connected by normal path
    for (int i = 0; i < curNode.edgeCount; ++i) {
        if (curNode.edges[i] == select) {
            return true;
        }
    }

    // Check if WING_BOOTS can be used to ignore paths
    if (gc.relics.has(RelicId::WING_BOOTS) && gc.relics.getRelicValue(RelicId::WING_BOOTS) > 0) {
        // Can choose any room on the next floor
        const auto &nextFloorNode = gc.map->getNode(select, gc.curMapNodeY + 1);
        return nextFloorNode.edgeCount > 0 || nextFloorNode.room != Room::NONE;
    }

    return false;
}

bool isValidRewardsAction(const GameContext &gc, const GameAction a) {
    const auto &r = gc.info.rewardsContainer;
    switch (a.getRewardsActionType()) {

        case GameAction::RewardsActionType::CARD: {
            if (a.getIdx1() >= r.cardRewardCount) {
                return false;
            }
            if (a.getIdx2() == GameAction::SINGING_BOWL_CARD_IDX) {
                // singing bowl if exists
                return true;
            }
            return a.getIdx2() < r.cardRewards[a.getIdx1()].size();
        }

        case GameAction::RewardsActionType::KEY:
            return r.sapphireKey || r.emeraldKey;

        case GameAction::RewardsActionType::POTION:
            return a.getIdx1() < r.potionCount;

        case GameAction::RewardsActionType::GOLD:
            return a.getIdx1() < r.goldRewardCount;

        case GameAction::RewardsActionType::RELIC:
            return a.getIdx1() < r.relicCount;

        case GameAction::RewardsActionType::SKIP:
            return true;

        default:
            return false;
    }
}

bool isValidShopAction(const GameContext &gc, const GameAction a) {
    const auto &s = gc.info.shop;

    const auto select = a.getIdx1();
    switch (a.getRewardsActionType()) {
        case GameAction::RewardsActionType::CARD:
            if (select > 6) {
                return false;
            }
            return s.cardPrice(select) != -1 && gc.gold >= s.cardPrice(select);

        case GameAction::RewardsActionType::POTION:
            if (select > 2) {
                return false;
            }
            return s.potionPrice(select) != -1 && gc.gold >= s.potionPrice(select);


        case GameAction::RewardsActionType::RELIC:
            if (select > 2) {
                return false;
            }
            return s.relicPrice(select) != -1 && gc.gold >= s.relicPrice(select);

        case GameAction::RewardsActionType::CARD_REMOVE:
            return s.removeCost != -1 && gc.gold >= s.removeCost;

        case GameAction::RewardsActionType::SKIP:
            return true;

        default:
            return false;
    }

}

bool isValidPotionAction(const GameContext &gc, const GameAction a) {
    if (gc.curEvent == Event::WE_MEET_AGAIN && gc.screenState == ScreenState::EVENT_SCREEN) {
        return false;
    }
    if (a.getIdx1() < 0 || a.getIdx1() >= gc.potionCapacity) {
        return false;
    }

    const auto p = gc.potions[a.getIdx1()];
    switch (p) {
        case Potion::BLOOD_POTION:
        case Potion::ENTROPIC_BREW:
        case Potion::FRUIT_JUICE:
            return true;

        case Potion::INVALID:
        case Potion::EMPTY_POTION_SLOT:
            return false;

        default:
            return a.isPotionDiscard() &&
                p >= sts::Potion::AMBROSIA && p <= sts::Potion::WEAK_POTION;
    }
}

bool isValidCardSelectScreenAction(const GameContext &gc, const GameAction a) {
    return a.getIdx1() >= 0 && a.getIdx1() < gc.info.toSelectCards.size();
}

bool isValidBossRelicRewardAction(const GameContext &gc, const GameAction a) {
    switch (a.getRewardsActionType()) {
        case GameAction::RewardsActionType::RELIC:
            return a.getIdx1() < 3;
        case GameAction::RewardsActionType::SKIP:
            return true;
        default:
            return false;
    }
}

bool GameAction::isValidAction(const sts::GameContext &gc) const {
    if (gc.outcome != GameOutcome::UNDECIDED) {
        return false;
    }

    if (isPotionAction()) {
        return isValidPotionAction(gc, *this);
    }

    switch (gc.screenState) {
        case ScreenState::EVENT_SCREEN:
            if (gc.curEvent == sts::Event::MATCH_AND_KEEP) {
                return isValidMatchAndKeepEventAction(gc, *this);
            } else {
                return isValidEventScreenAction(gc, *this);
            }

        case ScreenState::REWARDS:
            return isValidRewardsAction(gc, *this);

        case ScreenState::BOSS_RELIC_REWARDS:
            return isValidBossRelicRewardAction(gc, *this);

        case ScreenState::CARD_SELECT:
            return isValidCardSelectScreenAction(gc, *this);

        case ScreenState::MAP_SCREEN:
            return isValidMapAction(gc, *this);

        case ScreenState::TREASURE_ROOM:
            return getIdx1() == 0 || getIdx1() == 1;

        case ScreenState::REST_ROOM:
            return isValidRestAction(gc, *this);

        case ScreenState::SHOP_ROOM:
            return isValidShopAction(gc, *this);

        case ScreenState::BATTLE:
        case ScreenState::INVALID:
        default:
            return false;
    }
}

void executeRewardsAction(GameContext &gc, const GameAction a) {
    auto &r = gc.info.rewardsContainer;
    switch (a.getRewardsActionType()) {

        case GameAction::RewardsActionType::CARD:
            if (a.getIdx2() == GameAction::SINGING_BOWL_CARD_IDX) {
                if (gc.hasRelic(sts::RelicId::SINGING_BOWL)) {
                    gc.playerIncreaseMaxHp(2);
                }
            } else {
                gc.obtainCard(r.cardRewards[a.getIdx1()][a.getIdx2()]);
            }
            r.removeCardReward(a.getIdx1());
            break;

        case GameAction::RewardsActionType::GOLD:
            gc.obtainGold(r.gold[a.getIdx1()]);
            r.removeGoldReward(a.getIdx1());
            break;

        case GameAction::RewardsActionType::KEY:
            if (r.sapphireKey) {
                assert(!r.emeraldKey);
                gc.obtainKey(Key::SAPPHIRE_KEY);
                r.sapphireKey = false;
                if (r.relicCount > 0) {
                    r.removeRelicReward(r.relicCount-1);
                }
            } else {
                assert(r.emeraldKey);
                gc.obtainKey(Key::EMERALD_KEY);
                r.emeraldKey = false;
            }
            break;

        case GameAction::RewardsActionType::POTION:
            gc.obtainPotion(r.potions[a.getIdx1()]);
            r.removePotionReward(a.getIdx1());
            break;

        case GameAction::RewardsActionType::RELIC:
            gc.obtainRelic(r.relics[a.getIdx1()]);
            if (a.getIdx1() == r.relicCount-1) {
                r.sapphireKey = false;
            }
            r.removeRelicReward(a.getIdx1());
            break;

        case GameAction::RewardsActionType::SKIP:
            gc.regainControl();
            break;

        default:
            break;
    }
}

void executeShopAction(GameContext &gc, const GameAction a) {
    auto &s = gc.info.shop;

    switch (a.getRewardsActionType()) {
        case GameAction::RewardsActionType::CARD:
            s.buyCard(gc, a.getIdx1());
            break;

        case GameAction::RewardsActionType::POTION:
            s.buyPotion(gc, a.getIdx1());
            break;

        case GameAction::RewardsActionType::RELIC:
            s.buyRelic(gc, a.getIdx1());
            break;

        case GameAction::RewardsActionType::CARD_REMOVE:
            s.buyCardRemove(gc);
            break;

        case GameAction::RewardsActionType::SKIP:
            gc.regainControl();
            break;

        default:
#ifdef sts_asserts
            assert(false);
#endif
            break;
    }
}

void GameAction::execute(GameContext &gc) const {
#ifdef sts_asserts
    if (!isValidAction(gc)) {
        std::cerr << "invalid game action taken: ";
        printDesc(std::cerr, gc);
        std::cerr << " seed: " << gc << std::endl;
        assert(false);
    }
#endif

    if (isPotionAction()) {
        if (isPotionDiscard()) {
            gc.discardPotionAtIdx(getIdx1());
        } else {
            gc.drinkPotionAtIdx(getIdx1());
        }
        return;
    }

    switch (gc.screenState) {
        case ScreenState::EVENT_SCREEN:
            if (gc.curEvent == Event::MATCH_AND_KEEP) {
                gc.chooseMatchAndKeepCards(getIdx1(), getIdx2());
            } else {
                gc.chooseEventOption(getIdx1());
            }
            break;

        case ScreenState::REWARDS:
            executeRewardsAction(gc, *this);
            break;

        case ScreenState::BOSS_RELIC_REWARDS:
            if (getRewardsActionType() == GameAction::RewardsActionType::RELIC) {
                gc.chooseBossRelic(getIdx1());
            } else {
                gc.regainControl();
            }
            break;

        case ScreenState::CARD_SELECT:
            gc.chooseSelectCardScreenOption(getIdx1());
            break;

        case ScreenState::MAP_SCREEN: {
            const auto select = getIdx1();

            // Check if WING_BOOTS is being used (i.e., selecting a non-connected room)
            bool usedWingBoots = false;
            if (gc.curMapNodeY != -1 && gc.curMapNodeY != 14) {
                const auto &curNode = gc.map->getNode(gc.curMapNodeX, gc.curMapNodeY);
                bool isConnected = false;
                for (int i = 0; i < curNode.edgeCount; ++i) {
                    if (curNode.edges[i] == select) {
                        isConnected = true;
                        break;
                    }
                }
                if (!isConnected && gc.relics.has(RelicId::WING_BOOTS)) {
                    usedWingBoots = true;
                }
            }

            gc.transitionToMapNode(select);

            // Consume WING_BOOTS use after successful transition
            if (usedWingBoots) {
                gc.relics.getRelicValueRef(RelicId::WING_BOOTS)--;
            }
            break;
        }

        case ScreenState::TREASURE_ROOM:
            if (getIdx1() == 0) {
                gc.openTreasureRoomChest();
            } else {
                gc.regainControl();
            }
            break;

        case ScreenState::REST_ROOM:
            gc.chooseCampfireOption(getIdx1());
            break;

        case ScreenState::SHOP_ROOM:
            executeShopAction(gc, *this);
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

std::vector<GameAction> getAllActionsInEventState(const sts::GameContext &gc) {
    // given that gc is in event screen state
    std::vector<GameAction> actions;

    auto bits = GameAction::getValidEventSelectBits(gc);
    int curIdx = 0;
    while (bits) {
        if (bits & 0x1) {
            actions.emplace_back(curIdx);
        }

        ++curIdx;
        bits >>= 1;
    }

    return actions;
}

std::vector<GameAction> getAllShopActions(const sts::GameContext &gc) {
    std::vector<GameAction> actions;

    const auto &s = gc.info.shop;
    for (int i = 0; i < 7; ++i) {
        auto price = s.cardPrice(i);
        if (price != -1 && gc.gold >= price) {
            actions.emplace_back(GameAction::RewardsActionType::CARD, i);
        }
    }

    for (int i = 0; i < 3; ++i) {
        auto price = s.relicPrice(i);
        if (price != -1 && gc.gold >= price) {
            actions.emplace_back(GameAction::RewardsActionType::RELIC, i);
        }
    }

    for (int i = 0; i < 3; ++i) {
        auto price = s.potionPrice(i);
        if (price != -1 && gc.gold >= price) {
            actions.emplace_back(GameAction::RewardsActionType::POTION, i);
        }
    }

    if (s.removeCost != -1 && gc.gold >= s.removeCost) {
        actions.emplace_back(GameAction::RewardsActionType::CARD_REMOVE);
    }

    actions.emplace_back(GameAction::RewardsActionType::SKIP);
    for (const auto &a : actions) {
        assert(a.isValidAction(gc));
    }
    return actions;
}

std::vector<GameAction> getAllRestActions(const sts::GameContext &gc) {
    std::vector<GameAction> actions;

    if (!gc.relics.has(RelicId::COFFEE_DRIPPER)) {
        actions.emplace_back(0);
    }

    if (!gc.relics.has(RelicId::FUSION_HAMMER) && gc.deck.getUpgradeableCount() > 0) {
        actions.emplace_back(1);
    }

    if (!gc.hasKey(Key::RUBY_KEY)) {
        actions.emplace_back(2);
    }

    if (gc.relics.has(RelicId::GIRYA) && gc.relics.getRelicValue(RelicId::GIRYA) != 3) {
        actions.emplace_back(3);
    }

    if (gc.relics.has(RelicId::PEACE_PIPE)) { // assume we have card to remove
        actions.emplace_back(4);
    }

    if (gc.relics.has(RelicId::SHOVEL)) { // assume we have card to remove
        actions.emplace_back(5);
    }

    if (actions.empty()) {
        actions.emplace_back(6);
    }

    return actions;
}

std::vector<GameAction> getAllRewardActions(const sts::GameContext &gc) {
    std::vector<GameAction> actions;

    const auto &r = gc.info.rewardsContainer;
    for (int i = 0; i < r.goldRewardCount; ++i) {
        actions.emplace_back(GameAction::RewardsActionType::GOLD);
    }

    for (int i = 0; i < r.cardRewardCount; ++i) {
        for (int x = 0; x < r.cardRewards[i].size(); ++x) {
            actions.emplace_back(GameAction::RewardsActionType::CARD, i, x);
        }
    }

    if (r.cardRewardCount > 0 && gc.hasRelic(RelicId::SINGING_BOWL)) {
        actions.emplace_back(GameAction::RewardsActionType::CARD, r.cardRewardCount - 1, 5);
    }

    for (int i = 0; i < r.relicCount; ++i) {
        actions.emplace_back(GameAction::RewardsActionType::RELIC, i);
    }

    if (r.emeraldKey || r.sapphireKey) {
        actions.emplace_back(GameAction::RewardsActionType::KEY);
    }

    for (int i = 0; i < r.potionCount; ++i) {
        actions.emplace_back(GameAction::RewardsActionType::POTION, i);
    }
    actions.emplace_back(GameAction::RewardsActionType::SKIP);

    return actions;
}

std::vector<GameAction> getAllMapActions(const sts::GameContext &gc) {
    std::vector<GameAction> actions;

    if (gc.curMapNodeY == 14) {
        actions.emplace_back(0);

    } else if (gc.curMapNodeY == -1) {
        for (const auto &node : gc.map->nodes[0]) {
            if (node.edgeCount > 0) {
                actions.emplace_back(node.x);
            }
        }

    } else {
        auto node = gc.map->getNode(gc.curMapNodeX, gc.curMapNodeY);
        for (int i = 0; i < node.edgeCount; ++i) {
            actions.emplace_back(node.edges[i]);
        }

        // Add WING_BOOTS bypass options
        if (gc.relics.has(RelicId::WING_BOOTS) && gc.relics.getRelicValue(RelicId::WING_BOOTS) > 0) {
            // Add all valid rooms on the next floor that aren't already connected
            for (int x = 0; x < 7; ++x) {
                const auto &nextFloorNode = gc.map->getNode(x, gc.curMapNodeY + 1);
                if (nextFloorNode.edgeCount > 0 || nextFloorNode.room != Room::NONE) {
                    // Check if this room is already in actions (connected by normal path)
                    bool alreadyConnected = false;
                    for (int i = 0; i < node.edgeCount; ++i) {
                        if (node.edges[i] == x) {
                            alreadyConnected = true;
                            break;
                        }
                    }
                    if (!alreadyConnected) {
                        actions.emplace_back(x);
                    }
                }
            }
        }
    }

    return actions;
}

std::vector<GameAction> getAllBossRelicRewardActions(const sts::GameContext &gc) {
    return {
        GameAction(GameAction::RewardsActionType::RELIC, 0),
        GameAction(GameAction::RewardsActionType::RELIC, 1),
        GameAction(GameAction::RewardsActionType::RELIC, 2),
        GameAction(GameAction::RewardsActionType::SKIP),
    };
}

std::vector<GameAction> GameAction::getAllActionsInState(const sts::GameContext &gc) {
    if (gc.outcome != GameOutcome::UNDECIDED) {
        return {};
    }

    switch (gc.screenState) {

        case ScreenState::EVENT_SCREEN:
            if (gc.curEvent == Event::MATCH_AND_KEEP) {
                // Two-card grid select: offer every pair of distinct, not-yet-kept face cards
                // (deckIdx == 0 marks a matched-and-kept slot). Each pick is a GameAction(i, j)
                // routed to chooseMatchAndKeepCards.
                std::vector<GameAction> actions;
                const auto &cards = gc.info.toSelectCards;
                const int n = static_cast<int>(cards.size());
                for (int i = 0; i < n; ++i) {
                    if (cards[i].card.id == CardId::INVALID || cards[i].deckIdx == 0) {
                        continue;
                    }
                    for (int j = i + 1; j < n; ++j) {
                        if (cards[j].card.id != CardId::INVALID && cards[j].deckIdx != 0) {
                            actions.emplace_back(i, j);
                        }
                    }
                }
                return actions;
            } else {
                return getAllActionsInEventState(gc);
            }

        case ScreenState::REWARDS:
            return getAllRewardActions(gc);

        case ScreenState::BOSS_RELIC_REWARDS:
            return getAllBossRelicRewardActions(gc);

        case ScreenState::CARD_SELECT: {
            std::vector<GameAction> actions;
            actions.reserve(gc.info.toSelectCards.size());
            for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
                actions.emplace_back(i);
            }
            return actions;
        }

        case ScreenState::MAP_SCREEN:
            return getAllMapActions(gc);

        case ScreenState::TREASURE_ROOM:
            return {0,1};

        case ScreenState::REST_ROOM:
            return getAllRestActions(gc);

        case ScreenState::SHOP_ROOM:
            return getAllShopActions(gc);

        case ScreenState::BATTLE:
        case ScreenState::INVALID:
        default:
            return {};
    }
}

int GameAction::getValidEventSelectBits(const GameContext &gc) {
    // given that game outcome is not undecided and screen state is event
    switch (gc.curEvent) {
        case Event::MATCH_AND_KEEP:
            return 0; // handle separately

        case Event::LAB:
        case Event::WHEEL_OF_CHANGE:
            return 0b1;

        case Event::ANCIENT_WRITING:
        case Event::DEAD_ADVENTURER:
        case Event::DUPLICATOR:
        case Event::OLD_BEGGAR:
        case Event::THE_DIVINE_FOUNTAIN:
        case Event::GHOSTS:
        case Event::THE_SSSSSERPENT:
        case Event::MASKED_BANDITS:
        case Event::HYPNOTIZING_COLORED_MUSHROOMS:
        case Event::MYSTERIOUS_SPHERE:
        case Event::THE_NEST:
        case Event::NOTE_FOR_YOURSELF:
        case Event::SCRAP_OOZE:
        case Event::SECRET_PORTAL:
        case Event::SHINING_LIGHT:
        case Event::THE_JOUST:
        case Event::THE_LIBRARY:
        case Event::THE_MAUSOLEUM:
        case Event::WORLD_OF_GOOP:
            return 0x3;

        case Event::BIG_FISH:
        case Event::FACE_TRADER:
        case Event::GOLDEN_SHRINE:
        case Event::NLOTH:
        case Event::SENSORY_STONE:
        case Event::WINDING_HALLS:
            return 0x7;

        case Event::NEOW: {
            // 4-option blessing or 2-option miniBlessing; unused slots are Bonus::INVALID.
            int validCount = 0;
            for (const auto &o : gc.info.neowRewards) {
                if (o.r != Neow::Bonus::INVALID) {
                    ++validCount;
                }
            }
            return (1 << validCount) - 1;
        }

        case Event::KNOWING_SKULL:
        case Event::THE_WOMAN_IN_BLUE:
            return 0xF;

        case Event::PLEADING_VAGRANT:
            if (gc.gold >= 85) {
                return 0x7;
            } else {
                return 0b110;
            }

        case Event::COLOSSEUM:
            if (gc.info.eventData == 0) { // first phase
                return 0x1;
            } else {
                return 0x3;
            }

        case Event::CURSED_TOME:
            switch (gc.info.eventData) { // event phase
                case 0:
                    return 0x3;
                case 1:
                case 2:
                case 3:
                    return 0x1 << (gc.info.eventData+1);

                case 4:
                    return 0x3 << (gc.info.eventData+1);

                default:
                    return 0;
            }

        case Event::DESIGNER_IN_SPIRE:{
            const auto upgradeOne = gc.info.upgradeOne;
            const auto cleanUpIsRemoveCard = gc.info.cleanUpIsRemoveCard;
            const bool unfavorable = gc.asc(15);
            const auto goldCost0 = unfavorable ? 50 : 40;
            int bits = 32;
            if (gc.gold >= goldCost0 && gc.deck.getUpgradeableCount() > 0) {
                if (upgradeOne) {
                    bits |= 1;
                } else {
                    bits |= 2;
                }
            }
            const auto goldCost1 = unfavorable ? 75 : 60;
            if (gc.gold >= goldCost1) {
                if (cleanUpIsRemoveCard) {
                    if (gc.deck.getTransformableCount(1) >= 1) {
                        bits |= 4;
                    }
                } else {
                    if (gc.deck.getTransformableCount(2) >= 2) {
                        bits |= 8;
                    }
                }
            }
            const auto goldCost2= unfavorable ? 110 : 90;
            if (gc.gold >= goldCost2) {
                if (gc.deck.getTransformableCount(1) >= 1) {
                    bits |= 16;
                }
            }
            return bits;
        }

        case Event::AUGMENTER:
            if (gc.deck.getTransformableCount(2) >= 2) {
                return 0x7;
            } else {
                return 0b101;
            }

        case Event::FALLING: {
            int bits = 0;
            if (gc.info.skillCardDeckIdx != -1) { // Skill
                bits |= 1;
            }
            if (gc.info.powerCardDeckIdx != -1) { // Power
                bits |= 2;
            }
            if (gc.info.attackCardDeckIdx != -1) {
                bits |= 4;
            }
            if (!bits) {
                return 8;
            } else {
                return bits;
            }
        }

        case Event::FORGOTTEN_ALTAR:
            if (gc.relics.has(sts::RelicId::GOLDEN_IDOL)) {
                return 0x7;
            } else {
                return 0b110;
            }

        case Event::GOLDEN_IDOL:
            if (!gc.relics.has(sts::RelicId::GOLDEN_IDOL)) { // map these to different selections
                return 0b11;
            } else { // phase 2
                return 0b11100;
            }

        case Event::WING_STATUE:
            if (gc.deck.hasCardForWingStatue()) {
                return 0x7;
            } else {
                return 0b101;
            }

        case Event::LIVING_WALL:
            if (gc.deck.getUpgradeableCount() > 0) {
                return 0x7;
            } else {
                return 0x3;
            }

        case Event::MINDBLOOM:
            if (gc.floorNum <= 40) {
                return 0x7;
            } else {
                return 0b1011;
            }

        case Event::PURIFIER:
        case Event::TRANSMORGRIFIER:
            if (gc.deck.getTransformableCount() > 0) {
                return 0x3;
            } else {
                return 0x2;
            }

        case Event::THE_CLERIC:
            if (gc.gold >= (gc.asc(15) ? 75 : 50)) {
                return 0x7;
            } else {
                return 0b101;
            }

        case Event::THE_MOAI_HEAD:
            if (gc.hasRelic(sts::RelicId::GOLDEN_IDOL)) {
                return 0x7;
            } else {
                return 0b101;
            }

        case Event::TOMB_OF_LORD_RED_MASK:
            if (gc.hasRelic(sts::RelicId::RED_MASK)) {
                return 0b101;
            } else {
                return 0b110;
            }

        case Event::UPGRADE_SHRINE:
            if (gc.deck.getUpgradeableCount() > 0) {
                return 0x3;
            } else {
                return 0x2;
            }

        case Event::VAMPIRES:
            if (gc.relics.has(sts::RelicId::BLOOD_VIAL)) {
                return 0x7;
            } else {
                return 0b110;
            }

        case Event::WE_MEET_AGAIN: {
            int bits = 8;
            if (gc.info.potionIdx != -1) {
                bits |= 1;
            }
            if (gc.info.gold != -1) {
                bits |= 2;
            }
            if (gc.info.cardIdx != -1) {
                bits |= 4;
            }
            return bits;
        }

        case Event::OMINOUS_FORGE: {
            if (gc.deck.getUpgradeableCount() > 0) {
                return 0x7;
            } else {
                return 0x6;
            }
        }

        case Event::BONFIRE_SPIRITS: // we skip the select phase of this event
        case Event::INVALID:
        case Event::MONSTER:
        case Event::REST:
        case Event::SHOP:
        case Event::TREASURE:
        default:
            return 0;
    }
}
