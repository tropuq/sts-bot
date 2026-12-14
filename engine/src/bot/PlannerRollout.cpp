// sts-bot code, not part of Ziegler's fork (see NOTICE.md).

#include "bot/PlannerRollout.h"

#include <algorithm>

#include "bot/NextTurn.h"

namespace sts::search {
    std::size_t hashBattleState(const BattleContext &bc);
}

namespace sts::bot {

    namespace {
        constexpr float WON = 1000.f;

        // HP taken from the enemies alive at start (a dead, escaped or half-dead enemy has 0).
        int damageTaken(const BattleContext &start, const BattleContext &x) {
            int dealt = 0;
            const int n = std::min(start.monsters.monsterCount, x.monsters.monsterCount);
            for (int i = 0; i < n; ++i) {
                const auto &a = start.monsters.arr[i];
                if (a.isDeadOrEscaped() || a.isHalfDead()) {
                    continue;
                }
                const auto &b = x.monsters.arr[i];
                const int after = (b.isDeadOrEscaped() || b.isHalfDead()) ? 0 : std::max(0, b.curHp);
                dealt += std::max(0, std::max(0, a.curHp) - after);
            }
            return dealt;
        }

        int powersPlayed(const BattleContext &bc) {
            return bc.player.cardsPlayedThisTurn - bc.player.attacksPlayedThisTurn - bc.player.skillsPlayedThisTurn;
        }

        PlannerConfig plannerConfig(const PlannerRolloutConfig &cfg) {
            PlannerConfig pc;
            pc.customLeaves = true;
            pc.maxNodes = cfg.maxNodes;
            pc.maxTotalNodes = std::max(cfg.maxTotalNodes, cfg.maxNodes);
            pc.chanceSamples = std::max(1, cfg.chanceSamples);
            pc.maxChanceDepth = cfg.maxChanceDepth;
            pc.potionDepth = cfg.potions ? 0 : -1;
            return pc;
        }
    }

    float plannerRolloutValue(const PlannerRolloutConfig &cfg, const BattleContext &start, const BattleContext &x) {
        if (x.outcome == Outcome::PLAYER_VICTORY) {
            return WON + static_cast<float>(x.player.curHp);
        }
        if (x.outcome == Outcome::PLAYER_LOSS) {
            return -WON;
        }
        int lost = std::max(0, start.player.curHp - x.player.curHp);
        float later = 0.f;
        if (x.turn == start.turn) {     // a turn that ended by itself has its enemy turn in curHp already
            lost += std::max(0, incomingDamage(x) - x.player.block);
            later = cfg.strengthWeight * static_cast<float>(x.player.strength - start.player.strength)
                    + cfg.dexterityWeight * static_cast<float>(x.player.dexterity - start.player.dexterity)
                    + cfg.powerWeight * static_cast<float>(std::max(0, powersPlayed(x) - powersPlayed(start)));
        }
        return static_cast<float>(damageTaken(start, x)) - cfg.lossWeight * static_cast<float>(lost) + later;
    }

    PlannerRollout::PlannerRollout(const PlannerRolloutConfig &c) : cfg(c), planner(plannerConfig(c)) {}

    bool PlannerRollout::choose(const BattleContext &bc, search::Action &out) {
        // Card choices stay SimpleAgent's: the search hash need not tell two choice screens apart, and a line that
        // went through one is planned again when the state differs from it.
        if (bc.inputState != InputState::PLAYER_NORMAL) {
            return false;
        }
        const std::size_t h = search::hashBattleState(bc);
        if (pos < line.size() && line[pos].first == h && line[pos].second.isValidAction(bc)) {
            out = line[pos++].second;
            ++st.followed;
            return true;
        }
        bool winCheck = false;
        if (cfg.criticalOnly) {
            const bool dies = incomingDamage(bc) - bc.player.block >= bc.player.curHp;
            int enemies = 0;
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                const auto &m = bc.monsters.arr[i];
                if (!m.isDeadOrEscaped() && !m.isHalfDead()) {
                    enemies += std::max(0, m.curHp) + m.block;
                }
            }
            const bool mayWin = enemies <= cfg.winGate;
            if (!dies && !mayWin) {
                line.clear();
                return false;
            }
            ++st.critical;
            winCheck = !dies;
        }
        planner.plan(bc);
        ++st.plans;
        st.nodes += planner.stats().nodes;
        planner.valueLeaves([&](int, const BattleContext &x, TurnPlanner::LeafHow) {
            return plannerRolloutValue(cfg, bc, x);
        });
        if (winCheck) {
            const auto &vals = planner.rootValues();
            const float best = vals.empty() ? -WON : *std::max_element(vals.begin(), vals.end());
            if (best < WON) {           // no line wins this turn: the table plays it
                ++st.noWin;
                line.clear();
                return false;
            }
        }
        planner.bestLine(line);
        pos = 0;
        if (line.empty() || line[0].first != h || !line[0].second.isValidAction(bc)) {
            line.clear();
            ++st.fallbacks;
            return false;
        }
        out = line[pos++].second;
        return true;
    }
}
