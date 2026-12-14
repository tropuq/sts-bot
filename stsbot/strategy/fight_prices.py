"""What a fight's outcome is worth to the run, by the value networks of the policy that plays acts 2-4 (CR0 of PLAN.md
14.2, the end of part 10: the user's idea of 2026-11-26 21:29, prices at the end of tm's rollouts that depend on the
game's state).

At a fight's start (acts 2-4, not the Heart) post_context(chain, gc, kind) says how the policy values the state after
the fight, the way its own decisions value it:

- act 2 and act 3 hallways, events and elites: V_2 or V_3 at the best of the nodes the map lets the player enter next
  (how act2_policy and act3_policy value a node's rewards; in act 3 0 when the keys can no longer all be held);
- act 2's boss: W_3 at act 3's start, healed as the act transition heals;
- act 3's first boss: V_3 at the second boss's start; the second boss: W_4 at act 4's start, healed;
- act 4's elite: the Heart's network (stsbot.strategy.value_policy, the "heart" point).

probe(chain, gc, kind) values variants of the state at the fight's start as if the fight had just ended: HP on a grid
of max HP shares, and at a reference HP (the start less a usual loss for the room) each potion held taken away, a
Parasite added, gold -50 and +50, and max HP +3 (Feed). The values are P(Heart), the networks' outcome, so their
differences are the strategic prices of what a fight can change. The fight's rewards are left out: they are the same
in every variant. Nothing here changes the game: it reads the state and calls the networks (no random draws).
"""
from __future__ import annotations

import math
import numpy as np
import slaythespire as sts

from stsbot.strategy import boundary as B

HP_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # shares of max HP
REF_LOSS = {"hallway": 0.10, "event": 0.10, "elite": 0.18, "boss": 0.28}  # a fight's usual HP loss, share of max HP
SLOPE_STEP = 0.05  # the local slope's step below the reference HP, share of max HP
GOLD_STEP = 50
MAX_HP_STEP = 3


def _policy(chain, name: str):
    for p in getattr(chain, "policies", [chain]):
        if type(p).__name__ == name:
            return p
    return None


def post_context(chain, gc, kind: str):
    """(network, policy, places, keys reachable) that value the state after this fight, or None (act 1, the Heart, a
    policy of iteration 0 without the network)."""
    act, room = int(gc.act), kind.split("-")[1]
    if act == 2:
        p = _policy(chain, "Act2Policy")
        if p is None:
            return None
        if room == "boss":
            return ("w3", p, None, True) if "w3" in p.nets else None
        return ("v2", p, p._next_places(gc), True) if "v2" in p.nets else None
    if act == 3:
        p = _policy(chain, "Act3Policy")
        vp = _policy(chain, "ValuePolicy")
        second_boss = room == "boss" and (
            int(gc.floor_num) >= 51 or (p is not None and not p._next_places(gc))
        )
        if second_boss:
            keys_ok = bool(gc.red_key and gc.green_key and gc.blue_key)
            if vp is not None and "shop" in vp.nets:
                return ("shop4", vp, None, keys_ok)
            if p is not None and "w4" in p.nets:
                return ("w4", p, None, keys_ok)
            return None
        if p is None or "v3" not in p.nets:
            return None
        from stsbot.strategy.act3_policy import keys_reachable, nodes_ahead
        nxt = p._next_places(gc)
        return ("v3", p, nxt, bool(keys_reachable(gc, nodes_ahead(gc))))
    if act == 4 and room == "elite":
        p = _policy(chain, "ValuePolicy")
        return ("heart", p, None, True) if p is not None and "heart" in p.nets else None
    return None


def values(ctx, states: list) -> np.ndarray:
    """P(Heart) of states after the fight, as ctx (post_context) values them."""
    net, p, places, ok = ctx
    if net == "v2":
        items = [(s, pl, rm, ah) for s in states for (pl, rm, ah) in places]
        return p.values_v2(items).reshape(len(states), len(places)).max(1)
    if net == "v3":
        reach = [(pl, rm, ah) for (pl, rm, ah, r) in places if r]
        if not ok or not reach:
            return np.zeros(len(states))
        items = [(s, pl, rm, ah) for s in states for (pl, rm, ah) in reach]
        return p.values_v3(items).reshape(len(states), len(reach)).max(1)
    if net == "w3":
        return np.asarray(p.values(states, "w3"), dtype=float)
    if net == "w4":
        return np.asarray(p.values("w4", states), dtype=float)
    if net == "shop4":
        from stsbot.strategy.act3_policy import w4_state
        from stsbot.strategy.value_policy import point_state
        return np.asarray(p.values("shop", [point_state(w4_state(s), "shop") for s in states]), dtype=float)
    from stsbot.strategy.value_policy import point_state
    return np.asarray(p.values("heart", [point_state(s, "heart") for s in states]), dtype=float)


def probe(chain, gc, kind: str) -> dict | None:
    """The fight's post-fight values (see the module's text), or None when no network of the policy values them."""
    ctx = post_context(chain, gc, kind)
    if ctx is None:
        return None
    s = B.state(gc)
    mx, hp = int(s["max_hp"]), int(s["hp"])
    room = kind.split("-")[1]
    ref = max(1, min(hp, round(hp - REF_LOSS.get(room, 0.1) * mx)))
    step = max(1, round(SLOPE_STEP * mx))
    grid = sorted({max(1, round(f * mx)) for f in HP_GRID})
    states, names = [], []

    def add(name, **kw):
        states.append({**s, **kw})
        names.append(name)

    for h in grid:
        add(f"hp{h}", hp=h)
    add("ref", hp=ref)
    add("ref_lo", hp=max(1, ref - step))
    pots = list(s["potions"])
    for i in range(len(pots)):
        add(f"pot{i}", hp=ref, potions=pots[:i] + pots[i + 1:])
    add("parasite", hp=ref, deck=s["deck"] + [["PARASITE", 0]])
    add("gold_lo", hp=ref, gold=max(0, int(s["gold"]) - GOLD_STEP))
    add("gold_hi", hp=ref, gold=int(s["gold"]) + GOLD_STEP)
    add("maxhp", hp=ref + MAX_HP_STEP, max_hp=mx + MAX_HP_STEP)
    v = values(ctx, states)
    return {"net": ctx[0], "places": len(ctx[2] or ()), "keys_ok": ctx[3], "hp": hp, "max_hp": mx, "ref": ref,
            "step": step, "grid": grid, "potions": pots, "gold": int(s["gold"]), "keys": s["keys"], "boss": s["boss"],
            "x": int(gc.cur_map_node_x), "y": int(gc.cur_map_node_y), "deck_size": len(s["deck"]),
            "v": {n: round(float(x), 6) for n, x in zip(names, v)}}


# CR0's prices in tm's units and CR1's per-fight weights (scripts/cr0_prices.py, real_builder --price-weights). The
# unit: at each fight, 1 raw HP at the fight's usual end HP (the reference) keeps today's weight in tm, E tm units (1,
# or 1/4 in a boss room, where tm counts the HP after the act's heal: 3/4 of what is missing at A20); the networks'
# price of a change in raw HP (its value difference over the local HP slope) times E is its price in tm's units. At act
# 3's first boss tm's 1/4 is wrong (the second boss follows with no heal; Q3), so the part "act3boss" gives that fight
# hp_weight 4 (E 1). Every price is clamped to 1/4..4 times today's.
TM_PRICES = {"win": 53.0, "potion": 11.0, "parasite": 12.0, "gold": 0.25, "max_hp": 2.0}  # tm's fixed prices
CLAMP = (0.25, 4.0)
FAIRY_RESTORE = 0.3  # a Fairy in a Bottle's heal, share of max HP: tm also counts it (death_save_weight 1)
WEIGHT_PARTS = ("potions", "parasite", "gold", "act3boss", "table", "tablep",
                "tablev", "tablevl", "tablev2l", "tablev3l", "tablev4l", "tablev3lm", "tablevs", "tablevq",
                "tabletm", "rpm3", "rpm4", "rel", "relfloor", "relflat", "lvl125", "lvl15", "lvl20",
                "lps10", "lps30", "lps0",
                "potlogit", "potlogit34", "potlogit34f", "potlogit34f3", "potlogit3f", "potlogit34fx", "potlogit34fr", "potlogit4",
                "pottable", "pottable34", "pottable2", "potgain", "ib", "rcx",
                "ap1", "ap2", "ap3", "ap_roll", "aps1", "aps2", "aps3", "ap_root", "ap_root0", "ap_root_late", "ap_root_n2")
# Per-turn anti-panic potion price scaling (2026-12-03, opt-in):
# Uses PanicNet (or pure p_rollout ablation ap_roll) once per turn in act 3-4 elite/boss fights
# when holding >=1 non-Fairy potion to scale potion_factors up when P_tm_nopot(win) is high
# while p_rollout is low (false rollout panic).
# aps1/aps2: safe additive variants (min_p_tm=0.90/0.88, hard absolute cap max_factor=2.8/3.2 -> max 30.8/35.2 HP,
# strictly below win_bonus=53 so the bot never dies to save a potion in 3-elite).
# aps3: adds PanicNet's second head min_hp_tm=0.55 (0/9 life-saving drinks touched on OOS p1.jsonl, 47.9% false
# panic caught) and gentler cap max_factor=2.4 (26.4 HP) to protect boss1 survival.
# ap_root / ap_root0: surgical post-search MCTS root correction (user request 2026-12-03 14:32):
# leaves potion prices and the MCTS tree completely untouched; triggers ONLY when the root's best action is
# drinking a non-Fairy/non-Fruit potion and subtracts ONLY the artificial win-bonus term 53*(dp_roll - dp_real)
# computed from 64 paired rollouts + PanicNet, preserving 100% of genuine HP-saving drinks.
AP_KINDS = frozenset({"3-elite", "3-boss", "4-elite"})
AP_PARTS = {
    "ap1": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "k": 1.5, "min_p_tm": 0.75, "max_mult": 2.5, "rollouts": 32},
    "ap2": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "k": 2.5, "min_p_tm": 0.75, "max_mult": 3.0, "rollouts": 32},
    "ap3": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "k": 4.0, "min_p_tm": 0.75, "max_mult": 3.5, "rollouts": 32},
    "ap_roll": {"mode": "roll", "k": 2.5, "max_mult": 2.5, "rollouts": 32},
    "aps1": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "additive": True, "k": 2.0, "min_p_tm": 0.90, "max_factor": 2.8, "rollouts": 32},
    "aps2": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "additive": True, "k": 2.5, "min_p_tm": 0.88, "max_factor": 3.2, "rollouts": 32},
    "aps3": {"mode": "net", "net_path": "data/panic_probe/pn1.pt", "additive": True, "k": 2.0, "min_p_tm": 0.90, "min_hp_tm": 0.55, "max_factor": 2.4, "rollouts": 32},
    "ap_root": {"mode": "root", "net_path": "data/panic_probe/pn1.pt", "scale": 1.0, "min_p_tm": 0.85, "min_hp_tm": 0.0, "rollouts": 64},
    "ap_root0": {"mode": "root", "net_path": "data/panic_probe/pn1.pt", "scale": 0.75, "min_p_tm": 0.88, "min_hp_tm": 0.45, "rollouts": 64},
    "ap_root_late": {"mode": "root", "net_path": "data/panic_probe/pn1.pt", "scale": 1.0, "min_p_tm": 0.85, "min_hp_tm": 0.0, "rollouts": 64, "late_only": True},
    "ap_root_n2": {"mode": "root", "net_path": "data/panic_probe/pn2.pt", "scale": 1.0, "min_p_tm": 0.85, "min_hp_tm": 0.0, "rollouts": 64},
}
# Logit-scale per-potion factors from the networks (2026-12-02): avoids slope<=0 drops (5% HP step), works from
# 1 held potion (not only >=2), removes sigmoid compression at high P(Heart) (e.g. Duplication/Heart of Iron at 93-97%),
# adds a heal-floor for Blood/Regen in non-boss fights (prevents burning Blood Potion in hallways above 70% HP),
# and lowers lost_potion_share to 0.30 so pricey potions (18-22) do not inflate death-with-potion rewards.
# part -> (use_shop4, allowed_nets or None, clamp, context_bounds):
#   potlogit: each act's post_context net with per-net dlogit reference, clamp 0.50..2.00 (5.5..22);
#   potlogit34: skips act 2 (v2/w3), prices acts 3-4 with v3/w4/shop4/heart, clamp 0.50..2.00 (5.5..22);
#   potlogit34f: same as potlogit34 with a floor of 1.0 (never drops below tm's 11 -> 11..22);
#   potlogit34f3: same as potlogit34f with a higher cap of 2.6 (11..28.6);
#   potlogit3f: act 3 only (v3/w4/shop4, leaves 4-elite at tm's default 11), clamp 1.0..2.0 (11..22);
#   potlogit34fx: context-aware bounds (full slots 0.80 / White Beast 0.60 in act 3 non-boss, boss1 1.0..1.8,
#                 boss2 1.0..2.0, 4-elite 1.0..1.5 with lps=0.20);
#   potlogit4: always queries act 4's ValuePolicy "shop" net (legacy test; OOD on act 2 starts).
POTLOGIT_CLAMP = (0.50, 2.0)
POTLOGIT_FLOOR_CLAMP = (1.0, 2.0)
POTLOGIT_FLOOR_HI_CLAMP = (1.0, 2.6)
POTLOGIT_PARTS = {
    "potlogit": (False, None, POTLOGIT_CLAMP, False),
    "potlogit34": (False, frozenset({"v3", "w4", "shop4", "heart"}), POTLOGIT_CLAMP, False),
    "potlogit34f": (False, frozenset({"v3", "w4", "shop4", "heart"}), POTLOGIT_FLOOR_CLAMP, False),
    "potlogit34f3": (False, frozenset({"v3", "w4", "shop4", "heart"}), POTLOGIT_FLOOR_HI_CLAMP, False),
    "potlogit3f": (False, frozenset({"v3", "w4", "shop4"}), POTLOGIT_FLOOR_CLAMP, False),
    "potlogit34fx": (False, frozenset({"v3", "w4", "shop4", "heart"}), POTLOGIT_FLOOR_CLAMP, True),
    "potlogit34fr": (False, frozenset({"v3", "w4", "shop4", "heart"}), POTLOGIT_FLOOR_CLAMP, "relics"),
    "potlogit4": (True, None, POTLOGIT_CLAMP, False),
}
POTLOGIT_REF = 0.25   # fallback dlogit -> factor 1.0 (tm's 11)
# Calibrated per post_context network from 100-state single-potion probes (2026-12-02):
# v3 (v3zt on h35at / BOSS1 / BOSS2): mean dlogit ~0.152; shop4 (vs4e3,vs4f3 on boss3b): ~0.243;
# heart (vh4c,vh4d on act-4 elite): ~0.438 (median 0.487).
POTLOGIT_REF_BY_NET = {
    "v2": 0.15,
    "w3": 0.15,
    "v3": 0.16,
    "w4": 0.25,
    "shop4": 0.25,
    "heart": 0.45,
}
POTLOGIT_LPS = 0.30
# Relic counters (user's request 2026-12-04 08:49: Incense Burner and the other relics' counters in the bot). A won
# fight's bonus in tm HP by the counter a relic carries into the next fight (EvalWeights.set_relic_counter_bonus).
# 'ib': Incense Burner (Intangible every 6 turns), map-aware tables below (PLAN.md 2026-12-03, #4501/#4510/#4511;
# share/walka/incense-burner-next-rebuild). Every entry is <= 9.5 HP, under tm's 11 HP potion price, so the search
# never drinks a potion just to stall for a counter. Fair: reads only the act, the map row and the visible act boss
# (never second_boss or hidden RNG).
IB_HEART = (3.5, 2.8, 0.0, 9.5, 8.8, 0.7)          # 4-elite -> Heart (#4510: +4.46 +- 1.69 pp, z=+2.64)
IB_SHIELD_SPEAR = (0.0, 0.0, 0.8, 4.0, 9.5, 2.4)   # 3-boss2 -> 4-elite (#4501: c=4 T2 +19.14 HP-eq)
IB_ACT2_ELITE = (0.0, 0.7, 2.2, 2.6, 3.4, 5.0)     # early/mid act 2 -> random 2-elite (c=5 T1, #4511)
IB_ACT3_ELITE = (0.8, 2.5, 0.0, 3.3, 5.5, 1.7)     # early/mid act 3 -> random 3-elite (c=4 T2, #4511)
IB_ACT2_BOSS = {
    "AUTOMATON": (9.5, 1.2, 6.5, 1.6, 5.8, 0.0),   # c=0 T6 Hyper Beam (+23.01 HP-eq, z=+7.3)
    "COLLECTOR": (2.7, 2.9, 0.0, 5.8, 6.5, 3.1),   # c=4,3 (+9.85 HP-eq)
    "CHAMP": (0.2, 1.6, 2.2, 5.0, 0.0, 2.9),       # c=3 (+6.48 HP-eq)
}
IB_ACT3_BOSS = {
    "AWAKENED_ONE": (3.1, 0.0, 3.2, 6.5, 6.0, 5.0),
    "DONU_AND_DECA": (0.0, 1.9, 5.5, 3.6, 4.5, 5.2),
    "TIME_EATER": (0.5, 0.0, 4.6, 5.3, 3.5, 5.5),
}


# 'rcx': the other relics with a counter carried between fights, only where the next fight is known: the act 3 second
# boss (next: the act 4 elite) and the act 4 elite (next: the Heart). Half the gain measured over the worst counter
# (research/2026-12-04-liczniki-reliktow/counter_values.py on #4501: same deck and seed at each counter; noisy, and a
# Happy Flower bonus of 5.5 cost -2.6 +- 1.4 Heart points in rcc1). Happy Flower is out since 2026-12-04 10:35: at half
# the gain its bonus still cost -3.8 +- 1.5 Heart points in the chains rcc3 (the elite played worse for a counter that
# did not pay at the Heart). Pen Nib, Nunchaku and Ink Bottle were measured at
# 0 and 9 only, the counters between get a straight line. Sundial measured noise both ways: no bonus. Before the act 3
# second boss (3-boss) every relic but Incense Burner measured under 2.5 HP: no bonus.
RCX_NEXT = {
    "4-elite": {  # the end of act 3's second boss
        "PEN_NIB": tuple(round(1.4 * c / 9, 2) for c in range(10)),
        "NUNCHAKU": tuple(round(1.8 * c / 9, 2) for c in range(10)),
        "INK_BOTTLE": tuple(round(2.0 * c / 9, 2) for c in range(10)),
    },
    "4-boss": {  # the end of the act 4 elite
        "PEN_NIB": tuple(round(1.1 * c / 9, 2) for c in range(10)),
        "NUNCHAKU": tuple(round(1.3 * c / 9, 2) for c in range(10)),
        "INK_BOTTLE": tuple(round(3.2 * c / 9, 2) for c in range(10)),
    },
}


def other_counter_bonus(gc, kind: str) -> dict | None:
    """'rcx': {relic name: bonus by counter} for the relics other than Incense Burner the player holds, or None."""
    if kind == "4-elite":
        nxt = "4-boss"
    elif kind == "3-boss" and int(gc.act) == 3 and int(gc.floor_num) >= 51:
        nxt = "4-elite"
    else:
        return None
    held = {r.id.name for r in gc.relics}
    out = {k: v for k, v in RCX_NEXT[nxt].items() if k in held}
    return out or None


def incense_burner_bonus(gc, kind: str) -> tuple[float, ...] | None:
    """Empirical victory-only Incense Burner bonus tuple (counters 0..5) for this fight, or None."""
    if kind == "4-boss":
        return None
    if not any(r.id == sts.RelicId.INCENSE_BURNER for r in gc.relics):
        return None
    act = int(gc.act)
    if kind == "4-elite":
        return IB_HEART
    if act == 3:
        if kind == "3-boss":
            if int(gc.floor_num) >= 51:
                return IB_SHIELD_SPEAR
            # First Act-3 boss -> unknown 2nd Act-3 boss (average of the other two; never reads second_boss).
            first = getattr(gc.boss, "name", "")
            others = [v for k, v in IB_ACT3_BOSS.items() if k != first]
            if not others:
                others = list(IB_ACT3_BOSS.values())
            avg = [sum(v[c] for v in others) / len(others) for c in range(6)]
            lo = min(avg)
            hi = max(avg)
            if hi <= lo:
                return None
            scale = 5.5 / (hi - lo)
            return tuple(round((x - lo) * scale, 2) for x in avg)
        if int(gc.cur_map_node_y) >= 11:
            return IB_ACT3_BOSS.get(getattr(gc.boss, "name", ""), IB_ACT3_ELITE)
        return IB_ACT3_ELITE
    if act == 2:
        if kind == "2-boss":
            return None  # next fight is an Act-3 hallway; do not stall on Act-2 boss
        if int(gc.cur_map_node_y) >= 11:
            return IB_ACT2_BOSS.get(getattr(gc.boss, "name", ""), IB_ACT2_ELITE)
        return IB_ACT2_ELITE
    return None

# Static data-driven potion price table (2026-12-03, user request 20:53): derived from median dlogit
# on 120 clean Act-4 entries (vs4e3,vs4f3 and vh4c,vh4d), clamped to [1.0, 2.0] (11..22 HP) with
# lost_potion_share=0.30 and Blood/Regen heal-floor. Works in acts 2-4 with zero network calls.
POTTABLE_A23 = {
    "ENTROPIC_BREW": 2.00,
    "DUPLICATION_POTION": 2.00,
    "POWER_POTION": 1.96,
    "ANCIENT_POTION": 1.76,
    "HEART_OF_IRON": 1.71,
    "BLOOD_POTION": 1.64,
    "LIQUID_MEMORIES": 1.49,
    "GAMBLERS_BREW": 1.41,
    "SNECKO_OIL": 1.40,
    "COLORLESS_POTION": 1.40,
    "WEAK_POTION": 1.29,
    "ATTACK_POTION": 1.29,
    "BLESSING_OF_THE_FORGE": 1.28,
    "BLOCK_POTION": 1.26,
    "DISTILLED_CHAOS": 1.25,
    "FEAR_POTION": 1.22,
    "REGEN_POTION": 1.18,
    "SKILL_POTION": 1.11,
    "CULTIST_POTION": 1.03,
    "ENERGY_POTION": 1.03,
    "SWIFT_POTION": 1.03,
    "SPEED_POTION": 1.01,
}
POTTABLE_E4 = {
    "ENTROPIC_BREW": 2.00,
    "POWER_POTION": 2.00,
    "HEART_OF_IRON": 1.89,
    "DUPLICATION_POTION": 1.77,
    "ANCIENT_POTION": 1.67,
    "DISTILLED_CHAOS": 1.50,
    "BLOOD_POTION": 1.47,
    "WEAK_POTION": 1.40,
    "REGEN_POTION": 1.37,
    "BLOCK_POTION": 1.25,
    "GAMBLERS_BREW": 1.23,
    "LIQUID_MEMORIES": 1.20,
    "SWIFT_POTION": 1.04,
}


POTTABLE_A2_EARLY = {
    # Early/mid Act 2 (floor < 28): gentler ceiling (~18 HP) so tm still spends potions to survive
    # brutal Act-2 elites (Slavers, Book of Stabbing), while protecting top scaling/utility potions.
    "ENTROPIC_BREW": 1.75,
    "DUPLICATION_POTION": 1.65,
    "POWER_POTION": 1.60,
    "ANCIENT_POTION": 1.50,
    "HEART_OF_IRON": 1.45,
    "BLOOD_POTION": 1.50,
    "LIQUID_MEMORIES": 1.35,
    "GAMBLERS_BREW": 1.35,
    "SNECKO_OIL": 1.30,
    "COLORLESS_POTION": 1.25,
    "BLOCK_POTION": 1.20,
    "DISTILLED_CHAOS": 1.20,
    "WEAK_POTION": 1.15,
    "REGEN_POTION": 1.15,
    "BLESSING_OF_THE_FORGE": 1.15,
    "ATTACK_POTION": 1.15,
    "FEAR_POTION": 1.10,
}


# potgain (2026-12-04): prices by what a potion of each kind really gives in a fight (scripts/potion_sweep.py
# ps1: full tm on 1000 real hallway and elite fights of people's learning decks, the same fight without and with the potion;
# HP + 53 x win, shrunk for noise), price = 20 HP x sqrt(strength / mean strength), so 12.6 (Ancient) to 27.5 (Blood). The
# level and the square root come from research/2026-12-04-pomiar-mikstur (kind_cv.py: the dynamic program over a run's
# fights). Acts 2-4 but the Heart, lost_potion_share 0.30, no network calls. The Fairy, Smoke Bomb and Fruit Juice keep
# tm's prices (not measured); Entropic Brew, not measured either, has the mean.
POTGAIN = {
    "BLOOD_POTION": 2.52,
    "DISTILLED_CHAOS": 2.30,
    "REGEN_POTION": 2.30,
    "HEART_OF_IRON": 2.23,
    "SNECKO_OIL": 2.13,
    "BLOCK_POTION": 2.03,
    "DUPLICATION_POTION": 2.00,
    "POWER_POTION": 1.99,
    "SKILL_POTION": 1.94,
    "ATTACK_POTION": 1.93,
    "LIQUID_MEMORIES": 1.90,
    "GAMBLERS_BREW": 1.88,
    "COLORLESS_POTION": 1.83,
    "BLESSING_OF_THE_FORGE": 1.82,
    "SWIFT_POTION": 1.81,
    "FLEX_POTION": 1.80,
    "ENERGY_POTION": 1.77,
    "STRENGTH_POTION": 1.65,
    "FIRE_POTION": 1.65,
    "CULTIST_POTION": 1.60,
    "WEAK_POTION": 1.57,
    "ESSENCE_OF_STEEL": 1.54,
    "FEAR_POTION": 1.53,
    "EXPLOSIVE_POTION": 1.48,
    "LIQUID_BRONZE": 1.45,
    "SPEED_POTION": 1.41,
    "ELIXIR_POTION": 1.37,
    "DEXTERITY_POTION": 1.30,
    "ANCIENT_POTION": 1.16,
    "ENTROPIC_BREW": 1.82,
}

def pottable_factors(gc, kind: str, acts_34_only: bool = False, act2_only: bool = False) -> dict[str, float]:
    """Static data-driven potion factors (11..22 HP) with zero network queries."""
    act = int(gc.act)
    if kind == "4-boss" or (acts_34_only and act < 3) or (act2_only and act != 2):
        return {}
    s = B.state(gc)
    pots = [n for n in s["potions"] if n and n != "FAIRY_POTION"]
    if not pots:
        return {}
    room = kind.split("-")[1]
    boss = room == "boss"
    if kind == "4-elite":
        tbl = POTTABLE_E4
    elif act == 2 and (not boss) and int(s.get("floor", 0)) < 28:
        tbl = POTTABLE_A2_EARLY
    else:
        tbl = POTTABLE_A23
    relics = set(s.get("relics") or ())
    bloom = "MARK_OF_THE_BLOOM" in relics
    bark = 2.0 if "SACRED_BARK" in relics else 1.0
    mx = int(s["max_hp"])
    first_act3_boss = boss and act == 3 and int(s.get("floor", 0)) < 51
    no_act_heal = (not boss) or first_act3_boss or bloom
    out = {}
    for name in dict.fromkeys(pots):
        fac = tbl.get(name, 1.0)
        if no_act_heal and not bloom:
            if name == "BLOOD_POTION":
                fac = max(fac, min(2.5, (0.20 * bark * mx + 2.0) / TM_PRICES["potion"]))
            elif name == "REGEN_POTION":
                fac = max(fac, min(2.5, (15.0 * bark) / TM_PRICES["potion"]))
        out[name] = round(fac, 4)
    return out
# per-state relative potion prices: part -> (a factor's least value, flat) (rel_factors); 'relflat' is relfloor's
# level with no split (each held potion gets the mean of relfloor's factors): the control telling level from split
REL_PARTS = {"rel": (0.25, False), "relfloor": (1.0, False), "relflat": (1.0, True)}
# a flat potion price level: part -> factor over tm's 11 for every potion kind but the Fairy (tm prices its save
# apart), in every fight with price weights but the Heart, whose lower potion prices tested better (Hpot0/Hpot5);
# no probe, no networks: the test of "tm's 11 is too low where drinking hurts later" (2026-12-01)
LVL_PARTS = {"lvl125": 1.25, "lvl15": 1.5, "lvl20": 2.0}
# the share of held potions' price a lost rollout keeps: part -> lost_potion_share (tm 0.5), in every fight with price
# weights but the Heart (tm's own 0, Hlost0): weak rollouts lose fights tm wins, which makes drinking look cheap there
# (Gemini 4 Neon audit 2026-12-01, 2.3 point 3; Blost0, the share 0 at bosses, was even on single fights).
# lps0: a lost rollout keeps nothing of the potions held (dying ends the run). With relfloor's higher prices the share
# 0.5 also makes losing while holding potions look less bad; relfloor in whole games drank less and died more in act 3
# below half HP (2026-12-02)
LPS_PARTS = {"lps10": 1.0, "lps30": 0.30, "lps0": 0.0}
# the rollouts' potion policy in a fight with price weights: part -> EvalWeights.rollout_potion_mode
# (3: drink at an opportune moment, 4: only in a turn whose incoming damage would otherwise kill); not at the
# Heart, which keeps tm's own (stsbot.battle.TM_HEART_WEIGHTS: mode 3 since Hlrp)
RPM_PARTS = {"rpm3": 3, "rpm4": 4}
TABLE_NETS = ("v2", "w3", "v3", "w4", "shop4", "heart")
TABLE_ALIASES = {"boss3b": ("shop4", "w4"), "act3boss2": ("shop4", "w4")}
TABLEV_SCALE = 200.0  # fixed MCTS scale for tablev: win = TABLEV_SCALE * P(Heart)
TABLEV_LOSS_ZERO = {
    "monster_damage_weight": 0.0,
    "alive_weight": 0.0,
    "energy_waste_weight": 0.0,
    "draw_weight": 0.0,
    "turn_survival_weight": 0.0,
    "lost_potion_share": 0.0,
    "death_save_weight": 0.0,
    "potion_weight": 4.0,  # ~2 pct pts of P(Heart) at scale 200 for potions created mid-fight
}
TABLEV_LOSS_KEEP = {
    "lost_potion_share": 0.0,
    "death_save_weight": 0.0,
    "potion_weight": 4.0,
}
# part -> (diff_mult k on (P - V_ref), keep_loss_signal, monotone_hp_and_nonneg_potions, pot_curve)
# pot_curve: "linear" (default), "scurve" (linear <1.5pp -> quadratic 1.5..6pp -> capped linear), "sqrt" (115*sqrt(dP))
TABLEV_MODES = {
    "tablev": (1.0, False, False, "linear"),
    "tablevl": (1.0, True, False, "linear"),
    "tablev2l": (2.0, True, False, "linear"),
    "tablev3l": (3.0, True, False, "linear"),
    "tablev4l": (4.0, True, False, "linear"),
    "tablev3lm": (3.0, True, True, "linear"),
    "tablevs": (3.0, True, True, "scurve"),
    "tablevq": (3.0, True, True, "sqrt"),
}


def _table_filter(part: str) -> tuple[str, set[str] | None] | None:
    """Parse 'table', 'tablep', 'tablev*', or 'table*:<net>+<net>' -> (base, allowed_nets or None), or None."""
    base, sep, scope = part.partition(":")
    if base not in ("table", "tablep", "tabletm") and base not in TABLEV_MODES:
        return None
    if not sep:
        return base, None
    allowed = set()
    for tok in scope.split("+"):
        tok = tok.strip()
        if not tok:
            continue
        if tok in TABLE_ALIASES:
            allowed.update(TABLE_ALIASES[tok])
        elif tok in TABLE_NETS:
            allowed.add(tok)
        else:
            raise ValueError(f"unknown CRt table scope {tok!r} (allowed: {TABLE_NETS + tuple(TABLE_ALIASES)})")
    if not allowed:
        raise ValueError(f"empty CRt table scope in {part!r}")
    return base, allowed


def parse_parts(spec: str) -> tuple[str, ...]:
    """Validate and split a --price-weights specification (comma-separated WEIGHT_PARTS or table[:scope])."""
    parts = tuple(p.strip() for p in spec.split(",") if p.strip())
    if not parts:
        raise ValueError(f"--price-weights takes parts of {','.join(WEIGHT_PARTS)}, not {spec!r}")
    for p in parts:
        if p in WEIGHT_PARTS:
            continue
        if _table_filter(p) is None:
            raise ValueError(f"--price-weights takes parts of {','.join(WEIGHT_PARTS)} (or table:<scope>), not {spec!r}")
    return parts


def interp(grid, vals, h):
    if h <= grid[0]:
        return vals[0]
    for (a, va), (b, vb) in zip(zip(grid, vals), zip(grid[1:], vals[1:])):
        if h <= b:
            return va + (vb - va) * (h - a) / max(1e-9, b - a)
    return vals[-1]


def summary(c: dict, boss: bool) -> dict | None:
    """A probe's prices: raw-HP equivalents of each change, E, the curve's slopes over the local one (None: no usable
    slope, or act 3's keys out of reach)."""
    v = c["v"]
    ref, lo = c["ref"], max(1, c["ref"] - c["step"])
    slope = (v["ref"] - v["ref_lo"]) / max(1, ref - lo)
    if slope <= 0 or v["ref"] <= 0 or not c.get("keys_ok", True):
        return None
    e_today = 0.25 if boss else 1.0
    first_act3_boss = boss and c["net"] == "v3"
    out = {"slope": slope, "v": v["ref"], "e_today": e_today, "first_act3_boss": first_act3_boss}
    pots = {}
    for i, name in enumerate(c["potions"]):
        raw = (v["ref"] - v[f"pot{i}"]) / slope
        pots.setdefault(name, []).append(raw)
    out["potions"] = {k: sum(x) / len(x) for k, x in pots.items()}  # raw HP per potion of the kind
    out["parasite"] = (v["ref"] - v["parasite"]) / slope
    g_lo, g_hi = max(0, c["gold"] - GOLD_STEP), c["gold"] + GOLD_STEP
    out["gold"] = (v["gold_hi"] - v["gold_lo"]) / max(1, g_hi - g_lo) / slope
    out["max_hp"] = (v["maxhp"] - v["ref"]) / MAX_HP_STEP / slope  # per point of max HP, with its HP (Feed)
    out["win"] = v["ref"] / slope  # the run after the fight, in raw HP
    grid = c["grid"]
    vals = [v[f"hp{h}"] for h in grid]
    mx = c["max_hp"]
    a, b = max(1, ref - round(0.2 * mx)), ref
    out["curv_range"] = (interp(grid, vals, b) - interp(grid, vals, a)) / max(1, b - a) / slope
    a2, b2 = max(1, round(0.05 * mx)), max(2, round(0.2 * mx))
    out["curv_low"] = (interp(grid, vals, b2) - interp(grid, vals, a2)) / max(1, b2 - a2) / slope
    a3, b3 = round(0.7 * mx), mx
    out["curv_high"] = (interp(grid, vals, b3) - interp(grid, vals, a3)) / max(1, b3 - a3) / slope
    return out


def tm_weights(p: dict, max_hp: int, parts, relics=()) -> dict:
    """The fight's tm weights from its prices (summary), over tm's own: {weight: value, "potion_factors": {potion name:
    factor}}; parts: which of WEIGHT_PARTS. Empty when none applies."""
    lo, hi = CLAMP
    e = 1.0 if (p["first_act3_boss"] and "act3boss" in parts) else p["e_today"]
    w = {}
    if p["first_act3_boss"] and "act3boss" in parts:
        w["hp_weight"] = 4.0  # 4 x the act heal's 1/4: the second boss follows with the HP as it is
    if "potions" in parts and p["potions"]:
        fairy_rate = 0.0 if "MARK_OF_THE_BLOOM" in relics else (0.6 if "SACRED_BARK" in relics else FAIRY_RESTORE)
        f = {}
        for k, raw in p["potions"].items():
            units = raw * e - (fairy_rate * max_hp if k == "FAIRY_POTION" else 0.0)
            f[k] = round(min(hi, max(lo, units / TM_PRICES["potion"])), 4)
        w["potion_factors"] = f
    if "parasite" in parts:
        w["parasite_penalty"] = round(min(hi * TM_PRICES["parasite"], max(lo * TM_PRICES["parasite"], p["parasite"] * e)), 3)
    if "gold" in parts:
        w["gold_weight"] = round(min(hi * TM_PRICES["gold"], max(lo * TM_PRICES["gold"], p["gold"] * e)), 4)
    return w


def rel_factors(names, worth_by_kind: dict, least: float, flat: bool = False) -> dict:
    """Per-state relative potion prices (parts 'rel' and 'relfloor'; 2026-12-01 after the user's decision
    of 13:11, "ceny mikstur ... to jest bardziej bug, który trzeba naprawić"): {potion name: factor over tm's potion
    weight}. A held potion's factor is its worth by the networks (the raw HP the state loses without it, summary's
    "potions") over the mean worth of the potions held, so the held potions cost together what tm's fixed price gives
    them and only the split changes: tm's level, tuned to the search's own rollouts, stays, and the networks say only
    which potion is worth more. A Fairy keeps factor 1 (tm prices its save apart). Factors are clamped to least..4
    ('rel': 1/4; 'relfloor': 1, never under tm's price). flat ('relflat'): every held potion gets the mean factor of
    the potions held (relfloor's level, tm's even split). Under two other potions held, or no positive worth: {}."""
    others = [n for n in names if n != "FAIRY_POTION"]
    if len(others) < 2:
        return {}
    worth = {n: max(0.0, float(worth_by_kind.get(n, 0.0))) for n in set(others)}
    mean = sum(worth[n] for n in others) / len(others)
    if mean <= 0:
        return {}
    f = {n: min(CLAMP[1], max(least, w / mean)) for n, w in worth.items()}
    if flat:
        level = sum(f[n] for n in others) / len(others)
        return {n: round(level, 4) for n in f}
    return {n: round(x, 4) for n, x in f.items()}


def _logit(p: float) -> float:
    p = min(1.0 - 1e-5, max(1e-5, float(p)))
    return math.log(p / (1.0 - p))


def potlogit_factors(chain, gc, kind: str, use_shop4: bool = False, allowed_nets: frozenset[str] | None = None,
                     clamp: tuple[float, float] = POTLOGIT_CLAMP, context_bounds: bool = False) -> dict:
    """Logit-scale per-potion factors over tm's 11 (parts 'potlogit', 'potlogit34', 'potlogit34f', 'potlogit34f3',
    'potlogit3f', 'potlogit34fx', 'potlogit4', 2026-12-02).
    For each distinct non-Fairy potion held, measures dlogit = logit(P(ref, [p])) - logit(P(ref, [])) without
    calling summary() (no slope<=0 drops on a 5% HP step) and works from 1 held potion. Scales dlogit by
    the network's calibrated reference (POTLOGIT_REF_BY_NET: v3=0.16, shop4=0.25, heart=0.45 -> 1.0x) clamped
    to clamp (or context-aware bounds in potlogit34fx), plus a heal floor for Blood/Regen in fights without an
    act-transition heal."""
    if use_shop4:
        vp = _policy(chain, "ValuePolicy")
        if vp is None or "shop" not in vp.nets:
            return {}
        ctx = ("shop4", vp, None, True)
    else:
        ctx = post_context(chain, gc, kind)
        if ctx is None or not ctx[3]:
            return {}
    if allowed_nets is not None and ctx[0] not in allowed_nets:
        return {}
    s = B.state(gc)
    pots = [n for n in s["potions"] if n and n != "FAIRY_POTION"]
    if not pots:
        return {}
    uniq = list(dict.fromkeys(pots))
    mx, hp = int(s["max_hp"]), int(s["hp"])
    room = kind.split("-")[1]
    ref = max(1, min(hp, round(hp - REF_LOSS.get(room, 0.1) * mx)))
    states = [{**s, "hp": ref, "potions": []}] + [{**s, "hp": ref, "potions": [p]} for p in uniq]
    v = values(ctx, states)
    l0 = _logit(v[0])
    relics = set(s.get("relics") or ())
    bloom = "MARK_OF_THE_BLOOM" in relics
    bark = 2.0 if "SACRED_BARK" in relics else 1.0
    boss = room == "boss"
    first_act3_boss = boss and int(s.get("act", 0)) == 3 and int(s.get("floor", 0)) < 51
    no_act_heal = (not boss) or first_act3_boss or bloom
    ref_dl = POTLOGIT_REF_BY_NET.get(ctx[0], POTLOGIT_REF)
    if context_bounds == "relics":
        # Isolated relic-aware bounds on top of potlogit34f (11..22):
        # - WHITE_BEAST_STATUE (no SOZU, non-boss act 3 where a potion drops after the fight):
        #   full slots -> floor 0.45 (~5 HP), open slots -> floor 0.75 (~8.25 HP).
        # - SOZU (no more potion drops): floor 1.15, cap 2.50, dlogit scale x1.25.
        # - SACRED_BARK (2x potion strength): cap 2.50.
        lo, hi = clamp
        sozu = "SOZU" in relics
        white_beast = "WHITE_BEAST_STATUE" in relics
        relic_mult = 1.0
        if sozu:
            lo, hi = max(lo, 1.15), max(hi, 2.50)
            relic_mult = 1.25
        else:
            if white_beast and not boss and ctx[0] == "v3":
                slots = list(gc.potion_slots)
                full_slots = bool(slots) and all(p != sts.Potion.EMPTY_POTION_SLOT for p in slots)
                lo = 0.45 if full_slots else 0.75
            if bark > 1.0:
                hi = max(hi, 2.50)
    elif context_bounds:
        relic_mult = 1.0
        if ctx[0] == "heart":
            lo, hi = 1.0, 1.5
        elif ctx[0] in ("shop4", "w4"):
            lo, hi = 1.0, 2.0
        elif boss:
            lo, hi = 1.0, 1.8
        else:
            slots = list(gc.potion_slots)
            full_slots = bool(slots) and all(p != sts.Potion.EMPTY_POTION_SLOT for p in slots)
            sozu = "SOZU" in relics
            white_beast = "WHITE_BEAST_STATUE" in relics
            lo = 0.60 if (full_slots and white_beast and not sozu) else (0.80 if (full_slots and not sozu) else 1.0)
            hi = 2.2
    else:
        relic_mult = 1.0
        lo, hi = clamp
    out = {}
    for i, name in enumerate(uniq):
        dlogit = max(0.0, _logit(v[i + 1]) - l0)
        fac = min(hi, max(lo, (dlogit / ref_dl) * relic_mult))
        if no_act_heal and not bloom:
            if name == "BLOOD_POTION":
                fac = max(fac, min(hi if context_bounds is True and ctx[0] == "heart" else 2.5,
                                   (0.20 * bark * mx + 2.0) / TM_PRICES["potion"]))
            elif name == "REGEN_POTION":
                fac = max(fac, min(hi if context_bounds is True and ctx[0] == "heart" else 2.5,
                                   (15.0 * bark) / TM_PRICES["potion"]))
        out[name] = round(fac, 4)
    return out


def fight_weights(chain, gc, kind: str, parts, c: dict | None = None) -> tuple[dict | None, dict | None]:
    """CR1: (the fight's tm weights or None, its probe) at a fight's start; c: a probe already taken for this fight.
    The part "table" (CRt) adds "win_table" (win_table's table) and needs no probe; "table:<scope>" limits it to
    selected post_context nets (e.g. "table:boss3b" for act 3's second boss valued by act 4's networks)."""
    parts = tuple(parts)
    rest = []
    table_specs = []
    for x in parts:
        tf = _table_filter(x)
        if tf is None:
            rest.append(x)
        else:
            table_specs.append(tf)
    w = {}
    ap = [x for x in rest if x in AP_PARTS]
    if len(ap) > 1:
        raise ValueError("--price-weights takes one of " + ", ".join(AP_PARTS))
    if ap:
        cfg = AP_PARTS[ap[0]]
        if cfg.get("late_only"):
            if kind == "4-elite" or (kind == "3-boss" and int(gc.floor_num) >= 51):
                w["anti_panic"] = dict(cfg)
        elif kind in AP_KINDS:
            w["anti_panic"] = dict(cfg)
        rest = [x for x in rest if x not in AP_PARTS]
    rpm = [x for x in rest if x in RPM_PARTS]
    if len(rpm) > 1:
        raise ValueError("--price-weights takes one of " + ", ".join(RPM_PARTS))
    if rpm:
        if kind != "4-boss":  # the Heart: tm's own mode (fight weights would override its heart_weights)
            w["rollout_potion_mode"] = RPM_PARTS[rpm[0]]
        rest = [x for x in rest if x not in RPM_PARTS]
    lps = [x for x in rest if x in LPS_PARTS]
    if len(lps) > 1:
        raise ValueError("--price-weights takes one of " + ", ".join(LPS_PARTS))
    if lps:
        if kind != "4-boss":
            w["lost_potion_share"] = LPS_PARTS[lps[0]]
        rest = [x for x in rest if x not in LPS_PARTS]
    lvl = [x for x in rest if x in LVL_PARTS]
    if len(lvl) > 1 or (lvl and ("potions" in rest or any(x in REL_PARTS for x in rest))):
        raise ValueError("--price-weights takes one of potions, rel, relfloor, relflat, " + ", ".join(LVL_PARTS))
    if lvl:
        if kind != "4-boss":
            w["potion_factors"] = {n: LVL_PARTS[lvl[0]] for n in sts.Potion.__members__
                                   if n not in ("INVALID", "EMPTY_POTION_SLOT", "FAIRY_POTION")}
        rest = [x for x in rest if x not in LVL_PARTS]
    rel = [x for x in rest if x in REL_PARTS]
    plg = [x for x in rest if x in POTLOGIT_PARTS]
    ptb = [x for x in rest if x in ("pottable", "pottable34", "pottable2")]
    # pottable2 (Act 2 only) may combine cleanly with potlogit34f (Acts 3-4 only).
    ptb_conflicts_plg = bool(ptb and plg and ptb[0] != "pottable2")
    if len(rel) > 1 or len(plg) > 1 or len(ptb) > 1 or (rel and ("potions" in rest or plg or ptb)) or ptb_conflicts_plg or ((plg or ptb) and "potions" in rest):
        raise ValueError("--price-weights takes one of potions, rel, relfloor, relflat, potlogit*, pottable* (pottable2 may combine with potlogit34*)")
    rest = [x for x in rest if x not in REL_PARTS and x not in POTLOGIT_PARTS and x not in ("pottable", "pottable34", "pottable2")]
    rc = {}
    if "ib" in rest:
        rest.remove("ib")
        ib = incense_burner_bonus(gc, kind)
        if ib is not None:
            rc["INCENSE_BURNER"] = ib
    if "rcx" in rest:
        rest.remove("rcx")
        rc.update(other_counter_bonus(gc, kind) or {})
    if rc:
        w["relic_counters"] = rc
    if "potgain" in rest:
        if plg or ptb or rel or lvl or "potions" in rest:
            raise ValueError("--price-weights potgain goes alone (no other potion price part)")
        rest.remove("potgain")
        if kind != "4-boss" and int(gc.act) >= 2:
            w["potion_factors"] = dict(POTGAIN)
            w.setdefault("lost_potion_share", POTLOGIT_LPS)
    if ptb and kind != "4-boss":
        f = pottable_factors(gc, kind, acts_34_only=(ptb[0] == "pottable34"), act2_only=(ptb[0] == "pottable2"))
        if f:
            w["potion_factors"] = f
            if "lost_potion_share" not in w:
                w["lost_potion_share"] = POTLOGIT_LPS
    if plg and kind != "4-boss":
        use_shop4, allowed_nets, clamp, ctx_bounds = POTLOGIT_PARTS[plg[0]]
        f = potlogit_factors(chain, gc, kind, use_shop4=use_shop4, allowed_nets=allowed_nets,
                             clamp=clamp, context_bounds=ctx_bounds)
        if f:
            w["potion_factors"] = f
            if "lost_potion_share" not in w:
                w["lost_potion_share"] = 0.20 if (ctx_bounds is True and kind == "4-elite") else POTLOGIT_LPS
    if rest or rel:
        if c is None:
            c = probe(chain, gc, kind)
        if c is not None:
            p = summary(c, kind.split("-")[1] == "boss")
            if p is not None and rest:
                relics = c.get("relics") if "relics" in c else tuple(r.id.name for r in gc.relics)
                w.update(tm_weights(p, int(c["max_hp"]), rest, relics))
                if "hp_weight" in w and hasattr(sts.BattleContext, "has_post_battle_heal"):
                    # The act3boss multiplier compensated for healing in older engine builds.
                    del w["hp_weight"]
            if p is not None and rel:
                f = rel_factors(c["potions"], p["potions"], *REL_PARTS[rel[0]])
                if f:
                    w["potion_factors"] = f
    if table_specs:
        if any(sc is None for _, sc in table_specs):
            allowed = None
        else:
            allowed = set().union(*(sc for _, sc in table_specs))
        tv = next((b for b, _ in table_specs if b in TABLEV_MODES), None)
        if tv is not None:
            diff_mult, keep_loss, monotone, pot_curve = TABLEV_MODES[tv]
            t = win_table_value(chain, gc, kind, diff_mult=diff_mult, monotone=monotone,
                                pot_curve=pot_curve, allowed_nets=allowed)
            if t is not None:
                w["win_table"] = t["table"]
                lw = dict(TABLEV_LOSS_KEEP if keep_loss else TABLEV_LOSS_ZERO)
                lw["potion_weight"] = 4.0 * diff_mult
                w.update(lw)
        elif any(b == "tabletm" for b, _ in table_specs):
            t = win_table_tm(chain, gc, kind, allowed_nets=allowed)
            if t is not None:
                w["win_table"] = t["table"]
        else:
            potion_floor = 1.0 if any(b == "tablep" for b, _ in table_specs) else CLAMP[0]
            t = win_table(chain, gc, kind, potion_floor=potion_floor, allowed_nets=allowed)
            if t is not None:
                w["win_table"] = t["table"]
    return w or None, c


# CRt (PLAN.md 14.2, end of part 10; the user's decision of 2026-11-29 02:06: "możemy grać z tą tabelą"): instead of one
# rate per potion at one guessed HP (CR1), the networks value the state after the fight on a grid of HP rows times
# every subset of the potions held at the fight's start, and a won rollout of tm scores the cell of the HP and the
# potions it ends with (the engine's EvalWeights.winTable, linear between rows). Units: at the reference (the start
# less the room's usual loss, all potions held) a cell is what tm scores today (53 + the HP as tm counts it + 11 per
# potion + a held Fairy's save), and 1 HP there keeps today's weight (E; the slope is the secant over TABLE_SECANT of
# max HP below the reference, steadier than CR1's 5% step). Clamps against the networks' errors: along each column
# 1 HP is worth 1/4..4 times E, and in every row each potion adds 1/4..4 times 11 (a Fairy also up to its save), so
# a potion is never free. Lost rollouts keep Ziegler's value; gold, max HP, the Parasite and Lizard Tail keep tm's.
TABLE_HP = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # rows, shares of max HP
TABLE_SECANT = 0.2  # the HP slope's span below the reference, share of max HP
TABLE_MAX_POTIONS = 5  # columns 2**k; more held potions than this: no table (the fixed weights)


def _today_hp(h: float, mx: int, boss: bool, first_act3_boss: bool, s: dict) -> float:
    """The HP of a won fight as tm counts it today: after the act's heal in a boss room (A20: 3/4 of what is
    missing, nothing with Mark of the Bloom), but raw at act 3's first boss (the second boss follows; CR1's act3boss)."""
    if not boss or first_act3_boss or "MARK_OF_THE_BLOOM" in (s.get("relics") or ()):
        return float(h)
    return min(float(mx), h + 0.75 * (mx - h))


def win_table(chain, gc, kind: str, potion_floor: float = CLAMP[0], allowed_nets: set[str] | None = None) -> dict | None:
    """CRt: {"table": (rows' HP, potion names, values), "info": {...}} for this fight, or None (no network values the
    state after it, too many potions, no usable slope). Reads the state and calls the networks only. potion_floor: each
    potion's least worth in times 11 (the part "tablep": 1, never cheaper than today; the CRt test drank more in
    hallways with 1/4). allowed_nets: optional set of post_context net keys (e.g. {"shop4", "w4"}) to restrict which
    fights use the table. The engine keeps every win above the best loss (its loss ceiling)."""
    ctx = post_context(chain, gc, kind)
    if ctx is None or (allowed_nets is not None and ctx[0] not in allowed_nets):
        return None
    s = B.state(gc)
    mx, hp = int(s["max_hp"]), int(s["hp"])
    pots = list(s["potions"])
    if len(pots) > TABLE_MAX_POTIONS:
        return None
    room = kind.split("-")[1]
    boss = room == "boss"
    first_act3_boss = boss and ctx[0] == "v3"
    e = 1.0 if (first_act3_boss or not boss) else 0.25
    ref = max(1, min(hp, round(hp - REF_LOSS.get(room, 0.1) * mx)))
    lo = max(1, ref - round(TABLE_SECANT * mx))
    if lo >= ref:
        return None
    rows = sorted({max(1, round(f * mx)) for f in TABLE_HP})
    k = len(pots)
    cols = 1 << k
    states = [{**s, "hp": h, "potions": [pots[i] for i in range(k) if m >> i & 1]} for h in rows for m in range(cols)]
    states += [{**s, "hp": ref}, {**s, "hp": lo}]
    v = values(ctx, states)
    v_ref, v_lo = float(v[-2]), float(v[-1])
    slope = (v_ref - v_lo) / (ref - lo)
    if slope <= 0 or v_ref <= 0 or not ctx[3]:
        return None
    fairy = 0.0
    if "FAIRY_POTION" in pots and "MARK_OF_THE_BLOOM" not in (s.get("relics") or ()):
        fairy = mx * (0.6 if "SACRED_BARK" in (s.get("relics") or ()) else FAIRY_RESTORE)
    anchor = TM_PRICES["win"] + _today_hp(ref, mx, boss, first_act3_boss, s) + TM_PRICES["potion"] * k + fairy
    scale = e / slope  # tm units per unit of P(Heart)
    cell = [[anchor + scale * (float(v[r * cols + m]) - v_ref) for m in range(cols)] for r in range(len(rows))]
    # 1 HP: 1/4..4 times E along every column, from the row nearest the reference
    r0 = min(range(len(rows)), key=lambda r: abs(rows[r] - ref))
    lo_s, hi_s = CLAMP[0] * e, CLAMP[1] * e
    for m in range(cols):
        for r in range(r0 + 1, len(rows)):
            dh = rows[r] - rows[r - 1]
            d = (cell[r][m] - cell[r - 1][m]) / dh
            cell[r][m] = cell[r - 1][m] + min(hi_s, max(lo_s, d)) * dh
        for r in range(r0 - 1, -1, -1):
            dh = rows[r + 1] - rows[r]
            d = (cell[r + 1][m] - cell[r][m]) / dh
            cell[r][m] = cell[r + 1][m] - min(hi_s, max(lo_s, d)) * dh
    # each potion: 1/4..4 times 11 over the same column without it (a Fairy up to its save more), in every row
    order = sorted(range(1, cols), key=lambda m: bin(m).count("1"))
    for r in range(len(rows)):
        for m in order:
            low, high = -1e18, 1e18
            for i in range(k):
                if m >> i & 1:
                    base = cell[r][m & ~(1 << i)]
                    extra = fairy if pots[i] == "FAIRY_POTION" else 0.0
                    low = max(low, base + potion_floor * TM_PRICES["potion"])
                    high = min(high, base + CLAMP[1] * TM_PRICES["potion"] + extra)
            high = max(high, low)
            cell[r][m] = min(high, max(low, cell[r][m]))
    vals = tuple(round(cell[r][m], 3) for r in range(len(rows)) for m in range(cols))
    near = cell[r0]
    full = cols - 1
    prices = {pots[i]: round(near[full] - near[full & ~(1 << i)], 2) for i in range(k)}
    info = {"net": ctx[0], "ref": ref, "hp": hp, "max_hp": mx, "slope": slope, "e": e, "anchor": round(anchor, 2),
            "row_ref": rows[r0], "prices_at_ref": prices, "cells": len(vals)}
    return {"table": (tuple(float(h) for h in rows), tuple(pots), vals), "info": info}


def _pot_curve_val(dp: float, curve: str) -> float:
    """Nonlinear potion value in MCTS units from dp = P(HP, mask) - P(HP, 0) >= 0."""
    if dp <= 0.0:
        return 0.0
    if curve == "scurve":
        # Linear and cheap for weak potions (<1.5pp -> 0..3), quadratic for 1.5..6pp (-> 3..39.45), capped linear above
        if dp <= 0.015:
            return 200.0 * dp
        if dp <= 0.060:
            return 3.0 + 18000.0 * (dp - 0.015) ** 2
        return min(85.0, 39.45 + 500.0 * (dp - 0.060))
    if curve == "sqrt":
        # Concave anti-panic barrier: 0->0, 1pp->11.5, 2pp->16.3, 4.5pp->24.4, 14pp->43.0
        return 115.0 * (dp ** 0.5)
    raise ValueError(f"unknown pot_curve {curve!r}")


def win_table_value(chain, gc, kind: str, scale: float = TABLEV_SCALE, diff_mult: float = 1.0,
                    monotone: bool = False, pot_curve: str = "linear",
                    allowed_nets: set[str] | None = None) -> dict | None:
    """Direct-value CRt (parts 'tablev', 'tablevl', 'tablev2l', 'tablev3l', 'tablev4l', 'tablev3lm', 'tablevs',
    'tablevq'): each cell is scale * (v_ref + diff_mult * (P(Heart) - v_ref)) from the post-fight network (no local HP
    slope, no 1/4..4 clamps, no potion floor of 11). diff_mult > 1 scales HP/potion differences against the win bonus
    to counter weak-rollout panic; monotone enforces gentle HP monotonicity (+0.05/HP) and non-negative potion deltas;
    pot_curve ('scurve' or 'sqrt') applies a nonlinear curve to each subset's potion gain over mask 0 at the same HP."""
    ctx = post_context(chain, gc, kind)
    if ctx is None or not ctx[3] or (allowed_nets is not None and ctx[0] not in allowed_nets):
        return None
    s = B.state(gc)
    mx, hp = int(s["max_hp"]), int(s["hp"])
    pots = list(s["potions"])
    if len(pots) > TABLE_MAX_POTIONS:
        return None
    rows = sorted({max(1, round(f * mx)) for f in TABLE_HP})
    k = len(pots)
    cols = 1 << k
    states = [{**s, "hp": h, "potions": [pots[i] for i in range(k) if m >> i & 1]} for h in rows for m in range(cols)]
    v = values(ctx, states)
    room = kind.split("-")[1]
    ref = max(1, min(hp, round(hp - REF_LOSS.get(room, 0.1) * mx)))
    r0 = min(range(len(rows)), key=lambda r: abs(rows[r] - ref))
    v_ref = float(v[r0 * cols + (cols - 1)])
    if pot_curve == "linear":
        cell = [[scale * (v_ref + diff_mult * (float(v[r * cols + m]) - v_ref)) for m in range(cols)]
                for r in range(len(rows))]
    else:
        # HP curve from mask 0 with diff_mult, plus nonlinear potion value over mask 0 at each HP row
        v0_ref = float(v[r0 * cols])
        cell = []
        for r in range(len(rows)):
            v0 = float(v[r * cols])
            base_hp = scale * (v0_ref + diff_mult * (v0 - v0_ref))
            row = [base_hp]
            for m in range(1, cols):
                dp = max(0.0, float(v[r * cols + m]) - v0)
                row.append(base_hp + _pot_curve_val(dp, pot_curve))
            cell.append(row)
    if monotone:
        for m in range(cols):
            for r in range(1, len(rows)):
                cell[r][m] = max(cell[r][m], cell[r - 1][m] + 0.05 * (rows[r] - rows[r - 1]))
        order = sorted(range(1, cols), key=lambda m: bin(m).count("1"))
        for r in range(len(rows)):
            for m in order:
                low = max(cell[r][m & ~(1 << i)] for i in range(k) if m >> i & 1)
                if cell[r][m] < low:
                    cell[r][m] = low
    vals = tuple(round(cell[r][m], 3) for r in range(len(rows)) for m in range(cols))
    info = {"net": ctx[0], "scale": scale, "diff_mult": diff_mult, "monotone": monotone, "pot_curve": pot_curve,
            "hp": hp, "max_hp": mx, "cells": len(vals)}
    return {"table": (tuple(float(h) for h in rows), tuple(pots), vals), "info": info}


def win_table_tm(chain, gc, kind: str, allowed_nets: set[str] | None = None) -> dict | None:
    """Hybrid tm + network per-potion prices (part 'tabletm'): keeps tm's exact HP formula (53 + _today_hp) and
    tm's exact loss weights (including lost_potion_share=0.5), replacing only each potion's kept value with an
    additive 115*sqrt(max(0, P(ref_hp, {i}) - P(ref_hp, {}))) from the post-fight network (no Fairy shadow effect,
    no sigmoid compression at >=2 potions, and identical to tm when holding 0 potions)."""
    ctx = post_context(chain, gc, kind)
    if ctx is None or not ctx[3] or (allowed_nets is not None and ctx[0] not in allowed_nets):
        return None
    s = B.state(gc)
    mx, hp = int(s["max_hp"]), int(s["hp"])
    pots = list(s["potions"])
    if not pots or len(pots) > TABLE_MAX_POTIONS:
        return None
    room = kind.split("-")[1]
    boss = room == "boss"
    first_act3_boss = boss and int(s.get("act", 0)) == 3 and int(s.get("floor", 0)) < 51
    ref = max(1, min(hp, round(hp - REF_LOSS.get(room, 0.1) * mx)))
    k = len(pots)
    # Evaluate 0-potion state and each single-potion state at reference HP
    probe_states = [{**s, "hp": ref, "potions": []}] + [{**s, "hp": ref, "potions": [p]} for p in pots]
    pv = values(ctx, probe_states)
    v0 = float(pv[0])
    prices = [_pot_curve_val(max(0.0, float(pv[i + 1]) - v0), "sqrt") for i in range(k)]
    rows = sorted({max(1, round(f * mx)) for f in TABLE_HP})
    cols = 1 << k
    vals = []
    for h in rows:
        base_hp = 53.0 + _today_hp(h, mx, boss, first_act3_boss, s)
        for m in range(cols):
            p_sum = sum(prices[i] for i in range(k) if (m >> i) & 1)
            vals.append(round(base_hp + p_sum, 3))
    info = {"net": ctx[0], "mode": "tabletm", "hp": hp, "max_hp": mx,
            "prices": [round(x, 2) for x in prices], "cells": len(vals)}
    return {"table": (tuple(float(h) for h in rows), tuple(pots), tuple(vals)), "info": info}
