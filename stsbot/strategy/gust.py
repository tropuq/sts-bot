"""A game's taste ("gust") for the wide generator of learning from the end (PLAN.md 14.2, "Nauka sieci strategicznej od
końca", 4.1): games without networks, each with one fixed taste for the whole run, so that the decks are coherent but
different from game to game. GameConfig.gust (a dict of ranges, None: off) turns it on; draw(settings, seed) gives a
game's taste from its seed alone, and action() makes the decisions the taste covers, before the engine's heuristic:

- card rewards and boss relics: each option is worth the taste's preference for the cards and relics it adds (drawn
  once per id, normal with the game's spread sigma), plus follow if it is the heuristic's own pick, plus w_judge times
  what it adds to the fight judge's chances (the logit of P(win) at full HP against the act's bosses, and w_heart times
  against the Heart): a greedy deck plan from a model of fights learnt on logged fights, no strategic network; skipping
  is worth the game's skip bias;
- the map: follow for the heuristic's pick, plus the game's appetite for elites, rest sites and shops by the room an
  option enters, plus its appetite for the burning elite (the emerald key) while that elite is still reachable; in act
  3 without the emerald key only paths that still reach the burning elite (options.filter_actions), as our bots;
- the campfire: rest below the game's HP thresholds (play.rest_rule), else smith;
- with the setting shop_remove (a stronger generator, off by default): at a shop the card removal first when the gold
  buys it, and on its screen a curse, else a Strike, else a Defend (unupgraded first);
- with the setting safe_events (off by default): at an event, when the heuristic's option would leave little HP (below
  12% of max HP and 6), the option that leaves the most HP instead (each read on an honest copy);
- with the setting act4_rest (off by default; act 4's fixed policy of learning from the end's act 4 data): at act 4's
  campfire rest or smith, and the card to smith, by the computed W_4 of the state after each option (the elite, then
  the Heart: stsbot.strategy.boss_step.values_after_campfire).

A deck plan (the setting plan, off by default; PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, the user's
request of 2026-11-16 09:54: a generator under which decks like people's can arise, built without their decks): the
game draws its plan at the start, from its seed alone, and every deck decision follows it as well as the taste:

- the core: plan_core cards drawn uniformly from Ironclad's cards (any rarity), each worth plan_w_core more;
- the greedy part (w_judge times the fight judge's gain at the act's bosses and the Heart on the deck as it is) keeps
  only the share plan_judge of its weight, which otherwise drowns the plan (+5 to +40 against a core's +1 to +4);
- the dream deck: the deck with the core cards it still lacks; an option is also worth what it adds there to act 4's
  value (the fight judge's log P(win) at full HP against act 4's elite plus against the Heart): for cards plan_w_final
  times the change by the judge's card table (scripts/card_table.py: each card's value and each pair's on real act 4
  decks, not on the small deck of act 1), for relics and upgrades plan_w_dream times the judge's change itself;
- the heuristic's own pick (follow) keeps only the share plan_follow of its weight at card rewards and boss relics,
  and the taste's liking of each card and relic (sigma) the share plan_pref: noise around the plan, not its driver
  (with them in full the first plan games took a card at nearly every reward: 38 cards, 18 attacks);
- the shape: skipping a card is worth plan_skip, and plan_w_size more for every 5 cards above a target deck size
  plan_size (below it nothing: a plan takes a card for its value, it does not fill the deck up; pushing below the
  target too took a card at nearly every reward), and a target share of attacks plan_attack (an option is worth
  plan_w_shape times how much closer it brings the share, in tenths);
- with plan_shop: at a shop each card, relic, potion and the removal is worth its plan value less what its price costs
  (plan_price times the drop of log(1 + gold / 100): dear when gold is scarce, cheap when it piles up), and leaving 0
  (the heuristic buys nothing); with plan_remove (and on the removal screen of a shop or an event):
  the card worth least to the plan goes (a curse first, the basics plan_basic less);
- with plan_upgrade: on an upgrade screen the card worth most to the plan, upgraded;
- on the map a shop is worth plan_shop_gold more for every 100 gold above 100 (a run spends its gold).

The settings of a plan are ranges like the rest; without plan the taste is exactly as before (its draws untouched).
Everything else (events, shops, card selects, Neow) stays with the rules and the heuristic. No network, no hidden
information: an option is read on an honest copy (slaythespire.bot.resampled_copy), never gc.copy().
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import slaythespire as sts

from stsbot.strategy.options import RAT, filter_actions, map_entering, mix
from stsbot.strategy.ziegler import decision_kind

DEFAULTS = {"sigma": (0.3, 1.5), "follow": (0.0, 2.0), "skip": (-1.0, 0.5), "elite": (-1.5, 1.5), "rest": (-0.5, 0.5),
            "shop": (-0.5, 0.5), "key": (0.0, 2.0), "rest_hp": (0.3, 0.7), "rest_boss_hp": (0.5, 0.95),
            "w_judge": (0.0, 6.0), "w_heart": (0.0, 1.0)}
_COPY_SEED = 0x6057
# a plan's settings when plan is on and settings give no range of their own (scripts/act4_data.py --gust)
PLAN_DEFAULTS = {"plan_core": (1.0, 3.0), "plan_w_core": (1.0, 4.0), "plan_w_dream": (0.0, 8.0), "plan_size": (20.0, 45.0),
                 "plan_w_size": (0.0, 2.0), "plan_attack": (0.15, 0.6), "plan_w_shape": (0.0, 3.0),
                 "plan_price": (0.5, 3.0), "plan_basic": (0.0, 2.0), "plan_potion": (-1.0, 1.0),
                 "plan_shop": (1.0, 1.0), "plan_remove": (1.0, 1.0), "plan_upgrade": (1.0, 1.0), "plan_judge": (0.0, 0.3),
                 "plan_shop_gold": (0.0, 1.5), "plan_w_final": (0.0, 6.0), "plan_follow": (0.0, 0.3),
                 "plan_pref": (0.2, 0.8), "plan_skip": (-0.5, 1.0)}
PLAN_SEED = 0x9147
ELITE4, HEART = ("elite", "SHIELD_AND_SPEAR", 55), ("boss", "THE_HEART", 56)


def draw(settings: dict | None, seed: int) -> dict:
    """A game's taste: each setting drawn uniformly from its range (DEFAULTS where settings has none). With plan on,
    the plan's settings (PLAN_DEFAULTS where settings has none) and its core come from an RNG of their own, so the
    taste's own draws are those of the same settings without a plan."""
    s = {**DEFAULTS, **(settings or {})}
    planned = {k: s.pop(k) for k in [k for k in s if k == "plan" or k in PLAN_DEFAULTS]}
    rng = random.Random(mix(seed, 0x60577))
    g = {k: rng.uniform(*v) for k, v in s.items()}
    g["rng"] = rng
    g["pref"] = {}
    prng = random.Random(mix(seed, PLAN_SEED))
    if "plan" in planned and prng.uniform(*planned["plan"]) > 0.5:  # plan [0, 1]: half the games with a plan
        g["plan"] = 1.0
        for k, v in PLAN_DEFAULTS.items():
            g[k] = prng.uniform(*planned.get(k, v))
        from stsbot.strategy.variants import card_pools
        pools = card_pools()
        cards = sorted({c for r in ("common", "uncommon", "rare") for c in pools[r]})
        g["core"] = prng.sample(cards, max(1, int(round(g["plan_core"]))))
        g["sigma"] *= g["plan_pref"]  # the taste's own liking of cards and relics: noise around the plan
    return g


def _pref(g: dict, key: str) -> float:
    if key not in g["pref"]:
        g["pref"][key] = g["rng"].gauss(0.0, g["sigma"])
    return g["pref"][key]


def _added(gc, a) -> tuple[list, list]:
    """The cards ([name, upgrades]) and relic names an option adds, read on an honest copy."""
    c = sts.bot.resampled_copy(gc, _COPY_SEED)
    if not a.isValidAction(c):
        return [], []
    a.execute(c)
    before = {}
    for card in gc.deck:
        k = (card.id.name, int(card.upgrade_count))
        before[k] = before.get(k, 0) + 1
    cards = []
    for card in c.deck:
        k = (card.id.name, int(card.upgrade_count))
        if before.get(k, 0) > 0:
            before[k] -= 1
        else:
            cards.append(list(k))
    old = {r.id.name for r in gc.relics}
    return cards, [r.id.name for r in c.relics if r.id.name not in old]


def _judge_gain(gc, options: list, judge, w_heart: float) -> list:
    """Per option ((cards, relics) it adds) the fight judge's gain: the mean change of the logit of P(win) at full HP
    against the act's bosses, plus w_heart times the change against the Heart (acts 1-3)."""
    import numpy as np

    from stsbot.strategy import judge as J
    from stsbot.strategy.act_judge import BOSS_FLOOR, BOSSES
    act = min(int(gc.act), 4)
    refs = [(act, b) for b in BOSSES[act]] + ([(4, "THE_HEART")] if act < 4 else [])
    deck = [[c.id.name, int(c.upgrade_count)] for c in gc.deck]
    relics = [r.id.name for r in gc.relics]
    sets = [(deck, relics)] + [(deck + cards, relics + rel) for cards, rel in options]
    rows = J.empty(len(sets) * len(refs))
    i = 0
    for d, r in sets:
        for a, enc in refs:
            J.put_spec(rows, i, {"deck": d, "relics": r, "potions": [], "act": a, "kind": "boss", "floor": BOSS_FLOOR[a],
                                 "hp": int(gc.max_hp), "max_hp": int(gc.max_hp), "burning": False, "encounter": enc, "n": 1})
            i += 1
    p = np.clip(J.predict(judge, rows)[0], 1e-6, 1 - 1e-6).reshape(len(sets), len(refs))
    z = np.log(p / (1 - p))
    d = z[1:] - z[0]
    n_act = len(BOSSES[act])
    gain = d[:, :n_act].mean(1)
    if act < 4:
        gain = gain + w_heart * d[:, n_act]
    return [float(x) for x in gain]


def _removed(gc, a):
    """The card ([name, upgrades]) an option takes out of the deck, read on an honest copy, or None."""
    c = sts.bot.resampled_copy(gc, _COPY_SEED)
    if not a.isValidAction(c):
        return None
    a.execute(c)
    after = {}
    for card in c.deck:
        k = (card.id.name, int(card.upgrade_count))
        after[k] = after.get(k, 0) + 1
    for card in gc.deck:
        k = (card.id.name, int(card.upgrade_count))
        if after.get(k, 0) > 0:
            after[k] -= 1
        else:
            return card
    return None


def _remove_pick(gc, actions):
    """On a removal's screen: a curse, else a Strike, else a Defend (unupgraded first); None: the heuristic."""
    best, rank = None, None
    for a in actions:
        card = _removed(gc, a)
        if card is None:
            continue
        name = card.id.name
        r = (0 if card.type == sts.CardType.CURSE else 1 if name == "STRIKE_RED" else 2 if name == "DEFEND_RED" else 9,
             int(card.upgrade_count))
        if r[0] < 9 and (rank is None or r < rank):
            best, rank = a, r
    return best


def _shop_remove(gc, actions):
    """At a shop: the card removal when the gold buys it (its screen opens on an honest copy), else None."""
    for a in actions:
        if a.rewards_action_type != RAT.CARD_REMOVE:
            continue
        c = sts.bot.resampled_copy(gc, _COPY_SEED)
        if a.isValidAction(c):
            a.execute(c)
            if c.screen_state == sts.ScreenState.CARD_SELECT:
                return a
    return None


def _safe_event(gc, actions, cpp):
    """At an event: None when the heuristic's option keeps enough HP (at least 12% of max HP or 6), else the option
    that leaves the most HP (each read on an honest copy)."""
    floor_hp = max(6, int(0.12 * gc.max_hp))
    left = []
    for a in actions:
        c = sts.bot.resampled_copy(gc, _COPY_SEED)
        if not a.isValidAction(c):
            continue
        a.execute(c)
        left.append((a, int(c.cur_hp) if c.outcome == sts.GameOutcome.UNDECIDED else 0))
    base = cpp.pick_gameaction(gc)
    hp_base = next((h for a, h in left if a == base), None)
    if hp_base is None or hp_base >= floor_hp or hp_base >= gc.cur_hp:
        return None
    best = max(left, key=lambda t: t[1])
    return best[0] if best[1] > hp_base else None


def _act4_campfire(gc, actions, judge, g: dict):
    """At act 4's campfire: rest, or smith, whichever option's state has the larger computed W_4 after the campfire
    (stsbot.strategy.boss_step.values_after_campfire: the elite, then the Heart); smithing remembers the card for the
    upgrade's screen. None when neither option is on the screen."""
    import numpy as np

    from stsbot.strategy import boss_step
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import REST, SMITH
    rest = next((a for a in actions if a.idx1 == REST), None)
    smith = next((a for a in actions if a.idx1 == SMITH), None)
    if rest is None and smith is None:
        return None
    s = B.state(gc, "act4")
    opts = []
    if rest is not None:
        opts.append((rest, None, {**s, "hp": min(s["max_hp"], s["hp"] + int(boss_step.REST * s["max_hp"]))}))
    if smith is not None:
        opts += [(smith, c, {**s, "deck": boss_step.upgraded(s["deck"], c)}) for c in boss_step.upgrades(s["deck"])]
    vals = boss_step.values_after_campfire(judge, [o[2] for o in opts])
    a, card, _ = opts[int(np.argmax(vals))]
    g["_upgrade"] = card
    return a


def _act4_upgrade(gc, actions, g: dict):
    """On act 4's upgrade screen: the card _act4_campfire chose (read on honest copies), else None."""
    card, g["_upgrade"] = g.get("_upgrade"), None
    if card is None:
        return None
    want = [card[0], int(card[1]) + 1]
    for a in actions:
        cards, _ = _added(gc, a)
        if cards and list(cards[0]) == want:
            return a
    return None


_TYPES = {}


def _card_type(name: str):
    if name not in _TYPES:
        _TYPES[name] = sts.Card(getattr(sts.CardId, name), 0).type
    return _TYPES[name]


def _act4_logp(judge, sets: list, max_hp: int):
    """Per (deck, relics) of sets: the fight judge's log P(win) at full HP against act 4's elite plus that against the
    Heart (the log of the chance of winning both, before the campfire, the shop and the rewards)."""
    import numpy as np

    from stsbot.strategy import judge as J
    rows = J.empty(2 * len(sets))
    i = 0
    for deck, relics in sets:
        for kind, enc, floor in (ELITE4, HEART):
            J.put_spec(rows, i, {"deck": deck, "relics": relics, "potions": [], "act": 4, "kind": kind, "floor": floor,
                                 "hp": int(max_hp), "max_hp": int(max_hp), "burning": False, "encounter": enc, "n": 1})
            i += 1
    p = np.clip(J.predict(judge, rows)[0], 1e-6, 1.0).reshape(len(sets), 2)
    return np.log(p).sum(1)


def _dream(deck: list, g: dict) -> list:
    """The plan's dream deck of a deck ([name, upgrades]): the deck with the core cards it still lacks."""
    have = {c[0] for c in deck}
    return [list(c) for c in deck] + [[name, 0] for name in g["core"] if name not in have]


def _gold_cost(g: dict, gold: int, price: int) -> float:
    """What spending price of gold costs the plan: plan_price times the drop of log(1 + gold / 100), so gold is dear
    when there is little of it and cheap when it piles up (a run spends it or loses it)."""
    return g["plan_price"] * (math.log1p(gold / 100) - math.log1p(max(0, gold - price) / 100))


def _shape(g: dict, names: list) -> float:
    """How far the deck's share of attacks is from the plan's, in tenths, as a negative number."""
    if not names:
        return 0.0
    attacks = sum(1 for n in names if _card_type(n) == sts.CardType.ATTACK)
    return -10.0 * abs(attacks / len(names) - g["plan_attack"])


_TABLE = {"path": None, "data": None}
TABLE = Path(__file__).resolve().parents[2] / "data" / "judge" / "j4d" / "card_table.npz"


def set_table(path) -> None:
    """Use this card table (scripts/card_table.py) instead of TABLE."""
    _TABLE["path"], _TABLE["data"] = path, None


def _table():
    """({card name: index}, g, S) of the card table, or ({}, None, None) without one (its term is then 0)."""
    if _TABLE["data"] is None:
        path = _TABLE["path"] or TABLE
        try:
            import numpy as np
            z = np.load(path)
            _TABLE["data"] = ({str(n): i for i, n in enumerate(z["names"])}, z["g"], z["S"])
        except OSError:
            _TABLE["data"] = ({}, None, None)
            print(f"gust: no card table at {path}: a plan's table term is 0", flush=True)
    return _TABLE["data"]


def _table_delta(g: dict, before: list, after: list) -> float:
    """The card table's change of act 4's value (scripts/card_table.py: the judge's log P against the elite and the
    Heart) from the dream deck of before (card names) to that of after: V(x) = g . x + x' S x / 2 over the cards'
    counts x (cards outside the table count 0)."""
    import numpy as np
    ix, gv, S = _table()
    if gv is None:
        return 0.0

    def counts(names):
        x = np.zeros(len(gv))
        have = set(names)
        for n in list(names) + [c for c in g["core"] if c not in have]:
            i = ix.get(n)
            if i is not None:
                x[i] += 1
        return x

    x0, x1 = counts(before), counts(after)
    return float(gv @ (x1 - x0) + 0.5 * (x1 @ S @ x1 - x0 @ S @ x0))


def _plan_values(gc, g: dict, judge, adds: list, removes: list | None = None) -> list:
    """Each option's plan value. adds: per option the (cards [name, upgrades], relic names) it adds; removes: per
    option the cards [name, upgrades] it takes out. The core bonus, plan_w_shape times the change of _shape, and what
    the option does to act 4's value on the dream deck: for a change of the deck's cards plan_w_final times the card
    table's change (_table_delta), for a relic or an upgrade (which the table does not see) plan_w_dream times the
    change of the fight judge's _act4_logp (with a judge)."""
    removes = removes or [[] for _ in adds]
    names = [c.id.name for c in gc.deck]
    base_shape = _shape(g, names)
    out, by_judge = [], []
    for k, ((cards, relics), gone) in enumerate(zip(adds, removes)):
        after = list(names)
        for n, _ in gone:
            if n in after:
                after.remove(n)
        after += [c[0] for c in cards]
        v = g["plan_w_core"] * (sum(1 for c in cards if c[0] in g["core"]) - sum(1 for c in gone if c[0] in g["core"]))
        v += g["plan_w_shape"] * (_shape(g, after) - base_shape)
        if relics or sorted(after) == sorted(names):
            by_judge.append(k)
        else:
            v += g["plan_w_final"] * _table_delta(g, names, after)
        out.append(v)
    if judge is not None and g["plan_w_dream"] > 0 and by_judge:
        deck = [[c.id.name, int(c.upgrade_count)] for c in gc.deck]
        rel = [r.id.name for r in gc.relics]
        sets = [(_dream(deck, g), rel)]
        for k in by_judge:
            (cards, relics), gone = adds[k], removes[k]
            d = [list(c) for c in deck]
            for n, up in gone:
                i = next((j for j, c in enumerate(d) if c[0] == n and int(c[1]) == int(up)), None)
                if i is not None:
                    d.pop(i)
            # a core card taken leaves the dream deck as it was: the dream already had it
            sets.append((_dream(d + [list(c) for c in cards], g), rel + list(relics)))
        lp = _act4_logp(judge, sets, gc.max_hp)
        for m, k in enumerate(by_judge):
            out[k] += g["plan_w_dream"] * float(lp[m + 1] - lp[0])
    return out


def _removal_values(gc, g: dict, judge, cards: list) -> list:
    """What taking each of these deck cards ([name, upgrades]) out is worth to the plan: a curse 10, a basic (Strike,
    Defend) plan_basic, less the taste's preference for the card, plus its _plan_values."""
    pv = _plan_values(gc, g, judge, [([], []) for _ in cards], [[c] for c in cards])
    out = []
    for (name, _), v in zip(cards, pv):
        t = _card_type(name)
        v -= _pref(g, "c:" + name)
        if t in (sts.CardType.CURSE, sts.CardType.STATUS):
            v += 10.0
        elif name in ("STRIKE_RED", "DEFEND_RED"):
            v += g["plan_basic"]
        out.append(v)
    return out


def _plan_remove(gc, actions, g: dict, judge):
    """On a removal screen with a plan: the card worth least to the plan (_removal_values), read on honest copies;
    None when no option removes a card the run can take out."""
    from stsbot.strategy.variants import UNREMOVABLE
    opts = []
    for a in actions:
        card = _removed(gc, a)
        if card is not None and card.id.name not in UNREMOVABLE:
            opts.append((a, [card.id.name, int(card.upgrade_count)]))
    if not opts:
        return None
    vals = _removal_values(gc, g, judge, [c for _, c in opts])
    return opts[max(range(len(opts)), key=lambda i: vals[i])][0]


def _plan_upgrade(gc, actions, g: dict, judge):
    """On an upgrade screen with a plan: the card whose upgrade is worth most, the taste's preference for the card
    plus its _plan_values (the core, the dream deck with the card upgraded)."""
    opts = []
    for a in actions:
        cards, _ = _added(gc, a)
        if cards:
            name, up = cards[0]
            opts.append((a, [name, int(up)], [name, int(up) - 1]))
    if not opts:
        return None
    pv = _plan_values(gc, g, judge, [([new], []) for _, new, _ in opts], [[old] for _, _, old in opts])
    vals = [v + _pref(g, "c:" + new[0]) + g["rng"].random() * 1e-3 for (_, new, _), v in zip(opts, pv)]
    return opts[max(range(len(opts)), key=lambda i: vals[i])][0]


def _plan_shop(gc, actions, g: dict, judge):
    """At a shop with a plan: of the cards, relics, potions and the removal the gold buys, the one with the most value
    less _gold_cost, while it is worth more than leaving (0); each read on an honest copy. A card or relic
    is worth the taste's preference, the fight judge's gain as at a reward, and its _plan_values; a
    potion its preference plus plan_potion; the removal its best _removal_values."""
    leave, opts = None, []  # (action, cards, relics, potion, price)
    for a in actions:
        t = a.rewards_action_type
        if t not in (RAT.CARD, RAT.RELIC, RAT.POTION, RAT.CARD_REMOVE):
            leave = a
            continue
        c = sts.bot.resampled_copy(gc, _COPY_SEED)
        if not a.isValidAction(c):
            continue
        a.execute(c)
        if t == RAT.CARD_REMOVE:
            cost = gc.screen_state_info.shop.remove_cost
            if c.screen_state == sts.ScreenState.CARD_SELECT and cost is not None and cost <= gc.gold:
                opts.append((a, None, None, None, int(cost)))
            continue
        price = int(gc.gold) - int(c.gold)
        if t == RAT.POTION:
            new = [p.name for old, p in zip(gc.potion_slots, c.potion_slots) if old != p]
            if new:
                opts.append((a, [], [], new[0], price))
            continue
        cards, relics = _added(gc, a)
        if cards or relics:
            opts.append((a, cards, relics, None, price))
    if leave is None or not opts:
        return leave
    adds = [(o[1], o[2]) for o in opts if o[1] is not None and o[3] is None]
    pv = iter(_plan_values(gc, g, judge, adds) if adds else [])
    gains = iter(_judge_gain(gc, adds, judge, g["w_heart"]) if judge is not None and adds and g["w_judge"] > 0 else [])
    removal = None
    best, best_v = leave, 0.0
    for a, cards, relics, potion, price in opts:
        if cards is None:  # the removal: the best card to take out
            if removal is None:
                from stsbot.strategy.variants import UNREMOVABLE
                deck = [[x.id.name, int(x.upgrade_count)] for x in gc.deck if x.id.name not in UNREMOVABLE]
                removal = max(_removal_values(gc, g, judge, deck)) if deck else -1e9
            v = removal
        elif potion is not None:
            v = _pref(g, "p:" + potion) + g["plan_potion"]
        else:
            v = sum(_pref(g, "c:" + n) for n, _ in cards) + sum(_pref(g, "r:" + n) for n in relics) + next(pv)
            gain = next(gains, None)
            if gain is not None:
                v += g["w_judge"] * g["plan_judge"] * gain
        v -= _gold_cost(g, int(gc.gold), price) - g["rng"].random() * 1e-3
        if v > best_v:
            best, best_v = a, v
    return best


def _room(gc, a):
    x, y = map_entering(gc, a)
    return None if y >= 15 else gc.map.get_room_type(x, y)


def action(gc, actions, g: dict, cpp, judge=None):
    """The taste's action on this screen, or None (the rules and the heuristic decide). judge: the fight judge for
    the greedy part of card rewards and boss relics (None: the taste alone)."""
    if len(actions) < 2:
        return None
    kind = decision_kind(gc, actions)
    if g.get("act4_rest", 0) > 0.5 and int(gc.act) >= 4 and judge is not None:
        if kind == "rest":
            a = _act4_campfire(gc, actions, judge, g)
            if a is not None:
                return a
        elif kind == "card_select" and gc.screen_state_info.select_screen_type == sts.CardSelectScreenType.UPGRADE:
            a = _act4_upgrade(gc, actions, g)
            if a is not None:
                return a
    plan = g.get("plan", 0) > 0.5
    if plan and kind == "shop" and g["plan_shop"] > 0.5:
        return _plan_shop(gc, actions, g, judge)
    if plan and kind == "card_select":
        screen = gc.screen_state_info.select_screen_type
        a = None
        if screen == sts.CardSelectScreenType.REMOVE and g["plan_remove"] > 0.5:
            a = _plan_remove(gc, actions, g, judge)
        elif screen == sts.CardSelectScreenType.UPGRADE and g["plan_upgrade"] > 0.5:
            a = _plan_upgrade(gc, actions, g, judge)
        if a is not None:
            return a
    if g.get("shop_remove", 0) > 0.5:
        if kind == "shop":
            return _shop_remove(gc, actions)
        if kind == "card_select" and gc.screen_state_info.select_screen_type == sts.CardSelectScreenType.REMOVE:
            return _remove_pick(gc, actions)
    if kind == "event" and g.get("safe_events", 0) > 0.5:
        return _safe_event(gc, actions, cpp)
    if kind == "rest":
        from stsbot.strategy.play import rest_rule
        return rest_rule(gc, actions, {"hp": g["rest_hp"], "boss_hp": g["rest_boss_hp"]})
    if kind == "path":
        acts = filter_actions(gc, actions)
        if len(acts) < 2:
            return acts[0] if acts else None
        base = cpp.pick_gameaction(gc)
        burning = None
        if not gc.green_key and gc.act <= 3:
            from stsbot.strategy.encode import map_graph
            from stsbot.strategy.options import _reachable
            mg = map_graph(gc.map)
            burning = (mg, mg.burning) if mg.burning is not None else None
        best, best_v = None, -1e9
        for a in acts:
            room = _room(gc, a)
            v = g["follow"] * (a == base)
            v += {sts.Room.ELITE: g["elite"], sts.Room.REST: g["rest"], sts.Room.SHOP: g["shop"]}.get(room, 0.0)
            if plan and room == sts.Room.SHOP:  # a plan spends its gold: shops draw it more the more gold it has
                v += g["plan_shop_gold"] * max(0, int(gc.gold) - 100) / 100
            if burning is not None and burning[1] in _reachable(burning[0], map_entering(gc, a)):
                v += g["key"]
            v += g["rng"].random() * 1e-3  # ties at random, from the game's own draws
            if v > best_v:
                best, best_v = a, v
        return best
    if kind in ("cards", "boss_relic"):
        base = cpp.pick_gameaction(gc)
        opts = []
        for a in actions:
            if kind == "cards" and a.rewards_action_type not in (RAT.CARD, RAT.SKIP):
                continue  # gold, relics, potions and keys: the rules took them before
            skip = kind == "cards" and a.rewards_action_type == RAT.SKIP
            cards, relics = ([], []) if skip else _added(gc, a)
            opts.append((a, cards, relics))
        adds = [(c, r) for _, c, r in opts if c or r]
        gains = _judge_gain(gc, adds, judge, g["w_heart"]) if judge is not None and adds and g["w_judge"] > 0 else []
        pv = _plan_values(gc, g, judge, adds) if plan and adds else []
        w_judge = g["w_judge"] * (g["plan_judge"] if plan else 1.0)
        follow = g["follow"] * (g["plan_follow"] if plan else 1.0)
        best, best_v, k = None, -1e9, 0
        for a, cards, relics in opts:
            if not cards and not relics:  # skipping (a boss relic screen's skip, or an option the copy refused)
                v = g["skip"]
                if plan and kind == "cards":  # a plan takes a card only for its value; above its size skipping gains
                    v = g["plan_skip"] + g["plan_w_size"] * max(0, len(gc.deck) - g["plan_size"]) / 5
            else:
                v = sum(_pref(g, "c:" + n) for n, _ in cards) + sum(_pref(g, "r:" + n) for n in relics)
                if gains:
                    v += w_judge * gains[k]
                if pv:
                    v += pv[k]
                k += 1
            v += follow * (a == base) + g["rng"].random() * 1e-3
            if v > best_v:
                best, best_v = a, v
        return best
    return None
