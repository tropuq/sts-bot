"""The battle network's hint for the strategic network (PLAN.md 5.3, 14.2).

A frozen battle checkpoint looks at the start of a few typical fights with the deck, relics, HP and
potions of a state: the act's boss, its three elites, two of its strong hallway fights, and the
Heart. For each it gives P(win) and the expected HP fraction after the fight (0 when lost), so the
strategic network starts out knowing roughly how strong a deck is against what lies ahead, instead
of learning card values from run results alone.

With bosses on (games.hint_bosses, PLAN.md 14.2 "Akt 3, podpowiedź z bossami"), six fixed slots
follow: the three act-2 bosses and the three act-3 bosses, each as (applies, P(win), HP fraction).
A slot applies to a boss still ahead: in act 1 all six, in act 2 the act-3 bosses, in act 3 at A20
the two act-3 bosses other than this act's (one of them is the hidden second boss). A slot that does
not apply is all zeros, which the applies bit tells apart from a fight with no chance. These fights
start with full HP and no potions: by then both will have changed, and the HP and potions of now
are already in the act's own fights and on the strategic network's input. So the slots measure the
deck and relics alone, and their cache key leaves HP and potions out (every option that does not
touch the deck shares them).

With the projection on too (games.hint_projection, stsbot.strategy.projection), six more slots follow,
the same bosses in the same order and the same three numbers, but fought by the projected deck: the
deck a few rewards, upgrades and removals ahead, grown on its own honest copy up to that boss, the
mean of `draws` such futures. Every option of a decision gets the same futures (see projection).

The fights are built on an honest copy of the game (slaythespire.bot.resampled_copy) with one fixed
seed, so the same deck gets the same draws and monster rolls in every option of every decision
(common random numbers), and nothing hidden reaches the bot. Results are cached by what the fight
sees: the deck, relics, HP, max HP, potions, act, boss and ascension.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import slaythespire as sts

BOT = sts.bot
ME = sts.MonsterEncounter
# Per act: three elites and two strong hallway fights; the act's boss and the Heart come on top.
FIGHTS = {
    1: ["GREMLIN_NOB", "LAGAVULIN", "THREE_SENTRIES", "LOTS_OF_SLIMES", "EXORDIUM_THUGS"],
    2: ["GREMLIN_LEADER", "SLAVERS", "BOOK_OF_STABBING", "CHOSEN_AND_BYRDS", "SNECKO"],
    3: ["GIANT_HEAD", "NEMESIS", "REPTOMANCER", "WRITHING_MASS", "FOUR_SHAPES"],
}
FIGHTS[4] = FIGHTS[3]
N_FIGHTS = 7
N_HINT = 2 * N_FIGHTS
HINT_SEED = 0x5EED_0F_A11
# The bosses of later acts, in fixed slots after the N_HINT numbers, each fought on its act's boss
# floor (the battle network sees the act and floor).
BOSS_SLOTS = [(2, ME.AUTOMATON), (2, ME.COLLECTOR), (2, ME.CHAMP),
              (3, ME.AWAKENED_ONE), (3, ME.TIME_EATER), (3, ME.DONU_AND_DECA)]
BOSS_FLOOR = {1: 16, 2: 33, 3: 50, 4: 55}  # 4: the Heart (stsbot.strategy.search); 1: deckjudge
SLOT_FIELDS = 3  # applies, P(win), expected HP fraction
N_HINT_BOSSES = N_HINT + SLOT_FIELDS * len(BOSS_SLOTS)
N_HINT_PROJECTED = N_HINT_BOSSES + SLOT_FIELDS * len(BOSS_SLOTS)


def fight_list(gc) -> list:
    act = min(max(gc.act, 1), 4)
    boss = gc.boss if gc.boss != ME.INVALID else ME.THE_HEART
    rooms = [sts.Room.BOSS] + [sts.Room.ELITE] * 3 + [sts.Room.MONSTER] * 2 + [sts.Room.BOSS]
    names = [boss] + [getattr(ME, n) for n in FIGHTS[act]] + [ME.THE_HEART]
    return list(zip(names, rooms))


def boss_slots(gc) -> tuple:
    """Which of BOSS_SLOTS apply to a state: the bosses still ahead of it."""
    def applies(act, enc):
        if gc.act < act:
            return True
        # At A20 the second act-3 boss is one of the two others, hidden until the first is beaten.
        return gc.act == act == 3 and gc.asc(20) and enc != gc.boss
    return tuple(applies(a, e) for a, e in BOSS_SLOTS)


def hint_width(bosses: bool, projected: bool = False) -> int:
    return N_HINT_PROJECTED if bosses and projected else N_HINT_BOSSES if bosses else N_HINT


class HintModel:
    """Hints for many states at once; the battle evaluator is the frozen network's. bosses: the
    slots of later acts' bosses after the act's fights (N_HINT_BOSSES numbers instead of N_HINT)."""

    def __init__(self, battle_eval, max_cache: int = 20_000, bosses: bool = False, projection: dict | None = None):
        from stsbot.strategy import projection as proj
        self.battle = battle_eval
        self.cache: OrderedDict = OrderedDict()
        self.boss_cache: OrderedDict = OrderedDict()
        self.proj_cache: OrderedDict = OrderedDict()
        self.max_cache = max_cache
        self.bosses = bosses
        self.proj = proj.settings(projection) if bosses and projection and projection.get("draws") else None
        self.table = proj.PickTable.load(self.proj["table"]) if self.proj else None
        self.width = hint_width(bosses, self.proj is not None)
        self.fights = 0
        self.boss_fights = 0
        self.proj_fights = 0
        self.lookups = {"act": 0, "act_new": 0, "bosses": 0, "bosses_new": 0, "projected": 0, "projected_new": 0}

    @staticmethod
    def key(gc, hp) -> tuple:
        deck = tuple(sorted((int(c.id), c.upgrade_count, c.misc) for c in gc.deck))
        relics = tuple(sorted((int(r.id), r.data) for r in gc.relics))
        pots = tuple(int(p) for p in gc.potion_slots)
        return (deck, relics, pots, gc.cur_hp if hp is None else hp, gc.max_hp, gc.act, int(gc.boss), gc.ascension,
                gc.ascension_flags, gc.enemy_strength)

    def features(self, ctx: list) -> np.ndarray:
        """ctx: (GameContext, HP or None) per row (None rows get zeros) -> hints [n, width]."""
        out = np.zeros((len(ctx), self.width), np.float32)
        out[:, :N_HINT] = self._act_features(ctx)
        if self.bosses:
            out[:, N_HINT:N_HINT_BOSSES] = self._boss_features(ctx)
        if self.proj:
            out[:, N_HINT_BOSSES:] = self._projected_features(ctx)
        return out

    def _act_features(self, ctx: list) -> np.ndarray:
        out = np.zeros((len(ctx), N_HINT), np.float32)
        todo, rows, keys = {}, [], []
        for i, c in enumerate(ctx):
            if c is None:
                keys.append(None)
                continue
            k = self.key(*c)
            keys.append(k)
            self.lookups["act"] += 1
            if k in self.cache or k in todo:
                continue
            self.lookups["act_new"] += 1
            got = self._fights(*c)
            if got is None:
                continue
            todo[k] = len(rows)
            rows.append(got)
        if rows:
            from stsbot.battle import concat_inputs
            x = concat_inputs(rows)
            p_win, e_frac = self.battle.outcomes(x)
            for k, j in todo.items():
                h = np.empty(N_HINT, np.float32)
                h[0::2] = p_win[j * N_FIGHTS:(j + 1) * N_FIGHTS]
                h[1::2] = e_frac[j * N_FIGHTS:(j + 1) * N_FIGHTS]
                self.cache[k] = h
                if len(self.cache) > self.max_cache:
                    self.cache.popitem(last=False)
        for i, k in enumerate(keys):
            if k is not None and k in self.cache:
                out[i] = self.cache[k]
        return out

    def _fights(self, gc, hp):
        c = BOT.resampled_copy(gc, HINT_SEED)
        if hp is not None:
            c.cur_hp = max(1, min(c.max_hp, hp))
        if c.cur_hp <= 0:
            return None
        parts = []
        for enc, room in fight_list(c):
            c.cur_room = room
            bc = BOT.battle_for_encounter(c, enc)
            parts.append(BOT.encode(bc, False))
            self.fights += 1
        from stsbot.battle import concat_inputs
        return concat_inputs(parts)

    @staticmethod
    def boss_key(gc, slots) -> tuple:
        deck = tuple(sorted((int(c.id), c.upgrade_count, c.misc) for c in gc.deck))
        relics = tuple(sorted((int(r.id), r.data) for r in gc.relics))
        return (deck, relics, gc.max_hp, gc.potion_capacity, gc.ascension, gc.ascension_flags, gc.enemy_strength,
                slots)

    def _boss_features(self, ctx: list) -> np.ndarray:
        out = np.zeros((len(ctx), SLOT_FIELDS * len(BOSS_SLOTS)), np.float32)
        todo, rows, keys = {}, [], []
        for c in ctx:
            slots = boss_slots(c[0]) if c is not None else ()
            if not any(slots):
                keys.append(None)
                continue
            k = self.boss_key(c[0], slots)
            keys.append(k)
            self.lookups["bosses"] += 1
            if k in self.boss_cache or k in todo:
                continue
            self.lookups["bosses_new"] += 1
            todo[k] = len(rows)
            rows.append(self._boss_fights(c[0], slots))
        if rows:
            from stsbot.battle import concat_inputs
            p_win, e_frac = self.battle.outcomes(concat_inputs(rows))
            off = 0  # the fights of the slots that apply, deck after deck
            for k in todo:
                h = np.zeros((len(BOSS_SLOTS), SLOT_FIELDS), np.float32)
                for s, on in enumerate(k[-1]):
                    if on:
                        h[s] = (1.0, p_win[off], e_frac[off])
                        off += 1
                self.boss_cache[k] = h.reshape(-1)
                if len(self.boss_cache) > self.max_cache:
                    self.boss_cache.popitem(last=False)
        for i, k in enumerate(keys):
            if k is not None and k in self.boss_cache:
                out[i] = self.boss_cache[k]
        return out

    def _boss_fights(self, gc, slots):
        """The fights of the slots that apply, in slot order: full HP, no potions, the boss's act and floor."""
        from stsbot.battle import concat_inputs
        c = BOT.resampled_copy(gc, HINT_SEED)
        parts = []
        for (act, enc), on in zip(BOSS_SLOTS, slots):
            if on:
                parts.append(boss_input(c, act, enc, second=act == gc.act))
                self.fights += 1
                self.boss_fights += 1
        return concat_inputs(parts)

    def _projected_features(self, ctx: list) -> np.ndarray:
        from stsbot.strategy.projection import floor_bucket, map_print
        out = np.zeros((len(ctx), SLOT_FIELDS * len(BOSS_SLOTS)), np.float32)
        todo, rows, keys = {}, [], []
        for c in ctx:
            slots = boss_slots(c[0]) if c is not None else ()
            if not any(slots):
                keys.append(None)
                continue
            gc = c[0]
            fp = map_print(gc)
            # The futures depend on where the run is (map, act, stretch of floors) and the rarity offset,
            # not on HP.
            k = (self.boss_key(gc, slots), fp, gc.act, floor_bucket(gc), gc.card_rarity_factor)
            keys.append(k)
            self.lookups["projected"] += 1
            if k in self.proj_cache or k in todo:
                continue
            self.lookups["projected_new"] += 1
            x, which = self._projected_fights(gc, slots, fp)
            todo[k] = which
            rows.append(x)
        if rows:
            from stsbot.battle import concat_inputs
            p_win, e_frac = self.battle.outcomes(concat_inputs(rows))
            off = 0
            for k, which in todo.items():
                h = np.zeros((len(BOSS_SLOTS), SLOT_FIELDS), np.float32)
                n = np.zeros(len(BOSS_SLOTS), np.int32)
                for s in which:
                    h[s, 1] += p_win[off]
                    h[s, 2] += e_frac[off]
                    n[s] += 1
                    off += 1
                on = n > 0
                h[on, 0] = 1.0
                h[on, 1:] /= n[on, None]
                self.proj_cache[k] = h.reshape(-1)
                if len(self.proj_cache) > self.max_cache:
                    self.proj_cache.popitem(last=False)
        for i, k in enumerate(keys):
            if k is not None and k in self.proj_cache:
                out[i] = self.proj_cache[k]
        return out

    def _projected_fights(self, gc, slots, fp):
        """The applying slots' fights of every draw's projected deck, and each row's slot."""
        from stsbot.battle import concat_inputs
        from stsbot.strategy.projection import draw_seed, project
        targets = sorted({act for (act, _), on in zip(BOSS_SLOTS, slots) if on})
        parts, which = [], []

        def fights(act, c):
            for s, ((a, enc), on) in enumerate(zip(BOSS_SLOTS, slots)):
                if on and a == act:
                    parts.append(boss_input(c, a, enc, second=a == gc.act))
                    which.append(s)
                    self.fights += 1
                    self.proj_fights += 1

        for d in range(self.proj["draws"]):
            project(gc, targets, draw_seed(gc, HINT_SEED, d, fp), self.table, self.proj, fights)
        return concat_inputs(parts), which


def boss_input(c, act, enc, second: bool) -> dict:
    """The battle network's input for a boss fight of the deck of c: full HP, no potions, the boss's
    act and floor (the second act-3 boss one floor later), and Neow's Lament spent (its 1-HP enemies
    are the first three fights', long before). Changes c's HP, room, act, floor and Lament."""
    from stsbot.battle import LAYOUT
    if any(r.id == sts.RelicId.NEOWS_LAMENT for r in c.relics):
        c.set_relic_value(sts.RelicId.NEOWS_LAMENT, 0)
    c.cur_hp = c.max_hp
    c.cur_room = sts.Room.BOSS
    c.act = act
    c.floor_num = BOSS_FLOOR[act] + second
    x = BOT.encode(BOT.battle_for_encounter(c, enc), False)
    pots = x["potions"]
    pots[pots > 0] = int(sts.Potion.EMPTY_POTION_SLOT)  # the slots stay (their number is seen)
    x["player_floats"][:, LAYOUT["player_float_names"].index("potion_count")] = 0.0
    return x


class HintedStrategic:
    """The strategic evaluator with the hint added to every batch."""

    def __init__(self, strategic, hint: HintModel):
        self.strategic = strategic
        self.hint = hint

    @property
    def net(self):
        return self.strategic.net

    def __call__(self, x: dict, ctx: list | None = None) -> np.ndarray:
        n = len(x["cards"])
        x = dict(x)
        x["hint"] = self.hint.features(ctx if ctx is not None else [None] * n)
        return self.strategic(x)
