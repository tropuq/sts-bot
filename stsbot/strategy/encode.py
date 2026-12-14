"""Run-state encoder: the strategic network's input for one state of a run (PLAN.md 5.3, 14.2).

Only what the player can see: the deck, relics with their counters, potions, HP, gold, keys, the
act's map and boss, the counters a player could keep (rare-card offset, potion chance, "?" room
chances, removals bought) and what the screen shows. Never the seed, the rng or the coming fights.

encode(gc, ...) gives one state as a dict of arrays; stack() makes a batch of them. The state can
be changed on the way, so the planners need no copy of the game for it:
  entering=(x, y)   the player is about to enter that map node (a path option)
  post_fight=True   a fight was just won, its rewards not taken yet
  hp=, potions=     other HP or potion slots (the battle currency, PLAN.md 5.4)

The map part is computed exactly from the visible map, from the first rooms still ahead: how many
rooms of each type are reachable in each row before the boss, the fewest and most rooms of each type
on one path to the boss, the number of paths, and the burning elite.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict

import numpy as np
import slaythespire as sts

ENCODER_VERSION = 1

MAX_CARDS = 96          # the engine's Deck::MAX_SIZE
MAX_RELICS = 48
MAX_POTIONS = 5
CARD_FIELDS = 3         # card id (0 = none), upgrades, misc (Ritual Dagger, Genetic Algorithm)
RELIC_FIELDS = 2        # relic id + 1 (0 = none), counter

# Identifiers, each with its own embedding: act, act boss, screen, the room being entered, the
# fight that starts, the event on screen.
ID_NAMES = ("act", "boss", "screen", "entering_room", "encounter", "event")
POST_FIGHT_SCREEN = 10  # screen id of a state right after a won fight

ROOM_TYPES = {sts.Room.MONSTER: 0, sts.Room.ELITE: 1, sts.Room.REST: 2, sts.Room.SHOP: 3,
              sts.Room.EVENT: 4, sts.Room.TREASURE: 5, sts.Room.BOSS: 6}
N_ROOM_TYPES = 7
MAP_ROWS = 16           # rows 0..14 and the boss

SCALAR_NAMES = (
    "hp", "max_hp", "hp_frac", "gold", "floor", "floor_in_act", "ruby", "emerald", "sapphire",
    "potion_capacity", "potion_count", "rare_offset", "potion_chance", "monster_chance", "shop_chance",
    "treasure_chance", "removals", "deck_size", "curses", "entering", "post_fight", "pre_fight",
    "neow", "act4", "rows_to_boss", "ascension", "alpha")
# Scalars added at the end after the first checkpoints, with their value in the games played before
# them. Older samples are padded with it (pad_scalars), and older checkpoints get zero weights for
# them (stsbot.nn.strategic_net.load_checkpoint), so they compute what they did.
ADDED_SCALARS = {"alpha": 1.0}     # the enemy-strength knob (PLAN.md 6.3); games before it had 1
MAP_NAMES = tuple(f"reach_{t}_{r}" for t in range(N_ROOM_TYPES) for r in range(MAP_ROWS)) + tuple(
    f"path_{k}_{t}" for k in ("min", "max") for t in range(N_ROOM_TYPES)) + (
    "paths", "burning_reachable", "burning_rows", "burning_entering", "no_map")

N_SCALARS = len(SCALAR_NAMES)
N_MAP = len(MAP_NAMES)

# The run ends on a floor (0..59) or with the Heart killed: the network's output classes.
N_FLOORS = 60
WIN_CLASS = N_FLOORS
N_CLASSES = N_FLOORS + 1


def layout() -> dict:
    return {
        "version": ENCODER_VERSION, "max_cards": MAX_CARDS, "max_relics": MAX_RELICS, "max_potions": MAX_POTIONS,
        "card_fields": CARD_FIELDS, "relic_fields": RELIC_FIELDS, "n_ids": len(ID_NAMES),
        "n_scalars": N_SCALARS, "n_map": N_MAP, "n_classes": N_CLASSES,
        "card_vocab": len(sts.CardId.__members__), "relic_vocab": len(sts.RelicId.__members__) + 1,
        "potion_vocab": len(sts.Potion.__members__) + 1,
        "id_vocab": [6, len(sts.MonsterEncounter.__members__), POST_FIGHT_SCREEN + 1,
                     len(sts.Room.__members__) + 1, len(sts.MonsterEncounter.__members__),
                     len(sts.Event.__members__)],
        "id_names": list(ID_NAMES), "scalar_names": list(SCALAR_NAMES), "map_names": list(MAP_NAMES),
    }


LAYOUT = layout()
KEYS = ("cards", "relics", "potions", "ids", "scalars", "map", "floor")
CURSES = {int(getattr(sts.CardId, n)) for n in (
    "ASCENDERS_BANE", "CLUMSY", "CURSE_OF_THE_BELL", "DECAY", "DOUBT", "INJURY", "NECRONOMICURSE", "NORMALITY",
    "PAIN", "PARASITE", "PRIDE", "REGRET", "SHAME", "WRITHE") if hasattr(sts.CardId, n)}


# ------------------------------------------------------------------------------------------- map
class MapGraph:
    """The visible map of an act: room type of each node and its children."""

    def __init__(self, rep: dict):
        self.type = {}
        self.children = {}
        for x, y, room, px in zip(rep["xs"], rep["ys"], rep["roomTypes"], rep["pathXs"]):
            node = (int(x), int(y))
            self.type[node] = ROOM_TYPES.get(sts.Room(int(room)), 4)
            kids = []
            for cx in px:
                if cx >= 0:
                    kids.append((int(cx), 15) if y == 14 else (int(cx), int(y) + 1))
            self.children[node] = kids
        bx, by = rep["burningEliteX"], rep["burningEliteY"]
        self.burning = (bx, by) if bx >= 0 and by >= 0 else None
        self.first_row = sorted(n for n in self.type if n[1] == 0)
        self._cache: dict = {}

    def features(self, starts: tuple) -> np.ndarray:
        """Map features seen from the rooms still ahead (starts: the first of them)."""
        got = self._cache.get(starts)
        if got is not None:
            return got
        f = np.zeros(N_MAP, np.float32)
        starts = tuple(s for s in starts if s in self.type)
        if not starts:
            f[-1] = 1.0  # nothing ahead in this act (the boss room, or no map)
            self._cache[starts] = f
            return f
        y0 = min(s[1] for s in starts)
        seen = set(starts)
        todo = list(starts)
        while todo:
            n = todo.pop()
            for c in self.children.get(n, ()):
                if c not in seen and c in self.type:
                    seen.add(c)
                    todo.append(c)
        for (x, y) in seen:
            f[self.type[(x, y)] * MAP_ROWS + min(MAP_ROWS - 1, max(0, y - y0))] += 1.0 / 3.0
        # Fewest and most rooms of each type on one path to the end of the act, and the number of paths.
        lo, hi, paths = {}, {}, {}
        for n in sorted(seen, key=lambda n: -n[1]):
            own = np.zeros(N_ROOM_TYPES)
            own[self.type[n]] = 1.0
            kids = [c for c in self.children.get(n, ()) if c in seen]
            if kids:
                lo[n] = own + np.min([lo[c] for c in kids], 0)
                hi[n] = own + np.max([hi[c] for c in kids], 0)
                paths[n] = sum(paths[c] for c in kids)
            else:
                lo[n], hi[n], paths[n] = own, own, 1
        base = N_ROOM_TYPES * MAP_ROWS
        f[base:base + N_ROOM_TYPES] = np.min([lo[s] for s in starts], 0) / 5.0
        f[base + N_ROOM_TYPES:base + 2 * N_ROOM_TYPES] = np.max([hi[s] for s in starts], 0) / 5.0
        f[base + 2 * N_ROOM_TYPES] = math.log1p(sum(paths[s] for s in starts)) / 5.0
        if self.burning is not None and self.burning in seen:
            f[base + 2 * N_ROOM_TYPES + 1] = 1.0
            f[base + 2 * N_ROOM_TYPES + 2] = (self.burning[1] - y0) / 15.0
            f[base + 2 * N_ROOM_TYPES + 3] = float(self.burning in starts and len(starts) == 1)
        self._cache[starts] = f
        return f

    def ahead(self, x: int, y: int) -> tuple:
        """The first rooms still ahead of a player who finished the room at (x, y)."""
        if y < 0:
            return tuple(self.first_row)
        return tuple(self.children.get((x, y), ()))


_GRAPHS: OrderedDict = OrderedDict()


def map_graph(m) -> MapGraph:
    """The graph of a map, cached by its content (copies of a game share equal maps)."""
    rep = m.get_nn_rep().as_dict()
    h = hashlib.blake2b(digest_size=16)
    for k in ("xs", "ys", "roomTypes", "pathXs"):
        h.update(np.ascontiguousarray(rep[k]).tobytes())
    h.update(f"{rep['burningEliteX']},{rep['burningEliteY']}".encode())
    key = h.digest()
    g = _GRAPHS.get(key)
    if g is None:
        g = MapGraph(rep)
        _GRAPHS[key] = g
        if len(_GRAPHS) > 64:
            _GRAPHS.popitem(last=False)
    else:
        _GRAPHS.move_to_end(key)
    return g


# ------------------------------------------------------------------------------------------- state
def _symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def encode(gc, entering: tuple | None = None, post_fight: bool = False, hp: int | None = None,
           potions: list | None = None) -> dict:
    """One state as arrays (see the module docstring for the changes it can make on the way)."""
    cards = np.zeros((MAX_CARDS, CARD_FIELDS), np.int16)
    deck = gc.deck
    curses = 0
    for i, c in enumerate(deck[:MAX_CARDS]):
        cid = int(c.id)
        cards[i] = (cid, min(15, c.upgrade_count), max(-30000, min(30000, c.misc)))
        curses += cid in CURSES
    relics = np.zeros((MAX_RELICS, RELIC_FIELDS), np.int16)
    for i, r in enumerate(gc.relics[:MAX_RELICS]):
        relics[i] = (int(r.id) + 1, max(-30000, min(30000, r.data)))
    slots = potions if potions is not None else gc.potion_slots
    pot = np.zeros(MAX_POTIONS, np.int16)
    count = 0
    for i, p in enumerate(slots[:MAX_POTIONS]):
        pot[i] = int(p) + 1
        count += p not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)

    screen = gc.screen_state
    floor = gc.floor_num
    act = gc.act
    x, y = gc.cur_map_node_x, gc.cur_map_node_y
    graph = map_graph(gc.map) if gc.map is not None else None
    entering_room = 0
    if entering is not None:
        x, y = entering
        floor += 1
        entering_room = 1 + int(sts.Room.BOSS if y >= 15 else gc.map.get_room_type(x, y))
        starts = (entering,)
    else:
        starts = graph.ahead(x, y) if graph is not None and y < 15 else ()
    mapf = graph.features(starts) if graph is not None else _NO_MAP

    pre_fight = screen == sts.ScreenState.BATTLE and not post_fight
    ids = np.array([
        act, int(gc.boss), POST_FIGHT_SCREEN if post_fight else int(screen), entering_room,
        int(gc.encounter) if pre_fight else 0,
        int(gc.cur_event) if screen == sts.ScreenState.EVENT_SCREEN and entering is None else 0], np.int16)

    cur_hp = gc.cur_hp if hp is None else hp
    max_hp = max(1, gc.max_hp)
    rows_left = (15 - y) if 0 <= y < 15 else (16 if y < 0 else 0)
    if act == 4:
        rows_left = max(0, 3 - y) if y >= 0 else 4
    s = np.array([
        cur_hp / 100.0, max_hp / 100.0, cur_hp / max_hp, _symlog(gc.gold) / 6.0, floor / 55.0,
        (floor - 17 * (act - 1)) / 17.0, float(gc.red_key), float(gc.green_key), float(gc.blue_key),
        gc.potion_capacity / 5.0, count / 5.0, gc.card_rarity_factor / 40.0, gc.potion_chance / 50.0,
        gc.monster_chance, gc.shop_chance, gc.treasure_chance, gc.shop_remove_count / 5.0,
        len(deck) / 50.0, curses / 5.0, float(entering is not None), float(post_fight), float(pre_fight),
        float(screen == sts.ScreenState.EVENT_SCREEN and gc.cur_event == sts.Event.NEOW), float(act == 4),
        rows_left / 16.0, gc.ascension / 20.0, gc.enemy_strength], np.float32)
    return {"cards": cards, "relics": relics, "potions": pot, "ids": ids, "scalars": s, "map": mapf,
            "floor": np.array([min(floor, N_FLOORS - 1)], np.int16)}


_NO_MAP = np.zeros(N_MAP, np.float32)
_NO_MAP[-1] = 1.0


def stack(states: list[dict]) -> dict:
    """A batch from single states (encode's output, with the battle network's hint when it is there)."""
    if not states:
        return empty(0)
    return {k: np.stack([s[k] for s in states]) for k in states[0]}


def empty(n: int = 0) -> dict:
    return {"cards": np.zeros((n, MAX_CARDS, CARD_FIELDS), np.int16),
            "relics": np.zeros((n, MAX_RELICS, RELIC_FIELDS), np.int16),
            "potions": np.zeros((n, MAX_POTIONS), np.int16), "ids": np.zeros((n, len(ID_NAMES)), np.int16),
            "scalars": np.zeros((n, N_SCALARS), np.float32), "map": np.zeros((n, N_MAP), np.float32),
            "floor": np.zeros((n, 1), np.int16)}


def pad_scalars(s: np.ndarray) -> np.ndarray:
    """Scalars [n, k] of samples from before the last ADDED_SCALARS -> [n, N_SCALARS]."""
    k = s.shape[-1]
    if k >= N_SCALARS:
        return s
    missing = SCALAR_NAMES[k:]
    if any(name not in ADDED_SCALARS for name in missing):
        raise ValueError(f"samples with {k} scalars: {', '.join(missing)} have no value for older games")
    fill = np.array([ADDED_SCALARS[name] for name in missing], s.dtype)
    return np.concatenate([s, np.broadcast_to(fill, s.shape[:-1] + fill.shape)], -1)


def concat(parts: list[dict]) -> dict:
    parts = [p for p in parts if len(p["cards"])]
    if not parts:
        return empty(0)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def take(x: dict, idx) -> dict:
    return {k: v[idx] for k, v in x.items()}


def state_hash(x: dict) -> int:
    """A 63-bit hash of one encoded state: seeds for the honest copies come from what is visible."""
    h = hashlib.blake2b(digest_size=8)
    for k in KEYS:
        h.update(np.ascontiguousarray(x[k]).tobytes())
    return int.from_bytes(h.digest(), "little") >> 1


def same_state(a: dict, b: dict) -> bool:
    return all(np.array_equal(a[k], b[k]) for k in KEYS)
