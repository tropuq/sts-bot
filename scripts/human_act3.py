"""Act 3's last campfire and act 3's start from people's runs (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part
11; the user's task of 2026-11-17 00:51: "akt 3 ognisko" at very high accuracy, after act 4's gate; act 3's start: the
sketch of W_3 and V_3, the user's decision of 2026-11-18 17:47). People's decks are starting points of learning (the
user's decision of 2026-11-16 12:56): only the state at the start, its results by our own bots, a part held out for
tests, decks of any ascension (Ascender's Bane added below A10).

    python -u scripts/human_act3.py starts --cores 8
    python -u scripts/human_act3.py sample --name h73a --train 8000 --test 1000
    python -u scripts/act3_rest.py play --name h73a --states h73a --cores 12 --smiths 4 --playouts 1
    python -u scripts/human_act3.py starts --point start --cores 8
    python -u scripts/human_act3.py sample --point start --name h35a --train 16000 --test 1000
    python -u scripts/human_act3.py starts --point start2 --cores 8
    python -u scripts/human_act3.py sample --point start2 --name h25a --train 16000 --test 1000
    python -u scripts/human_act3.py starts --point rest1 --cores 8
    python -u scripts/human_act3.py sample --point rest1 --name r1a --train 3000 --test 500
    python -u scripts/human_act3.py starts --point mid1 --cores 8
    python -u scripts/human_act3.py sample --point mid1 --name m1a --train 3000 --test 500
    python -u scripts/human_act3.py build --source data/human/top-player-runs.zip --point start2 --name bl25

starts: every Ironclad run of the dump (data/human/dump77/scan/ironclad/, scripts/dump77.py scan) that fought act 3's
boss after the campfire in the row before it gives its state at that campfire, before the choice (rest3_start) ->
data/human/dump77/scan/starts3/<piece>.jsonl.gz; with --point start every run that entered act 3 gives its state at
act 3's start (act3_start) -> data/human/dump77/scan/starts35/<piece>.jsonl.gz; with --point start2 every run that
entered act 2 gives its state at act 2's start (act2_start) -> scan/starts25b/ (starts25/: the scan before 2026-12-02, with later boss relics), sampled to data/act2/<name>/ with
CATEGORY_SHARES_2 (runs that died in act 2 too); with --point rest1 every run that fought act 1's boss after a campfire
gives its state at that campfire -> scan/starts1/, sampled to data/act1/<name>/ with CATEGORY_SHARES_1; with --point
mid1 every run alive after a floor F of act 1 (F drawn per run from MID1_FLOORS by its key, below the floor it reached)
gives its state on act 1's map after floor F's room, before the next node (mid1_start; scripts/act1_play.py's starts
from the middle of act 1, the user's decision of 2026-12-04 16:33) -> scan/starts1m/, sampled to data/act1/<name>/.
sample: --train and --test starts spread over where the runs ended (CATEGORY_SHARES) and ascension groups (dump77's
ASC_SHARES), train starts from the train split and test starts from the test split (stsbot.human_decks.split_of, as
dump77.py sample: no run of act 4's training samples is in a test here), unrealistic starts out (dump77.REAL_LIMITS)
-> data/act3/<name>/states.jsonl and data/act3/<name>t/states.jsonl, each start with its frame's generator seed.
build: one source's run files (a folder or a zip, e.g. a top player's run archive, stsbot.human_decks.iter_runs) -> every
start of --point of its Ironclad runs at --asc (default 20), no sampling, with the person's own results ("cat",
"won_heart"): a test of our bot on one strong player's decks against their own results (the user's request 2026-11-22
19:09). Each start notes the other samples in data/act2, data/act3 and data/act4 that hold the same run ("seen_in").

The run files are other players' data: they and everything built from them stay in data/ (ignored by git).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "data" / "act3"
OUT2 = ROOT / "data" / "act2"  # act 2's starts (--point start2)
OUT1 = ROOT / "data" / "act1"  # act 1's last campfires (--point rest1)
SOURCE = "dump77"
# where the runs ended (human_act4.category), the share of each in a sample; runs that died at act 3's bosses and runs
# without keys give weaker decks than the ones that met the Heart, as our own games do
CATEGORY_SHARES = {"heart_won": 0.20, "heart_lost": 0.15, "elite_lost": 0.06, "act4_other": 0.02, "no_keys": 0.22,
                   "died_act3": 0.28, "abandoned": 0.07}
FRAME_SEED0 = 20100001  # the frames' generator seeds: FRAME_SEED0 + index (test: + 500 000); a retry adds 10 000 000
FRAME_SEED0_START = 20700001  # the same for act 3's starts (--point start)
FRAME_SEED0_START2 = 21500001  # the same for act 2's starts (--point start2)
FRAME_SEED0_REST1 = 23700001  # the same for act 1's last campfires (--point rest1)
FRAME_SEED0_MID1 = 24100001  # the same for act 1's middle (--point mid1)
FRAME_SEED0_MID2 = 24500001  # the same for act 2's middle (--point mid2)
FRAME_SEED0_MID3 = 24700001  # the same for act 3's middle (--point mid3)
FRAME_SEED0_BUILD = {"rest": 23500001, "start": 23300001, "start2": 23100001, "rest1": 23900001,
                     "mid1": 24300001, "mid2": 24900001, "mid3": 25100001}  # build's frames, by --point
SCAN_DIRS = {"rest": "starts3", "start": "starts35", "start2": "starts25b", "rest1": "starts1",
             "mid1": "starts1m", "mid2": "starts2m", "mid3": "starts3m"}  # data/human/dump77/scan/<dir>/ of each point
MID1_FLOORS = (2, 13)  # --point mid1: the floors F after which a state is taken (the next node is on floor F + 1 <= 14)
MID2_FLOORS = (19, 30)  # --point mid2: act 2 middle floors F (rows y=1..12, before last campfire floor 32)
MID3_FLOORS = (36, 47)  # --point mid3: act 3 middle floors F (rows y=1..12, before last campfire floor 49)
# act 2's starts: runs that died in act 2 too
CATEGORY_SHARES_2 = {"heart_won": 0.15, "heart_lost": 0.12, "elite_lost": 0.05, "act4_other": 0.02, "no_keys": 0.18,
                     "died_act3": 0.20, "died_act2": 0.22, "abandoned": 0.06}
# act 1's last campfire: runs that died at act 1's boss and in act 2 too
CATEGORY_SHARES_1 = {"heart_won": 0.12, "heart_lost": 0.09, "elite_lost": 0.04, "act4_other": 0.01, "no_keys": 0.14,
                     "died_act3": 0.18, "died_act2": 0.22, "died_act1": 0.15, "abandoned": 0.05}
BOSSES = {"Awakened One": "AWAKENED_ONE", "Time Eater": "TIME_EATER", "Donu and Deca": "DONU_AND_DECA"}
# relics that change cards the run file does not name when taken (random upgrades, a copy of a chosen card, five card
# rewards): a run that took one in act 3 has no clear deck at act 3's start, so act3_start leaves it out
UNCLEAR_RELICS = {"whetstone", "warpaint", "dollysmirror", "orrery"}
# boss relics that change the deck or add relics the run file does not name
UNCLEAR_BOSS_RELICS = {"astrolabe", "emptycage", "pandorasbox", "tinyhouse", "callingbell"}


def act3_boss_floor(run: dict) -> int | None:
    """The floor of act 3's first boss: the first boss floor past act 2's boss chest (floor 34)."""
    for i, p in enumerate(run.get("path_per_floor") or []):
        if p == "B" and i + 1 > 34:
            return i + 1
    return None


def _deck_relics(deck: list, relics: list, run: dict, floor: int, asc: int, unknown: Counter, bottle_any: bool,
                 max_unknown_relics: int | None):
    """The run file's card and relic names (after the undoing) as the engine's: (deck, relics, bottled, relic_values), or
    None (more than MAX_UNKNOWN cards or max_unknown_relics relics the engine does not know, or no deck). Below A10
    Ascender's Bane is added; Girya's lifts are the ones before floor."""
    from stsbot import human_decks as H
    cards, relic_map = H.name_maps()
    rec_deck, n_unknown = [], 0
    for s in deck:
        base, ups = H.split_card(s)
        name = cards.get(base) if base in H.IRONCLAD_CARDS else None
        if name is None:
            unknown["card " + base] += 1
            n_unknown += 1
            continue
        rec_deck.append([name, ups])
    if n_unknown > H.MAX_UNKNOWN or not rec_deck:
        return None
    bane = cards.get("AscendersBane")
    if asc < 10 and bane and not any(c[0] == bane for c in rec_deck):
        rec_deck.append([bane, 0])
    rec_relics, bottled, n_unknown_relics = [], {}, 0
    stats = run.get("relic_stats") if isinstance(run.get("relic_stats"), dict) else {}
    for r in relics:
        name = relic_map.get(H._norm(r)) if isinstance(r, str) else None
        if name is None:
            unknown["relic " + str(r)] += 1
            n_unknown_relics += 1
        elif name in H.BOTTLES:
            inside = stats.get(r)
            card = cards.get(H.split_card(inside)[0]) if isinstance(inside, str) else None
            if card is None and not bottle_any:
                unknown["bottle without its card"] += 1
            elif name not in rec_relics:
                rec_relics.append(name)
                bottled[name] = card
        elif name not in H.DROP_RELICS and name not in rec_relics:
            rec_relics.append(name)
    if max_unknown_relics is not None and n_unknown_relics > max_unknown_relics:
        return None
    values = {}
    if "GIRYA" in rec_relics:
        values["GIRYA"] = min(3, sum(1 for c in run.get("campfire_choices") or []
                                     if c.get("key") == "LIFT" and H._floor(c) < floor))
    return rec_deck, rec_relics, bottled, values


def rest3_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
                max_unknown_relics: int | None = 2) -> dict | None:
    """The state at act 3's last campfire (the rest site in the row before act 3's boss), before its choice, of one
    Ironclad run file of any ascension that fought act 3's boss after it, or None.

    Everything from the campfire's floor on is undone: the campfire's own choice (an upgrade, a card given to Peace
    Pipe, Shovel's relic), act 3's boss rewards and act 4's elite, shop and campfire. HP, max HP and gold are the ones at
    the end of the floor before. The run files keep no potions (a frame's potions stay, transplant keep_potions) and
    record the emerald and sapphire keys only in some versions: the keys the run is known to hold go under keys_run,
    and the frame gets all three keys (act3_rest.py --states), so that every option of the campfire can reach act 4.
    Also kept: act 3's boss (the frame's must match), what the person chose there and how the run ended."""
    import human_act4 as HA

    from stsbot import human_decks as H
    if run.get("character_chosen") != "IRONCLAD":
        return None
    if run.get("is_daily") or run.get("is_endless") or run.get("is_trial"):
        return None
    boss_floor = act3_boss_floor(run)
    if boss_floor is None or int(run.get("floor_reached") or 0) < boss_floor:
        return None
    path = run.get("path_per_floor") or []
    rest = boss_floor - 1
    if path[rest - 1] != "R":
        return None
    boss = next((BOSSES.get(d.get("enemies")) for d in run.get("damage_taken") or []
                 if isinstance(d, dict) and int(d.get("floor") or 0) == boss_floor), None)
    if boss is None:
        return None
    hp, mx, gold = run.get("current_hp_per_floor") or [], run.get("max_hp_per_floor") or [], run.get("gold_per_floor") or []
    if rest - 2 < 0 or rest - 2 >= min(len(hp), len(mx), len(gold)):
        return None
    asc = int(run.get("ascension_level") or 0) if run.get("is_ascension_mode", True) else 0
    fs = next((int(d["floor"]) for d in run.get("damage_taken") or []
               if isinstance(d, dict) and d.get("enemies") == HA.SHIELD_SPEAR and "floor" in d), None)
    deck, relics = list(run.get("master_deck") or []), list(run.get("relics") or [])
    if not deck:
        return None

    def drop_card(name: str):
        same = [i for i, d in enumerate(deck) if d == name] or \
               [i for i, d in enumerate(deck) if H.split_card(d)[0] == H.split_card(name)[0]]
        if same:
            del deck[same[-1]]

    for c in run.get("card_choices") or []:  # act 3's boss rewards, act 4's elite
        if H._floor(c) >= rest and c.get("picked") not in (None, "SKIP", "Singing Bowl"):
            drop_card(c["picked"])
    for r in run.get("relics_obtained") or []:  # Shovel's relic, act 4's elite
        if H._floor(r) >= rest and r.get("key") in relics:
            relics.remove(r["key"])
    for name, f in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if int(f) >= rest:
            if name in relics:
                relics.remove(name)
            else:
                drop_card(name)  # a potion matches no card
    for name, f in zip(run.get("items_purged") or [], run.get("items_purged_floors") or []):
        if int(f) >= rest:
            deck.append(name)
    choice = None
    for c in run.get("campfire_choices") or []:
        if H._floor(c) < rest:
            continue
        if H._floor(c) == rest:
            choice = [c.get("key"), c.get("data")]
        if c.get("key") == "SMITH" and c.get("data"):
            base = H.split_card(c["data"])[0]
            up = [i for i, d in enumerate(deck) if H.split_card(d)[0] == base and H.split_card(d)[1] > 0]
            if up:
                b, u = H.split_card(deck[up[-1]])
                deck[up[-1]] = f"{b}+{u - 1}" if u > 1 else b
        elif c.get("key") == "PURGE" and c.get("data"):  # Peace Pipe
            deck.append(c["data"])
    got = _deck_relics(deck, relics, run, rest, asc, unknown, bottle_any, max_unknown_relics)
    if got is None:
        return None
    rec_deck, rec_relics, bottled, values = got
    keys_run = {"red": int(any(c.get("key") == "RECALL" and H._floor(c) < rest for c in run.get("campfire_choices") or [])),
                "green": int(isinstance(run.get("green_key_taken_log"), (dict, int, float))),
                "blue": int(isinstance(run.get("blue_key_relic_skipped_log"), dict))}
    max_hp = int(mx[rest - 2])
    if max_hp < 1:
        return None
    key = H.run_key(source, run)
    won_boss = fs is not None or bool(run.get("victory")) or int(run.get("floor_reached") or 0) > boss_floor
    return {"id": key, "split": H.split_of(key), "deck": rec_deck, "relics": rec_relics, "relic_values": values,
            "bottled": bottled, "max_hp": max_hp, "hp": max(1, min(int(hp[rest - 2]), max_hp)),
            "gold": max(0, int(gold[rest - 2])), "boss": boss, "floor_rest": rest, "keys_run": keys_run,
            "choice": choice, "won_boss": bool(won_boss), "reached_act4": fs is not None,
            "won_heart": bool(run.get("victory")) and fs is not None, "build_version": run.get("build_version"),
            "cat": HA.category(run, fs), "asc": asc, "floor_reached": int(run.get("floor_reached") or 0)}


def act2_boss_floor(run: dict) -> int | None:
    """The floor of act 2's boss: the first boss floor past act 1's boss chest (floor 17)."""
    for i, p in enumerate(run.get("path_per_floor") or []):
        if p == "B" and i + 1 > 17:
            return i + 1
    return None


def act1_boss_floor(run: dict) -> int | None:
    """The floor of act 1's boss: the first boss floor."""
    for i, p in enumerate(run.get("path_per_floor") or []):
        if p == "B":
            return i + 1
    return None


ACT1_BOSSES = {"Slime Boss": "SLIME_BOSS", "The Guardian": "THE_GUARDIAN", "Hexaghost": "HEXAGHOST"}
ACT2_BOSSES = {"Champ": "THE_CHAMP", "Automaton": "BRONZE_AUTOMATON", "Collector": "THE_COLLECTOR"}


def act3_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
               max_unknown_relics: int | None = 2) -> dict | None:
    """act_start for act 3."""
    return act_start(run, unknown, 3, source, bottle_any, max_unknown_relics)


def act2_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
               max_unknown_relics: int | None = 2) -> dict | None:
    """act_start for act 2 (act 2's start, the user's decision of 2026-11-21 09:15: act 2 from W_3)."""
    return act_start(run, unknown, 2, source, bottle_any, max_unknown_relics)


def rest1_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
                max_unknown_relics: int | None = 2) -> dict | None:
    """The state at act 1's last campfire (the rest site in the row before act 1's boss), before its choice, of one
    Ironclad run that fought act 1's boss after it (runs that died there too), or None: act_start from that floor on."""
    boss_floor = act1_boss_floor(run)
    if boss_floor is None or boss_floor < 2 or (run.get("path_per_floor") or [])[boss_floor - 2] != "R":
        return None
    rest = boss_floor - 1
    names = [d.get("enemies") for d in run.get("damage_taken") or []
             if isinstance(d, dict) and int(d.get("floor") or 0) == boss_floor]
    if int(run.get("floor_reached") or 0) == boss_floor:
        names.append(run.get("killed_by"))  # the fight a run died in may not be in damage_taken
    boss = next((ACT1_BOSSES[n] for n in names if n in ACT1_BOSSES), None)
    if boss is None or int(run.get("floor_reached") or 0) < boss_floor:
        return None
    rec = act_start(run, unknown, 1, source, bottle_any, max_unknown_relics)
    if rec is None:
        return None
    choice = next(([c.get("key"), c.get("data")] for c in run.get("campfire_choices") or [] if int(c.get("floor") or 0) == rest), None)
    rec.update({"boss": boss, "boss_run": boss, "reached_boss": True, "floor_rest": rest, "choice": choice,
                "won_boss": int(run.get("floor_reached") or 0) > boss_floor})
    return rec


def _mid_floor(run: dict, act: int, bounds: tuple[int, int]) -> int | None:
    from stsbot import human_decks as H
    reached = int(run.get("floor_reached") or 0)
    boss = act1_boss_floor(run) if act == 1 else (act2_boss_floor(run) if act == 2 else None)
    if act == 3:
        path = run.get("path_per_floor") or []
        boss = next((i + 1 for i, p in enumerate(path) if i >= 48 and p == "B"), None)
    hi = min(bounds[1], reached - 1, (boss - 2) if boss else bounds[1])
    lo = bounds[0]
    if hi < lo:
        return None
    h = int(hashlib.sha1(f"mid{act}:{H.run_key(SOURCE, run)}".encode()).hexdigest()[:8], 16)
    return lo + h % (hi - lo + 1)


def _mid_start(run: dict, unknown: Counter, act: int, bounds: tuple[int, int], source: str = SOURCE,
               bottle_any: bool = True, max_unknown_relics: int | None = 2) -> dict | None:
    floor = _mid_floor(run, act, bounds)
    if floor is None:
        return None
    path = run.get("path_per_floor") or []
    if len(path) <= floor or path[floor] in (None, "B"):
        return None
    rec = act_start(run, unknown, act, source, bottle_any, max_unknown_relics, first=floor + 1)
    if rec is None:
        return None
    rec.update({"floor_done": floor, "boss": rec.get("boss_run")})
    if act == 1:
        boss_floor = act1_boss_floor(run)
        rec.update({"won_boss": bool(boss_floor) and int(run.get("floor_reached") or 0) > boss_floor,
                    "died_act1": int(run.get("floor_reached") or 0) <= (boss_floor or 17) and not run.get("victory")})
    return rec


def mid1_floor(run: dict) -> int | None:
    """--point mid1: the floor F after which this run's state is taken: drawn by the run's key from MID1_FLOORS, below
    the floor the run reached (it was alive after F) and before act 1's last row; None when no such floor."""
    return _mid_floor(run, 1, MID1_FLOORS)


def mid1_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
               max_unknown_relics: int | None = 2) -> dict | None:
    """The state on act 1's map after floor F's room, before the next node is chosen (F: mid1_floor)."""
    return _mid_start(run, unknown, 1, MID1_FLOORS, source, bottle_any, max_unknown_relics)


def mid2_floor(run: dict) -> int | None:
    return _mid_floor(run, 2, MID2_FLOORS)


def mid2_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
               max_unknown_relics: int | None = 2) -> dict | None:
    """The state on act 2's map after floor F's room, before the next node is chosen (F: mid2_floor)."""
    return _mid_start(run, unknown, 2, MID2_FLOORS, source, bottle_any, max_unknown_relics)


def mid3_floor(run: dict) -> int | None:
    return _mid_floor(run, 3, MID3_FLOORS)


def mid3_start(run: dict, unknown: Counter, source: str = SOURCE, bottle_any: bool = True,
               max_unknown_relics: int | None = 2) -> dict | None:
    """The state on act 3's map after floor F's room, before the next node is chosen (F: mid3_floor)."""
    return _mid_start(run, unknown, 3, MID3_FLOORS, source, bottle_any, max_unknown_relics)


def act_start(run: dict, unknown: Counter, act: int = 3, source: str = SOURCE, bottle_any: bool = True,
              max_unknown_relics: int | None = 2, first: int | None = None) -> dict | None:
    """The state at the start of act 3 (after act 2's boss chest, before act 3's first floor) or of act 2 (after act 1's
    boss chest) of one Ironclad run file of any ascension that entered that act, or None. act 1: before its last
    campfire (rest1_start).

    Boss relics taken later are undone too since 2026-12-02 (the run file keeps them apart, boss_relics). Before, an
    act 2 start of a run that beat act 2's boss still held the relic of that boss: every starts25 sample made earlier
    (h25a-h25g, h25at, h25ev, h25ev2; docs/pitfalls.md). Act 3's starts were right (no boss relic after them).

    Everything from act 3's first floor on is undone, latest first: card rewards, relics (rewards, the shop's, events'),
    shop purchases and removals, the campfires' upgrades and Peace Pipe's removals, and every event's logged changes
    (cards obtained, removed, upgraded and transformed, relics obtained and lost). A run that took a relic in act 3
    whose card changes the file does not name (UNCLEAR_RELICS: Whetstone, War Paint, Dolly's Mirror, Orrery) is left
    out. HP, max HP and gold are the ones at the end of act 2's boss chest (already healed after act 2's boss: below A5
    every run has full HP there). The run files keep no potions (the frame's stay). Keys before act 3: the ruby key from
    a campfire's recall (exact), the sapphire key from a chest that gave no relic (inferred), the emerald key unknown:
    the frame's stays, so that its act 3 map has a burning elite exactly when the key is missing."""
    import human_act4 as HA

    from stsbot import human_decks as H
    if run.get("character_chosen") != "IRONCLAD":
        return None
    if run.get("is_daily") or run.get("is_endless") or run.get("is_trial"):
        return None
    if first is None:  # mid1_start gives its own: the first floor undone
        boss_before = act2_boss_floor(run) if act == 3 else act1_boss_floor(run)
        if boss_before is None:
            return None
        first = boss_before - 1 if act == 1 else boss_before + 2  # the act's first floor (after the boss before it and
        # its chest); act 1: its last campfire's
    if int(run.get("floor_reached") or 0) < first:
        return None
    hp, mx, gold = run.get("current_hp_per_floor") or [], run.get("max_hp_per_floor") or [], run.get("gold_per_floor") or []
    if first - 2 >= min(len(hp), len(mx), len(gold)):
        return None
    for r in run.get("relics_obtained") or []:
        if H._floor(r) >= first and H._norm(str(r.get("key"))) in UNCLEAR_RELICS:
            unknown[f"unclear relic in act {act}"] += 1
            return None
    for name, f in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if int(f) >= first and H._norm(str(name)) in UNCLEAR_RELICS:
            unknown[f"unclear relic in act {act}"] += 1
            return None
    for e in run.get("event_choices") or []:
        if isinstance(e, dict) and H._floor(e) >= first and any(H._norm(str(x)) in UNCLEAR_RELICS
                                                                 for x in e.get("relics_obtained") or []):
            unknown[f"unclear relic in act {act}"] += 1
            return None
    chests = [i + 1 for i, p in enumerate(run.get("path_per_floor") or []) if p is None]
    boss_later = [(chest, b["picked"]) for chest, b in zip(chests, run.get("boss_relics") or [])
                  if chest >= first and isinstance(b, dict) and b.get("picked") not in (None, "SKIP")]
    if any(H._norm(str(name)) in UNCLEAR_BOSS_RELICS for _, name in boss_later):
        unknown[f"unclear boss relic after the act {act} point"] += 1
        return None
    asc = int(run.get("ascension_level") or 0) if run.get("is_ascension_mode", True) else 0
    fs = next((int(d["floor"]) for d in run.get("damage_taken") or []
               if isinstance(d, dict) and d.get("enemies") == HA.SHIELD_SPEAR and "floor" in d), None)
    deck, relics = list(run.get("master_deck") or []), list(run.get("relics") or [])
    if not deck:
        return None

    def drop_card(name: str):
        same = [i for i, d in enumerate(deck) if d == name] or \
               [i for i, d in enumerate(deck) if H.split_card(d)[0] == H.split_card(name)[0]]
        if same:
            del deck[same[-1]]

    def drop_boss_relic(name: str):
        if name in relics:
            i = relics.index(name)
            relics[i:i + 1] = ["Burning Blood"] if H._norm(name) == "blackblood" else []

    def downgrade(name: str):
        base = H.split_card(name)[0]
        up = [i for i, d in enumerate(deck) if H.split_card(d)[0] == base and H.split_card(d)[1] > 0]
        if up:
            b, u = H.split_card(deck[up[-1]])
            deck[up[-1]] = f"{b}+{u - 1}" if u > 1 else b

    def drop_relic(name: str):
        if name in relics:
            relics.remove(name)

    # (floor, step, action, name): undone latest first; on one floor the rewards (step 2) before the room's own
    # changes (step 1: the shop's purchases, the campfire's choice, the event's changes)
    ops = []
    for c in run.get("card_choices") or []:
        if H._floor(c) >= first and c.get("picked") not in (None, "SKIP", "Singing Bowl"):
            ops.append((H._floor(c), 2, drop_card, c["picked"]))
    for r in run.get("relics_obtained") or []:
        if H._floor(r) >= first and r.get("key"):
            ops.append((H._floor(r), 2, drop_relic, r["key"]))
    ops += [(chest, 2, drop_boss_relic, name) for chest, name in boss_later]
    for name, f in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if int(f) >= first:  # a relic, a card, or a potion (matches neither)
            ops.append((int(f), 1, drop_relic if name in relics else drop_card, name))
    for name, f in zip(run.get("items_purged") or [], run.get("items_purged_floors") or []):
        if int(f) >= first:
            ops.append((int(f), 1, deck.append, name))
    for c in run.get("campfire_choices") or []:
        if H._floor(c) >= first and c.get("data"):
            if c.get("key") == "SMITH":
                ops.append((H._floor(c), 1, downgrade, c["data"]))
            elif c.get("key") == "PURGE":  # Peace Pipe
                ops.append((H._floor(c), 1, deck.append, c["data"]))
    for e in run.get("event_choices") or []:
        if not isinstance(e, dict) or H._floor(e) < first:
            continue
        f = H._floor(e)
        for name in e.get("cards_obtained") or []:
            ops.append((f, 1, drop_card, name))
        for name in e.get("cards_upgraded") or []:
            ops.append((f, 1, downgrade, name))
        for name in (e.get("cards_removed") or []) + (e.get("cards_transformed") or []):
            ops.append((f, 1, deck.append, name))
        for name in e.get("relics_obtained") or []:
            ops.append((f, 1, drop_relic, name))
        for name in e.get("relics_lost") or []:
            ops.append((f, 1, lambda n: relics.append(n) if n not in relics else None, name))
    for _, _, undo, name in sorted(ops, key=lambda o: (-o[0], -o[1])):
        undo(name)
    got = _deck_relics(deck, relics, run, first, asc, unknown, bottle_any, max_unknown_relics)
    if got is None:
        return None
    rec_deck, rec_relics, bottled, values = got
    path = run.get("path_per_floor") or []
    relic_floors = {H._floor(r) for r in run.get("relics_obtained") or [] if isinstance(r, dict)}
    keys_run = {"red": int(any(c.get("key") == "RECALL" and H._floor(c) < first
                               for c in run.get("campfire_choices") or [])),
                "blue": int(any(p == "T" and i + 1 < first and i + 1 not in relic_floors for i, p in enumerate(path)))}
    max_hp = int(mx[first - 2])
    if max_hp < 1:
        return None
    boss3 = {1: act1_boss_floor, 2: act2_boss_floor, 3: act3_boss_floor}[act](run)  # this act's boss
    names = {1: ACT1_BOSSES, 2: ACT2_BOSSES, 3: BOSSES}[act]
    boss = next((names.get(d.get("enemies"), d.get("enemies")) for d in run.get("damage_taken") or []
                 if boss3 and isinstance(d, dict) and int(d.get("floor") or 0) == boss3), None)
    key = H.run_key(source, run)
    return {"id": key, "split": H.split_of(key), "deck": rec_deck, "relics": rec_relics, "relic_values": values,
            "bottled": bottled, "max_hp": max_hp, "hp": max(1, min(int(hp[first - 2]), max_hp)),
            "gold": max(0, int(gold[first - 2])), "floor_start": first, "keys_run": keys_run, "boss_run": boss,
            "reached_boss": boss3 is not None and int(run.get("floor_reached") or 0) >= boss3,
            "reached_act4": fs is not None, "won_heart": bool(run.get("victory")) and fs is not None,
            "build_version": run.get("build_version"), "cat": HA.category(run, fs), "asc": asc,
            "floor_reached": int(run.get("floor_reached") or 0), "act": act}


def starts_piece(item):
    import dump77 as DM
    piece = item["key"]
    point = item.get("point", "rest")
    start_of = {"start": act3_start, "start2": act2_start, "rest1": rest1_start,
                "mid1": mid1_start, "mid2": mid2_start, "mid3": mid3_start}.get(point, rest3_start)
    unknown, cats = Counter(), Counter()
    out = DM._Lines(DM.SCAN / SCAN_DIRS[point] / f"{piece}.jsonl.gz")
    with gzip.open(DM.SCAN / "ironclad" / f"{piece}.jsonl.gz", "rt", encoding="utf-8") as f:
        for x in f:
            if not x.strip():
                continue
            try:
                rec = start_of(json.loads(x), unknown)
            except (AttributeError, TypeError, ValueError, KeyError, IndexError):  # a malformed run
                cats["malformed"] += 1
                continue
            if rec is None:
                cats["rejected"] += 1
                continue
            rec["piece"] = piece
            cats[rec["cat"]] += 1
            out.write(rec)
    out.close()
    return {"ironclad": sum(cats.values()), "cats": dict(cats), "unknown": dict(unknown.most_common(40))}


def out_of(point: str) -> Path:
    return {"start2": OUT2, "mid2": OUT2, "rest1": OUT1, "mid1": OUT1}.get(point, OUT)


def check_new_set(out: Path, force: bool = False) -> None:
    """A start set goes to a new folder of its own. data/act2|act3/<name>/ may already hold a play run of that name
    (config.json, parts/) or another set: a states.jsonl written there would share the name with the run (h25g,
    2026-11-28) or change the starts under a data round that reads them. --force writes there anyway."""
    if out.exists() and not force:
        inside = sorted(x.name for x in out.iterdir())
        if inside:
            raise SystemExit(f"{out} exists and is not empty ({', '.join(inside[:5])}): pick another --name "
                             "(--force writes there anyway)")


def cmd_starts(a):
    import dump77 as DM

    from stsbot import elastic
    items = [{"key": p.name.split(".")[0], "point": a.point}
             for p in sorted((DM.SCAN / "ironclad").glob("*.jsonl.gz"))]
    what = {"start": "act 3 starts", "start2": "act 2 starts", "rest1": "act 1 campfire starts",
            "mid1": "act 1 middle starts", "mid2": "act 2 middle starts",
            "mid3": "act 3 middle starts"}.get(a.point, "act 3 campfire starts")
    elastic.run(DM.SCAN / "jobs" / f"{SCAN_DIRS[a.point]}-{a.tag}", items, starts_piece, cores=a.cores,
                summary=DM._summary, log_every=120, name=f"dump77 {what}")


def cmd_sample(a):
    """dump77.py sample's way, on scan/starts3/ and with this file's CATEGORY_SHARES."""
    from multiprocessing import Pool

    import dump77 as DM
    for name, n in ((a.name, a.train), (a.name + "t", a.test)):
        if n > 0:
            check_new_set(out_of(a.point) / name, a.force)
    exclude = set()
    for name in [n for n in a.exclude.split(",") if n]:
        path = out_of(a.point) / name / "states.jsonl"
        if not path.exists():
            raise SystemExit(f"--exclude: no {path}")
        for x in open(path, encoding="utf-8"):
            if x.strip():
                exclude.add(json.loads(x)["id"].split(":", 1)[1])
    files = sorted((DM.SCAN / SCAN_DIRS[a.point]).glob("*.jsonl.gz"))
    sizes = {"train": a.train, "test": a.test}
    shares = {"start2": CATEGORY_SHARES_2, "mid2": CATEGORY_SHARES_2,
              "rest1": CATEGORY_SHARES_1, "mid1": CATEGORY_SHARES_1}.get(a.point, CATEGORY_SHARES)
    want = {(sp, c, g): n * cs * gs for sp, n in sizes.items() for c, cs in shares.items()
            for g, gs in DM.ASC_SHARES.items()}
    k = {key: math.ceil(w / len(files) * 4) + 20 for key, w in want.items()}
    cand, count = {}, Counter()
    with Pool(a.cores) as pool:
        for c, n in pool.imap_unordered(DM._sample_file, [(p, exclude, a.min_asc, 0, k, True) for p in files]):
            count.update(n)
            for key, v in c.items():
                cand.setdefault(key, []).extend(v)
    print(f"{len(files)} files; starts available {dict(sorted(count.items()))}", flush=True)
    seed00 = {"start": FRAME_SEED0_START, "start2": FRAME_SEED0_START2, "rest1": FRAME_SEED0_REST1,
              "mid1": FRAME_SEED0_MID1, "mid2": FRAME_SEED0_MID2, "mid3": FRAME_SEED0_MID3}.get(a.point, FRAME_SEED0)
    out_root = out_of(a.point)
    for split, n, name, seed0 in (("train", a.train, a.name, seed00 + a.seed_offset),
                                  ("test", a.test, a.name + "t", seed00 + 500_000 + a.seed_offset)):
        if n <= 0:
            continue
        seen, picked, spare = set(), [], []
        for c in shares:
            rows = {g: sorted(cand.get((split, c, g), [])) for g in DM.ASC_SHARES}
            got = []
            for g in DM.ASC_SHARES:
                got += DM._take(rows[g], int(round(want[(split, c, g)])), seen)
            need = int(round(n * shares[c])) - len(got)
            rest = sorted(r for g in DM.ASC_SHARES for r in rows[g] if r[0] not in seen)
            got += DM._take(rest, need, seen)
            picked += got
            spare += [r for r in rest if r[0] not in seen]
        picked += DM._take(sorted(spare), n - len(picked), seen)
        picked = [json.loads(x) for _, x in sorted(picked, key=lambda t: hashlib.sha1(f'place:{t[0]}'.encode()).digest())]
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "states.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(picked):
                r["frame_seed"] = seed0 + i
                f.write(json.dumps(r) + "\n")
        cats = Counter(r["cat"] for r in picked)
        asc = Counter(DM._group(r["asc"]) for r in picked)
        choice = Counter((r.get("choice") or ["-"])[0] for r in picked)
        print(f"{split}: {len(picked)} starts -> {out / 'states.jsonl'}; by category {dict(cats.most_common())}; "
              f"by ascension {dict(asc)}; the person's choice {dict(choice.most_common())}", flush=True)


def cmd_build(a):
    """Every start of --point of one source's Ironclad runs at --asc, with the person's results; see the docstring."""
    import re

    from stsbot import human_decks as H
    check_new_set(out_of(a.point) / a.name, a.force)
    start_of = {"start": act3_start, "start2": act2_start, "rest1": rest1_start, "mid1": mid1_start}.get(a.point, rest3_start)
    unknown, cats, recs, ids = Counter(), Counter(), [], set()
    for src in a.source.split(","):
        for run in H.iter_runs(Path(src)):
            if run.get("character_chosen") != "IRONCLAD":
                cats["not Ironclad"] += 1
                continue
            if a.asc >= 0 and (run.get("ascension_level") != a.asc or not run.get("is_ascension_mode", True)):
                cats["other ascension"] += 1
                continue
            try:
                rec = start_of(run, unknown, source=a.source_name)
            except (AttributeError, TypeError, ValueError, KeyError, IndexError):  # a malformed run
                cats["malformed"] += 1
                continue
            if rec is None:
                cats["no start"] += 1
                continue
            if rec["id"] in ids:
                cats["the same run again"] += 1
                continue
            ids.add(rec["id"])
            recs.append(rec)
    by_play = {r["id"].split(":", 1)[1]: r for r in recs}
    id_re = re.compile(r'"id": "[^":]*:([^"]+)"')
    for base in (OUT, OUT1, OUT2, ROOT / "data" / "act4"):
        for p in sorted(base.glob("*/states.jsonl")):
            if p.parent.name == a.name:
                continue
            with open(p, encoding="utf-8") as f:
                for x in f:
                    m = id_re.search(x[:200])
                    if m and m.group(1) in by_play:
                        by_play[m.group(1)].setdefault("seen_in", []).append(f"{base.name}/{p.parent.name}")
    seed0 = FRAME_SEED0_BUILD[a.point] + a.seed_offset
    out = out_of(a.point) / a.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "states.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            r["frame_seed"] = seed0 + i
            f.write(json.dumps(r) + "\n")
    n = max(len(recs), 1)
    seen = Counter(s for r in recs for s in r.get("seen_in", []))
    what = {"start": "act 3 starts", "start2": "act 2 starts", "rest1": "act 1 campfire starts",
            "mid1": "act 1 middle starts", "mid2": "act 2 middle starts",
            "mid3": "act 3 middle starts"}.get(a.point, "act 3 campfire starts")
    print(f"{len(recs)} {what} -> {out / 'states.jsonl'}; left out {dict(cats.most_common())}", flush=True)
    print(f"the person's results: by category {dict(Counter(r['cat'] for r in recs).most_common())}; reached act 4 "
          f"{sum(r['reached_act4'] for r in recs) / n:.3f}, beat the Heart {sum(r['won_heart'] for r in recs) / n:.3f}",
          flush=True)
    print(f"runs also in other samples: {sum(1 for r in recs if r.get('seen_in'))} ({dict(seen.most_common(12))}); "
          f"unknown names {dict(unknown.most_common(8))}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--source", required=True, help="run files: folders or zips, comma-separated")
    s.add_argument("--source-name", default="topplayer", help="the start ids' prefix (stsbot.human_decks.run_key)")
    s.add_argument("--name", required=True, help="-> data/act2/<name>/ (--point start2) or data/act3/<name>/")
    s.add_argument("--point", default="start2", choices=tuple(SCAN_DIRS),
                   help="rest: act 3's last campfire; start: act 3's start; start2: act 2's start; rest1: act 1's last campfire; mid1: act 1's middle")
    s.add_argument("--asc", type=int, default=20, help="only runs at this ascension (-1: any)")
    s.add_argument("--seed-offset", type=int, default=0)
    s.add_argument("--force", action="store_true", help="write into a folder that is not empty")
    s.set_defaults(func=cmd_build)
    s = sub.add_parser("starts")
    s.add_argument("--cores", type=int, default=4)
    s.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M"), help="the job folder's name (a new one each time)")
    s.add_argument("--point", default="rest", choices=tuple(SCAN_DIRS),
                   help="rest: act 3's last campfire (rest3_start); start: act 3's start (act3_start); start2: act 2's "
                        "start (act2_start); rest1: act 1's last campfire (rest1_start); mid1: act 1's middle (mid1_start)")
    s.set_defaults(func=cmd_starts)
    s = sub.add_parser("sample")
    s.add_argument("--name", required=True)
    s.add_argument("--train", type=int, default=8000)
    s.add_argument("--test", type=int, default=1000)
    s.add_argument("--min-asc", type=int, default=0)
    s.add_argument("--cores", type=int, default=6)
    s.add_argument("--exclude", default="", help="earlier samples (names in data/act3) whose runs to leave out")
    s.add_argument("--seed-offset", type=int, default=0)
    s.add_argument("--point", default="rest", choices=tuple(SCAN_DIRS), help="the starts scanned by starts --point")
    s.add_argument("--force", action="store_true", help="write into folders that are not empty")
    s.set_defaults(func=cmd_sample)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
