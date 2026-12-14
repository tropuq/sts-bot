"""Elite and boss fights of acts 1-3 with decks from a top player's runs, as they brought them (the user's request of
2026-11-25 17:36: tm next to the top player on every elite and boss).

    python -u scripts/human_fights.py rates data/human/top-player-runs.zip
    python -u scripts/human_fights.py build data/human/top-player-runs.zip --name tp-fights-v1 --per-encounter 60
    python -u scripts/human_fights.py heart-potions data/human/top-player-runs.zip --name act4-human-heart-pot-v1
    python -u scripts/human_fights.py used-potions data/human/top-player-runs.zip --name tp-pot
    python -u scripts/human_fights.py dump-bosses --name d77-boss --pieces p00357-p00448 --acts 1 --cores 8

rates: the top player's own win rate on each elite and boss of their Ironclad A20 runs (a fight is lost when the run's
killed_by names it on the run's last floor).
build: every elite and boss fight of acts 1-3 of those runs, with the deck, relics, HP and max HP at the start of its
floor, then --per-encounter of them drawn at random for each encounter (so their wins and losses keep their mix), one
seed each -> data/testsets/<name>.json, a fixed test set that search_bench.py and stage_bench.py play by --fights.
Act 4 (Spire Shield and Spear, the Heart) is left out: act4-human-* already plays it.
used-potions: every elite and boss fight of acts 1-4 (Shield and Spear and the Heart too) of the runs whose potions
rebuild exactly (potions_at), with the deck, relics, HP and max HP at that floor, as two test sets that pair fight by
fight (the user's request of 2026-11-27 22:21: fight as they did, but never with more potions than they drank there):
<name>-used holds only the potions they held and drank on that floor (as if the others were not there), <name>-held all
they held; the held set leaves out fights where both are the same. One seed per fight, the same in both sets, and the
relic counters drawn once. <name>-his.json: per fight their result, the HP they lost (damage_taken) and their potions. --hallways: the same for
the monster-room fights of acts 1-3 (HALLWAYS; event fights are left out).
dump-bosses: the boss fights of --acts in the Ironclad A20 runs of the 77M-run dump (data/human/dump77, scan pieces
--pieces, builds from --since on) that killed the Heart, as other people brought them (the user's request of
2026-11-28 09:39: people's act 1 decks, tm against tm with rollouts drinking potions); one elastic piece per scan
piece, results in data/human/dump77/bosses/<name>, then up to --per-encounter fights per boss drawn at random ->
data/testsets/<name>-v1.json and <name>-v1-his.json (per fight: the potions, whether they are exact, the potions drunk
at the boss, the HP lost, the build). The dump's files name no potion used, only the floors of the uses
(potions_floor_usage): the potions at the boss are the ones obtained less one drawn at random for each use on an
earlier floor (plausible_potions), exact when there was none.
heart-potions: the Heart fights of act4-human-v1, act4-human-heart-v2 and act4-human-heart-v3 (the top player's test decks,
14 seeds each) again, with the potions they held as they entered the Heart's floor instead of random ones and the relic
counters drawn from each fight's seed (Q4, user's decision 2026-11-26 08:55: is tm's gap at the Heart real?). Only
runs whose file names every potion used (potion_use_per_floor) and whose rebuild adds up are kept; ids are
<name>:<the base fight's id>, so results pair with the base sets fight by fight. <name>-his.json: their potions and
Heart result per run.

The state at a floor is the run's end state with everything from that floor on undone, latest first, as
human_act3.act3_start does for act 3's start: card rewards, relics (rewards, the shop's, events', the boss chests'),
shop purchases and removals, campfire upgrades and Peace Pipe, every event's logged changes. Approximations (the run
files do not say): Whetstone, War Paint and Tiny House taken later get back as many random upgrades of their kind of
card; Calling Bell taken later takes its curse and the three relics after it in the relic list; other changes the files
do not log stay (Astrolabe's and Pandora's Box's transforms, Empty Cage's removals, Cursed Key's curses). Potions: the
files do not say which were held, so each fight gets 1-3 random ones (as human_decks.human_scenario); the counters of
human_decks.COUNTER_RELICS are drawn from the fight's seed (human_decks.draw_counters).

The run files are other players' data: they and everything built from them stay in data/ (ignored by git).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

# run files' enemy names -> (engine encounter, act, kind); Shield and Spear and the Heart are act4-human-*'s
FIGHTS = {"Gremlin Nob": ("GREMLIN_NOB", 1, "elite"), "Lagavulin": ("LAGAVULIN", 1, "elite"),
          "3 Sentries": ("THREE_SENTRIES", 1, "elite"), "Gremlin Leader": ("GREMLIN_LEADER", 2, "elite"),
          "Slavers": ("SLAVERS", 2, "elite"), "Book of Stabbing": ("BOOK_OF_STABBING", 2, "elite"),
          "Giant Head": ("GIANT_HEAD", 3, "elite"), "Nemesis": ("NEMESIS", 3, "elite"),
          "Reptomancer": ("REPTOMANCER", 3, "elite"),
          "Hexaghost": ("HEXAGHOST", 1, "boss"), "Slime Boss": ("SLIME_BOSS", 1, "boss"),
          "The Guardian": ("THE_GUARDIAN", 1, "boss"), "Automaton": ("AUTOMATON", 2, "boss"),
          "Collector": ("COLLECTOR", 2, "boss"), "Champ": ("CHAMP", 2, "boss"),
          "Awakened One": ("AWAKENED_ONE", 3, "boss"), "Time Eater": ("TIME_EATER", 3, "boss"),
          "Donu and Deca": ("DONU_AND_DECA", 3, "boss")}
ACT4 = {"Shield and Spear": ("SHIELD_AND_SPEAR", 4, "elite"), "The Heart": ("THE_HEART", 4, "boss")}
# run files' hallway enemy names (monster rooms) -> engine encounter; the kind (weak: an act's first hallways' pool,
# else strong) and the act come from the encounter
_WEAK = {1: "CULTIST JAW_WORM TWO_LOUSE SMALL_SLIMES", 2: "SPHERIC_GUARDIAN CHOSEN SHELL_PARASITE THREE_BYRDS TWO_THIEVES",
         3: "THREE_DARKLINGS ORB_WALKER THREE_SHAPES"}
_STRONG = {1: "GREMLIN_GANG LOTS_OF_SLIMES RED_SLAVER EXORDIUM_THUGS EXORDIUM_WILDLIFE BLUE_SLAVER LOOTER LARGE_SLIME "
              "THREE_LOUSE TWO_FUNGI_BEASTS",
           2: "CHOSEN_AND_BYRDS SENTRY_AND_SPHERE SNAKE_PLANT SNECKO CENTURION_AND_HEALER CULTIST_AND_CHOSEN THREE_CULTIST "
              "SHELLED_PARASITE_AND_FUNGI",
           3: "SPIRE_GROWTH TRANSIENT FOUR_SHAPES MAW SPHERE_AND_TWO_SHAPES JAW_WORM_HORDE WRITHING_MASS"}
_NAMES = {"2 Louse": "TWO_LOUSE", "3 Louse": "THREE_LOUSE", "2 Fungi Beasts": "TWO_FUNGI_BEASTS", "2 Thieves": "TWO_THIEVES",
          "3 Byrds": "THREE_BYRDS", "3 Cultists": "THREE_CULTIST", "3 Darklings": "THREE_DARKLINGS", "3 Shapes": "THREE_SHAPES",
          "4 Shapes": "FOUR_SHAPES", "Sphere and 2 Shapes": "SPHERE_AND_TWO_SHAPES"}
HALLWAYS = {}
for _kind, _pools in (("weak", _WEAK), ("strong", _STRONG)):
    for _act, _encs in _pools.items():
        for _enc in _encs.split():
            _name = next((n for n, e in _NAMES.items() if e == _enc), _enc.replace("_", " ").title())
            HALLWAYS[_name] = (_enc, _act, _kind)
HALLWAYS["Shelled Parasite and Fungi"] = ("SHELLED_PARASITE_AND_FUNGI", 2, "strong")
HALLWAYS["Centurion and Healer"] = ("CENTURION_AND_HEALER", 2, "strong")
HALLWAYS["Cultist and Chosen"] = ("CULTIST_AND_CHOSEN", 2, "strong")
HALLWAYS["Chosen and Byrds"] = ("CHOSEN_AND_BYRDS", 2, "strong")
HALLWAYS["Sentry and Sphere"] = ("SENTRY_AND_SPHERE", 2, "strong")
HALLWAYS["Lots of Slimes"] = ("LOTS_OF_SLIMES", 1, "strong")
# relics that upgrade random cards when taken: (card type or None for any, upgrades)
UPGRADERS = {"whetstone": ("ATTACK", 2), "warpaint": ("SKILL", 2), "tinyhouse": (None, 1)}


def iter_runs(path: Path):
    with zipfile.ZipFile(path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.filename.endswith(".run"):
                try:
                    yield json.load(io.TextIOWrapper(z.open(info), encoding="utf-8"))
                except ValueError:
                    pass


def a20_ironclad(run: dict) -> bool:
    return (run.get("character_chosen") == "IRONCLAD" and run.get("ascension_level") == 20
            and not (run.get("is_daily") or run.get("is_endless") or run.get("is_trial")))


def fights_of(run: dict, table: dict) -> list[tuple[int, str, bool]]:
    """(floor, run-file enemy name, won) of every fight of the run against an enemy of table in an elite or boss room
    (the Heart's room counts too)."""
    path = run.get("path_per_floor") or []
    last = int(run.get("floor_reached") or 0)
    out = []
    for d in run.get("damage_taken") or []:
        if not isinstance(d, dict) or d.get("enemies") not in table or "floor" not in d:
            continue
        f = int(d["floor"])
        room = path[f - 1] if 0 < f <= len(path) else None
        if room in ("E", "B") or d["enemies"] == "The Heart":
            out.append((f, d["enemies"], not (run.get("killed_by") == d["enemies"] and f == last)))
    return out


def hallways_of(run: dict) -> list[tuple[int, str, bool]]:
    """(floor, run-file enemy name, won) of every fight of the run in a monster room against an enemy of HALLWAYS."""
    path = run.get("path_per_floor") or []
    last = int(run.get("floor_reached") or 0)
    out = []
    for d in run.get("damage_taken") or []:
        if not isinstance(d, dict) or d.get("enemies") not in HALLWAYS or "floor" not in d:
            continue
        f = int(d["floor"])
        if 0 < f <= len(path) and path[f - 1] == "M":
            out.append((f, d["enemies"], not (run.get("killed_by") == d["enemies"] and f == last)))
    return out


def state_at(run: dict, first: int, unknown: Counter, rng: random.Random) -> dict | None:
    """The deck, relics, HP and max HP at the start of floor `first` (see the module's doc), or None."""
    import human_act3 as A3

    from stsbot import human_decks as H
    hp, mx = run.get("current_hp_per_floor") or [], run.get("max_hp_per_floor") or []
    if first - 2 < 0 or first - 2 >= min(len(hp), len(mx)):
        return None
    deck, relics = list(run.get("master_deck") or []), list(run.get("relics") or [])
    if not deck:
        return None
    upgrades_back = []  # (card type or None, n) of upgrader relics taken from `first` on

    def drop_card(name: str):
        same = [i for i, d in enumerate(deck) if d == name] or \
               [i for i, d in enumerate(deck) if H.split_card(d)[0] == H.split_card(name)[0]]
        if same:
            del deck[same[-1]]

    def downgrade(name: str):
        base = H.split_card(name)[0]
        up = [i for i, d in enumerate(deck) if H.split_card(d)[0] == base and H.split_card(d)[1] > 0]
        if up:
            b, u = H.split_card(deck[up[-1]])
            deck[up[-1]] = f"{b}+{u - 1}" if u > 1 else b

    def drop_relic(name: str):
        if name in relics:
            relics.remove(name)
            if H._norm(name) in UPGRADERS:
                upgrades_back.append(UPGRADERS[H._norm(name)])

    def drop_boss_relic(name: str):
        if H._norm(name) == "callingbell" and name in relics:
            i = relics.index(name)
            for extra in relics[i + 1:i + 4]:
                relics.remove(extra)
            drop_card("CurseOfTheBell")
        drop_relic(name)

    ops = []
    for c in run.get("card_choices") or []:
        if H._floor(c) >= first and c.get("picked") not in (None, "SKIP", "Singing Bowl"):
            ops.append((H._floor(c), 2, drop_card, c["picked"]))
    for r in run.get("relics_obtained") or []:
        if H._floor(r) >= first and r.get("key"):
            ops.append((H._floor(r), 2, drop_relic, r["key"]))
    chests = [i + 1 for i, p in enumerate(run.get("path_per_floor") or []) if p is None]
    for chest, b in zip(chests, run.get("boss_relics") or []):
        if chest >= first and isinstance(b, dict) and b.get("picked"):
            ops.append((chest, 2, drop_boss_relic, b["picked"]))
    for name, f in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if int(f) >= first:
            ops.append((int(f), 1, drop_relic if name in relics else drop_card, name))
    for name, f in zip(run.get("items_purged") or [], run.get("items_purged_floors") or []):
        if int(f) >= first:
            ops.append((int(f), 1, deck.append, name))
    for c in run.get("campfire_choices") or []:
        if H._floor(c) >= first and c.get("data"):
            if c.get("key") == "SMITH":
                ops.append((H._floor(c), 1, downgrade, c["data"]))
            elif c.get("key") == "PURGE":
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
    for _, _, act, name in sorted(ops, key=lambda o: (-o[0], -o[1])):
        act(name)
    got = A3._deck_relics(deck, relics, run, first, 20, unknown, False, 2)
    if got is None:
        return None
    rec_deck, rec_relics, bottled, values = got
    if upgrades_back:
        import slaythespire as sts
        for kind, n in upgrades_back:
            idx = [i for i, (name, ups) in enumerate(rec_deck) if ups > 0 and
                   (kind is None or sts.Card(getattr(sts.CardId, name), 0).type.name == kind)]
            for i in rng.sample(idx, min(n, len(idx))):
                rec_deck[i][1] -= 1
    max_hp = int(mx[first - 2])
    if max_hp < 1:
        return None
    return {"deck": rec_deck, "relics": rec_relics, "relic_values": values, "bottled": bottled, "max_hp": max_hp,
            "hp": max(1, min(int(hp[first - 2]), max_hp))}


def cmd_rates(a):
    seen, lost, kinds = Counter(), Counter(), {}
    for run in iter_runs(a.runs):
        if not a20_ironclad(run):
            continue
        for _, enemies, won in fights_of(run, {**FIGHTS, **ACT4}):
            seen[enemies] += 1
            lost[enemies] += not won
    table = {**FIGHTS, **ACT4}
    for e in sorted(seen, key=lambda e: (table[e][2], table[e][1], e)):
        enc, act, kind = table[e]
        print(f"{kind:5} act {act} {enc:18} {seen[e]:4d} fights, won {100 * (1 - lost[e] / seen[e]):5.1f}%")


def cmd_build(a):
    from stsbot import human_decks as H
    from stsbot.scenarios import POTIONS, TESTSETS, Scenario
    out = TESTSETS / f"{a.name}.json"
    if out.exists():
        sys.exit(f"{out} exists: a test set never changes, pick another name")
    rng = random.Random(a.seed)
    unknown, problems = Counter(), Counter()
    by = {}
    for run in iter_runs(a.runs):
        if not a20_ironclad(run):
            continue
        key = H.run_key("topplayer", run)
        for floor, enemies, won in fights_of(run, FIGHTS):
            by.setdefault(enemies, []).append((key, run, floor, won))
    scen, stats = [], {}
    for enemies in sorted(by, key=lambda e: (FIGHTS[e][1], FIGHTS[e][2], e)):
        enc, act, kind = FIGHTS[enemies]
        pool = by[enemies][:]
        rng.shuffle(pool)
        took = won_n = 0
        for key, run, floor, won in pool:
            if took >= a.per_encounter:
                break
            st = state_at(run, floor, unknown, random.Random(f"{key}:{floor}"))
            if st is None:
                problems["no state"] += 1
                continue
            potions = [rng.choice(POTIONS) for _ in range(rng.choice((1, 2, 2, 3, 3)))]
            sc = Scenario(id=f"{a.name}:{key}:{floor}", seed=rng.randrange(1, 2**62), act=act, kind=kind, floor=floor,
                          encounter=enc, deck=st["deck"], relics=st["relics"], potions=potions,
                          gold=rng.randint(0, 300), max_hp=st["max_hp"], hp=st["hp"],
                          relic_values=st["relic_values"], bottled=st["bottled"])
            sc = replace(sc, relic_values={**sc.relic_values, **H.draw_counters(sc)})
            try:
                gc, bc = sc.build()
                if len(gc.deck) != len(sc.deck):
                    raise ValueError(f"deck {len(gc.deck)} cards, expected {len(sc.deck)}")
            except Exception as e:  # noqa: BLE001 - an engine gap: the fight is left out
                problems[f"{type(e).__name__}: {str(e)[:60]}"] += 1
                continue
            scen.append(sc)
            took += 1
            won_n += won
        stats[enc] = {"fights": took, "his_wins": won_n, "pool": len(pool)}
        print(f"{enc:18} {took:3d} fights of {len(pool):4d}, the top player won {won_n}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": a.name, "generator_version": "human_fights-1",
                               "scenarios": [s.to_json() for s in scen]}), encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({"fights": len(scen), "problems": problems.most_common(10),
                      "unknown": unknown.most_common(10)}, indent=1))
    (out.parent / f"{a.name}-his.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")


POTION_ALIASES = {"STEROIDPOTION": "FLEX_POTION"}  # run-file potion ids whose name is not the engine's


def potion_name(key: str) -> str | None:
    """The engine's Potion name of a run file's potion id ("Swift Potion", "FearPotion", "SteroidPotion"), or None."""
    import slaythespire as sts
    names = {n.replace("_", ""): n for n in dir(sts.Potion) if n.isupper()}
    k = "".join(ch for ch in str(key).upper() if ch.isalnum())
    return POTION_ALIASES.get(k) or names.get(k)


def potions_at(run: dict, floor: int) -> tuple[list | None, str]:
    """The potions held as the run entered `floor`, as engine names, rebuilt from the run file: obtained
    (potions_obtained, potions bought in shops) less used (potion_use_per_floor) and discarded
    (potion_discard_per_floor) on earlier floors; on a floor, uses and discards of potions not held yet wait for
    that floor's new potions. (None, why) when the file does not name the potions used (older runs), when a potion
    goes that never came (an event's or Alchemize's), when Entropic Brew fills slots with unknown potions, or when
    more are held than the slots allow (2, 4 with Potion Belt)."""
    use, disc = run.get("potion_use_per_floor"), run.get("potion_discard_per_floor")
    if not isinstance(use, list) or not use and (run.get("potions_floor_usage") or []):
        return None, "uses not named"
    got = {}
    for p in run.get("potions_obtained") or []:
        if isinstance(p, dict) and "floor" in p:
            got.setdefault(int(p["floor"]), []).append(p.get("key"))
    for name, fl in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if potion_name(name):
            got.setdefault(int(fl), []).append(name)
    belt = [int(r["floor"]) for r in run.get("relics_obtained") or [] if isinstance(r, dict) and r.get("key") == "Potion Belt"]
    belt += [int(fl) for name, fl in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or [])
             if name == "Potion Belt"]  # a shop's relic is a purchase, not in relics_obtained
    held: list = []
    for f in range(1, floor):
        slots = 2 + 2 * any(b <= f for b in belt)
        gone = [x for x in ((use[f - 1] if f - 1 < len(use) and isinstance(use[f - 1], list) else [])
                            + (disc[f - 1] if isinstance(disc, list) and f - 1 < len(disc) and isinstance(disc[f - 1], list) else []))]
        late = []
        for key in gone:
            n = potion_name(key)
            if n in held:
                held.remove(n)
            else:
                late.append(n)
        for key in got.get(f, []):
            n = potion_name(key)
            if n is None:
                return None, f"unknown potion {key}"
            held.append(n)
        for n in late:
            if n not in held:
                return None, f"floor {f}: {n} used, never obtained"
            held.remove(n)
        if any(potion_name(k) == "ENTROPIC_BREW" for k in gone) and len(held) < slots:
            return None, f"floor {f}: Entropic Brew"
        if len(held) > slots:
            return None, f"floor {f}: {len(held)} potions in {slots} slots"
    return held, ""


def plausible_potions(run: dict, floor: int, rng: random.Random) -> tuple[list | None, bool, str]:
    """The potions held as the run entered `floor`, from a file that names no potion used (the dump, 2018-2020):
    potions_obtained and shop purchases, less one held potion drawn at random for each use of an earlier floor
    (potions_floor_usage gives the floors only; a floor's uses before its new potions), and above the slots (2, 4 with
    Potion Belt) one drawn at random (a discard the file does not log). -> (potions, exact, why): exact when no potion
    was used before `floor` and the slots never overflowed, so these are the run's real potions; None on an unknown
    potion."""
    got = {}
    for p in run.get("potions_obtained") or []:
        if isinstance(p, dict) and "floor" in p:
            got.setdefault(int(p["floor"]), []).append(p.get("key"))
    for name, fl in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if potion_name(name):
            got.setdefault(int(fl), []).append(name)
    uses = Counter(int(f) for f in run.get("potions_floor_usage") or [] if isinstance(f, int))
    belt = [int(r["floor"]) for r in run.get("relics_obtained") or [] if isinstance(r, dict) and r.get("key") == "Potion Belt"]
    belt += [int(fl) for name, fl in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or [])
             if name == "Potion Belt"]
    held, exact = [], True
    for f in range(1, floor):
        for _ in range(uses.get(f, 0)):
            exact = False
            if held:
                held.pop(rng.randrange(len(held)))
        for key in got.get(f, []):
            n = potion_name(key)
            if n is None:
                return None, False, f"unknown potion {key}"
            held.append(n)
        slots = 2 + 2 * any(b <= f for b in belt)
        while len(held) > slots:
            exact = False
            held.pop(rng.randrange(len(held)))
    return held, exact, ""


def heart_won(run: dict) -> bool:
    return bool(run.get("victory")) and int(run.get("floor_reached") or 0) >= 55 and any(
        isinstance(d, dict) and d.get("enemies") == "The Heart" for d in run.get("damage_taken") or [])


def dump_setup(name: str, acts: list, since: str) -> dict:
    return {"name": name, "acts": set(acts), "since": since}


def dump_piece(ctx, item):
    """The boss fights of ctx's acts in one dump scan piece's Ironclad A20 runs that killed the Heart (dump-bosses)."""
    import gzip
    from stsbot import human_decks as H
    from stsbot.scenarios import Scenario
    fights, unknown, problems, runs = [], Counter(), Counter(), 0
    with gzip.open(item["path"], "rt", encoding="utf-8") as f:
        for line in f:
            if '"ascension_level": 20' not in line or '"victory": true' not in line:
                continue
            run = json.loads(line)
            if not a20_ironclad(run) or not heart_won(run) or str(run.get("build_version")) < ctx["since"]:
                continue
            runs += 1
            key = H.run_key("dump77", run)
            usage = [int(x) for x in run.get("potions_floor_usage") or [] if isinstance(x, int)]
            damage = {(int(d["floor"]), d.get("enemies")): d.get("damage") for d in run.get("damage_taken") or []
                      if isinstance(d, dict) and "floor" in d}
            for floor, enemies, won in fights_of(run, FIGHTS):
                enc, act, kind = FIGHTS[enemies]
                if kind != "boss" or act not in ctx["acts"]:
                    continue
                rng = random.Random(f"{key}:{floor}")
                held, exact, why = plausible_potions(run, floor, rng)
                if held is None:
                    problems[f"potions: {why.split(':')[0]}"] += 1
                    continue
                st = state_at(run, floor, unknown, rng)
                if st is None:
                    problems["no state"] += 1
                    continue
                sc = Scenario(id=f"{ctx['name']}-v1:{key}:{floor}", seed=random.Random(f"{key}:{floor}:seed").randrange(1, 2**62),
                              act=act, kind=kind, floor=floor, encounter=enc, deck=st["deck"], relics=st["relics"],
                              potions=list(held), gold=100, max_hp=st["max_hp"], hp=st["hp"],
                              relic_values=st["relic_values"], bottled=st["bottled"])
                sc = replace(sc, relic_values={**sc.relic_values, **H.draw_counters(sc)})
                try:
                    gc, bc = sc.build()
                    if len(gc.deck) != len(sc.deck):
                        raise ValueError(f"deck {len(gc.deck)} cards, expected {len(sc.deck)}")
                except Exception as e:  # noqa: BLE001 - an engine gap: the fight is left out
                    problems[f"{type(e).__name__}: {str(e)[:60]}"] += 1
                    continue
                fights.append({"scenario": sc.to_json(), "their": {
                    "enemies": enemies, "encounter": enc, "act": act, "kind": kind, "floor": floor, "won": won,
                    "hp": st["hp"], "max_hp": st["max_hp"], "damage": damage.get((floor, enemies)), "held": held,
                    "exact": exact, "drank": usage.count(floor), "build": str(run.get("build_version"))}})
    return {"runs": runs, "fights": fights, "problems": dict(problems), "unknown": dict(unknown.most_common(20))}


def cmd_dump_bosses(a):
    from stsbot import elastic
    from stsbot.scenarios import TESTSETS
    out = TESTSETS / f"{a.name}-v1.json"
    if out.exists():
        sys.exit(f"{out} exists: a test set never changes, pick another name")
    lo, hi = (int(x.lstrip("p")) for x in a.pieces.split("-"))
    scan = ROOT / "data" / "human" / "dump77" / "scan" / "ironclad"
    items = [{"key": f"p{i:05d}", "path": str(scan / f"p{i:05d}.jsonl.gz")} for i in range(lo, hi + 1)
             if (scan / f"p{i:05d}.jsonl.gz").exists()]
    acts = {int(x) for x in a.acts.split(",")}
    work_dir = ROOT / "data" / "human" / "dump77" / "bosses" / a.name
    elastic.run(work_dir, items, dump_piece, setup=dump_setup, setup_args=(a.name, sorted(acts), a.since),
                cores=a.cores, log_every=60, name=f"dump-bosses {a.name}",
                summary=lambda rs: f"{sum(r['runs'] for r in rs)} runs, {sum(len(r['fights']) for r in rs)} fights")
    by, problems, runs = {}, Counter(), 0
    for line in open(work_dir / "results.jsonl", encoding="utf-8"):
        r = json.loads(line)["result"]
        runs += r["runs"]
        problems.update(r["problems"])
        for x in r["fights"]:
            by.setdefault(x["their"]["encounter"], []).append(x)
    rng = random.Random(a.seed)
    scen, their = [], {}
    for enc in sorted(by):
        pool = sorted(by[enc], key=lambda x: x["scenario"]["id"])
        rng.shuffle(pool)
        for x in pool[:a.per_encounter]:
            scen.append(x["scenario"])
            their[x["scenario"]["id"].split(":", 1)[1]] = x["their"]
        took = pool[:a.per_encounter]
        print(f"{enc:14} {len(took):4d} of {len(pool):5d} fights, exact potions {sum(x['their']['exact'] for x in took)}, "
              f"potions {sum(len(x['their']['held']) for x in took) / max(1, len(took)):.2f}, drank at the boss "
              f"{sum(x['their']['drank'] for x in took) / max(1, len(took)):.2f}", flush=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": out.stem, "generator_version": "human_fights-dump-bosses-1", "scenarios": scen}),
                   encoding="utf-8")
    tmp.replace(out)
    (TESTSETS / f"{a.name}-v1-his.json").write_text(json.dumps(their, indent=1), encoding="utf-8")
    print(json.dumps({"runs": runs, "fights": len(scen), "problems": problems.most_common(10)}, indent=1), flush=True)


def cmd_heart_potions(a):
    from stsbot import human_decks as H
    from stsbot.scenarios import TESTSETS, load_test_set
    out = TESTSETS / f"{a.name}.json"
    if out.exists():
        sys.exit(f"{out} exists: a test set never changes, pick another name")
    bases = a.bases.split(",")
    base = [(b, s) for b in bases for s in load_test_set(b) if s.encounter == "THE_HEART"]
    keys = {":".join(s.id[len(b) + 1:].split(":")[:2]) for b, s in base}
    runs, why = {}, Counter()
    for run in iter_runs(a.runs):
        if not a20_ironclad(run):
            continue
        key = H.run_key("topplayer", run)
        if key not in keys:
            continue
        heart = [(f, won) for f, e, won in fights_of(run, ACT4) if e == "The Heart"]
        if not heart:
            why["no Heart fight"] += 1
            continue
        floor, won = heart[0]
        held, reason = potions_at(run, floor)
        runs[key] = {"won": won, "floor": floor, "potions": held, "why": reason}
        why[reason.split(":")[0] if reason else "exact"] += 1
    scen = []
    for b, s in base:
        r = runs.get(":".join(s.id[len(b) + 1:].split(":")[:2]))
        if not r or r["potions"] is None:
            continue
        sc = replace(s, id=f"{a.name}:{s.id}", potions=list(r["potions"]))
        scen.append(replace(sc, relic_values={**sc.relic_values, **H.draw_counters(sc)}))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": a.name, "generator_version": "human_fights-heart-potions-1",
                               "scenarios": [s.to_json() for s in scen]}), encoding="utf-8")
    tmp.replace(out)
    kept = [r for r in runs.values() if r["potions"] is not None]
    (out.parent / f"{a.name}-his.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(json.dumps({"fights": len(scen), "runs": len(runs), "kept": len(kept),
                      "his_wins_kept": sum(r["won"] for r in kept), "his_wins_all": sum(r["won"] for r in runs.values()),
                      "potions_per_run_kept": round(sum(len(r["potions"]) for r in kept) / max(1, len(kept)), 2),
                      "why": why.most_common()}, indent=1))



def cmd_used_potions(a):
    from stsbot import human_decks as H
    from stsbot.scenarios import TESTSETS, Scenario
    outs = {k: TESTSETS / f"{a.name}-{k}-v{a.version}.json" for k in ("used", "held")}
    if any(o.exists() for o in outs.values()):
        sys.exit(f"{outs['used']} exists: a test set never changes, pick another name or --version")
    table = HALLWAYS if a.hallways else {**FIGHTS, **ACT4}
    unknown, problems = Counter(), Counter()
    sets, their = {"used": [], "held": []}, {}
    for run in iter_runs(a.runs):
        if not a20_ironclad(run):
            continue
        key = H.run_key("topplayer", run)
        use = run.get("potion_use_per_floor") or []
        damage = {(int(d["floor"]), d.get("enemies")): d.get("damage") for d in run.get("damage_taken") or []
                  if isinstance(d, dict) and "floor" in d}
        for floor, enemies, won in (hallways_of(run) if a.hallways else fights_of(run, table)):
            held, why = potions_at(run, floor)
            if held is None:
                problems[f"potions: {why.split(':')[0]}"] += 1
                continue
            drank = [potion_name(k) for k in (use[floor - 1] if floor - 1 < len(use) and isinstance(use[floor - 1], list)
                                              else [])]
            used, left = [], list(held)
            for n in drank:
                if n in left:
                    left.remove(n)
                    used.append(n)
            st = state_at(run, floor, unknown, random.Random(f"{key}:{floor}"))
            if st is None:
                problems["no state"] += 1
                continue
            enc, act, kind = table[enemies]
            seed = random.Random(f"{key}:{floor}:seed").randrange(1, 2**62)
            sc = Scenario(id=f"{key}:{floor}", seed=seed, act=act, kind=kind, floor=floor, encounter=enc,
                          deck=st["deck"], relics=st["relics"], potions=list(held), gold=100, max_hp=st["max_hp"],
                          hp=st["hp"], relic_values=st["relic_values"], bottled=st["bottled"])
            sc = replace(sc, relic_values={**sc.relic_values, **H.draw_counters(sc)})
            try:
                gc, bc = sc.build()
                if len(gc.deck) != len(sc.deck):
                    raise ValueError(f"deck {len(gc.deck)} cards, expected {len(sc.deck)}")
            except Exception as e:  # noqa: BLE001 - an engine gap: the fight is left out
                problems[f"{type(e).__name__}: {str(e)[:60]}"] += 1
                continue
            sets["used"].append(replace(sc, id=f"{a.name}-used-v{a.version}:{sc.id}", potions=used))
            if sorted(used) != sorted(held):
                sets["held"].append(replace(sc, id=f"{a.name}-held-v{a.version}:{sc.id}"))
            their[sc.id] = {"enemies": enemies, "encounter": enc, "act": act, "kind": kind, "floor": floor, "won": won,
                          "hp": st["hp"], "max_hp": st["max_hp"], "damage": damage.get((floor, enemies)),
                          "held": held, "used": used, "drank": len(drank)}
    for k, out in outs.items():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": out.stem, "generator_version": "human_fights-used-potions-1",
                                   "scenarios": [s.to_json() for s in sets[k]]}), encoding="utf-8")
        tmp.replace(out)
    (outs["used"].parent / f"{a.name}-v{a.version}-his.json").write_text(json.dumps(their, indent=1), encoding="utf-8")
    by = Counter(h["encounter"] for h in his.values())
    print(json.dumps({"fights": len(sets["used"]), "held_differs": len(sets["held"]),
                      "his_wins": sum(h["won"] for h in his.values()),
                      "held_per_fight": round(sum(len(h["held"]) for h in his.values()) / max(1, len(their)), 2),
                      "used_per_fight": round(sum(len(h["used"]) for h in his.values()) / max(1, len(their)), 2),
                      "by_encounter": dict(by.most_common()), "problems": problems.most_common(10),
                      "unknown": unknown.most_common(10)}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rates")
    r.add_argument("runs", type=Path)
    b = sub.add_parser("build")
    b.add_argument("runs", type=Path)
    b.add_argument("--name", required=True)
    b.add_argument("--per-encounter", type=int, default=60)
    b.add_argument("--seed", type=int, default=20261125)
    h = sub.add_parser("heart-potions")
    h.add_argument("runs", type=Path)
    h.add_argument("--name", required=True)
    h.add_argument("--bases", default="act4-human-v1,act4-human-heart-v2,act4-human-heart-v3")
    u = sub.add_parser("used-potions")
    u.add_argument("runs", type=Path)
    u.add_argument("--name", required=True)
    u.add_argument("--version", type=int, default=1)
    u.add_argument("--hallways", action="store_true", help="the monster-room fights of acts 1-3 instead of elites and bosses")
    d = sub.add_parser("dump-bosses")
    d.add_argument("--name", required=True)
    d.add_argument("--pieces", default="p00357-p00448", help="scan pieces, a range (the 2020 runs are p00357 on)")
    d.add_argument("--since", default="2020", help="builds from this one on (build_version compared as text)")
    d.add_argument("--acts", default="1")
    d.add_argument("--per-encounter", type=int, default=600)
    d.add_argument("--seed", type=int, default=20261128)
    d.add_argument("--cores", type=int, default=4)
    a = ap.parse_args(argv)
    {"rates": cmd_rates, "build": cmd_build, "heart-potions": cmd_heart_potions, "used-potions": cmd_used_potions,
     "dump-bosses": cmd_dump_bosses}[a.cmd](a)


if __name__ == "__main__":
    main()
