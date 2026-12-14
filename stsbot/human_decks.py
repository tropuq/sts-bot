"""Act-4 fights with decks from human runs (PLAN.md 14.2).

Random decks almost never beat the Heart, so the battle camp's Heart fights teach the network
little: every line of play loses. Run files of human runs that reached act 4 give real decks for
those fights: the deck, relics and HP a player brought to Spire Shield and Spear and to the Heart.

    .venv\\Scripts\\python.exe -m stsbot.human_decks build data\\human\\top-player-runs.zip --source topplayer

reads every .run file (in a folder or a zip, as the game writes them), keeps the Ironclad A20 runs
that reached act 4 and writes data/human/act4-decks.json: one record per run and fight. Each run is
in the train part or in the test part (about 15% of the runs, chosen by a hash of the run, so the
parts never change when sources are added). The camp mixes the train part into its act-4 fights
(setting human_decks); the test set act4-human-v1 plays the test part, and act4-human-train-v1
plays Heart decks of the train part (does the network learn the decks it trains on by heart?).

Run files are the players' data. They stay in data/ (ignored by git), as does everything built
from them.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import slaythespire as sts

from stsbot.fileio import replace_file

DECKS = Path(__file__).resolve().parent.parent / "data" / "human" / "act4-decks.json"
VERSION = 1
TEST_PERCENT = 15
# The fights, as run files name the enemies, and how the camp files them (scenarios.ENCOUNTERS).
FIGHTS = {"Shield and Spear": ("SHIELD_AND_SPEAR", "elite", 53), "The Heart": ("THE_HEART", "boss", 55)}
# Relics left out of the fights:
#  - Neow's Lament: used up long before act 4, but one obtained afresh gives the enemies 1 HP;
#  - relics that open a screen when obtained and do nothing in a fight.
DROP_RELICS = {"NEOWS_LAMENT", "ASTROLABE", "CAULDRON", "CALLING_BELL", "EMPTY_CAGE", "ORRERY", "TINY_HOUSE"}
# A bottle stays only when the run file says which card is in it (relic_stats, written by the
# Run History Plus mod).
BOTTLES = ("BOTTLED_FLAME", "BOTTLED_LIGHTNING", "BOTTLED_TORNADO")
# Relics whose counter goes on from fight to fight, with its period. The run files do not keep the counters,
# so a human deck's fight starts them at 0, as a relic just picked up; draw_counters gives each one a counter
# drawn from the fight's seed instead (PLAN.md 14.2, "Liczniki reliktów w taliach ludzi": Incense Burner's
# counter alone moves tm's Heart wins between 78.5% and 93.6% on its decks).
COUNTER_RELICS = {"INCENSE_BURNER": 6, "HAPPY_FLOWER": 3, "PEN_NIB": 10, "NUNCHAKU": 10, "INK_BOTTLE": 10,
                  "SUNDIAL": 3}
MAX_UNKNOWN = 2     # a deck with more cards the engine cannot play is left out
# Every card an Ironclad game can hold, by the game's card id (the table of
# engine/silverbot/bridge/mappings.py). Other characters' cards (through Prismatic Shard) have ids
# in the engine but no effects, so they count as unknown.
IRONCLAD_CARDS = frozenset({
    'Anger', 'Apotheosis', 'Armaments', 'AscendersBane', 'Bandage Up', 'Barricade',
    'Bash', 'Battle Trance', 'Berserk', 'Bite', 'Blind', 'Blood for Blood',
    'Bloodletting', 'Bludgeon', 'Body Slam', 'Brutality', 'Burn', 'Burning Pact',
    'Carnage', 'Chrysalis', 'Clash', 'Cleave', 'Clothesline', 'Clumsy',
    'Combust', 'Corruption', 'CurseOfTheBell', 'Dark Embrace', 'Dark Shackles', 'Dazed',
    'Decay', 'Deep Breath', 'Defend_R', 'Demon Form', 'Disarm', 'Discovery',
    'Double Tap', 'Doubt', 'Dramatic Entrance', 'Dropkick', 'Dual Wield', 'Enlightenment',
    'Entrench', 'Evolve', 'Exhume', 'Feed', 'Feel No Pain', 'Fiend Fire',
    'Finesse', 'Fire Breathing', 'Flame Barrier', 'Flash of Steel', 'Flex', 'Forethought',
    'Ghostly', 'Ghostly Armor', 'Good Instincts', 'HandOfGreed', 'Havoc', 'Headbutt',
    'Heavy Blade', 'Hemokinesis', 'Immolate', 'Impatience', 'Impervious', 'Infernal Blade',
    'Inflame', 'Injury', 'Intimidate', 'Iron Wave', 'J.A.X.', 'Jack Of All Trades',
    'Juggernaut', 'Limit Break', 'Madness', 'Magnetism', 'Master of Strategy', 'Mayhem',
    'Metallicize', 'Metamorphosis', 'Mind Blast', 'Necronomicurse', 'Normality', 'Offering',
    'Pain', 'Panacea', 'Panache', 'PanicButton', 'Parasite', 'Perfected Strike',
    'Pommel Strike', 'Power Through', 'Pride', 'Pummel', 'Purity', 'Rage',
    'Rampage', 'Reaper', 'Reckless Charge', 'Regret', 'RitualDagger', 'Rupture',
    'Sadistic Nature', 'Searing Blow', 'Second Wind', 'Secret Technique', 'Secret Weapon', 'Seeing Red',
    'Sentinel', 'Sever Soul', 'Shame', 'Shockwave', 'Shrug It Off', 'Slimed',
    'Spot Weakness', 'Strike_R', 'Swift Strike', 'Sword Boomerang', 'The Bomb', 'Thinking Ahead',
    'Thunderclap', 'Transmutation', 'Trip', 'True Grit', 'Twin Strike', 'Uppercut',
    'Violence', 'Void', 'Warcry', 'Whirlwind', 'Wild Strike', 'Wound',
    'Writhe',
})


def _norm(name: str) -> str:
    return "".join(c for c in name.casefold() if c.isalnum())


_MAPS = None


def name_maps() -> tuple[dict, dict]:
    """Run-file names -> engine enum names: (cards by the game's card id, relics by relic id or name)."""
    global _MAPS
    if _MAPS is None:
        cards = {}
        for idx, sid in sts.getAllCardStringIds():
            name = sts.CardId(idx).name
            if sid and name != "INVALID":
                cards[sid] = name
        relics = {}
        for idx, name in sts.getAllRelicNames():
            relics[_norm(name)] = sts.RelicId(idx).name
        for r in sts.RelicId.__members__.values():
            if r.name != "INVALID":
                relics[_norm(sts.getRelicId(r))] = r.name    # the game's relic id, as in run files
        relics.pop("", None)
        _MAPS = cards, relics
    return _MAPS


def split_card(s: str) -> tuple[str, int]:
    """'Pommel Strike+1' -> ('Pommel Strike', 1); 'Searing Blow+5' -> ('Searing Blow', 5)."""
    base, plus, ups = s.rpartition("+")
    if plus and ups.isdigit():
        return base, int(ups)
    return s, 0


def _floor(entry: dict) -> int:
    f = entry.get("floor")
    return int(f) if isinstance(f, (int, float)) else 99


def run_key(source: str, run: dict) -> str:
    return f"{source}:{run.get('play_id') or run.get('timestamp')}"


def split_of(key: str) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100 < TEST_PERCENT else "train"


def act4_records(run: dict, source: str, unknown: Counter) -> list[dict]:
    """The act-4 fights of one run file: [] unless it is an Ironclad A20 run that reached act 4."""
    if run.get("character_chosen") != "IRONCLAD" or run.get("ascension_level") != 20:
        return []
    if run.get("is_daily") or run.get("is_endless") or run.get("is_trial"):
        return []
    # Floors are numbers, in some files written as floats.
    fights = {d["enemies"]: int(d["floor"]) for d in run.get("damage_taken", []) if d.get("enemies") in FIGHTS}
    if not fights:
        return []
    cards, relic_map = name_maps()
    hp, mx = run.get("current_hp_per_floor", []), run.get("max_hp_per_floor", [])
    key = run_key(source, run)
    out = []
    for enemies, floor in fights.items():
        encounter, kind, camp_floor = FIGHTS[enemies]
        deck = list(run["master_deck"])
        relics = list(run["relics"])
        if enemies == "Shield and Spear":
            # The deck and relics before the elite's reward. The Heart comes right after it.
            for c in run.get("card_choices", []):
                if _floor(c) == floor and c.get("picked") not in (None, "SKIP", "Singing Bowl"):
                    p = c["picked"]
                    same = [i for i, d in enumerate(deck) if d == p] or \
                           [i for i, d in enumerate(deck) if split_card(d)[0] == split_card(p)[0]]
                    if same:
                        del deck[same[-1]]
            for r in run.get("relics_obtained", []):
                if _floor(r) == floor and r.get("key") in relics:
                    relics.remove(r["key"])
        # HP when the fight starts: as the floor before it ended (index floor - 1 is that floor).
        if floor - 2 < 0 or floor - 2 >= len(hp) or floor - 2 >= len(mx):
            continue
        rec_deck, n_unknown = [], 0
        for s in deck:
            base, ups = split_card(s)
            name = cards.get(base) if base in IRONCLAD_CARDS else None
            if name is None:
                unknown["card " + base] += 1
                n_unknown += 1
                continue
            rec_deck.append([name, ups])
        if n_unknown > MAX_UNKNOWN:
            continue
        rec_relics, bottled = [], {}
        stats = run.get("relic_stats") if isinstance(run.get("relic_stats"), dict) else {}
        for r in relics:
            name = relic_map.get(_norm(r))
            if name is None:
                unknown["relic " + r] += 1
            elif name in BOTTLES:
                inside = stats.get(r)
                card = cards.get(split_card(inside)[0]) if isinstance(inside, str) else None
                if card is None:
                    unknown["bottle without its card"] += 1
                elif name not in rec_relics:
                    rec_relics.append(name)
                    bottled[name] = card
            elif name not in DROP_RELICS and name not in rec_relics:
                rec_relics.append(name)
        values = {}
        if "GIRYA" in rec_relics:
            values["GIRYA"] = sum(1 for c in run.get("campfire_choices", [])
                                  if c.get("key") == "LIFT" and _floor(c) < floor)
        lost_here = run.get("killed_by") == enemies
        out.append({
            "id": f"{key}:{'heart' if encounter == 'THE_HEART' else 'shield-spear'}", "run": key,
            "source": source, "split": split_of(key), "encounter": encounter, "kind": kind,
            "floor": camp_floor, "deck": rec_deck, "relics": rec_relics, "relic_values": values,
            "bottled": bottled,
            "max_hp": int(mx[floor - 2]), "hp": int(hp[floor - 2]), "won": not lost_here,
            "build_version": run.get("build_version"),
        })
    return out


def iter_runs(path: Path):
    """Every run file in a folder (searched recursively) or a zip, as dicts."""
    if path.is_dir():
        for p in sorted(path.rglob("*.run")):
            try:
                yield json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return
    with zipfile.ZipFile(path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.filename.endswith(".run"):
                try:
                    yield json.load(io.TextIOWrapper(z.open(info), encoding="utf-8"))
                except ValueError:
                    pass


def _builds(rec: dict) -> str | None:
    """None when the record makes a fight with exactly its deck and relics, else what went wrong."""
    try:
        sc = human_scenario(random.Random(0), rec, perturb=False)
        gc, bc = sc.build()
    except Exception as e:  # an engine gap the mapping did not catch
        return f"{type(e).__name__}: {e}"
    if len(gc.deck) != len(rec["deck"]):
        return f"deck {len(gc.deck)} cards, expected {len(rec['deck'])}"
    held = {r.id.name for r in gc.relics}
    missing = [r for r in rec["relics"] if r not in held and r != "BURNING_BLOOD"]
    if missing:
        return f"relics missing: {missing}"
    if gc.max_hp != rec["max_hp"] or gc.cur_hp != max(1, min(rec["hp"], rec["max_hp"])):
        return f"HP {gc.cur_hp}/{gc.max_hp}, expected {rec['hp']}/{rec['max_hp']}"
    # Bottled cards start in the first hand. With Toolbox the fight opens on its card choice and
    # the hand comes after it.
    hand = {c.id.name for c in bc.cards.hand}
    if hand and any(card not in hand for card in rec["bottled"].values()):
        return "bottled card not in the first hand"
    return None


def build(sources: list[tuple[str, Path]], out: Path = DECKS) -> dict:
    records, unknown, problems = [], Counter(), Counter()
    runs = Counter()
    for source, path in sources:
        for run in iter_runs(path):
            runs[source] += 1
            for rec in act4_records(run, source, unknown):
                why = _builds(rec)
                if why:
                    problems[why.split(":")[0]] += 1
                    continue
                records.append(rec)
    records.sort(key=lambda r: r["id"])
    stats = {
        "runs_read": dict(runs),
        "records": len(records),
        "by_split_and_fight": dict(Counter(f"{r['split']} {r['encounter']}" for r in records)),
        "human_won": dict(Counter(f"{r['encounter']} {'won' if r['won'] else 'lost'}" for r in records)),
        "unknown_names": dict(unknown.most_common(40)),
        "left_out": dict(problems),
    }
    from stsbot.train.common import now_utc
    doc = {"version": VERSION, "built_at": str(now_utc()), "sources": {s: str(p) for s, p in sources},
           "stats": stats, "records": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    replace_file(tmp, out)
    return stats


# ---------------------------------------------------------------------------------- fights
_LOADED: dict = {}


def load(path: str | Path = DECKS, split: str = "train") -> list[dict]:
    """The records of one part (train or test) of a decks file; cached per process."""
    p = Path(path)
    if not p.is_absolute():
        p = DECKS.parent.parent.parent / p
    k = (str(p), split)
    if k not in _LOADED:
        doc = json.loads(p.read_text(encoding="utf-8"))
        _LOADED[k] = [r for r in doc["records"] if r["split"] == split]
    return _LOADED[k]


def _can_change(name: str) -> bool:
    c = sts.Card(getattr(sts.CardId, name), 0)
    return c.type not in (sts.CardType.CURSE, sts.CardType.STATUS)


def human_scenario(rng: random.Random, rec: dict, perturb: bool = True, sid: str | None = None):
    """A camp fight from one record. perturb: one or two small changes to the deck and other HP
    in half of the fights, so the camp does not replay the same few hundred decks exactly.
    Potions are random either way: the run file does not say which ones the player held."""
    from stsbot.scenarios import POTIONS, Scenario, card_pools
    deck = [list(c) for c in rec["deck"]]
    hp = rec["hp"]
    if perturb:
        pools = card_pools()
        in_bottles = set(rec.get("bottled", {}).values())
        for _ in range(rng.choice((0, 0, 1, 1, 2))):
            r = rng.random()
            if r < 0.4:
                idx = [i for i, (n, _) in enumerate(deck) if _can_change(n) and n not in in_bottles]
                if len(idx) > 10:
                    del deck[rng.choice(idx)]
            elif r < 0.8:
                pool = pools[rng.choices(("COMMON", "UNCOMMON", "RARE"), weights=(0.35, 0.45, 0.2))[0]]
                deck.append([rng.choice(pool), int(rng.random() < 0.7)])
            else:
                idx = [i for i, (n, _) in enumerate(deck) if _can_change(n) and n != "SEARING_BLOW"]
                if idx:
                    c = deck[rng.choice(idx)]
                    c[1] = 0 if c[1] else 1
        if rng.random() < 0.5:
            hp = round(rng.uniform(0.6, 1.0) * rec["max_hp"])
    potions = [rng.choice(POTIONS) for _ in range(rng.choice((1, 2, 2, 3, 3)))]
    return Scenario(id=sid or f"human:{rec['id']}", seed=rng.randrange(1, 2**62), act=4,
                    kind=rec["kind"], floor=rec["floor"], encounter=rec["encounter"], deck=deck,
                    relics=list(rec["relics"]), potions=potions, gold=rng.randint(0, 400),
                    max_hp=rec["max_hp"], hp=hp, relic_values=dict(rec.get("relic_values", {})),
                    bottled=dict(rec.get("bottled", {})))


def draw_counters(sc) -> dict:
    """Counters for the fight's relics of COUNTER_RELICS that it has no stored value for, each uniform over
    its period, from a generator seeded by the fight's seed (the same fight always gets the same ones)."""
    rng = random.Random(f"relic-counters:{sc.seed}")
    return {name: rng.randrange(period) for name, period in COUNTER_RELICS.items()
            if name in sc.relics and name not in sc.relic_values}


def make_test_set(name: str, seed: int, path: str | Path = DECKS, per_record: int = 2, split: str = "test",
                  encounter: str | None = None, decks: int | None = None) -> list:
    """One part of the decks file as fixed fights: every record (of that encounter; at most `decks`
    of them, picked at random) as the player brought it, with per_record seeds (other draws and
    potions) each."""
    recs = [r for r in load(path, split) if encounter is None or r["encounter"] == encounter]
    if decks is not None and len(recs) > decks:
        # A generator of its own, so that rng gives the fights' seeds as for a whole part.
        recs = sorted(random.Random(seed + 1).sample(recs, decks), key=lambda r: r["id"])
    rng = random.Random(seed)
    out = []
    for rec in recs:
        for i in range(per_record):
            out.append(human_scenario(rng, rec, perturb=False, sid=f"{name}:{rec['id']}:{i}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="read run files and write the decks file")
    b.add_argument("paths", nargs="+", type=Path, help="folders or zips of .run files")
    b.add_argument("--source", action="append", help="a name for each path (default: the file name)")
    b.add_argument("--out", type=Path, default=DECKS)
    args = ap.parse_args(argv)
    names = args.source or []
    sources = [(names[i] if i < len(names) else p.stem, p) for i, p in enumerate(args.paths)]
    stats = build(sources, args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
