"""The 77M-run dump (SlayTheData: run uploads from 2018-10 to 2020-09, data/human/dump77): what is in it, and people's
decks as starting points of act 4 (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11).

The user's decisions: 2026-11-16 08:25, the download; 12:56: people's decks may be starting points of learning ("chodzi
tylko o talie startowa, wynik tej talii oceniamy sami naszymi botami"): only the deck at the start, its result by our own
bots, decks may be changed or regenerated, a part held out for tests; decks of lower ascensions get the ascension's curse;
decks of runs that died on the way or lacked the keys count too: strong and weak decks alike. The dump and everything built
from it are other players' data: they stay in data/ (ignored by git) and are never published.

    python -u scripts/dump77.py scan --cores 8
    python -u scripts/dump77.py report
    python -u scripts/dump77.py sample --name h77a --train 8000 --test 2000

scan reads data/human/dump77/raw/*.json (each a list of {"event": run}) in pieces of --per-piece files and writes, per
piece, into data/human/dump77/scan/:
  runs/<piece>.parquet: one row per run of every character, the fields to count and filter by;
  ironclad/<piece>.jsonl.gz: every Ironclad run outside daily, endless and custom modes, whole;
  starts/<piece>.jsonl.gz: each such run's starting point of act 4 (human_act4.rebuild): the state at act 4's start when
  the run met act 4's elite, else the deck and relics it ended with; Ascender's Bane added below A10; its category
  (heart_won, heart_lost, elite_lost, act4_other, no_keys, died_act3, died_act2, died_act1, abandoned) and split (15%
  test by the run's play_id, stsbot.human_decks.split_of).
starts writes starts/ again from ironclad/ (after a change of human_act4.rebuild) without the raw files.
report: data/human/dump77/report.txt: runs by character, ascension and outcome, data quality, Ironclad starts by category.
stats: data/human/dump77/stats.txt: what decks win against the Heart in people's runs (train split): by deck size,
attacks, upgrades, relics, max HP, each card and relic (won with it minus without), a few deck plans.
sample: --train and --test starts spread over the categories (CATEGORY_SHARES, or --shares), each run once, none of h4a's runs (people's
act 4 test from a top player's run archive) -> data/act4/<name>/states.jsonl (train) and data/act4/<name>t/states.jsonl (test),
for scripts/human_act4.py play.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

DUMP = ROOT / "data" / "human" / "dump77"
RAW = DUMP / "raw"
SCAN = DUMP / "scan"
SOURCE = "dump77"
# the share of each category in a sample (both splits); a category with too few starts leaves its share to the others
CATEGORY_SHARES = {"heart_won": 0.22, "heart_lost": 0.12, "elite_lost": 0.06, "act4_other": 0.02, "no_keys": 0.14,
                   "died_act3": 0.18, "died_act2": 0.16, "died_act1": 0.05, "abandoned": 0.05}
ASC_SHARES = {"A20": 0.4, "A10-19": 0.3, "A0-9": 0.3}  # within each category
FRAME_SEED0 = 6100001  # the frames' generator seeds of a sample: FRAME_SEED0 + index (test: + 500 000)


def _row(piece: str, run: dict) -> dict:
    asc = int(run.get("ascension_level") or 0) if run.get("is_ascension_mode") else 0
    fights = [d.get("enemies") for d in run.get("damage_taken") or [] if isinstance(d, dict)]
    return {"piece": piece, "character": str(run.get("character_chosen")), "ascension": asc,
            "victory": bool(run.get("victory")), "floor_reached": int(run.get("floor_reached") or 0),
            "killed_by": run.get("killed_by"), "build_version": str(run.get("build_version")),
            "timestamp": int(run.get("timestamp") or 0), "playtime": int(run.get("playtime") or 0),
            "is_daily": bool(run.get("is_daily")), "is_endless": bool(run.get("is_endless")),
            "is_trial": bool(run.get("is_trial")), "chose_seed": bool(run.get("chose_seed")),
            "is_beta": bool(run.get("is_beta")), "n_cards": len(run.get("master_deck") or []),
            "n_relics": len(run.get("relics") or []), "act4": "Shield and Spear" in fights,
            "play_id": str(run.get("play_id"))}


def _ironclad(run: dict) -> bool:
    return (run.get("character_chosen") == "IRONCLAD" and not run.get("is_daily") and not run.get("is_endless")
            and not run.get("is_trial"))


class _Lines:
    """A gzip file of JSON lines, written under a temporary name and renamed when closed."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.tmp = path, path.with_name(path.name + ".tmp")
        self.f = gzip.open(self.tmp, "wt", encoding="utf-8", compresslevel=3)

    def write(self, obj):
        self.f.write(obj if isinstance(obj, str) else json.dumps(obj))
        self.f.write("\n")

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.path)


def _starts(runs, piece: str, out: _Lines, unknown: Counter, cats: Counter):
    import human_act4 as HA
    for run in runs:
        try:
            rec = HA.rebuild(run, unknown, source=SOURCE, bottle_any=True, max_unknown_relics=2)
        except (AttributeError, TypeError, ValueError, KeyError, IndexError):  # a malformed run (None in a list, say)
            cats["malformed"] += 1
            continue
        if rec is None:
            cats["rejected"] += 1
            continue
        rec["piece"] = piece
        cats[rec["cat"]] += 1
        out.write(rec)


def scan_piece(item):
    import pyarrow as pa
    import pyarrow.parquet as pq
    piece = item["key"]
    rows, unknown, cats, bad = [], Counter(), Counter(), 0
    iron = _Lines(SCAN / "ironclad" / f"{piece}.jsonl.gz")
    starts = _Lines(SCAN / "starts" / f"{piece}.jsonl.gz")
    for name in item["files"]:
        try:
            data = json.loads((RAW / name).read_bytes())
        except (OSError, ValueError):
            bad += 1
            continue
        keep = []
        for x in data if isinstance(data, list) else []:
            run = x.get("event") if isinstance(x, dict) else None
            if not isinstance(run, dict):
                bad += 1
                continue
            try:
                rows.append(_row(piece, run))
            except (TypeError, ValueError):
                bad += 1
                continue
            if _ironclad(run):
                keep.append(run)
                iron.write(json.dumps(run))
        _starts(keep, piece, starts, unknown, cats)
    iron.close()
    starts.close()
    out = SCAN / "runs" / f"{piece}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    os.replace(tmp, out)
    return {"files": len(item["files"]), "runs": len(rows), "bad": bad, "ironclad": sum(cats.values()),
            "cats": dict(cats), "unknown": dict(unknown.most_common(40))}


def starts_piece(item):
    piece = item["key"]
    unknown, cats = Counter(), Counter()
    out = _Lines(SCAN / "starts" / f"{piece}.jsonl.gz")
    with gzip.open(SCAN / "ironclad" / f"{piece}.jsonl.gz", "rt", encoding="utf-8") as f:
        _starts((json.loads(x) for x in f if x.strip()), piece, out, unknown, cats)
    out.close()
    return {"ironclad": sum(cats.values()), "cats": dict(cats), "unknown": dict(unknown.most_common(40))}


def _summary(res):
    res = list(res.values()) if isinstance(res, dict) else list(res)
    cats = Counter()
    for r in res:
        cats.update(r["cats"])
    return (f"{sum(r.get('runs', 0) for r in res)} runs, {sum(r['ironclad'] for r in res)} Ironclad runs read; "
            f"starts by category {dict(cats.most_common())}")


def _pieces(per_piece: int) -> list:
    names = sorted(e.name for e in os.scandir(RAW) if e.name.endswith(".json"))
    return [{"key": f"p{i // per_piece:05d}", "files": names[i:i + per_piece]} for i in range(0, len(names), per_piece)]


def cmd_scan(a):
    from stsbot import elastic
    items = _pieces(a.per_piece)
    print(f"{sum(len(x['files']) for x in items)} files in {len(items)} pieces", flush=True)
    elastic.run(SCAN / "jobs" / "scan", items, scan_piece, cores=a.cores, summary=_summary, log_every=120,
                name="dump77 scan")


def cmd_starts(a):
    from stsbot import elastic
    items = [{"key": p.name.split(".")[0]} for p in sorted((SCAN / "ironclad").glob("*.jsonl.gz"))]
    elastic.run(SCAN / "jobs" / f"starts-{a.tag}", items, starts_piece, cores=a.cores, summary=_summary,
                log_every=120, name="dump77 starts")


def cmd_report(a):
    import duckdb
    db = duckdb.connect()
    db.execute("SET threads TO 4")
    runs = str(SCAN / "runs" / "*.parquet").replace("\\", "/")
    out = []

    def q(title, sql):
        out.append("")
        out.append(title)
        for r in db.execute(sql).fetchall():
            out.append("  " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r))

    db.execute(f"CREATE VIEW runs AS SELECT * FROM read_parquet('{runs}')")
    n = db.execute("SELECT count(*), count(DISTINCT play_id) FROM runs").fetchone()
    out.append(f"{n[0]} runs, {n[1]} distinct play_id")
    q("By character: runs, share of victories, mean floor, act 4 reached, distinct play_id",
      "SELECT character, count(*), avg(victory::int), avg(floor_reached), avg(act4::int), count(DISTINCT play_id) "
      "FROM runs GROUP BY 1 ORDER BY 2 DESC LIMIT 20")
    q("Modes (all characters): daily, endless, custom, chosen seed, beta",
      "SELECT avg(is_daily::int), avg(is_endless::int), avg(is_trial::int), avg(chose_seed::int), avg(is_beta::int) "
      "FROM runs")
    plain = "character = 'IRONCLAD' AND NOT is_daily AND NOT is_endless AND NOT is_trial"
    q("Ironclad outside daily, endless and custom modes, by ascension: runs, victories, act 4 reached, act 4 and won",
      f"SELECT ascension, count(*), avg(victory::int), avg(act4::int), avg((act4 AND victory)::int) FROM runs "
      f"WHERE {plain} GROUP BY 1 ORDER BY 1")
    q("Ironclad (as above) by year and month: runs, act 4 reached",
      f"SELECT strftime(to_timestamp(timestamp), '%Y-%m'), count(*), avg(act4::int) FROM runs WHERE {plain} "
      f"AND timestamp > 0 GROUP BY 1 ORDER BY 1")
    q("Ironclad (as above) by version: runs",
      f"SELECT build_version, count(*) FROM runs WHERE {plain} GROUP BY 1 ORDER BY 2 DESC LIMIT 25")
    q("Ironclad (as above) by floor reached, in steps of 5: runs",
      f"SELECT floor_reached // 5 * 5, count(*) FROM runs WHERE {plain} GROUP BY 1 ORDER BY 1")
    q("Suspicious Ironclad runs: playtime under 10 minutes with floor 50+, more than 60 cards, more than 40 relics",
      f"SELECT sum((playtime < 600 AND floor_reached >= 50)::int), sum((n_cards > 60)::int), sum((n_relics > 40)::int) "
      f"FROM runs WHERE {plain}")
    starts = str(SCAN / "starts" / "*.jsonl.gz").replace("\\", "/")
    db.execute(f"CREATE VIEW starts AS SELECT * FROM read_json('{starts}', format='newline_delimited', "
               f"columns={{'id': 'VARCHAR', 'cat': 'VARCHAR', 'asc': 'INTEGER', 'split': 'VARCHAR', "
               f"'floor_reached': 'INTEGER'}})")
    q("Ironclad starting points by category: starts, distinct runs, test split share, mean ascension, A20 share",
      "SELECT cat, count(*), count(DISTINCT id), avg((split = 'test')::int), avg(\"asc\"), avg((\"asc\" = 20)::int) "
      "FROM starts GROUP BY 1 ORDER BY 2 DESC")
    q("Ironclad starting points by ascension group and category: starts",
      "SELECT CASE WHEN \"asc\" < 10 THEN 'A0-9' WHEN \"asc\" < 20 THEN 'A10-19' ELSE 'A20' END, cat, count(*) "
      "FROM starts GROUP BY 1, 2 ORDER BY 1, 3 DESC")
    unknown, bad = Counter(), 0
    results = SCAN / "jobs" / "scan" / "results.jsonl"
    for x in open(results, encoding="utf-8") if results.exists() else []:
        if x.strip():
            r = json.loads(x)["result"]
            unknown.update(r["unknown"])
            bad += r["bad"]
    out.append("")
    out.append(f"Unreadable files or runs (scan results): {bad}")
    if unknown:
        out.append("")
        out.append("Unknown cards and relics in Ironclad runs (scan results): " + str(dict(unknown.most_common(40))))
    text = "\n".join(out)
    print(text)
    (DUMP / "report.txt").write_text(text + "\n", encoding="utf-8")


def _order(rid: str) -> str:
    return hashlib.sha1(f"sample:{rid}".encode()).hexdigest()


def _group(asc: int) -> str:
    return "A20" if asc == 20 else "A10-19" if asc >= 10 else "A0-9"


def _fields(x: str) -> tuple:
    """A start line's id, split, category, ascension and floor reached, read without parsing the deck (json.dumps writes
    id and split first and cat, asc, floor_reached after the deck); a line of another shape is parsed whole."""
    try:
        def val(name, last=True):
            i = (x.rindex if last else x.index)(f'"{name}": ') + len(name) + 4
            j = min(k for k in (x.find(",", i), x.find("}", i)) if k >= 0)
            return json.loads(x[i:j])
        return val("id", False), val("split", False), val("cat"), int(val("asc")), int(val("floor_reached"))
    except ValueError:
        rec = json.loads(x)
        return rec["id"], rec["split"], rec["cat"], int(rec["asc"]), int(rec["floor_reached"])


def _sample_file(args):
    """One starts file: per (split, category, ascension group) the k starts first in the sample's order, and how many
    there were."""
    import heapq
    path, exclude, min_asc, min_floor, k, realistic = (args + (False,))[:6]
    cand, count = {}, Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for x in f:
            if not x.strip():
                continue
            rid, split, cat, asc, floor = _fields(x)
            pid = rid.split(":", 1)[1]
            if pid in exclude or pid in ("None", "") or not min_asc <= asc <= 20 or floor < min_floor:
                continue
            key = (split, cat, _group(asc))
            count[key] += 1
            cand.setdefault(key, []).append((_order(rid), x))
    out = {key: heapq.nsmallest(k[key], v) for key, v in cand.items() if k.get(key)}
    if realistic:  # unrealistic starts out (k has room for them: 4 times a file's share and 20 more)
        out = {key: [(o, x) for o, x in v if not unrealistic(json.loads(x))] for key, v in out.items()}
    return out, count


def _take(rows: list, n: int, seen: set) -> list:
    out = []
    for o, x in rows:
        if len(out) >= n:
            break
        if o not in seen:  # the same run uploaded twice has the same order
            seen.add(o)
            out.append((o, x))
    return out


def cmd_sample(a):
    """--train and --test starts: each category's share (CATEGORY_SHARES) split over ascension groups (ASC_SHARES: decks
    of lower ascensions too, the user's decision of 12:56, but A20 first), each in the sample's order (a hash of the
    run's id); a group or category with too few starts leaves the rest to the others."""
    import math
    from multiprocessing import Pool
    exclude = set()
    # h4a, people's act 4 test from a top player's run archive: none of its runs in a sample; --exclude: earlier samples
    # (a second sample of new starts)
    for name in ["h4a"] + [n for n in a.exclude.split(",") if n]:
        path = ROOT / "data" / "act4" / name / "states.jsonl"
        if not path.exists():
            if name != "h4a":
                raise SystemExit(f"--exclude: no {path}")
            continue
        for x in open(path, encoding="utf-8"):
            if x.strip():
                exclude.add(json.loads(x)["id"].split(":", 1)[1])
    print(f"{len(exclude)} runs excluded", flush=True)
    shares = ({k: float(v) for k, v in (x.split("=") for x in a.shares.split(","))} if a.shares else CATEGORY_SHARES)
    files = sorted((SCAN / "starts").glob("*.jsonl.gz"))
    sizes = {"train": a.train, "test": a.test}
    want = {(sp, c, g): n * cs * gs for sp, n in sizes.items() for c, cs in shares.items()
            for g, gs in ASC_SHARES.items()}
    # the starts first in a hash order spread evenly over the files: 4 times a file's share and 20 more is plenty
    k = {key: math.ceil(w / len(files) * 4) + 20 for key, w in want.items()}
    cand, count = {}, Counter()
    with Pool(a.cores) as pool:
        for c, n in pool.imap_unordered(_sample_file, [(p, exclude, a.min_asc, a.min_floor, k, not a.any_start) for p in files]):
            count.update(n)
            for key, v in c.items():
                cand.setdefault(key, []).extend(v)
    print(f"{len(files)} files; starts available {dict(sorted(count.items()))}", flush=True)
    for split, n, name, seed0 in (("train", a.train, a.name, FRAME_SEED0 + a.seed_offset),
                                  ("test", a.test, a.name + "t", FRAME_SEED0 + 500_000 + a.seed_offset)):
        if n <= 0:
            continue
        seen, picked, spare = set(), [], []
        for c in shares:
            rows = {g: sorted(cand.get((split, c, g), [])) for g in ASC_SHARES}
            got = []
            for g in ASC_SHARES:
                got += _take(rows[g], int(round(want[(split, c, g)])), seen)
            need = int(round(n * shares[c])) - len(got)
            rest = sorted(r for g in ASC_SHARES for r in rows[g] if r[0] not in seen)
            got += _take(rest, need, seen)  # a short ascension group: the category's other groups
            picked += got
            spare += [r for r in rest if r[0] not in seen]
        picked += _take(sorted(spare), n - len(picked), seen)  # a short category: the others
        # placed by a second hash: the selection's order is not uniform across categories (a large category's picks
        # have the smallest hashes), so a sample cut in parts by place (h77a, h77b) would split the categories unevenly
        picked = [json.loads(x) for _, x in sorted(picked, key=lambda t: hashlib.sha1(f'place:{t[0]}'.encode()).digest())]
        out = ROOT / "data" / "act4" / name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "states.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(picked):
                r["frame_seed"] = seed0 + i
                f.write(json.dumps(r) + "\n")
        cats = Counter(r["cat"] for r in picked)
        asc = Counter(_group(r["asc"]) for r in picked)
        print(f"{split}: {len(picked)} starts -> {out / 'states.jsonl'}; by category {dict(cats.most_common())}; "
              f"by ascension {dict(asc)}", flush=True)


ACT4_CATS = ("heart_won", "heart_lost", "elite_lost")
# a few deck plans, by cards (engine names): a deck has a plan when it holds all cards of one of its sets
PLANS = {
    "exhaust (Corruption + Feel No Pain or Dark Embrace)": [{"CORRUPTION", "FEEL_NO_PAIN"}, {"CORRUPTION", "DARK_EMBRACE"}],
    "block (Barricade + Body Slam or Entrench)": [{"BARRICADE", "BODY_SLAM"}, {"BARRICADE", "ENTRENCH"}],
    "strength (Demon Form or Limit Break)": [{"DEMON_FORM"}, {"LIMIT_BREAK"}],
    "Feed": [{"FEED"}],
    "Reaper": [{"REAPER"}],
    "Barricade alone": [{"BARRICADE"}],
    "Corruption alone": [{"CORRUPTION"}],
}


def _bucket(x: float, edges: list) -> str:
    for lo, hi in zip(edges, edges[1:]):
        if lo <= x < hi:
            return f"{lo}-{hi - 1}" if isinstance(lo, int) else f"{lo:.2f}-{hi:.2f}"
    return f">={edges[-1]}"


def _stats_file(args):
    """One starts file: act 4 starts of the train split, as counts of (feature value -> [decks, Hearts won]) for decks
    that reached the Heart, and of reaching it."""
    import slaythespire as sts
    path, = args
    types = {}
    out = {k: {} for k in ("asc", "size", "attacks", "attack_share", "upgraded", "relics", "max_hp", "card", "card20",
                           "relic", "relic20", "plan", "plan20")}
    reach = {}
    total = [0, 0]

    def add(table, key, won):
        v = table.setdefault(key, [0, 0])
        v[0] += 1
        v[1] += won
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for x in f:
            if not x.strip():
                continue
            _, split, cat, asc, _ = _fields(x)
            if split != "train" or cat not in ACT4_CATS or not 0 <= asc <= 20:
                continue
            rec = json.loads(x)
            g = _group(asc)
            add(reach, g, cat != "elite_lost")
            if cat == "elite_lost" or len(rec["relics"]) > 40:
                continue
            won = int(cat == "heart_won")
            total[0] += 1
            total[1] += won
            n = len(rec["deck"])
            kinds = Counter()
            for name, _ in rec["deck"]:
                if name not in types:
                    types[name] = sts.Card(getattr(sts.CardId, name), 0).type.name
                kinds[types[name]] += 1
            add(out["asc"], g, won)
            add(out["size"], _bucket(n, [0, 21, 26, 31, 36, 41]), won)
            add(out["attacks"], _bucket(kinds["ATTACK"], [0, 6, 9, 12, 15, 18]), won)
            add(out["attack_share"], _bucket(kinds["ATTACK"] / max(1, n), [0.0, 0.2, 0.3, 0.4, 0.5]), won)
            add(out["upgraded"], _bucket(sum(1 for _, u in rec["deck"] if u > 0), [0, 6, 11, 16, 21]), won)
            add(out["relics"], _bucket(len(rec["relics"]), [0, 11, 16, 21, 26]), won)
            add(out["max_hp"], _bucket(rec["max_hp"], [0, 70, 80, 90, 100, 110]), won)
            names = {c for c, _ in rec["deck"]}
            for c in names:
                add(out["card"], c, won)
                if g == "A20":
                    add(out["card20"], c, won)
            for r in set(rec["relics"]):
                add(out["relic"], r, won)
                if g == "A20":
                    add(out["relic20"], r, won)
            for plan, sets in PLANS.items():
                has = any(st <= names for st in sets)
                add(out["plan"], (plan, has), won)
                if g == "A20":
                    add(out["plan20"], (plan, has), won)
    return out, reach, total


def cmd_stats(a):
    """What decks win against the Heart in people's runs (the train split; a test split stays apart): Ironclad act 4
    starts that reached the Heart, the Heart won by deck size, attacks, upgrades, relics, max HP, cards, relics and a
    few deck plans. People's play is in these numbers too: a card good players take looks better than it is."""
    from multiprocessing import Pool
    files = sorted((SCAN / "starts").glob("*.jsonl.gz"))
    tab, reach, total = {}, {}, [0, 0]

    def merge(dst, src):
        for k, v in src.items():
            w = dst.setdefault(k, [0, 0])
            w[0] += v[0]
            w[1] += v[1]
    with Pool(a.cores) as pool:
        for out, r, t in pool.imap_unordered(_stats_file, [(p,) for p in files]):
            for k, v in out.items():
                merge(tab.setdefault(k, {}), v)
            merge(reach, r)
            total[0] += t[0]
            total[1] += t[1]
    base = total[1] / max(1, total[0])
    lines = [f"Ironclad act 4 starts of the train split that reached the Heart: {total[0]}, the Heart won in {base:.3f}",
             "", "Reaching the Heart (the elite of act 4 won), by ascension: starts at act 4, share that reached it"]
    for g in ("A0-9", "A10-19", "A20"):
        n, k = reach.get(g, [0, 0])
        lines.append(f"  {g}: {n}, {k / max(1, n):.3f}")

    def table(title, key, order=None):
        lines.append("")
        lines.append(title + ": decks, Heart won")
        rows = tab.get(key, {})
        for k in (order or sorted(rows)):
            if k in rows:
                n, w = rows[k]
                lines.append(f"  {k}: {n}, {w / n:.3f}")
    table("By ascension", "asc", ["A0-9", "A10-19", "A20"])
    for key, title in (("size", "By deck size"), ("attacks", "By attacks"), ("attack_share", "By share of attacks"),
                       ("upgraded", "By upgraded cards"), ("relics", "By relics"), ("max_hp", "By max HP")):
        rows = tab.get(key, {})
        table(title, key, sorted(rows, key=lambda s: float(s.lstrip(">=").split("-")[0])))

    def lift(key, min_n, title):
        rows = tab.get(key, {})
        n_all, w_all = tab.get("asc", {}).get("A20", [0, 0]) if key.endswith("20") else total
        out = []
        for k, (n, w) in rows.items():
            if n >= min_n and n_all - n >= min_n:
                out.append(((w / n) - (w_all - w) / (n_all - n), k, n / n_all, w / n))
        out.sort(reverse=True)
        lines.append("")
        lines.append(f"{title} (at least {min_n} decks with and without): Heart won with it minus without, share of "
                     f"decks with it, Heart won with it")
        for d, k, sh, wr in out[:a.top]:
            lines.append(f"  + {k}: {d:+.3f}, {sh:.3f}, {wr:.3f}")
        lines.append("  ...")
        for d, k, sh, wr in out[-a.bottom:]:
            lines.append(f"  - {k}: {d:+.3f}, {sh:.3f}, {wr:.3f}")
    lift("card", 3000, "Cards, all ascensions")
    lift("card20", 500, "Cards, A20")
    lift("relic", 3000, "Relics, all ascensions")
    lift("relic20", 500, "Relics, A20")
    for key, title in (("plan", "Deck plans, all ascensions"), ("plan20", "Deck plans, A20")):
        lines.append("")
        lines.append(f"{title}: decks with the plan, Heart won with / without it")
        rows = tab.get(key, {})
        for plan in PLANS:
            yes, no = rows.get((plan, True), [0, 0]), rows.get((plan, False), [0, 0])
            if yes[0] and no[0]:
                lines.append(f"  {plan}: {yes[0]}, {yes[1] / yes[0]:.3f} / {no[1] / no[0]:.3f}")
    text = "\n".join(lines)
    print(text)
    (DUMP / "stats.txt").write_text(text + "\n", encoding="utf-8")


# --- unrealistic starts: decks, gold, HP or relics no unmodded run of the game reaches (cheats, mods, endless mode)
_card_info = None


def _cards_known():
    """name -> (type, rarity, ironclad's pool or colorless or special) from the engine."""
    global _card_info
    if _card_info is None:
        import slaythespire as sts
        cc = sts.CharacterClass.IRONCLAD
        red = {"STRIKE_RED", "DEFEND_RED", "BASH"}
        for r in (sts.CardRarity.COMMON, sts.CardRarity.UNCOMMON, sts.CardRarity.RARE):
            for t in (sts.CardType.ATTACK, sts.CardType.SKILL, sts.CardType.POWER):
                red |= {c.name for c in sts.get_card_pool(cc, t, r)}
        colorless = {c.name for c in sts.get_colorless_card_pool()}
        _card_info = {"red": red, "colorless": colorless, "sts": sts, "cache": {}}
    return _card_info


def _card(name: str):
    info = _cards_known()
    c = info["cache"].get(name)
    if c is None:
        sts = info["sts"]
        card = sts.Card(getattr(sts.CardId, name), 0)
        kind = ("red" if name in info["red"] else "colorless" if name in info["colorless"]
                else "curse" if card.type in (sts.CardType.CURSE, sts.CardType.STATUS)
                else "special" if card.rarity == sts.CardRarity.SPECIAL else "other")
        c = info["cache"][name] = (kind, card.rarity.name, card.type.name)
    return c


def start_features(rec: dict) -> dict:
    """What audit and the filter look at in a start: deck size, gold, max HP, relics, the most copies of one card that
    is not a starter or a curse, rare cards, cards upgraded more than once (only Searing Blow can be), cards of
    another colour without Prismatic Shard, a relic held twice (only Circlet can be), the floor reached."""
    deck = rec["deck"]
    # event cards (Bite: 5 from the Vampires, Apparition: 3 or 5 from the Council of Ghosts) come in heaps by design
    copies = Counter(n for n, _ in deck if n not in ("STRIKE_RED", "DEFEND_RED", "BASH")
                     and _card(n)[0] not in ("curse", "special") and _card(n)[1] != "SPECIAL")
    relics = rec["relics"]
    rc = Counter(r for r in relics if r != "CIRCLET")
    return {
        "size": len(deck), "gold": int(rec.get("gold") or 0), "max_hp": int(rec.get("max_hp") or 0),
        "relics": len(relics), "copies": max(copies.values(), default=0),
        "rares": sum(1 for n, _ in deck if _card(n)[1] == "RARE"),
        "multi_upgrade": sum(1 for n, u in deck if int(u) > 1 and n != "SEARING_BLOW"),
        "searing": max((int(u) for n, u in deck if n == "SEARING_BLOW"), default=0),
        "off_color": 0 if "PRISMATIC_SHARD" in relics else sum(1 for n, _ in deck if _card(n)[0] == "other"),
        "relic_twice": sum(1 for v in rc.values() if v > 1),
        "floor": int(rec.get("floor_reached") or 0),
    }


# the limits of a realistic start, from audit's report of 2026-11-16 (data/human/dump77/audit.txt): each feature's
# share falls with its value and then rises again past the limit (gold: act 4's starts 0.13% at 1500-1999, then 0.33%
# at 2000-2999 and 0.83% at 10 000 or more; max HP 0.12% at 200-299, 0.20% at 500 or more; relics 0.15% at 38-39,
# 0.32% at 50-79), a mark of cheats and mods; floor 57 is the Heart won, more is endless. Cards of other colours,
# unknown cards and unknown relics are already gone (human_act4.rebuild), so those limits never bite.
REAL_LIMITS = {"size": 70, "gold": 2000, "max_hp": 200, "relics": 38, "copies": 6, "rares": 16, "multi_upgrade": 0,
               "searing": 20, "off_color": 0, "relic_twice": 0, "floor": 57}


def unrealistic(rec: dict, limits: dict = REAL_LIMITS) -> list:
    """The features of a start past REAL_LIMITS (empty: realistic)."""
    f = start_features(rec)
    return [k for k, v in limits.items() if f[k] > v]


AUDIT_EDGES = {"size": [0, 30, 40, 50, 60, 70, 80, 100, 150], "gold": [0, 500, 1000, 1500, 2000, 3000, 5000, 10000],
               "max_hp": [0, 80, 100, 120, 150, 200, 300, 500], "relics": [0, 20, 25, 30, 35, 38, 40, 50, 80],
               "copies": [0, 3, 4, 5, 6, 8, 10, 20], "rares": [0, 5, 10, 13, 16, 20, 30],
               "multi_upgrade": [0, 1, 2, 5], "searing": [0, 1, 5, 10, 20, 40], "off_color": [0, 1, 2, 5, 10],
               "relic_twice": [0, 1, 2, 5], "floor": [0, 50, 55, 56, 57, 60, 100]}


def _audit_file(args):
    path, = args
    hist = {}  # (group, feature, bucket) -> starts
    flags = Counter()  # (group, flags as a tuple) -> starts
    extremes = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for x in f:
            if not x.strip():
                continue
            rec = json.loads(x)
            try:
                feats = start_features(rec)
            except (AttributeError, KeyError, TypeError, ValueError):
                flags[("all", ("broken",))] += 1
                continue
            groups = ["all", "act4" if rec["cat"] in ACT4_CATS else "other"]
            bad = tuple(k for k, v in REAL_LIMITS.items() if feats[k] > v)
            for g in groups:
                flags[(g, bad)] += 1
                for k, v in feats.items():
                    hist[(g, k, _bucket(v, AUDIT_EDGES[k]))] = hist.get((g, k, _bucket(v, AUDIT_EDGES[k])), 0) + 1
            if bad and len(extremes) < 3:
                extremes.append({"id": rec["id"], "cat": rec["cat"], "asc": rec["asc"], "build": rec.get("build_version"),
                                 "bad": list(bad), **feats})
    return hist, flags, extremes


def cmd_audit(a):
    """How many starts are unrealistic, and why: each feature's buckets, each limit's share and the share of starts
    past any limit, over all starts and over act 4's categories; a few examples to data/human/dump77/audit.txt."""
    from multiprocessing import Pool
    files = sorted((SCAN / "starts").glob("*.jsonl.gz"))
    hist, flags, ex = Counter(), Counter(), []
    with Pool(a.cores) as pool:
        for h, fl, e in pool.imap_unordered(_audit_file, [(p,) for p in files]):
            hist.update(h)
            flags.update(fl)
            ex += e
    out = []
    for g in ("all", "act4", "other"):
        n = sum(v for (gg, _), v in flags.items() if gg == g)
        bad = sum(v for (gg, b), v in flags.items() if gg == g and b)
        out.append(f"== {g}: {n} starts, {bad} past a limit ({bad / max(1, n):.2%})")
        per = Counter()
        for (gg, b), v in flags.items():
            if gg == g:
                for k in b:
                    per[k] += v
        out.append("  past each limit: " + ", ".join(f"{k} > {REAL_LIMITS.get(k, '')}: {v} ({v / max(1, n):.3%})"
                                                     for k, v in per.most_common()))
        for k, edges in AUDIT_EDGES.items():
            row = [(b, hist.get((g, k, b), 0)) for b in [_bucket(e, edges) for e in edges[:-1]] + [f">={edges[-1]}"]]
            out.append(f"  {k}: " + ", ".join(f"{b} {v / max(1, n):.3%}" for b, v in row if v))
    out.append("== examples")
    out += [json.dumps(e) for e in ex[:60]]
    text = "\n".join(out)
    print(text, flush=True)
    path = DUMP / "audit.txt"
    path.write_text(text + "\n", encoding="utf-8")
    print(f"-> {path}", flush=True)



def cmd_filter(a):
    """dropped.json beside each sample's states.jsonl: the ids of its starts past REAL_LIMITS (act4_data.load then
    leaves out every variant of them), with each limit's count."""
    for name in a.names.split(","):
        path = ROOT / "data" / "act4" / name / "states.jsonl"
        ids, why, n = [], Counter(), 0
        for x in open(path, encoding="utf-8"):
            if not x.strip():
                continue
            rec = json.loads(x)
            n += 1
            bad = unrealistic(rec)
            if bad:
                ids.append(rec["id"])
                why.update(bad)
        (path.parent / "dropped.json").write_text(json.dumps({"limits": REAL_LIMITS, "ids": ids, "why": why}),
                                                  encoding="utf-8")
        print(f"{name}: {len(ids)} of {n} starts dropped ({len(ids) / max(1, n):.1%}): {dict(why.most_common())}",
              flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--cores", type=int, default=4)
    s.add_argument("--per-piece", type=int, default=100)
    s.set_defaults(func=cmd_scan)
    s = sub.add_parser("starts")
    s.add_argument("--cores", type=int, default=4)
    s.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M"), help="the job folder's name (a new one each time)")
    s.set_defaults(func=cmd_starts)
    s = sub.add_parser("filter")
    s.add_argument("--names", required=True, help="samples in data/act4, comma-separated")
    s.set_defaults(func=cmd_filter)
    s = sub.add_parser("audit")
    s.add_argument("--cores", type=int, default=6)
    s.set_defaults(func=cmd_audit)
    s = sub.add_parser("stats")
    s.add_argument("--cores", type=int, default=6)
    s.add_argument("--top", type=int, default=30)
    s.add_argument("--bottom", type=int, default=15)
    s.set_defaults(func=cmd_stats)
    s = sub.add_parser("report")
    s.set_defaults(func=cmd_report)
    s = sub.add_parser("sample")
    s.add_argument("--name", required=True)
    s.add_argument("--train", type=int, default=8000)
    s.add_argument("--test", type=int, default=2000)
    s.add_argument("--min-asc", type=int, default=0, help="only runs of this ascension or higher")
    s.add_argument("--cores", type=int, default=6)
    s.add_argument("--min-floor", type=int, default=6,
                   help="only runs that reached this floor (lower: runs abandoned at the start, Neow's deck)")
    s.add_argument("--exclude", default="", help="earlier samples (names in data/act4) whose runs to leave out")
    s.add_argument("--any-start", action="store_true",
                   help="keep unrealistic starts (past REAL_LIMITS: cheats, mods, endless), as h77a-h77e were drawn")
    s.add_argument("--seed-offset", type=int, default=0,
                   help="added to the frames' seeds (a second sample: frames other than the first one's)")
    s.add_argument("--shares", default="", help="the categories' shares instead of CATEGORY_SHARES, e.g. "
                   "heart_won=0.55,heart_lost=0.3,elite_lost=0.15 (only these categories)")
    s.set_defaults(func=cmd_sample)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
