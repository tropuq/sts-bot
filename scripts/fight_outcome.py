"""The fight outcome model (PLAN.md 2.2, 2026-12-04 09:45, the user's idea "starty z symulacji"; docs/todo.md 40): from a
fight's start as the player sees it (the fight judge's row, stsbot.strategy.judge: deck, relics, potions, HP, max HP, act,
room, floor, the burning elite; the encounter only for bosses, which the map shows) a network tells how the present fight
bot ends the fight: P(win), the share of max HP kept at the fight's end (before the healing relics of the battle's exit),
each held potion's chance to be used, and the max HP gained (Feed, Fruit Juice). It only sets up starts: a simulated act
(Game._outcome_fight, GameConfig.fights "judge") gives the next act's starts, and every fight after a start is played.

It learns from scratch from our own games' points (the state on entering each node, data/act2/<set>/parts for act 2 lines,
data/act3/<set>/parts for act 3 lines), only the present bot's games and only the sets' learning parts (h25pe12a, h35xl:
their tests h25pe12at and h35xt stay out). A fight is a MONSTER, ELITE or BOSS node of a line:
- won when the line goes on; lost when the line ends there in a death;
- the HP at the fight's end: for bosses exact (the fight's record: the start's HP minus the HP lost); for hallways and
  elites the next node's HP with the rewards' max HP relics (Strawberry, Pear, Mango) taken off and the battle exit's
  heals undone (Burning Blood, Black Blood, Meat on the Bone, as engine BattleContext::updateRelicsOnExit; the largest
  such HP when several heal to the same, which then heal to the same in the simulation too);
- the max HP gained: the next state's max HP over the start's, the rewards' relics taken off;
- the potions used: a kind's copies held at the start and missing at the next node (rewards add potions, never remove).
Fights in "?" nodes are left out (the point does not say whether the node was a fight).

    python -u scripts/fight_outcome.py build --data fo1 --act2 h25pe12a --act3 h35xl
    python -u scripts/fight_outcome.py build --data fo2 --act1 m1a1-neow,m1a1-mid1 --act2 m1a2-start2 --act2-act3 m1a2-start2
        (--act1: whole games from act 1, data/act1/<set>/parts: their act 1, 2 and 3 lines, the present bot's fights in
        every act a judged rollout plays; docs/todo.md 57)
    python -u scripts/fight_outcome.py train --data fo1 --name fo1a --device cuda
    python -u scripts/fight_outcome.py report --data fo1 --judge data/judge/fo1a/judge.pt

build writes data/judge/<data>/outcome.npz (the judge's rows and the labels) and meta.json (counts per act and room).
train learns every head at once from scratch (cross-entropy of P(win) and E[share kept] as fight_judge.py train, the HP
bins and the gain classes on the wins, the potions held in won fights); the held-out tenth is by start (crc32 of the set
and the start's seed), and the weights of its lowest loss go to data/judge/<name>/judge.pt (log.jsonl, progress.json).
report: per act and room on the held-out fights, predicted against real: P(win), the mean share kept after a win and the
share of wins below 30% of max HP, each potion's use, the max HP gain.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stsbot.strategy import judge as J  # noqa: E402

DATA = ROOT / "data"
ROOMS = {"MONSTER": "hallway", "ELITE": "elite", "BOSS": "boss"}
MAX_HP_RELICS = {"STRAWBERRY": 7, "PEAR": 10, "MANGO": 14}
GAIN_BINS = 11  # max HP gained 0, 1, ..., 9, and 10 or more
HP_BINS = 20


def exit_heal(e: int, mx: int, relics: list) -> int:
    """The HP after the battle's exit from e at the fight's end (engine BattleContext::updateRelicsOnExit: the relics in
    order, GameContext::playerHeal, nothing under Mark of the Bloom)."""
    if "MARK_OF_THE_BLOOM" in relics:
        return e
    h = e
    for r in relics:
        if r == "BURNING_BLOOD":
            h = min(mx, h + 6)
        elif r == "BLACK_BLOOD":
            h = min(mx, h + 12)
        elif r == "MEAT_ON_THE_BONE" and h <= mx // 2:
            h = min(mx, h + 12)
    return h


def fight_end_hp(after: int, mx: int, relics: list) -> int:
    """The largest HP at the fight's end that the battle's exit heals to `after` (the nearest one when none does)."""
    best, gap = 1, None
    for e in range(mx, 0, -1):
        d = abs(exit_heal(e, mx, relics) - after)
        if d == 0:
            return e
        if gap is None or d < gap:
            best, gap = e, d
    return best


def potions_used(before: list, after: list) -> list:
    """Per potion held at the fight's start (in the state's order): 1 when used. A kind's copies missing at the next node
    count as used, the last ones first."""
    left = Counter(after)
    out = []
    for p in before:
        if left[p] > 0:
            left[p] -= 1
            out.append(0)
        else:
            out.append(1)
    return out


def label(st: dict, nxt: dict | None, lost: int | None) -> dict:
    """The labels of one fight from st at its start: nxt the state at the line's next point (None: the line died here),
    lost the HP lost in it by the fight's record (bosses; None: undo the exit's heals from nxt's HP)."""
    if nxt is None:
        return {"won": 0, "share": 0.0, "gain": -1, "used": [-1] * len(st.get("potions") or [])}
    mx = int(st["max_hp"])
    extra = sum(MAX_HP_RELICS.get(r, 0) * n for r, n in (Counter(nxt["relics"]) - Counter(st["relics"])).items())
    m_end = int(nxt["max_hp"]) - extra
    gain = max(0, m_end - mx)
    if lost is not None:
        e = int(st["hp"]) - int(lost)
    else:
        bloom = "MARK_OF_THE_BLOOM" in st["relics"]
        e = fight_end_hp(int(nxt["hp"]) - (0 if bloom else extra), m_end, st["relics"])
    share = min(1.0, max(1, e - gain) / max(1, mx))
    return {"won": 1, "share": share, "gain": min(gain, GAIN_BINS - 1),
            "used": potions_used(st.get("potions") or [], nxt.get("potions") or [])}


def line_fights(points: list, ended_next: dict | None, bosses: list) -> list:
    """(point, next state or None, HP lost or None, the boss's place) for each fight node of one line: points its nodes
    in order, ended_next the state after the last node when the line went on past it (the next act's start), bosses the
    line's boss fights' records [kind, won, HP lost] in order. The boss's place: 1 for an act's boss, 2 for act 3's
    second boss (whose encounter the state does not hold: its "boss" stays the first one, as the engine's
    GameContext::boss), 0 for other fights."""
    out = []
    b = 0
    for i, pt in enumerate(points):
        room = pt.get("room")
        lost = None
        if room == "BOSS":
            rec = bosses[b] if b < len(bosses) else None
            b += 1
            if rec is None:
                continue
            lost = int(rec[2])
        if room not in ROOMS:
            continue
        if i + 1 < len(points):
            nxt = points[i + 1]["state"]
        elif ended_next is not None:
            nxt = ended_next
        else:
            nxt = None  # the line died on this node
        if room == "BOSS" and nxt is None and lost is not None and int(bosses[b - 1][1]):
            continue  # a won boss without the next state (a line cut there): no labels
        out.append((pt, nxt, lost, b if room == "BOSS" else 0))
    return out


def rows_of(path: Path, act_of_file: int):
    """(set row, act, points, state after the last point or None, boss records) of the main lines in one part file: an
    act 2 set's rows hold the act 2 line and its act 3 line; an act 3 set's rows the act 3 line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for p in row.get("playouts") or []:
                if p.get("error"):
                    continue
                if act_of_file == 1:  # a whole game from act 1 (scripts/act1_play.py): its act 1, 2 and 3 lines
                    out = (p.get("out") or []) + [0] * 5
                    bosses = p.get("bosses") or []
                    for act, key, nxt, reached in ((1, "points", "a2", out[0]), (2, "points2", "a3", out[1]),
                                                   (3, "points3", "a4", out[3])):
                        yield (row, act, p.get(key) or [], p.get(nxt) if reached else None,
                               [b for b in bosses if str(b[0]).startswith(f"{act}-")])
                elif act_of_file == 2:
                    out = p.get("out") or [0]
                    yield row, 2, p.get("points") or [], p.get("a3") if out[0] else None, p.get("bosses2") or []
                    o3 = p.get("act3")
                    if out[0] and o3 and not o3.get("error"):
                        out3 = o3.get("out") or [0, 0]
                        yield row, 3, o3.get("points") or [], o3.get("act4") if len(out3) > 1 and out3[1] else None, \
                            o3.get("bosses") or []
                else:
                    out = p.get("out") or [0, 0]
                    yield row, 3, p.get("points") or [], p.get("act4") if len(out) > 1 and out[1] else None, \
                        p.get("bosses") or []


def cmd_build(a):
    import slaythespire as sts
    sets = ([(n, 1, k) for n in a.act1.split(",") if n for k in (1, 2, 3)]
            + [(n, 2, 2) for n in a.act2.split(",") if n] + [(n, 2, 3) for n in a.act2_act3.split(",") if n]
            + [(n, 3, 3) for n in a.act3.split(",") if n])
    from stsbot import bad_data
    bad_data.refuse_simulated(*[DATA / f"act{act}" / name.partition("@")[0] for name, act, _ in sets])  # the model never learns from itself
    items = []
    counts = Counter()
    for si, (spec, act, keep_act) in enumerate(sets):
        name, _, share = spec.partition("@")  # name@0.3: a fixed share of the set's rows (by the row's seed), for RAM
        share = float(share or 1.0)
        files = sorted((DATA / f"act{act}" / name / "parts").glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no part files in data/act{act}/{name}/parts")
        t0 = time.time()
        for fi, path in enumerate(files):
            for row, lact, points, after, bosses in rows_of(path, act):
                if lact != keep_act:
                    continue
                if share < 1.0 and zlib.crc32(f"{name}:{row.get('seed')}:{row.get('v')}".encode()) / 2.0 ** 32 >= share:
                    continue
                group = zlib.crc32(f"{name}:{row.get('seed')}".encode()) / 2.0 ** 32
                for pt, nxt, lost, place in line_fights(points, after, bosses):
                    st = pt["state"]
                    room = ROOMS[pt["room"]]
                    items.append((st, room, bool(pt.get("burning")), label(st, nxt, lost), group, si, lact, place))
                    counts[(lact, room, "won" if nxt is not None else "lost")] += 1
            if (fi + 1) % 500 == 0:
                print(time.strftime("%H:%M:%S"), f"{name}: {fi + 1}/{len(files)} files, {len(items)} fights "
                      f"({time.time() - t0:.0f} s)", flush=True)
    n = len(items)
    rows = J.empty(n)
    won = np.zeros(n, np.float32)
    share = np.zeros(n, np.float32)
    gain = np.full(n, -1, np.int8)
    used = np.full((n, J.MAX_POTS), -1, np.int8)
    group = np.zeros(n, np.float32)
    set_i = np.zeros(n, np.int8)
    act_a = np.zeros(n, np.int8)
    cards = {k: int(v) for k, v in sts.CardId.__members__.items()}
    relics = {k: int(v) for k, v in sts.RelicId.__members__.items()}
    pots = {k: int(v) for k, v in sts.Potion.__members__.items()}
    encs = {k: int(v) for k, v in sts.MonsterEncounter.__members__.items()}
    for i, (st, room, burning, lab, g, si, lact, place) in enumerate(items):
        enc = encs.get(st.get("boss") or "", 0) if place == 1 else 0  # act 3's second boss: unknown (INVALID)
        J.put(rows, i, [(cards[c], up) for c, up in st["deck"]], [relics[r] for r in st["relics"]],
              [pots[p] for p in st.get("potions") or []], lact, room, int(st["floor"]), int(st["hp"]),
              int(st["max_hp"]), burning, enc)
        won[i], share[i], gain[i] = lab["won"], lab["share"], lab["gain"]
        u = lab["used"][:J.MAX_POTS]
        used[i, :len(u)] = u
        group[i], set_i[i], act_a[i] = g, si, lact
    out = DATA / "judge" / a.data
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "outcome.npz", cards=rows.cards, relics=rows.relics, pots=rows.pots, info=rows.info,
                        won=won, share=share, gain=gain, used=used, group=group, set=set_i, act=act_a)
    meta = {"sets": [f"{n}:act{k}" for n, _, k in sets], "n": n,
            "counts": {f"{k[0]}-{k[1]}-{k[2]}": v for k, v in sorted(counts.items())},
            "boss_encounters": dict(Counter(st.get("boss") if it[-1] == 1 else "second" for it in items
                                            for st, room in [it[:2]] if room == "boss"))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    w = won == 1
    print(f"{n} fights: " + ", ".join(f"{k}: {v}" for k, v in meta["counts"].items()))
    print(f"wins: mean share kept {share[w].mean():.3f}, max HP gained in {np.mean(gain[w] > 0):.1%} of wins "
          f"(mean {gain[w].mean():.2f}); potions held in won fights {int((used[w] >= 0).sum())}, used "
          f"{float((used[w] == 1).sum() / max(1, (used[w] >= 0).sum())):.1%}")
    print("boss encounters:", meta["boss_encounters"])


def load(name: str):
    z = np.load(DATA / "judge" / name / "outcome.npz")
    rows = J.Rows(z["cards"], z["relics"], z["pots"], z["info"])
    return rows, {k: z[k] for k in ("won", "share", "gain", "used", "group", "set", "act")}


def losses(net, batch, lab, torch):
    """The mean loss of each head on a batch (tensors): win, kept, hp, pots, gain."""
    import torch.nn.functional as F
    cards, relics, pots, info = batch
    feat = net.features(cards, relics, pots, info)
    y = net.head(feat).float()
    won, share, gain, used = lab
    out = {"win": F.binary_cross_entropy_with_logits(y[:, 0], won),
           "kept": F.binary_cross_entropy_with_logits(y[:, 1], share * won)}
    w = won > 0.5
    if w.any():
        bins = torch.clamp((share[w] * HP_BINS).long(), max=HP_BINS - 1)
        out["hp"] = F.cross_entropy(net.hp_logits(feat[w]), bins)
        out["gain"] = F.cross_entropy(net.gain_head(feat[w]).float(), gain[w].long().clamp(min=0))
        held = pots[w].long()
        known = (used[w] >= 0) & (held != 0)
        if known.any():
            q = net.pot_head(feat[w]).float().gather(1, held)
            out["pots"] = F.binary_cross_entropy_with_logits(q[known], used[w][known].float())
    return out


def cmd_train(a):
    import torch
    torch.manual_seed(a.seed)
    rows, lab = load(a.data)
    val = lab["group"] < a.val
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    dev = torch.device(a.device)
    net = J.make_judge(a.d, a.layers, a.heads, hp_bins=HP_BINS, pot_head=True, gain_bins=GAIN_BINS, enc="boss").to(dev)
    ema = None
    if a.ema:  # an exponential average of the weights, checked and saved instead of the weights themselves
        import copy
        ema = copy.deepcopy(net)
        for q in ema.parameters():
            q.requires_grad_(False)
    to = lambda idx: (tuple(torch.from_numpy(np.ascontiguousarray(x[idx])).to(dev)  # noqa: E731
                            for x in (rows.cards, rows.relics, rows.pots, rows.info)),
                      tuple(torch.from_numpy(np.ascontiguousarray(lab[k][idx])).to(dev) for k in ("won", "share", "gain", "used")))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.05, 1 - s / a.steps))
    out = DATA / "judge" / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    rng = np.random.default_rng(a.seed)
    va = va_idx[rng.permutation(len(va_idx))[:a.val_rows]]
    weights = {"win": 1.0, "kept": 1.0, "hp": a.hp_weight, "pots": a.pot_weight, "gain": a.gain_weight}
    best, best_step, bad, t0 = None, 0, 0, time.time()
    from stsbot.progress import Progress
    prog = Progress(out, a.steps, "steps", name=f"fight outcome model {a.name}")
    for step in range(1, a.steps + 1):
        net.train()
        idx = tr_idx[rng.integers(0, len(tr_idx), a.batch)]
        x, y = to(idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            parts = losses(net, x, y, torch)
        loss = sum(weights[k] * v for k, v in parts.items())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for q, w in zip(ema.parameters(), net.parameters()):
                    q.mul_(a.ema).add_(w.detach(), alpha=1 - a.ema)
        model = ema if ema is not None else net
        if step % a.val_every == 0 or step == a.steps:
            model.eval()
            tot = Counter()
            with torch.no_grad():
                for i in range(0, len(va), 4096):
                    x, y = to(va[i:i + 4096])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        parts = losses(model, x, y, torch)
                    for k, v in parts.items():
                        tot[k] += float(v) * len(x[0])
            v = {k: tot[k] / len(va) for k in tot}
            vl = sum(weights[k] * v[k] for k in v)
            rec = {"step": step, "val": round(vl, 5), **{k: round(x, 5) for k, x in v.items()},
                   "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if best is None or vl < best:
                best, best_step, bad = vl, step, 0
                J.save(model, out / "judge.pt", {"data": a.data, "step": step, "val": vl, **({"ema": a.ema} if ema is not None else {})})
            else:
                bad += 1
            print(time.strftime("%H:%M:%S"), json.dumps(rec), "best" if best_step == step else f"(best {best:.5f} at {best_step})",
                  flush=True)
            if bad >= a.patience:
                break
        prog.step()
    prog.finish()
    print(f"best {best:.5f} at step {best_step}: {out / 'judge.pt'}")


def cmd_report(a):
    rows, lab = load(a.data)
    net = J.load(a.judge, a.device)
    val = lab["group"] < a.val
    idx = np.flatnonzero(val)
    sub = rows.take(idx)
    f = J.predict_outcome(net, sub, a.device)
    won, share, gain, used = (lab[k][idx] for k in ("won", "share", "gain", "used"))
    act, room = sub.info[:, J.ACT], sub.info[:, J.ROOM]
    mid = (np.arange(HP_BINS) + 0.5) / HP_BINS
    lines = [f"held-out fights: {len(idx)} (tenth by start), judge {a.judge}"]
    for ac in sorted(set(act.tolist())):
        for r in range(len(J.ROOMS)):
            m = (act == ac) & (room == r)
            if m.sum() < 30:
                continue
            p = np.clip(f["p"][m], 1e-6, 1 - 1e-6)
            y = won[m]
            ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            c = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            llc = float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))
            w = m & (won == 1)
            hp_pred = f["hp"][w] @ mid
            low_pred = f["hp"][w][:, :int(0.3 * HP_BINS)].sum(1)
            held = sub.pots[w] != 0
            known = held & (used[w] >= 0)
            g_pred = f["gain"][w] @ np.arange(GAIN_BINS)
            lines.append(f"act {ac} {J.ROOMS[r]:7} n {int(m.sum()):6}: P(win) {p.mean():.4f} real {y.mean():.4f}, log loss "
                         f"{ll:.4f} (constant {llc:.4f}); share kept after a win {hp_pred.mean():.3f} real {share[w].mean():.3f}, "
                         f"below 30% {low_pred.mean():.3f} real {np.mean(share[w] < 0.3):.3f}; potions used "
                         f"{f['pots'][w][known].mean() if known.any() else 0:.3f} real {used[w][known].mean() if known.any() else 0:.3f} "
                         f"({int(known.sum())}); max HP gained {g_pred.mean():.2f} real {gain[w].mean():.2f}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--act1", default="", help="act 1 sets (data/act1/<set>/parts), comma-separated: whole games, their "
                                              "act 1, 2 and 3 lines; in every set list name@0.3 keeps that share of the "
                                              "set's rows")
    b.add_argument("--act2", default="", help="act 2 sets (data/act2/<set>/parts), comma-separated: their act 2 lines")
    b.add_argument("--act2-act3", default="", help="act 2 sets whose act 3 lines go in too (h25pe12a's played the "
                                                   "default potion prices, not the present bot's potlogit34f)")
    b.add_argument("--act3", default="", help="act 3 sets (data/act3/<set>/parts), comma-separated: their act 3 lines")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--device", default="cuda")
    t.add_argument("--d", type=int, default=96)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--steps", type=int, default=20_000)
    t.add_argument("--val", type=float, default=0.1, help="the held-out share of the starts")
    t.add_argument("--val-rows", type=int, default=50_000)
    t.add_argument("--val-every", type=int, default=250)
    t.add_argument("--patience", type=int, default=12, help="checks in a row without a new best before stopping")
    t.add_argument("--hp-weight", type=float, default=0.5)
    t.add_argument("--pot-weight", type=float, default=1.0)
    t.add_argument("--gain-weight", type=float, default=0.5)
    t.add_argument("--ema", type=float, default=0.0, help="the decay of an exponential average of the weights (0.995): "
                   "the average is checked and saved (0: the weights themselves)")
    t.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("report")
    r.add_argument("--data", required=True)
    r.add_argument("--judge", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--val", type=float, default=0.1)
    r.add_argument("--out", default="")
    a = ap.parse_args(argv)
    {"build": cmd_build, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
