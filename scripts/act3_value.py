"""B_3, the act 3 campfire network, for learning from the end (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part
11; the user's decision of 2026-11-18 09:14: B_3 without PPO, PPO comes back at the act 3 start network): the chance of
killing the Heart from the state after an option of act 3's last campfire (its boss's start, act judge point "boss"),
learnt on the option lines of scripts/act3_rest.py play, whose playouts fight act 3's bosses and play act 4 for real
(--act4 play), so the targets do not depend on W_4.

The network is the act judge's (stsbot.strategy.act_judge, its first output) on the option's state. --init starts it
from a learnt W_4 (data/act4/models/<name>, scripts/act4_value.py, base none): it already prices cards, relics and HP
against the Heart; --init-judge starts it from a fight judge's trunk (act4_value.init_from_judge: P(win) against the
state's boss); neither: random weights. Target per option: the share of its playouts that beat the Heart (a death in
act 3 counts 0, a playout whose act 4 failed is left out), weighted by their number. Options are split by start (the
person's run, or the generator's seed): --val of the starts are held out, and the weights of the lowest held-out loss
are kept. --pair-weight also learns the differences between the options of one variant (shared playout seeds).

    python -u scripts/act3_value.py train --data h73a,h73aw2 --name b3w1 --init w4hh1 --device cuda
    python -u scripts/act3_value.py eval --name b3w1,b3w2 --test h73at          (several: the mean of their P)
    python -u scripts/act3_value.py eval --name b3w1 --test h73a,h73aw2 --held  (the starts held out in training)

eval reports, over option lines: the network against the playouts (act4_data.accuracy: Brier, and on lines with 2+
playouts the error against the true chance and the share of its variance explained), by option kind and in deciles;
and the campfire's choice: per variant the option the network picks, against resting always, the person's own choice
(where it was among the options) and a random option (not the computed W_4 of the line's w4c: it is taken at the act 4
start the playout itself reached, so it knows how act 3's bosses went), each as the true share of Hearts beaten on the same shared playout seeds, with the paired difference to the network's
choice and its standard error over variants.

    python scripts/act3_value.py act4 --data h73a,h73aw2 --name h73a4

act4 turns the playouts that reached act 4 into act 4 data for W_4 (scripts/act4_value.py --data h73a4): each such
playout's act 4 start state with its real act 4 result (the same bot and value policy as act 4's data), a record of
its own with the act 3 start's seed (so W_4's split keeps one start's records together), kind "a3".

    python -u scripts/act3_value.py v3 --data h35a --name v3a1 --init b3w1 --device cuda           (V_3)
    python -u scripts/act3_value.py v3 --data h35a --name w3a1 --init v3a1 --places start --device cuda  (W_3)
    python scripts/act3_value.py v3eval --name v3a1,v3a2 --test h35a --held --vs v3b1,v3b2

v3 learns V_3, the chance of the Heart from any act 3 place (stsbot.strategy.v3net; the sketch of W_3 and V_3, the
user's decision of 2026-11-18 17:47), on scripts/act3_play.py's playouts: the state on entering each node (its row),
at each act 3 boss fight's start, and with --places start act 3's start with its boss and map hidden (W_3); each row's
target is its playout's Heart. It starts from B_3 (or a V_3; or a W_4), the new inputs at zero, so at first it tells at
every place what B_3 tells. --heads 18: a head per place; 1: one head. v3eval: by place group, and --vs paired.
Option sets (act3_play.py --branch-share, --branch-camp) add each option's first places after it, with its own
Heart (--no-branches: main lines only).

Output: data/act3/models/<name>/net.pt, log.jsonl; eval: report-<test>.txt there; act4: data/act4/<name>/parts/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from act4_data import accuracy, fmt_acc, paired_log_loss  # noqa: E402
from act4_value import MODELS as W4_MODELS, init_from_judge, pair_index  # noqa: E402

DATA = ROOT / "data" / "act3"
MODELS = DATA / "models"
MAP_FLOORS = 15  # stsbot.strategy.builder.MAP_FLOORS: an act's rows; node_chains takes y = MAP_FLOORS for the boss
SUFFIX_POINTS = 2  # act2_play.py's SUFFIX_POINTS: an option line keeps its first places after its node (since 2026-11-23)


def load(names: list) -> list:
    rows = []
    for name in names:
        for p in sorted((DATA / name / "parts").glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    return rows


def outcomes(x: dict) -> list:
    """An option line's playouts as Heart results (1 beaten, 0 not or a death in act 3); a playout that reached act 4
    but whose act 4 failed is left out."""
    out = []
    for p in x["playouts"]:
        if not p[0]:
            out.append(0.0)
        elif len(p) >= 4 and p[3] is not None:
            out.append(float(p[3][0]))
    return out


def start_key(x: dict) -> str:
    h = x.get("human") or {}
    return str(h.get("id") or x["seed"])


def act2_origin(key: str) -> str | None:
    """The act 2 seed a start of ours comes from: 'own:<seed>' (the act 3 of our act 2 playouts, act2_play.py a3data)
    or '<set>:<part>:<seed>:<v>' (act3_play.py ours states and their playouts); None for people's and the generator's
    starts."""
    p = key.split(":")
    if len(p) == 2 and p[0] == "own":
        return p[1]
    if len(p) == 4 and p[2].isdigit():
        return p[2]
    return None


def held_out_origins(names: str) -> set:
    """The act 2 seeds of these act3_play.py state sets' starts (e.g. o3at, our held-out act 3 starts). Every act 3 row
    of ours from one of these act 2 starts shares the act 3 map, the boss and the play seeds with the held-out start's
    playouts (in every round on our act 2 starts o2a), so v3 --exclude-starts leaves it out of training."""
    seeds = set()
    for name in (n for n in names.split(",") if n):
        with open(DATA / name / "states.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = act2_origin(json.loads(line)["id"])
                    if o is not None:
                        seeds.add(o)
    return seeds


def held_mask(rows: list, val: float, seed: int) -> np.ndarray:
    return np.array([zlib.crc32(f"{start_key(x)}:{seed}".encode()) % 1000 < val * 1000 for x in rows])


def encode(rows: list):
    from stsbot.strategy import act_judge as A
    r = A.empty(len(rows))
    for i, x in enumerate(rows):
        A.put_state(r, i, x["state"])
    return r


def prepare(names: str) -> tuple[list, np.ndarray, np.ndarray]:
    rows, y, w = [], [], []
    for x in load(names.split(",")):
        o = outcomes(x)
        if o:
            rows.append(x)
            y.append(float(np.mean(o)))
            w.append(float(len(o)))
    return rows, np.array(y), np.array(w)


def early_stop(prog, a, best_step: int) -> None:
    """The estimate's end: training stops at the best held-out step plus the patience unless the held-out loss gets
    better again (a new best moves it), and at --steps at the latest."""
    stop = min(a.steps, best_step + a.patience)
    prog.set_total(stop, f"early stop: best at {best_step} + {a.patience}" if stop < a.steps else None)


def cmd_train(a):
    import torch

    from stsbot.progress import Progress
    from stsbot.strategy import act_judge as A
    torch.manual_seed(a.seed)
    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out, a.steps, unit="steps", name=a.name)  # held-out checks are part of the pace
    rows, y, w = prepare(a.data)
    held = held_mask(rows, a.val, a.split_seed)
    enc = encode(rows)
    dev = torch.device(a.device)
    tensors = A.to_device(enc, dev)
    ty, tw = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (y, w))
    tr, va = np.where(~held)[0], np.where(held)[0]
    if a.init and a.init_judge:
        raise SystemExit("--init and --init-judge: one start, not both")
    if a.init:  # a learnt W_4 (or an earlier B_3: a name in data/act3/models)
        path = MODELS / a.init / "net.pt" if (MODELS / a.init / "net.pt").exists() else W4_MODELS / a.init / "net.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("base", "none") != "none":
            raise SystemExit(f"--init {path}: learnt with --base {ck.get('base')}, B_3 needs base none")
        net = A.make_act_judge(**ck["cfg"])
        net.load_state_dict(A.upgrade_state(ck["state"]))
    else:
        net = A.make_act_judge(d=a.d, layers=a.layers)
        if a.init_judge:
            init_from_judge(net, a.init_judge)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    pairs_tr = pairs_va = None
    if a.pair_weight > 0:  # pairs: the options of one variant (same seed and person: shared playout seeds)
        for x in rows:
            x.setdefault("bot", None)
            x["seed"] = f"{x['seed']}:{x['v']}"
        pairs_tr, pairs_va = (tuple(torch.as_tensor(v, device=dev, dtype=torch.long if k < 2 else torch.float32)
                                    for k, v in enumerate(pair_index(rows, ix, y, w))) for ix in (tr, va))
        print(time.strftime("%H:%M:%S"), f"pairs: {len(pairs_tr[0])} train, {len(pairs_va[0])} held out", flush=True)
    print(time.strftime("%H:%M:%S"), f"{len(rows)} options ({len(tr)} train, {len(va)} held out; "
          f"{len({start_key(x) for x in rows})} starts), {int(w.sum())} playouts, mean target "
          f"{np.average(y, weights=w):.4f}; init {a.init or a.init_judge or 'random'}", flush=True)

    def loss_on(idx):
        ii = torch.as_tensor(idx, device=dev)
        z = net(*(t[ii] for t in tensors))[:, 0]
        return (torch.nn.functional.binary_cross_entropy_with_logits(z, ty[ii], reduction="none") * tw[ii]).sum() / tw[ii].sum()

    def pair_loss(pairs, sel):
        I, J, D, W = (v[sel] for v in pairs)
        both = torch.cat([I, J])
        pr = torch.sigmoid(net(*(t[both] for t in tensors))[:, 0])
        return (((pr[len(I):] - pr[:len(I)] - D) ** 2) * W).sum(), W.sum()

    def held_loss():
        s = 0.0
        for i in range(0, len(va), 4096):
            part = va[i:i + 4096]
            s += loss_on(part).item() * float(w[part].sum())
        vl = s / max(1e-9, float(w[va].sum()))
        vp = 0.0
        if pairs_va is not None and len(pairs_va[0]):
            ps = pn = 0.0
            for i in range(0, len(pairs_va[0]), 2048):
                a_, b_ = pair_loss(pairs_va, slice(i, i + 2048))
                ps, pn = ps + a_.item(), pn + b_.item()
            vp = ps / max(pn, 1e-9)
        return vl, vp

    net.eval()
    with torch.no_grad():
        vl0, vp0 = held_loss()
    print(time.strftime("%H:%M:%S"), f"step 0: held out {vl0:.5f}" + (f", pairs {vp0:.5f}" if pairs_va is not None else ""),
          flush=True)
    best, best_step, log = vl0 + a.pair_weight * vp0, 0, [{"step": 0, "val": vl0, "val_pairs": vp0}]
    early_stop(prog, a, best_step)
    A.save(net, out / "net.pt", {"base": "none", "data": a.data, "step": 0, "init": a.init, "init_judge": a.init_judge,
                                 "point": "act3_campfire", "val": a.val, "split_seed": a.split_seed})
    rng = np.random.default_rng(a.seed)
    for step in range(1, a.steps + 1):
        net.train()
        loss = loss_on(rng.choice(tr, size=min(a.batch, len(tr)), replace=False))
        if pairs_tr is not None and len(pairs_tr[0]):
            sel = torch.as_tensor(rng.choice(len(pairs_tr[0]), size=min(a.pair_batch, len(pairs_tr[0])), replace=False),
                                  device=dev)
            ps, pn = pair_loss(pairs_tr, sel)
            loss = loss + a.pair_weight * ps / pn
        opt.zero_grad()
        loss.backward()
        opt.step()
        prog.step(1)
        if step % a.val_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                vl, vp = held_loss()
            v = vl + a.pair_weight * vp
            log.append({"step": step, "train": float(loss.item()), "val": vl, "val_pairs": vp})
            if v < best:
                best, best_step = v, step
                early_stop(prog, a, best_step)
                A.save(net, out / "net.pt", {"base": "none", "data": a.data, "step": step, "init": a.init,
                                             "init_judge": a.init_judge, "point": "act3_campfire", "val": a.val,
                                             "split_seed": a.split_seed})
            print(time.strftime("%H:%M:%S"), f"step {step}: train {loss.item():.5f}, held out {vl:.5f}"
                  + (f", pairs {vp:.5f}" if pairs_va is not None else "") + f" (best {best:.5f} at {best_step})", flush=True)
            if step - best_step >= a.patience:
                break
    prog.finish()
    with open(out / "log.jsonl", "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")
    print(time.strftime("%H:%M:%S"), f"done: best held-out loss {best:.5f} at step {best_step} -> {out / 'net.pt'}",
          flush=True)


def predict(names: list, rows: list, device: str) -> np.ndarray:
    import torch

    from stsbot.strategy import act_judge as A
    enc = encode(rows)
    ps = []
    for name in names:
        net = A.load(MODELS / name / "net.pt", device)
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 2048):
                out.append(torch.sigmoid(net(*A.to_device(enc.take(slice(i, i + 2048)), device))[:, 0]).float().cpu().numpy())
        ps.append(np.concatenate(out))
    return np.mean(ps, 0)


def option_card(rows: list, group: list, i: int):
    """The card an option changes ([name, upgrades] before), read from its state's deck against the variant's rest
    option (the deck before the campfire); the option's own label when there is no rest option. Labels of smith
    options before 2026-11-18 20:30 are wrong (act3_rest.changed_card), the states are right."""
    from collections import Counter
    if rows[i]["option"][1] is None:
        return None
    rest = next((j for j in group if rows[j]["option"][0] == "rest"), None)
    if rest is None:
        return rows[i]["option"][1]
    base = Counter(tuple(c) for c in rows[rest]["state"]["deck"])
    mine = Counter(tuple(c) for c in rows[i]["state"]["deck"])
    lost = base - mine
    return list(next(iter(lost))) if lost else rows[i]["option"][1]


def choice_report(rows: list, pred: np.ndarray) -> list:
    """The campfire's choice per variant (the options of one variant share their playout seeds): the true share of
    Hearts beaten by the network's choice and by other rules, and the paired difference to the network's."""
    groups = {}
    for i, x in enumerate(rows):
        groups.setdefault((start_key(x), x["v"]), []).append(i)
    rules = {"the network": [], "rest always": [], "the person's choice": [], "a random option": [],
             "the best option in hindsight": []}
    picks = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        m = {i: float(np.mean(outcomes(rows[i]))) for i in g}
        net_i = max(g, key=lambda i: pred[i])
        kind = rows[net_i]["option"][0]
        picks[kind] = picks.get(kind, 0) + 1
        rest = [i for i in g if rows[i]["option"][0] == "rest"]
        hc = (rows[g[0]].get("human") or {}).get("choice")
        card = None if not hc or hc[1] is None else str(hc[1]).upper().replace(" ", "_").replace("-", "_")
        person = [i for i in g if hc and rows[i]["option"][0].upper() == str(hc[0]).upper()
                  and (option_card(rows, g, i) or [None])[0] == card] if rows[g[0]].get("kind") == "human" else []
        vals = {"the network": m[net_i], "rest always": m[rest[0]] if rest else None,
                "the person's choice": m[person[0]] if person else None, "a random option": float(np.mean(list(m.values()))),
                "the best option in hindsight": max(m.values())}
        for k, v in vals.items():
            rules[k].append((m[net_i], v))
    lines = [f"the campfire's choice on {len(rules['the network'])} variants (true share of Hearts beaten on shared "
             f"playout seeds; difference: the network's choice minus the rule's, its standard error over variants):"]
    for k, xs in rules.items():
        xs = [(a_, b_) for a_, b_ in xs if b_ is not None]
        if not xs:
            continue
        n_, r_ = np.array(xs).T
        d = n_ - r_
        lines.append(f"  {k:30s} {len(xs):5d} variants: {r_.mean():.4f}; the network minus it {d.mean():+.4f} ± "
                     f"{d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan'):.4f}")
    lines.append("  the network picks: " + ", ".join(f"{k} {v}" for k, v in sorted(picks.items(), key=lambda t: -t[1])))
    return lines


def cmd_eval(a):
    names = [x for x in a.name.split(",") if x]
    rows, y, w = prepare(a.test)
    if a.held:  # only the starts the first network held out in training
        import torch
        ck = torch.load(MODELS / names[0] / "net.pt", map_location="cpu", weights_only=False)
        keep = held_mask(rows, ck.get("val", 0.1), ck.get("split_seed", 0))
        rows, y, w = [x for x, k in zip(rows, keep) if k], y[keep], w[keep]
    k = w
    wins = y * w
    pred = predict(names, rows, a.device)
    vs = [x for x in a.vs.split(",") if x]
    kinds = np.array([x["option"][0] for x in rows])
    lines = [f"{a.test}{' (held-out starts)' if a.held else ''}: {len(rows)} options of {len({start_key(x) for x in rows})} "
             f"starts, {int(k.sum())} playouts, {int(round(wins.sum()))} Hearts beaten; networks {a.name}",
             "  " + fmt_acc("all", accuracy(pred, wins, k))]
    if vs:  # the other networks on the same rows, and the paired difference clustered by start
        pv = predict(vs, rows, a.device)
        m, se, n = paired_log_loss(pred, pv, wins, k, [start_key(x) for x in rows])
        lines.append("  " + fmt_acc(f"vs {a.vs}", accuracy(pv, wins, k)))
        lines.append(f"  all: log loss per playout {a.name} minus {a.vs}: {m:+.5f} ± {se:.5f} ({n} starts)")
        qv = np.quantile(pv, np.linspace(0, 1, 11))
        lines.append(f"  deciles of {a.vs} [lo, hi] predicted / real (playouts):")
        for i in range(10):
            sel = (pv >= qv[i]) & ((pv < qv[i + 1]) if i < 9 else (pv <= qv[i + 1]))
            if sel.any():
                lines.append(f"    [{qv[i]:.4f}, {qv[i + 1]:.4f}] {(pv[sel] * k[sel]).sum() / k[sel].sum():.4f} / "
                             f"{wins[sel].sum() / k[sel].sum():.4f} ({int(k[sel].sum())})")
    for kind in sorted(set(kinds)):
        sel = kinds == kind
        if sel.sum() >= 20:
            lines.append("  " + fmt_acc(kind, accuracy(pred[sel], wins[sel], k[sel])))
    qs = np.quantile(pred, np.linspace(0, 1, 11))
    lines.append("  deciles [lo, hi] predicted / real (playouts):")
    for i in range(10):
        sel = (pred >= qs[i]) & ((pred < qs[i + 1]) if i < 9 else (pred <= qs[i + 1]))
        if sel.any():
            lines.append(f"    [{qs[i]:.4f}, {qs[i + 1]:.4f}] {(pred[sel] * k[sel]).sum() / k[sel].sum():.4f} / "
                         f"{wins[sel].sum() / k[sel].sum():.4f} ({int(k[sel].sum())})")
    lines += choice_report(rows, pred)
    text = "\n".join(lines)
    print(text)
    tag = (a.test.replace(",", "+").replace("../", "").replace("/", "_") + ("-held" if a.held else "")
           + (f"-ens{len(names)}" if len(names) > 1 else ""))  # B_2's tests are ../act2/<name>
    (MODELS / names[0] / f"report-{tag}.txt").write_text(text + "\n", encoding="utf-8")


def held_keys(keys, val: float, seed: int) -> np.ndarray:
    return np.array([zlib.crc32(f"{k}:{seed}".encode()) % 1000 < val * 1000 for k in keys], dtype=bool)


def split_keys(keys, by_act2: bool):
    """The keys the held-out split and --data-half hash: with by_act2 (v3 --split-by-act2) every start of ours goes
    by its act 2 seed (act2_origin), so that all the act 3 lines from one act 2 start (the act 3 of the act 2 playouts,
    act3_play.py's replays of its act 3 starts, every variant) stay on one side; they share the act 3 map, the boss
    and, in the replays, the play seeds. People's and the generator's starts keep their own keys."""
    if not by_act2:
        return keys
    return np.array([f"own:{o}" if (o := act2_origin(str(k))) is not None else k for k in keys], dtype=object)


def half_keys(keys, half: int) -> np.ndarray:
    """The starts of one half of the data (--data-half): a hash of the start's key of its own, independent of the
    held-out split, so that two halves of an ensemble learn on disjoint starts and err apart (the double estimator,
    stsbot.strategy.estimate, needs that: 4 networks on the same starts err together, B11)."""
    return np.array([zlib.crc32(f"{k}:half".encode()) % 2 == half for k in keys], dtype=bool)


def v3_places(spec: str) -> set:
    """'rows,boss' (V_3: rows 0-14 and both bosses), 'start' (W_3), 'boss1', 'boss2', 'lo-hi' (rows), comma-separated."""
    from stsbot.strategy import v3net as V
    out = set()
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part == "rows":
            out |= set(range(V.ROWS))
        elif part == "boss":
            out |= {V.BOSS1, V.BOSS2}
        elif part in ("boss1", "boss2", "start"):
            out.add({"boss1": V.BOSS1, "boss2": V.BOSS2, "start": V.START}[part])
        elif "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            out |= set(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def v3_rows(names: list, places: set, camp: list = (), branches: bool = True, with_paths: bool = False,
            pairs: list | None = None, option_pairs: bool = False, row_sets: list | None = None,
            exclude: set | None = None, target: str = 'heart', chains: dict | None = None, aux: list | None = None,
            path_pairs: bool = False, path_pair_state: str = "arrival", pair_only: list | None = None,
            map_chains: bool = False, row_info: list | None = None, twin_kinds: set | None = None,
            row_ok: list | None = None) -> tuple:
    """V_3's and W_3's rows from scripts/act3_play.py's playouts: the state on entering each act 3 node (its row), at
    each act 3 boss fight's start, and the variant's act 3 start (W_3: boss and map hidden), each with its playout's
    Heart (a start: the mean of its playouts, weighted by their number); at the first boss also act3_rest.py's option
    lines (camp: B_3's data). With branches, also the option sets' lines (act3_play.py --branch-share, --branch-camp):
    each option's first places after its node (its points) with that option's Heart, and a campfire option without
    points (sets before 2026-11-19 07:00) as its state at the first boss fight's start. A failed playout or option is
    left out, and so is a place from which the three keys can no longer be held (the policy values it 0 by the game's
    rule). with_paths: each row node's paths (stsbot.strategy.map_paths) from the start's map (scripts/act3_maps.py's
    maps.jsonl; a start without one has none). row_sets: when a list, filled with each row's data set (cmd_v3's
    --set-weight and --val-data). exclude: act 2 seeds (held_out_origins) whose lines are left out. row_ok: when a
    list, filled with each row's keys rule (False: the three keys can no longer be held there, so the policy values the
    place 0 by the game's rule; such rows come in only with chains, for their deaths). Encoded part by part:
    (v3net.Rows, y, w, start keys)."""
    import act3_maps as AM

    from stsbot.strategy import map_paths as MP
    from stsbot.strategy import v3net as V
    from stsbot.strategy import k2cnet as K
    if target != 'heart' or chains is not None or map_chains:
        if branches or camp or V.START in places:
            raise ValueError('act 3 local/chain inputs require --no-branches, rows/bosses and no camp data')
    parts, ys, ws, keys = [], [], [], []
    chain_labels = []
    current_map = None
    maps, cur = {}, {"seed": None, "paths": None}
    if with_paths or map_chains:
        for name in names:
            mp = DATA / name / "maps.jsonl"
            if not mp.exists():
                raise SystemExit(f"{name}: no maps.jsonl (python scripts/act3_maps.py --name {name})")
            with open(mp, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        m = json.loads(line)
                        maps[(name, str(m.get("key", m["seed"])))] = m

    def node_paths(name, seed):
        if not with_paths:
            return None
        if cur["seed"] != (name, seed):
            m = maps.get((name, seed))
            cur["seed"], cur["paths"] = (name, seed), (MP.node_paths(m["rooms"], m["edges"], m.get("burning"))
                                                       if m else None)
        return cur["paths"]

    def flush(buf):
        if buf:
            r = V.Rows(len(buf))
            for i, item in enumerate(buf):
                r.put(i, *item)
            parts.append(r)

    if path_pair_state == "choice" and pair_only is None:
        raise ValueError("v3_rows: path_pair_state 'choice' needs pair_only (the pair rows' indices)")

    def add_points(buf, points, won: float, key, npaths=None, first=None, labels=None, a4: float = float("nan"),
                   only_pair: bool = False):
        nb = 0
        for i, pt in enumerate(points):
            s = pt["state"]
            k = s.get("keys") or {}
            if pt["room"] == "BOSS":
                place = V.BOSS1 if nb == 0 else V.BOSS2
                nb += 1
                ok = all(bool(k.get(c)) for c in ("green", "red", "blue"))
            else:
                place = int(pt["y"])
                ok = V.keys_reachable(k, pt["room"], pt.get("ahead") or {})
            if place in places and (ok or target != 'heart' or chains is not None):
                local = labels[i] if labels is not None else None
                if target != 'heart' and (local is None or local[1][0] < 0):
                    continue
                paths = None if npaths is None or pt["room"] == "BOSS" else npaths.get((int(pt["x"]), int(pt["y"])))
                cinputs = None
                if map_chains:
                    if current_map is None:
                        raise ValueError(f'{key}: chain inputs missing (act 3 map)')
                    nx, ny = (0, place) if pt['room'] == 'BOSS' else (int(pt['x']), int(pt['y']))
                    cinputs = K.encoded_node_chains(current_map, nx, ny, bool(k.get('green')))
                buf.append((s, place, k, pt.get("ahead") or {}, True, True, None if pt["room"] == "BOSS" else pt["room"],
                            paths, cinputs, pt.get("burning")))
                if only_pair:  # a pair's row only: weight 1 for the pairs, 0 in the row loss (the caller zeroes it)
                    pair_only.append(len(ys))
                ys.append(won if target == 'heart' else local[1][0])
                ws.append(1.0)
                keys.append(key)
                if aux is not None:
                    aux.append(a4)
                if chains is not None:
                    chain_labels.append(local)
                if row_info is not None:
                    row_info.append((pt['room'], float(s['hp']) / max(1, s['max_hp']), False))
                if row_ok is not None:
                    row_ok.append(bool(ok))
                if pairs is not None:
                    x_ = -1 if first is not None and first[0][0] == "e" else int(pt.get("x", -1))
                    pairs.append(((*first[0], x_, place), first[1]) if first is not None and i == 0 else None)

    bounds = []  # (data set, its first row)
    dropped = {}  # data set -> lines left out by exclude
    for name, path in [(name, p) for name in names for p in sorted((DATA / name / "parts").glob("*.jsonl"))]:
        if not bounds or bounds[-1][0] != name:
            bounds.append((name, len(ys)))
        buf = []
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                if not line.strip():
                    continue
                x = json.loads(line)
                key = start_key(x)
                origin = (name, path.name, line_no)  # one recorded decision, including its start variant
                if exclude and act2_origin(key) in exclude:
                    dropped[name] = dropped.get(name, 0) + 1
                    continue
                map_key = AM.map_key(x)
                # Previously generated frame maps used seed alone; retain their read compatibility.
                if (name, map_key) not in maps and x.get('map_seed') is None:
                    green_key = f"{int(x['seed'])}:{int(bool((x['state'].get('keys') or {}).get('green')))}"
                    map_key = green_key if (name, green_key) in maps else str(int(x['seed']))
                npaths = node_paths(name, map_key)
                current_map = maps.get((name, map_key))
                good = [q for q in x["playouts"] if not q.get("error") and q.get("out") is not None]
                vx = int(x.get("v", 0))  # --pair-twins: a twin of another kind is in no pair (its start stays)
                paired = not vx or not twin_kinds or any(op[0] in twin_kinds for op in (x.get("ops") or ()))
                if V.START in places and good and at_act_start(x["state"], 3):
                    won = [float(q["out"][2]) for q in good]
                    buf.append((x["state"], V.START, x["state"]["keys"], None, False, False))
                    ys.append(float(np.mean(won)))
                    ws.append(float(len(won)))
                    keys.append(key)
                    if aux is not None:
                        aux.append(float(np.mean([float(q["out"][1]) for q in good])))
                    if pairs is not None:
                        pairs.append((("start", name, key), vx) if paired else None)
                for kk, q in enumerate(x["playouts"]):
                    if q.get("error") or q.get("out") is None:
                        continue
                    labels = None
                    if target != 'heart' or chains is not None:
                        if q.get('sim'):
                            continue
                        survived = K.act3_survived(q)
                        labels = K.chain_targets(q.get('points') or [], survived is True, complete=survived is not None)
                    add_points(buf, q.get("points") or (), float(q["out"][2]), key, npaths,
                               (("p0", name, key, kk), vx) if paired else None, labels, float(q["out"][1]))
                    if (target != 'heart' or chains is not None) and branches:
                        raise ValueError('act 3 local labels currently require --no-branches (censored suffixes)')
                    if not branches:
                        continue
                    for bname in ("branch", "camp_branch"):
                        opts_ = (q.get(bname) or {}).get("options") or ()
                        anchor = next((j for j, o in enumerate(opts_) if (o.get("option") or [None])[0] == "rest"), 0)
                        # --pair-kinds paths (act 3, 2026-12-11): a path option set's options on its seed, each at its own
                        # node (its first point; the options of one decision share the row), paired with the first option
                        is_path = path_pairs and bname == "branch" and (q.get(bname) or {}).get("kind") == "path"
                        for j, o in enumerate(opts_):
                            if o.get("out") is None:
                                continue
                            pts = o.get("points")
                            if pts is None and bname == "camp_branch":
                                pts = [{"room": "BOSS", "state": o["state"], "ahead": {}}]
                            first = ((("o", *origin, kk, bname), 0 if j == anchor else j + 1) if option_pairs else None)
                            if is_path:
                                first = (("e", *origin, kk), 0 if j == anchor else j + 1)
                                p0 = (pts or [None])[0]
                                pre = (q.get(bname) or {}).get("state")
                                if path_pair_state == "choice" and p0 and p0.get("room") != "BOSS" and pre:
                                    # --path-pair-state choice (GPT Astra's audit 2026-12-12): the pair as the policy
                                    # values the options, the state before the choice at each option's node; a row of
                                    # the pairs only, so the ordinary rows stay as they are
                                    add_points(buf, [dict(p0, state=pre)], float(o["out"][2]), key, npaths, first,
                                               a4=float(o["out"][1]), only_pair=True)
                                    first = None
                            add_points(buf, pts or (), float(o["out"][2]), key, npaths, first, a4=float(o["out"][1]))
        flush(buf)
    if V.BOSS1 in places:
        for name in camp:
            bounds.append((name, len(ys)))
            buf = []
            for x in load([name]):
                o = outcomes(x)
                if o and exclude and act2_origin(start_key(x)) in exclude:
                    dropped[name] = dropped.get(name, 0) + 1
                    continue
                if o:
                    buf.append((x["state"], V.BOSS1, x["state"].get("keys") or {}, {}, True, True))
                    ys.append(float(np.mean(o)))
                    ws.append(float(len(o)))
                    keys.append(start_key(x))
                    if aux is not None:
                        aux.append(float("nan"))  # the campfire sets keep the Heart only
                    if pairs is not None:
                        pairs.append(None)
            flush(buf)
    if exclude is not None:
        print(time.strftime("%H:%M:%S"), f"--exclude-starts: {len(exclude)} act 2 seeds; lines left out: "
              + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "none"), flush=True)
    if row_sets is not None:  # each row's data set: a set's rows are contiguous, from its first row to the next set's
        ends = [b for _, b in bounds[1:]] + [len(ys)]
        for (name, b), e in zip(bounds, ends):
            row_sets.extend([name] * (e - b))
        assert len(row_sets) == len(ys), (len(row_sets), len(ys))
    if chains is not None:
        chains.update(K.chain_arrays(chain_labels))
        assert len(chain_labels) == len(ys)
    if aux is not None:
        assert len(aux) == len(ys), (len(aux), len(ys))
    return V.concat(parts), np.array(ys), np.array(ws), np.array(keys)


def _act2_map(x: dict, cache: dict):
    """The act 2 map of a line of our own start (human id 'own:<seed>'), as act3_play.own_start builds it (the game's
    seed, the burning elite unless the run held the emerald key at act 2's start), checked against the nodes and rooms
    ahead its main playouts entered: (map, reach memo), or None for people's and the generator's starts or a map that
    does not agree."""
    import slaythespire as sts

    from stsbot.strategy.act2_policy import ahead_counts
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import map_reach
    h = x.get("human") or {}
    hid = str(h.get("id") or "")
    if not hid.startswith("own:"):
        return None
    green = bool((h.get("keys_run") or {}).get("green"))
    k = (hid, green)
    if k not in cache:
        m, memo = sts.SpireMap(int(hid.split(":")[1]), 1, 2, not green), {}
        ok = True
        for q in x.get("playouts") or ():
            for pt in q.get("points") or ():
                if pt.get("room") == "BOSS":
                    continue
                px, py = int(pt["x"]), int(pt["y"])
                if room_name(m, px, py) != pt["room"]:
                    ok = False
                elif pt.get("ahead"):
                    g = bool((pt["state"].get("keys") or {}).get("green"))
                    got = ahead_counts(m, map_reach(m, px, py, memo) - {(px, py)}, g)
                    ok = ok and all(int(got.get(kk, 0)) == int(v) for kk, v in pt["ahead"].items())
        cache[k] = (m, memo) if ok else None
    return cache[k]


def _line_map_memo(x: dict, cache: dict):
    """The act 2 map and reach memo of any line, for _option_entry and K_2c's chains: our own starts as _act2_map;
    people's and the generator's starts on their frame (act2_play._frame: a generator game at act 2's start, seed
    x['seed'] plus 10 000 000 for each retry, with or without the burning elite), the first candidate that agrees with
    every node and the rooms ahead the line's main playouts entered. (map, memo), or None."""
    import slaythespire as sts

    from stsbot.strategy.act2_policy import ahead_counts
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import map_reach
    hid = str((x.get("human") or {}).get("id") or "")
    if hid.startswith("own:"):
        return _act2_map(x, cache)
    k = ("frame", int(x.get("seed", -1)))
    if k not in cache:
        pts = [pt for q in x.get("playouts") or () for pt in q.get("points") or () if pt.get("room") != "BOSS"]
        found = None
        for t in range(12):
            for burning in (True, False):
                m, memo = sts.SpireMap(int(x["seed"]) + t * 10_000_000, 1, 2, burning), {}
                ok = bool(pts)
                for pt in pts:
                    px, py = int(pt["x"]), int(pt["y"])
                    if room_name(m, px, py) != pt["room"]:
                        ok = False
                        break
                    if pt.get("ahead"):
                        g = bool((pt["state"].get("keys") or {}).get("green"))
                        got = ahead_counts(m, map_reach(m, px, py, memo) - {(px, py)}, g)
                        if not all(int(got.get(kk, 0)) == int(v) for kk, v in pt["ahead"].items()):
                            ok = False
                            break
                if ok:
                    found = (m, memo)
                    break
            if found is not None:
                break
        cache[k] = found
    return cache[k]


def _line_map(x: dict, cache: dict):
    """The act 2 map of any line, for K_2c's chains (v2_rows map_chains)."""
    mm = _line_map_memo(x, cache)
    return None if mm is None else mm[0]


def _act1_map(x: dict, cache: dict):
    """Rebuild only a map consistent with recorded act 1 nodes, public room counts and burning flags.

    Human frames can retry seed + 10_000_000; gen/own try once and Neow uses its seed.
    Ambiguous candidates are usable only when every recorded node has identical chain inputs, or when an earlier line of
    the same start (its twins share the map) fitted one retry alone: then that retry.
    No encounter, reward or draw RNG is inspected.
    """
    import slaythespire as sts
    from stsbot.strategy import k2cnet as K
    from stsbot.strategy.act2_policy import ahead_counts
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import burning_elite, map_reach
    points = []
    for q in x.get("playouts") or ():
        points.extend(q.get("points") or ())
        for name in ("branch", "camp_branch"):
            for option in (q.get(name) or {}).get("options") or ():
                for line in option.get("points") or ():
                    points.extend(line)
    evidence = []
    for pt in points:
        if pt["room"] == "BOSS":
            continue
        green = bool((pt.get("state", {}).get("keys") or {}).get("green"))
        evidence.append((int(pt["x"]), int(pt["y"]), str(pt["room"]), green,
                         tuple(sorted((k, int(v)) for k, v in (pt.get("ahead") or {}).items() if not k.startswith("_"))),
                         pt.get("burning")))
    evidence = tuple(sorted(set(evidence), key=repr))
    seed = int(x["seed"])
    key = ("act1", seed, x.get("start"), evidence)
    if key in cache:
        return cache[key]
    found = None
    if not evidence:
        cache[key] = None
        return None
    tries = 12 if x.get("start") == "human" else 1
    start = ("act1-start", seed, x.get("start"))  # the retry that rebuilt this start's map on one of its lines
    cands = []
    for retry in range(tries):
        fseed = seed + retry * 10_000_000
        mk = ("act1-map", fseed)
        m = cache.get(mk)
        if m is None:
            m = sts.SpireMap(fseed, 1, 1, True)
        memo = {}
        burn = burning_elite(m, 0)
        matches = True
        for nx, ny, room, green, ahead, flag in evidence:
            if not (0 <= nx < 7 and 0 <= ny < 15) or room_name(m, nx, ny) != room:
                matches = False
                break
            if flag is not None and bool(flag) != bool(not green and burn == (nx, ny)):
                matches = False
                break
            got = ahead_counts(m, map_reach(m, nx, ny, memo) - {(nx, ny)}, green)
            if any(int(got.get(k, 0)) != v for k, v in ahead):
                matches = False
                break
        if not matches:
            continue
        cands.append((retry, m, tuple(K.node_chains(m, nx, ny, green).tobytes() for nx, ny, _, green, _, _ in evidence)))
    if len({c[2] for c in cands}) > 1:
        # a twin line with few nodes can fit two human retries; the start's twins share one map, so the retry an
        # earlier line of the start settled alone decides (2026-12-13: seed 34064405 in m1a1-mid1, retries 0 and 5)
        cands = [c for c in cands if c[0] == cache.get(start)]
        if not cands:
            cache[key] = None
            return None
    elif len(cands) == 1:
        cache[start] = cands[0][0]
    for retry, m, _ in cands:
        found = m
        cache[("act1-map", seed + retry * 10_000_000)] = m
    cache[key] = found
    return found


def _option_entry(x: dict, o: dict, cache: dict) -> dict | None:
    """A path option's own node as a point (the state on entering it, before its room; act2_play.py's label 'node x,y
    room' names the node): the row the policy valued, which sets before 2026-11-26 did not record (v3 --option-entries).
    None when the line's act 2 map cannot be rebuilt or the node is not a row node."""
    import re

    from stsbot.strategy.act2_policy import ahead_counts
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import burning_elite, map_reach
    mt = re.match(r"node (\d+),(\d+) (\w+)", str(o.get("label") or ""))
    if not mt or o.get("state") is None or int(mt[2]) > 14:
        return None
    mm = _line_map_memo(x, cache)
    if mm is None:
        return None
    m, memo = mm
    nx, ny = int(mt[1]), int(mt[2])
    room = room_name(m, nx, ny)
    if room.lower() != mt[3].lower():
        return None
    s = o["state"]
    green = bool((s.get("keys") or {}).get("green"))
    return {"x": nx, "y": ny, "room": room, "state": s,
            "ahead": ahead_counts(m, map_reach(m, nx, ny, memo) - {(nx, ny)}, green),
            "burning": bool(not green and burning_elite(m, 0) == (nx, ny))}


def v2_rows(names: list, places: set, branches: bool = True, pairs: list | None = None, option_pairs: bool = False,
            row_sets: list | None = None, option_entries: bool = False, path_pairs: bool = False,
            row_info: list | None = None, target: str = "heart", chains: dict | None = None,
            map_chains: bool = False, act: int = 2, with_paths: bool = False, twin_kinds: set | None = None,
            boot: dict | None = None) -> tuple:
    """V_2's and W_2's rows (act 2; the same network as V_3, stsbot.strategy.v3net, on act 2's places) from
    scripts/act2_play.py's playouts (data/act2/<name>/parts): the state on entering each act 2 node (its row) and at act
    2's boss fight's start (place "boss 1"), each with its playout's real result to the game's end (beat the Heart: out[3];
    the user's rule of 2026-11-17 17:55, never the next network's forecast), and the variant's act 2 start (W_2: boss
    and map hidden; the mean of its playouts, weighted by their number). No key rule: every key can still be taken in
    act 3. A failed playout is left out. With branches, also the option sets' lines (act2_play.py --branch-share,
    --branch-camp): each option's first act 2 places after its decision's node on each of its seeds, with that seed's
    Heart (a failed option line is left out). pairs: when a list, filled row by row with (pair key, variant) or None for
    cmd_v3's pair loss: a variant's start row, and the first act 2 place of each of its main playouts (the variants of a
    start share playout seeds, so twin minus start is a paired difference). option_pairs: also each option set's options
    on one seed paired with the set's rest (else its first option) at their first place, entered at the same node
    (the user's decision of 2026-11-24 14:32: what the networks get wrong at the campfire is the difference between
    options of one state). row_sets: when a list, filled with each row's data set (as v3_rows). option_entries (v3
    --option-entries): also each path option's own node, the state on entering it, with each seed's Heart (0 for a line
    that died there), rebuilt from its label and the act 2 map of our own starts where the set did not record it (before
    2026-11-26 a path option's node gave no row, and a death there none at all). path_pairs (v3 --pair-kinds paths, with
    option_entries): each path option set's options on one seed paired with its first option at their own nodes (the
    state on entering each, Heart 0 for a line that died there), the decision's price itself; option_pairs meet only
    where two lines enter the same later node, so a death in the elite never made a pair. row_info: when a list, filled
    with each row's (room entered or None at act 2's start, HP as a share of max HP, whether it is a path option's own
    node) for v3 --focus. target (v3 --target): "heart" (the game's Heart), or a near-term result of each row's own
    line: "death0" (the line died on this node, i.e. in its fight or room), "death4" (it died on this node or one of the
    next three); a line that did not reach act 3 died on its last point, and act 2's start rows are left out. chains: when a
    dict, filled with K_2c's chain targets of every row (k2cnet.chain_targets on the row's whole line: rooms, hz, hp
    arrays [n, 4]; act 2's start rows get none). map_chains: each row's Rows.chains, the chains of four nodes from its
    node on the line's act 2 map (_line_map, k2cnet.node_chains), for V_2 with K_2c inside; rows of a line whose map
    is not found get none. act 1 (v3 --act 1, V_1; the user's decision of 2026-12-04 16:17): the same rows from
    scripts/act1_play.py's playouts (data/act1/<name>/parts, the same form; out is [reached act 2, act 3, act 3's last
    campfire, act 4, beat the Heart], so the Heart is out[-1] in both). boot (v3 --boot-w, act 2 only): when a dict, filled
    with "rows" (per row: None, or the (reached act 3, index in "states" or -1) of the playouts its target averages) and
    "states" (each playout's act 3 start, a3), for a target that mixes in W_3 there (cmd_v3); option lines get None.
    (v3net.Rows, y, w, start keys)."""
    from stsbot.strategy import k2cnet as K
    from stsbot.strategy import v3net as V
    parts, ys, ws, keys = [], [], [], []
    ch_items = [] if chains is not None else None
    cur = {"map": None, "burn": None}  # the act 2 map and burning elite of the line being read (map_chains / K_2c)
    mcache, ncache, pcache, mstat = {}, {}, {}, {"rows": 0, "without": 0}
    bounds = []  # (data set, its first row)
    from stsbot.strategy import map_paths as MP
    from stsbot.strategy.builder import burning_elite

    def node_paths(pt):
        if not with_paths or pt.get("room") == "BOSS":
            return None
        m = cur["map"]
        if m is None or pt.get("x") is None or pt.get("y") is None:
            return None
        k = id(m)
        if k not in pcache:
            pcache[k] = MP.engine_paths(m)
        return pcache[k].get((int(pt["x"]), int(pt["y"])))

    def pt_burning(pt):
        if pt.get("burning") is not None:
            return bool(pt["burning"])
        if cur["burn"] is not None and pt.get("room") == "ELITE":
            green = bool((pt.get("state", {}).get("keys") or {}).get("green"))
            if not green and pt.get("x") is not None and pt.get("y") is not None:
                return (int(pt["x"]), int(pt["y"])) == cur["burn"]
            return False
        return None

    def node_chain(pt):
        """The chains of four nodes from this point's node on the current line's map (shared per node), or None."""
        m = cur["map"]
        if act == 1 and pt["room"] == "BOSS":
            return np.array([[K.ROOM_CODES["BOSS"], 0, 0, 0]], dtype=np.int8)
        if m is None:
            return None
        green = bool((pt["state"].get("keys") or {}).get("green"))
        nx, ny = (0, MAP_FLOORS) if pt["room"] == "BOSS" else (int(pt["x"]), int(pt["y"]))
        k = (id(m), nx, ny, green)
        if k not in ncache:
            ncache[k] = K.node_chains(m, nx, ny, green)
        return ncache[k]
    root = ROOT / "data" / f"act{act}"
    maps, entries = {}, {"added": 0, "had": 0, "no map": 0}

    def near(points: list, out: list, complete: bool = True) -> list:
        """--target: each point's near-term result on its own line (out[0]: the line reached act 3). complete=False: an
        option line cut after its first places (act2_play.py SUFFIX_POINTS) that went on, so a death after them is not
        on its last recorded point: those targets are None (the row is left out). Before 2026-11-27 10:30 such a death
        counted on the last recorded point (K_2 k2d0 and k2d4 learnt that way)."""
        n, died = len(points), not bool(out[0])
        if target == "death0":
            if died and not complete:
                return [0.0] * (n - 1) + [None]
            return [1.0 if died and i == n - 1 else 0.0 for i in range(n)]
        if target == "death4":
            if died and not complete:  # the death is at the last recorded point or later: within 4 of every one
                return [None] * n
            return [1.0 if died and n - 1 - i < 4 else 0.0 for i in range(n)]
        return [float(out[-1])] * n

    def cut(o: dict, pts: list) -> bool:
        """Whether an option line's recorded places were cut (act2_play.suffix2 keeps SUFFIX_POINTS places after the
        option's own node, and since 2026-11-26 a path option's own node first)."""
        import re
        mt = re.match(r"node (\d+),(\d+) (\w+)", str(o.get("label") or ""))
        own = bool(mt and pts and pts[0].get("room") != "BOSS" and int(pts[0].get("y", -1)) == int(mt[2]))
        return len(pts) >= SUFFIX_POINTS + int(own)

    def add(buf, points, won, key, first=None, entry=False, ch=None, bt=None):
        for i, pt in enumerate(points):
            room = pt["room"]
            place = V.BOSS1 if room == "BOSS" else int(pt["y"])
            if place not in places or (isinstance(won, list) and won[i] is None):  # None: no near-term target
                continue
            s = pt["state"]
            ib = pt_burning(pt)
            np_ = node_paths(pt) if with_paths else None
            if map_chains:
                nc = node_chain(pt)
                mstat["rows"] += 1
                mstat["without"] += nc is None
                buf.append((s, place, s.get("keys") or {}, pt.get("ahead") or {}, True, True,
                            None if room == "BOSS" else room, np_, nc, ib))
            else:
                buf.append((s, place, s.get("keys") or {}, pt.get("ahead") or {}, True, True,
                            None if room == "BOSS" else room, np_, None, ib))
            ys.append(won[i] if isinstance(won, list) else won)
            ws.append(1.0)
            keys.append(key)
            if boot is not None:
                boot["rows"].append(bt)
            if ch_items is not None:
                ch_items.append(ch[i] if ch is not None else K.NO_CHAIN)
            if row_info is not None:  # entry: the first point is a path option's own node
                row_info.append((room, float(s.get("hp") or 0) / max(1.0, float(s.get("max_hp") or 1)), entry and i == 0))
            if pairs is not None:  # a path option's pair ("e") leaves the node's x out: each option has its own node
                x_ = -1 if first is not None and first[0][0] == "e" else int(pt.get("x", -1))
                pairs.append(((*first[0], x_, place), first[1]) if first is not None and i == 0 else None)

    for name in names:
        bounds.append((name, len(ys)))
        for path in sorted((root / name / "parts").glob("*.jsonl")):
            buf = []
            with open(path, encoding="utf-8") as f:
                for line_no, line in enumerate(f):
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    key = start_key(x)
                    origin = (name, path.name, line_no)  # one recorded decision, including its start variant
                    if map_chains or with_paths or ch_items is not None:
                        cur["map"] = (_line_map(x, mcache) if act == 2 else
                                      _act1_map(x, mcache) if (map_chains or with_paths) else None)
                        cur["burn"] = None if cur["map"] is None else burning_elite(cur["map"], 0)
                    good = [q for q in x["playouts"] if not q.get("error") and q.get("out") is not None]
                    vx = int(x.get("v", 0))  # --pair-twins: a twin of another kind is in no pair (its start stays)
                    paired = not vx or not twin_kinds or any(op[0] in twin_kinds for op in (x.get("ops") or ()))
                    bpl = {}  # boot: playout number -> (reached act 3, index of its a3 in boot["states"] or -1)
                    if boot is not None:
                        for k, q in enumerate(x["playouts"]):
                            if q.get("error") or q.get("out") is None:
                                continue
                            idx = -1
                            if bool(q["out"][0]) and q.get("a3") is not None:
                                idx = len(boot["states"])
                                boot["states"].append(q["a3"])
                            bpl[k] = (bool(q["out"][0]), idx)
                    if V.START in places and good and target == "heart" and at_act_start(x["state"], act):
                        won = [float(q["out"][-1]) for q in good]
                        buf.append((x["state"], V.START, x["state"].get("keys") or {}, None, False, False))
                        ys.append(float(np.mean(won)))
                        ws.append(float(len(won)))
                        keys.append(key)
                        if boot is not None:
                            boot["rows"].append([bpl[k] for k, q in enumerate(x["playouts"]) if k in bpl])
                        if ch_items is not None:
                            ch_items.append(K.NO_CHAIN)
                        if pairs is not None:
                            pairs.append((("start", name, key), vx) if paired else None)
                        if row_info is not None:
                            s0 = x["state"]
                            row_info.append((None, float(s0.get("hp") or 0) / max(1.0, float(s0.get("max_hp") or 1)), False))
                    for k, q in enumerate(x["playouts"]):
                        if q.get("error") or q.get("out") is None:
                            continue
                        pts0 = list(q.get("points") or ())
                        ch0 = K.chain_targets(pts0, bool(q["out"][0]), burning=cur["burn"]) if ch_items is not None else None
                        add(buf, pts0, near(pts0, q["out"]), key, (("p0", name, key, k), vx) if paired else None, ch=ch0,
                            bt=[bpl[k]] if boot is not None else None)
                        if not branches:
                            continue
                        for bname in ("branch", "camp_branch"):
                            opts_ = (q.get(bname) or {}).get("options") or ()
                            anchor = next((j for j, o in enumerate(opts_) if (o.get("option") or [None])[0] == "rest"), 0)
                            is_path = option_entries and bname == "branch" and (q.get(bname) or {}).get("kind") == "path"
                            for j, o in enumerate(opts_):
                                mt = re.match(r"node (\d+),(\d+) (\w+)", str(o.get("label") or "")) if is_path else None
                                ey = int(mt[2]) if mt and int(mt[2]) <= 14 else None
                                ent, ent_tried = None, False
                                for s_, (res, pts) in enumerate(zip(o.get("out") or (), o.get("points") or ())):
                                    if res is not None:
                                        v_ = 0 if j == anchor else j + 1
                                        first = (("o", *origin, k, bname, s_), v_) if option_pairs else None
                                        had, pts = False, list(pts or ())
                                        full = not cut(o, pts)
                                        if ey is not None and pts and pts[0].get("room") != "BOSS" and int(pts[0].get("y", -1)) == ey:
                                            entries["had"] += 1  # recorded by act2_play since 2026-11-26
                                            had = True
                                            if path_pairs:  # the pair at the option's own node
                                                first = (("e", *origin, k, s_), v_)
                                        elif ey is not None:
                                            if not ent_tried:
                                                ent_tried = True
                                                ent = _option_entry(x, o, maps)
                                                if ent is None:
                                                    entries["no map"] += 1
                                            if ent is not None:  # the rebuilt entry heads the line (a death there is its last point)
                                                efirst = (("e", *origin, k, s_), v_) if path_pairs else None
                                                t = near([ent] + pts, res, full)
                                                chf = (K.chain_targets([ent] + pts, bool(res[0]), full, burning=cur["burn"])
                                                       if ch_items is not None else None)
                                                add(buf, [ent], t[:1], key, efirst, entry=True, ch=chf[:1] if chf else None)
                                                entries["added"] += 1
                                                add(buf, pts, t[1:], key, first, ch=chf[1:] if chf else None)
                                                continue
                                        chl = K.chain_targets(pts, bool(res[0]), full, burning=cur["burn"]) if ch_items is not None else None
                                        add(buf, pts, near(pts, res, full), key, first, entry=had, ch=chl)
            if buf:
                r = V.Rows(len(buf))
                for i, item in enumerate(buf):
                    r.put(i, *item)
                parts.append(r)
    if boot is not None:
        assert len(boot["rows"]) == len(ys), (len(boot["rows"]), len(ys))
    if ch_items is not None:
        assert len(ch_items) == len(ys), (len(ch_items), len(ys))
        chains.update(K.chain_arrays(ch_items))
    if map_chains:
        if act == 1 and mstat["without"]:
            raise ValueError(f"act 1 chain inputs missing on {mstat['without']} rows; repair map reconstruction")
        print(time.strftime("%H:%M:%S"), f"map chains: {mstat['rows'] - mstat['without']} of {mstat['rows']} rows (a line "
              f"whose map was not found has none), {len(ncache)} distinct nodes", flush=True)
    if option_entries:
        print(time.strftime("%H:%M:%S"), f"--option-entries: {entries['added']} path option entry rows added, "
              f"{entries['had']} recorded, {entries['no map']} options without a map", flush=True)
    if row_sets is not None:  # each row's data set: a set's rows are contiguous, from its first row to the next set's
        ends = [b for _, b in bounds[1:]] + [len(ys)]
        for (name, b), e in zip(bounds, ends):
            row_sets.extend([name] * (e - b))
        assert len(row_sets) == len(ys), (len(row_sets), len(ys))
    return V.concat(parts), np.array(ys), np.array(ws), np.array(keys)


CACHE = DATA / "cache"  # v2_rows_cached's files
CACHE_VERSION = 4  # bump when v2_rows changes what it builds from the same files (4: relic counter tokens)
# The floor of a state at its act's start (place START: W_3 for act 3, W_2 for act 2). A line that starts later in the
# act (the loop's mid2/mid3 starts, floors 21-28 and 35-46) is no act start: until 2026-12-10 it went into START too,
# which pulled the loop's W heads down (v3m1a's START predicted 53% on act 3 starts that won 61%) and let START's
# loss lead the early stopping (Gemini 4 Neon's audit of 2026-12-10, 2.1).
ACT_START_FLOOR = {2: 17, 3: 34}


def at_act_start(state: dict, act: int) -> bool:
    """Whether a line's state is at its act's start (no floor: people's and older starts, which are)."""
    f = (state or {}).get("floor")
    return f is None or act not in ACT_START_FLOOR or int(f) <= ACT_START_FLOOR[act]
CACHE_KEEP = 3  # the newest (or last read) cache files kept; each is about 0.5 KB a row (2.5-3.5 GB for V_2's data)


def _parts_files(names: list, act: int = 2) -> list:
    """The act 2 (act 1) data sets' part files with their size and time: a cache made from other files does not count."""
    out = []
    for name in names:
        for p in sorted((ROOT / "data" / f"act{act}" / name / "parts").glob("*.jsonl")):
            st = p.stat()
            out.append([name, p.name, st.st_size, st.st_mtime_ns])
    return out


def v2_rows_cached(names: list, places: set, branches: bool = True, pairs: list | None = None,
                   option_pairs: bool = False, row_sets: list | None = None, option_entries: bool = False,
                   path_pairs: bool = False, row_info: list | None = None, target: str = "heart",
                   chains: dict | None = None, map_chains: bool = False, act: int = 2,
                   with_paths: bool = False, twin_kinds: set | None = None, boot: dict | None = None) -> tuple:
    """v2_rows through a file in data/act3/cache: the first training on a set of data builds its rows (V_2's 26 sets:
    17-23 minutes) and saves them, the next ones (the ensemble's other nets, other --focus, --set-weight, --val-data or
    --seed) read them in seconds. The file belongs to the data sets' part files as they are (names, sizes, times) and
    to the arguments that change the rows; row_info is always built and kept, so --focus or not share a file."""
    import hashlib
    import os
    import pickle

    from stsbot.strategy import v3net as V
    spec = {"version": CACHE_VERSION, "names": list(names), "places": sorted(int(p) for p in places),
            "branches": bool(branches), "pairs": pairs is not None, "option_pairs": bool(option_pairs),
            "option_entries": bool(option_entries), "path_pairs": bool(path_pairs), "target": target,
            "files": _parts_files(names, act)}
    if act != 2:  # act 1's rows (only then in the spec: act 2's cache files stay valid)
        spec["act"] = act
    if option_pairs or path_pairs:
        spec["option_pair_version"] = 2  # earlier keys mixed independent decisions of different start variants
    if chains is not None:  # K_2c's chain targets too (only then in the spec: the files of other runs stay valid)
        spec["chains"] = True
    if map_chains:  # each row's chains on the map, for V_2 with K_2c (likewise)
        spec["map_chains"] = True
        if act == 1:
            spec["act1_map_version"] = 1
    if with_paths:
        spec["with_paths"] = True
    if V.START in places:  # START rows only from act starts (2026-12-10): only these files change
        spec["start_rows"] = "act_start_only"
    if twin_kinds and pairs is not None:  # --pair-twins (2026-12-10: acts 1-2 ignored it before)
        spec["pair_twins"] = sorted(twin_kinds)
    if boot is not None:  # --boot-w: each row's playouts' act 3 starts too (only then in the spec)
        spec["boot"] = 1
    path = CACHE / f"v2rows-{hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]}.pkl"
    c = None
    if path.exists():
        t0 = time.time()
        try:
            with open(path, "rb") as f:
                c = pickle.load(f)
            if c.get("spec") != spec:
                c = None
            else:
                os.utime(path)  # the last read keeps it among the CACHE_KEEP newest
                print(time.strftime("%H:%M:%S"), f"rows from the cache {path} ({len(c['y'])} rows, {time.time() - t0:.0f} s)",
                      flush=True)
        except Exception as e:  # a broken file: build the rows again
            print(time.strftime("%H:%M:%S"), f"cache {path} not read ({e!r}); building the rows", flush=True)
            c = None
    if c is None:
        info, sets, pk = [], [], ([] if pairs is not None else None)
        ch = {} if chains is not None else None
        bt = {"rows": [], "states": []} if boot is not None else None
        rows, y, w, keys = v2_rows(names, places, branches, pk, option_pairs, sets, option_entries, path_pairs, info,
                                   target, ch, map_chains, act, with_paths=with_paths, twin_kinds=twin_kinds, boot=bt)
        c = {"spec": spec, "rows": rows, "y": y, "w": w, "keys": keys, "pk": pk, "row_sets": sets, "chains": ch,
             "boot": bt,
             "room": np.array([r for r, _, _ in info], dtype=object), "hp": np.array([h for _, h, _ in info], np.float64),
             "entry": np.array([e for _, _, e in info], bool)}
        del info
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            t0 = time.time()
            CACHE.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(c, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            print(time.strftime("%H:%M:%S"), f"rows saved to the cache {path} ({path.stat().st_size / 1e9:.1f} GB, "
                  f"{time.time() - t0:.0f} s)", flush=True)
            for old in sorted(CACHE.glob("v2rows-*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)[CACHE_KEEP:]:
                try:
                    old.unlink()
                    print(time.strftime("%H:%M:%S"), f"old cache {old.name} removed", flush=True)
                except OSError:  # another training reads it now
                    pass
        except OSError as e:  # no room or no rights: train without a cache
            print(time.strftime("%H:%M:%S"), f"cache not saved ({e!r})", flush=True)
            try:
                tmp.unlink()
            except OSError:
                pass
    if pairs is not None:
        pairs.extend(c["pk"])
    if row_sets is not None:
        row_sets.extend(c["row_sets"])
    if row_info is not None:
        row_info.extend(zip(c["room"].tolist(), c["hp"].tolist(), c["entry"].tolist()))
    if chains is not None:
        chains.update(c["chains"])
    if boot is not None:
        boot.update(c["boot"])
    return c["rows"], c["y"], c["w"], c["keys"]


def v3_init(name: str, heads: int, places: set, paths: str = "none", act: int = 3):
    """A V_3 to start from: a learnt V_3 (data/act3/models), or an act judge (B_3 there, W_4 in data/act4/models) whose
    trunk and head every head copies. W_3 (the start place) from a V_3 that never learnt it: its head starts as row 0's
    and the unknown boss as the mean of the act's three bosses (act 3; act 2 for W_2)."""
    import torch

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import v3net as V
    if name == "scratch" or name.startswith("scratch:"):  # random weights of this build (2026-12-11, todo 54 e)
        cfg = {"d": 96, "layers": 3, "heads": 4}
        for kv in (name.split(":", 1)[1].split(",") if ":" in name else ()):
            k, v = kv.split("=")
            if k not in cfg:
                raise SystemExit(f"--init scratch: d, layers and heads only, not {k!r}")
            cfg[k] = int(v)
        return V.make_v3(cfg, heads, paths)
    path = MODELS / name / "net.pt" if (MODELS / name / "net.pt").exists() else W4_MODELS / name / "net.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") == "v3":
        net, _ = V.load(path)
        if net.n_heads != heads:
            raise SystemExit(f"--init {name}: {net.n_heads} heads, not {heads}")
        net = V.with_paths(net, paths)
    else:
        if ck.get("base", "none") != "none":
            raise SystemExit(f"--init {path}: learnt with --base {ck.get('base')}, V_3 needs base none")
        net = V.from_judge(A.load(path), heads, paths)
    if V.START in places and V.START not in set(ck.get("places") or ()):
        import slaythespire as sts
        with torch.no_grad():
            ids = [int(getattr(sts.MonsterEncounter, b)) + 1 for b in A.BOSSES[act]]
            net.judge.boss.weight[0] = net.judge.boss.weight[ids].mean(0)
            if heads > V.START:
                net.heads[V.START].load_state_dict(net.heads[0].state_dict())
    return net


AUX_COL = 3  # --aux-weight: the heads' column for P(act 4), the act judge's own "act4" output (act_judge.OUTPUTS)


def v3_loss(pred: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per row: the log loss of its playouts (y: their mean, w: their number)."""
    p = np.clip(pred, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)) * w


V3_GROUPS = (("rows 0-4", range(0, 5)), ("rows 5-9", range(5, 10)), ("rows 10-14", range(10, 15)), ("boss 1", (15,)),
             ("boss 2", (16,)), ("start", (17,)))


def v3_report(pred: np.ndarray, y: np.ndarray, w: np.ndarray, place: np.ndarray) -> list:
    """The predictions against the playouts by place group: act4_data.accuracy and the log loss per playout."""
    lines = []
    for name, ps in (("all", None),) + V3_GROUPS:
        sel = np.ones(len(y), bool) if ps is None else np.isin(place, list(ps))
        if sel.sum() < 20:
            continue
        acc = accuracy(pred[sel], y[sel] * w[sel], w[sel])  # with the log loss per playout and AUC
        lines.append("  " + fmt_acc(name, acc))
    return lines


def parse_focus(text: str) -> list:
    """v3 --focus: ROOM<HP=W (rows entering a ROOM node below HP share of max HP weigh W, e.g. ELITE<0.4=10) and
    entries=W (each path option's own node, --option-entries), comma-separated; [(rule, weight), ...]."""
    out = []
    for part in (x.strip() for x in text.split(",") if x.strip()):
        rule, _, wt = part.rpartition("=")
        if not rule or (rule != "entries" and "<" not in rule):
            raise SystemExit(f"--focus: ROOM<HP=W or entries=W (got {part!r})")
        if rule != "entries":
            room, hp = rule.split("<", 1)
            float(hp)
            if room.upper() != room:
                raise SystemExit(f"--focus: room names in capitals, as the map's (got {room!r})")
        out.append((rule, float(wt)))
    return out


def focus_weights(row_info: list, focus: list) -> tuple:
    """Each row's --focus factor (the largest of the rules it meets) and how many rows each rule met."""
    fw, counts = np.ones(len(row_info)), {rule: 0 for rule, _ in focus}
    for n, (room, hp, entry) in enumerate(row_info):
        for rule, wt in focus:
            if rule == "entries":
                hit = entry
            else:
                rm, lim = rule.split("<", 1)
                hit = room == rm and hp < float(lim)
            if hit:  # the largest factor of the rules a row meets (an elite option's own node at low HP meets two)
                fw[n] = max(fw[n], wt)
                counts[rule] += 1
    return fw, counts


def twin_pairs(pk: list, idx: np.ndarray, y: np.ndarray, w: np.ndarray, w_raw: np.ndarray | None = None) -> tuple:
    """Pairs among rows idx for the pair loss: each twin's row with its start's row of the same pair key (the start row,
    or the first place of one main playout, entered at the same node) and the same number of playouts (w_raw, defaulting
    to w so --focus/--set-weight never drop unequal-weight pairs): (start rows, twin rows, the real difference twin minus
    start, its weight)."""
    wr = w if w_raw is None else w_raw
    groups = {}
    for i in idx:
        e = pk[i]
        if e is not None:
            groups.setdefault(e[0], {}).setdefault(e[1], []).append(int(i))
    I, J = [], []
    for g in groups.values():
        base = g.get(0)
        if not base:
            continue
        for v, js in g.items():
            if v:
                for j in js:
                    if wr[j] == wr[base[0]] > 0:
                        I.append(base[0])
                        J.append(j)
    I, J = np.array(I, np.int64), np.array(J, np.int64)
    return I, J, (y[J] - y[I]) if len(I) else np.zeros(0), np.maximum(w[I], w[J]) if len(I) else np.zeros(0)


FTERM_PARAMS = ("gold_w",)  # v3net fterm's parameters (--feature-term)


def counter_only(net) -> list:
    """Optimizer groups for --train-only counters: every parameter frozen except the act judge's relic tables, whose
    gradient is masked to the relic counter tokens' rows (act_judge.RELIC_COUNTERS; plain tokens and everything else
    stay as they are, no weight decay). 2026-12-02 (PLAN.md 2.2): on a small full-tm set the whole network overfits
    the rows from the first steps, so early stopping keeps step 0 and the twin pairs never move the counter tokens
    off their plain copies (o3rat: Lizard Tail real +10.9 Heart points, networks +0.2)."""
    import torch

    from stsbot.strategy import act_judge as A
    tables = [q for n, q in net.named_parameters() if n.endswith("relic.weight")]
    if not tables:
        raise SystemExit("--train-only counters: the network has no relic table")
    for q in net.parameters():
        q.requires_grad_(False)
    for q in tables:
        if q.shape[0] <= A.J.N_RELICS + 1:
            raise SystemExit("--train-only counters: a relic table without counter tokens (load through v3net)")
        mask = torch.zeros(q.shape[0], 1, dtype=q.dtype, device=q.device)
        mask[A.J.N_RELICS + 1:] = 1
        q.requires_grad_(True)
        q.register_hook(lambda g, m=mask: g * m)
    return [{"params": tables, "weight_decay": 0.0}]


def chain_only(net) -> list:
    """Learn only the zero-start chain adapter weights; keep V and K fixed."""
    if not getattr(net, "k2c_spec", None):
        raise SystemExit("--train-only chains requires --k2c")
    for q in net.parameters():
        q.requires_grad_(False)
    if net.k2c_spec["mode"] == "sum":
        net.c_sum.weight.requires_grad_(True)
        return [{"params": [net.c_sum.weight], "weight_decay": 0.0}]
    params = [p for n, p in net.named_parameters()
              if n.startswith(("c_in.", "c_mid.", "c_state.", "c_out.")) or n == "c_tau"]
    for p in params:
        p.requires_grad_(True)
    return [{"params": params, "weight_decay": 0.0}]


def cmd_v3(a):
    min_best_step = int(getattr(a, 'min_best_step', 0))
    if not 0 <= min_best_step <= a.steps:
        raise SystemExit('--min-best-step must be between 0 and --steps')
    import torch

    from stsbot.progress import Progress
    from stsbot.strategy import v3net as V
    torch.manual_seed(a.seed)
    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out, a.steps, unit="steps", name=a.name)  # held-out checks are part of the pace
    places = v3_places(a.places)
    camp = [c for c in a.camp_data.split(",") if c]
    pk = [] if a.pair_weight > 0 else None
    kinds = {x for x in a.pair_kinds.split(",") if x}
    if kinds - {"twins", "options", "paths"}:
        raise SystemExit(f"--pair-kinds: twins, options and/or paths (got {a.pair_kinds!r})")
    opt_pairs = pk is not None and "options" in kinds
    path_pairs = pk is not None and "paths" in kinds
    if path_pairs and (a.act == 1 or (a.act == 2 and not a.option_entries)):
        raise SystemExit("--pair-kinds paths: act 2 with --option-entries, or act 3 (the pair is at each option's own node)")
    row_sets = []  # each row's data set (--set-weight, --val-data)
    focus = parse_focus(a.focus)
    if focus and a.act not in (1, 2):
        raise SystemExit("--focus: acts 1 and 2 only")
    if a.target != "heart" and (a.target != "death0" and a.act == 3 or V.START in places):
        raise SystemExit("--target: act 1's or act 2's rows and boss only (--places rows,boss1)")
    if a.act == 1 and (V.START in places or a.option_entries):
        raise SystemExit("--act 1 (V_1): --places rows,boss1 (no start: act 1 starts at Neow or in its middle), no "
                         "--option-entries (act1_play.py records a path option's own node)")
    row_info = [] if focus else None
    twin_kinds = {k for k in (getattr(a, "pair_twins", "") or "").split(",") if k} or None
    aux_w = float(getattr(a, "aux_weight", 0.0) or 0.0)
    if aux_w > 0 and (a.act != 3 or a.target != "heart"):
        raise SystemExit("--aux-weight: act 3's Heart networks only (the act 4 target is in act 3's playouts)")
    aux = [] if aux_w > 0 else None
    boot_w = [n for n in (getattr(a, "boot_w", "") or "").split(",") if n]
    boot_alpha = float(getattr(a, "boot_alpha", 0.0) or 0.0)
    if (boot_w or boot_alpha) and (a.act != 2 or a.target != "heart" or not boot_w or not 0 <= boot_alpha <= 1):
        raise SystemExit("--boot-w (W_3 networks) and --boot-alpha in [0, 1]: act 2's Heart networks only")
    boot = {"rows": [], "states": []} if boot_w else None
    pair_only = [] if getattr(a, "path_pair_state", "arrival") == "choice" else None
    if pair_only is not None and (a.act != 3 or not path_pairs):
        raise SystemExit("--path-pair-state choice: act 3 with --pair-kinds paths")
    if a.act in (1, 2):
        if camp or a.exclude_starts:
            raise SystemExit(f"--act {a.act}: no --camp-data and no --exclude-starts")
        rows, y, w, keys = (v2_rows if a.no_cache else v2_rows_cached)(
            a.data.split(","), places, not a.no_branches, pk, opt_pairs, row_sets, a.option_entries, path_pairs, row_info,
            a.target, map_chains=bool(a.k2c), act=a.act, with_paths=a.paths != "none", twin_kinds=twin_kinds,
            boot=boot)
    else:
        rows, y, w, keys = v3_rows(a.data.split(","), places, camp, not a.no_branches, a.paths != "none", pk, opt_pairs,
                                   row_sets, held_out_origins(a.exclude_starts) if a.exclude_starts else None,
                                 target=a.target, map_chains=bool(a.k2c), twin_kinds=twin_kinds, aux=aux,
                                 path_pairs=path_pairs, path_pair_state=getattr(a, "path_pair_state", "arrival"),
                                 pair_only=pair_only)
    row_sets = np.array(row_sets, dtype=object)
    y_aux = np.array(aux, dtype=np.float64) if aux is not None else None
    known = set(a.data.split(",")) | set(camp)
    w_val = w.copy()  # the held-out loss and report: every playout once, whatever --set-weight says
    rec_val_sets: set[str] = set()
    if getattr(a, "recency_decay", 1.0) != 1.0 or getattr(a, "round_groups", "") or getattr(a, "val_current_round", False):
        from stsbot.strategy import estimate as E
        rec_w, rec_val_sets = E.recency_weights(a.data.split(","), a.recency_decay, a.round_groups)
        if a.recency_decay != 1.0:
            w = w * np.array([rec_w.get(s, 1.0) for s in row_sets])
            print(time.strftime("%H:%M:%S"), f"--recency-decay {a.recency_decay:g}: newest={sorted(rec_val_sets)}", flush=True)
    if a.set_weight:  # a data set's rows weigh more (or less) in training, as act4_value.py's --set-weight
        factor = {k: float(v) for k, v in (x.split("=") for x in a.set_weight.split(",") if x)}
        if set(factor) - known:
            raise SystemExit(f"--set-weight: {sorted(set(factor) - known)} not in --data or --camp-data")
        w = w * np.array([factor.get(s, 1.0) for s in row_sets])
        print(time.strftime("%H:%M:%S"), "--set-weight: " + ", ".join(
            f"{k} x{v:g} ({int((row_sets == k).sum())} rows)" for k, v in factor.items()), flush=True)
    w_stop = w_val  # the early stop's held-out weights: every playout once, or --focus's rows heavier too
    if focus:  # the rows that decide the elite's price weigh more in training and in the early stop
        fw, counts = focus_weights(row_info, focus)
        assert len(fw) == len(w), (len(fw), len(w))
        w, w_stop = w * fw, w_val * fw
        print(time.strftime("%H:%M:%S"), "--focus: " + ", ".join(f"{k} x{v:g} ({counts[k]} rows)" for k, v in focus),
              flush=True)
    if pk is not None and "twins" not in kinds:  # option and path pairs only: the twins' entries out
        pk = [e if e is not None and e[0][0] in ("o", "e") else None for e in pk]
    if pk is not None and a.pair_data:  # pairs only from these data sets (every pair key carries its set's name second)
        keep = {x for x in a.pair_data.split(",") if x}
        if keep - set(a.data.split(",")):
            raise SystemExit(f"--pair-data: {sorted(keep - set(a.data.split(',')))} not in --data")
        pk = [e if e is not None and e[0][1] in keep else None for e in pk]
    gkeys = split_keys(keys, a.split_by_act2)
    held = held_keys(gkeys, a.val, a.split_seed)
    tr, va = np.where(~held)[0], np.where(held)[0]
    if a.val_data or getattr(a, "val_current_round", False):  # the early stop and the report on these sets' held-out rows only
        keep = {x for x in a.val_data.split(",") if x} if a.val_data else set(rec_val_sets)
        if keep - known:
            raise SystemExit(f"--val-data: {sorted(keep - known)} not in --data or --camp-data")
        va = va[np.isin(row_sets[va], list(keep))]
        print(time.strftime("%H:%M:%S"), f"--val-data {','.join(sorted(keep))}: {len(va)} held-out rows", flush=True)
    if a.data_half is not None:  # one half of the training starts only (the held-out starts stay whole)
        tr = tr[half_keys(gkeys[tr], a.data_half)]
        print(time.strftime("%H:%M:%S"), f"--data-half {a.data_half}: {len(tr)} training rows", flush=True)
    pairs_tr = pairs_va = epairs_tr = epairs_va = None
    path_w = a.pair_weight if getattr(a, "path_pair_weight", None) is None else float(a.path_pair_weight)
    if pk is not None:  # the pair loss: twin minus its start on shared playout seeds (as act4_value.py's)
        assert len(pk) == len(y), (len(pk), len(y))
        pairs_tr, pairs_va = twin_pairs(pk, tr, y, w, w_val), twin_pairs(pk, va, y, w_stop, w_val)
        print(time.strftime("%H:%M:%S"), f"twin pairs: {len(pairs_tr[0])} train, {len(pairs_va[0])} held out, weight "
              f"{a.pair_weight}", flush=True)
        if a.act == 3 and path_pairs:  # the path options' pairs apart: they teach the whole network, not only the terms
            def split_e(pp):
                e = np.array([pk[int(i)][0][0] == "e" for i in pp[0]], bool)
                return tuple(v[~e] for v in pp), tuple(v[e] for v in pp)
            pairs_tr, epairs_tr = split_e(pairs_tr)
            pairs_va, epairs_va = split_e(pairs_va)
            print(time.strftime("%H:%M:%S"), f"of them path option pairs: {len(epairs_tr[0])} train, {len(epairs_va[0])} "
                  f"held out, weight {path_w}", flush=True)
    if pair_only:  # --path-pair-state choice: the pairs' own rows weigh nothing in the row loss and the held-out loss
        ix = np.array(pair_only, np.int64)
        w, w_val, w_stop = w.copy(), w_val.copy(), w_stop.copy()
        w[ix] = w_val[ix] = w_stop[ix] = 0.0
        print(time.strftime("%H:%M:%S"), f"--path-pair-state choice: {len(ix)} pair-only rows (weight 0 in the row "
              "losses)", flush=True)
    dev = torch.device(a.device)
    net = V.with_k2(v3_init(a.init, a.heads, places, a.paths, a.act), a.k2.split(","), MODELS)
    if a.k2c:
        if a.act not in (1, 2, 3):
            raise SystemExit("--k2c: acts 1, 2 and 3 only")
        kc_info = torch.load(MODELS / a.k2c / "net.pt", map_location="cpu", weights_only=False)
        if int(kc_info.get("act", 2)) != a.act:
            raise SystemExit("--k2c: the chain checkpoint belongs to another act")
        net = V.with_k2c(net, a.k2c, a.k2c_mode, MODELS)
    if getattr(a, "counter_term", False):
        from stsbot.strategy import variants as VV0
        net = V.with_cterm(net, [r for r in (a.counter_relics.split(",") if a.counter_relics else VV0.COUNTER_FLIPS) if r]
                           if a.counter_only_term else None)
    fterms = [t for t in (getattr(a, "feature_term", "") or "").split(",") if t]
    if fterms:
        net = V.with_fterm(net, fterms)
        print(time.strftime("%H:%M:%S"), f"feature term: {', '.join(net.fterm)} (learn from the pairs only)", flush=True)
    net = net.to(dev)
    if getattr(a, "counter_term", False):
        # only the relics with counter twins (variants.COUNTER_FLIPS) learn their numbers: under Adam the others drifted
        # with the pairs' noise (v3cs, 2026-12-09: Matryoshka, Tiny Chest, ... moved, the act's start fell 0.59 -> 0.50)
        from stsbot.strategy import act_judge as AJ
        from stsbot.strategy import variants as VV
        rel = [r for r in (a.counter_relics.split(",") if a.counter_relics else VV.COUNTER_FLIPS) if r]
        cmask = torch.zeros_like(net.cnt_bias)
        for r in rel:
            t, k = AJ.COUNTER_TOKENS[r]
            cmask[t:t + k] = 1
        net.cnt_bias.register_hook(lambda g, m=cmask: g * m)
        print(time.strftime("%H:%M:%S"), f"counter term: {', '.join(rel)} ({int(cmask.sum())} numbers learn)", flush=True)
    node = V.set_paths(net, rows, dev)
    cnode = V.set_chains(net, rows, dev)
    T = rows.tensors(dev, None, node, cnode)
    y_fit = y
    if boot is not None:  # --boot-w: the training target mixes in W_3 at each playout's act 3 start (held out: the Heart)
        from stsbot.strategy.act2_policy import w3_values
        wn = [V.load(MODELS / n / "net.pt", dev)[0] for n in boot_w]
        st = boot["states"]
        wv = np.concatenate([w3_values(wn, st[i:i + 4096], a.device) for i in range(0, len(st), 4096)]) if st else np.zeros(0)
        b = np.full(len(y), np.nan)
        for i, e in enumerate(boot["rows"]):
            if e and all(idx >= 0 or not reached for reached, idx in e):  # every playout that reached act 3 has its a3
                b[i] = float(np.mean([wv[idx] if reached else 0.0 for reached, idx in e]))
        ok = ~np.isnan(b)
        y_fit = np.where(ok, (1.0 - boot_alpha) * y + boot_alpha * np.nan_to_num(b), y)
        vok = va[ok[va]]
        print(time.strftime("%H:%M:%S"), f"--boot-w {','.join(boot_w)} --boot-alpha {boot_alpha:g}: {len(st)} act 3 starts, "
              f"{int(ok.sum())} of {len(y)} rows mixed; on them Heart {np.average(y[ok], weights=w[ok]):.4f}, W_3 "
              f"{np.average(b[ok], weights=w[ok]):.4f}, correlation "
              f"{(np.corrcoef(y[ok], b[ok])[0, 1] if ok.sum() > 1 and y[ok].std() > 0 and b[ok].std() > 0 else float('nan')):.3f}; W_3 alone on the "
              f"held-out rows: log loss {float(v3_loss(b[vok], y[vok], w_val[vok]).sum() / max(w_val[vok].sum(), 1e-9)):.5f} "
              f"({len(vok)} rows)", flush=True)
        del wn, wv
    ty, tw = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (y_fit, w))
    if y_aux is not None:  # --aux-weight: P(act 4) on the heads' act4 column (rows without it: the campfire sets)
        ta = torch.tensor(np.nan_to_num(y_aux, nan=0.0), dtype=torch.float32, device=dev)
        tm = torch.tensor(~np.isnan(y_aux), dtype=torch.float32, device=dev)
        print(time.strftime("%H:%M:%S"), f"--aux-weight {aux_w:g}: P(act 4) on {int(tm.sum().item())} rows, mean "
              f"{np.nanmean(y_aux):.4f}", flush=True)
    if getattr(a, "train_only", None) == "counters":
        opt = torch.optim.AdamW(counter_only(net), lr=a.lr, weight_decay=0.0)
    elif getattr(a, "train_only", None) == "chains":
        opt = torch.optim.AdamW(chain_only(net), lr=a.lr, weight_decay=0.0)
    else:
        new = [q for n, q in net.named_parameters() if n.startswith(("path_stats.", "p_"))]  # the path parts
        cnt = [q for n, q in net.named_parameters() if n == "cnt_bias"]  # the counter term (--counter-term)
        ftp = [q for n, q in net.named_parameters() if n in FTERM_PARAMS]  # the feature terms (--feature-term)
        rest = [q for n, q in net.named_parameters()
                if q.requires_grad and not n.startswith(("path_stats.", "p_")) and n != "cnt_bias"
                and n not in FTERM_PARAMS]
        opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}] + ([{"params": new, "lr": a.path_lr or a.lr}] if new else [])
                                + ([{"params": cnt, "lr": a.counter_lr, "weight_decay": 0.0}] if cnt else [])
                                + ([{"params": ftp, "lr": a.feature_lr or a.counter_lr, "weight_decay": 0.0}] if ftp else []),
                                lr=a.lr, weight_decay=a.wd)
    counts = {V.PLACE_NAMES[p]: int((rows.place == p).sum()) for p in sorted(places)}
    print(time.strftime("%H:%M:%S"), f"{len(y)} rows ({len(tr)} train, {len(va)} held out; {len(set(keys))} starts), "
          f"{int(w_val.sum())} playouts, mean target {np.average(y, weights=w):.4f}; init {a.init}, {a.heads} heads, "
          f"paths {a.paths} ({sum(1 for q in rows.paths if q is not None)} rows with paths); "
          f"K_2 inputs {(net.k2_spec or {}).get('names') or 'none'}; "
          f"rows by place: {counts}", flush=True)

    use_amp = dev.type == "cuda"

    split_counters = (bool(getattr(a, "counter_term", False)) or bool(fterms)) and not getattr(a, "counter_rows", False)

    def loss_on(idx, weighted: bool = True):
        ii = torch.as_tensor(idx, device=dev)
        net.cnt_mode = "rows" if split_counters else None  # the rows teach the rest, not the counter term
        args = [t[ii] for t in T]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if y_aux is not None:
                h, z = net.forward_with_h(*args)
                za = net.head_column(h, args[5], AUX_COL)
            else:
                z = net(*args)
        net.cnt_mode = None
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), ty[ii], reduction="none")
        if y_aux is not None:  # the auxiliary target: a denser signal through the same trunk, column 0 unchanged
            bce = bce + aux_w * tm[ii] * torch.nn.functional.binary_cross_entropy_with_logits(
                za.float(), ta[ii], reduction="none")
        if not weighted:
            return bce.mean()
        return (bce * tw[ii]).sum() / tw[ii].sum()

    def held_pred():
        net.eval()
        outp = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(va), 1024):  # small chunks: attention over ~100 tokens is the memory
                ii = torch.as_tensor(va[i:i + 1024], device=dev)
                outp.append(torch.sigmoid(net(*(t[ii] for t in T))).float().cpu().numpy())
        return np.concatenate(outp) if outp else np.zeros(0)

    def held_loss():
        p = held_pred()
        vl = float(v3_loss(p, y[va], w_stop[va]).sum() / max(w_stop[va].sum(), 1e-9))
        held_loss.plain = vl if w_stop is w_val else float(v3_loss(p, y[va], w_val[va]).sum() / max(w_val[va].sum(), 1e-9))
        if pairs_va is not None and len(pairs_va[0]):  # early stop on both parts, as act4_value.py
            pos = {int(i): n for n, i in enumerate(va)}
            I, J, D, W = pairs_va
            pi, pj = p[[pos[int(i)] for i in I]], p[[pos[int(j)] for j in J]]
            held_loss.pairs = float((((pj - pi - D) ** 2) * W).sum() / max(W.sum(), 1e-9))
            vl += a.pair_weight * held_loss.pairs
        if epairs_va is not None and len(epairs_va[0]):  # act 3 path option pairs
            pos = {int(i): n for n, i in enumerate(va)}
            I, J, D, W = epairs_va
            pi, pj = p[[pos[int(i)] for i in I]], p[[pos[int(j)] for j in J]]
            held_loss.epairs = float((((pj - pi - D) ** 2) * W).sum() / max(W.sum(), 1e-9))
            vl += path_w * held_loss.epairs
        return vl, p

    held_loss.pairs = held_loss.plain = held_loss.epairs = 0.0
    if pairs_tr is not None:
        T_pairs = tuple(torch.as_tensor(v, device=dev, dtype=torch.long if k < 2 else torch.float32)
                        for k, v in enumerate(pairs_tr))
    T_epairs = (tuple(torch.as_tensor(v, device=dev, dtype=torch.long if k < 2 else torch.float32)
                      for k, v in enumerate(epairs_tr)) if epairs_tr is not None and len(epairs_tr[0]) else None)

    def pair_loss(sel, Tp=None, mode="twins"):
        I, J, D, W = (v[sel] for v in (Tp or T_pairs))
        both = torch.cat([I, J])
        # the twin pairs teach the counter term only; the path option pairs (mode "paths") the whole network
        net.cnt_mode = "pairs" if split_counters and mode == "twins" else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pr = torch.sigmoid(net(*(t[both] for t in T)).float())
        net.cnt_mode = None
        return (((pr[len(I):] - pr[:len(I)] - D) ** 2) * W).sum() / W.sum()

    meta = {"data": a.data, "camp_data": a.camp_data, "init": a.init, "places": sorted(places), "val": a.val,
            "split_seed": a.split_seed, "split_by_act2": a.split_by_act2, "point": f"act{a.act}_any", "act": a.act,
            "paths_mode": a.paths, "pair_weight": a.pair_weight, "set_weight": a.set_weight, "val_data": a.val_data,
            "focus": a.focus, "target": a.target, "k2_inputs": a.k2, "k2c_name": a.k2c, "k2c_mode": a.k2c_mode,
            "train_only": a.train_only, "min_best_step": min_best_step,
            "counter_term": bool(getattr(a, "counter_term", False)), "pair_twins": getattr(a, "pair_twins", ""),
            "counter_rows": bool(getattr(a, "counter_rows", False)),
            "counter_relics": getattr(a, "counter_relics", ""),
            "counter_only_term": bool(getattr(a, "counter_only_term", False)),
            "feature_term": getattr(a, "feature_term", ""), "feature_lr": getattr(a, "feature_lr", None),
            "aux_weight": aux_w, "boot_w": ",".join(boot_w), "boot_alpha": boot_alpha,
            "pair_kinds": a.pair_kinds, "path_pair_weight": path_w,
            "path_pair_state": getattr(a, "path_pair_state", "arrival")}
    vl0, p0 = held_loss()
    plain = (lambda: f", log loss {held_loss.plain:.5f}") if focus else (lambda: "")  # --focus: the stop is weighted
    print(time.strftime("%H:%M:%S"), f"step 0: held out {vl0:.5f}" + plain(), flush=True)
    best, best_step, log = vl0, 0, [{"step": 0, "val": vl0, "val_plain": held_loss.plain}]
    if min_best_step:
        best = float('inf')  # experimental trained checkpoint; step 0 remains reported as the control
    early_stop(prog, a, best_step)
    V.save(net, out / "net.pt", {**meta, "step": 0})
    rng = np.random.default_rng(a.seed)
    grad_clip = float(getattr(a, "grad_clip", 1.0) or 0.0)
    ema_decay = float(getattr(a, "ema", 0.0) or 0.0)
    use_is = bool(getattr(a, "importance_sampling", False))
    tr_cdf = None
    if use_is and len(tr):
        tr_cdf = np.cumsum(w[tr].astype(np.float64))
        tr_cdf /= max(tr_cdf[-1], 1e-12)
        tr_cdf[-1] = 1.0
    ema_params = [q for q in net.parameters() if q.requires_grad] if ema_decay > 0 else []
    ema_shadow = [q.detach().clone() for q in ema_params] if ema_decay > 0 else []
    for step in range(1, a.steps + 1):
        net.train()
        if a.train_only == "chains":
            net.eval()  # frozen backbone and K1 stay deterministic; adapter weights still receive gradients
        bs = min(a.batch, len(tr))
        if tr_cdf is not None:
            idx = tr[np.searchsorted(tr_cdf, rng.random(bs))]
            loss = loss_on(idx, weighted=False)
        else:
            loss = loss_on(tr[rng.integers(0, len(tr), size=bs)])
        if pairs_tr is not None and len(pairs_tr[0]):
            sel = torch.as_tensor(rng.integers(0, len(pairs_tr[0]), size=min(a.pair_batch, len(pairs_tr[0]))), device=dev)
            loss = loss + a.pair_weight * pair_loss(sel)
        if T_epairs is not None:
            ne = len(epairs_tr[0])
            sel = torch.as_tensor(rng.integers(0, ne, size=min(a.pair_batch, ne)), device=dev)
            loss = loss + path_w * pair_loss(sel, T_epairs, "paths")
        opt.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        opt.step()
        if ema_shadow:
            with torch.no_grad():
                for sh, q in zip(ema_shadow, ema_params):
                    sh.lerp_(q, 1.0 - ema_decay)
        prog.step(1)
        if step % a.val_every == 0 or step == a.steps:
            saved_w = None
            if ema_shadow:
                saved_w = [q.detach().clone() for q in ema_params]
                with torch.no_grad():
                    for q, sh in zip(ema_params, ema_shadow):
                        q.copy_(sh)
            try:
                vl, _ = held_loss()
                log.append({"step": step, "train": float(loss.item()), "val": vl, "val_pairs": held_loss.pairs,
                            "val_plain": held_loss.plain, "val_epairs": held_loss.epairs})
                if step >= min_best_step and vl < best:
                    best, best_step = vl, step
                    early_stop(prog, a, best_step)
                    V.save(net, out / "net.pt", {**meta, "step": step})
            finally:
                if saved_w is not None:
                    with torch.no_grad():
                        for q, sw in zip(ema_params, saved_w):
                            q.copy_(sw)
            print(time.strftime("%H:%M:%S"), f"step {step}: train {loss.item():.5f}, held out {vl:.5f} "
                  f"(best {best:.5f} at {best_step})" + (f"; pairs {held_loss.pairs:.5f}" if pairs_tr is not None else "")
                  + (f"; path pairs {held_loss.epairs:.5f}" if epairs_va is not None else "") + plain(), flush=True)
            if step >= min_best_step and step - best_step >= a.patience:
                break
    if min_best_step and best_step < min_best_step:
        raise RuntimeError('no eligible trained checkpoint was selected')
    prog.finish()
    with open(out / "log.jsonl", "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")
    net, _ = V.load(out / "net.pt", dev)
    V.set_paths(net, rows, dev)
    V.set_chains(net, rows, dev)
    _, pb = held_loss()
    lines = [f"{a.name}: best held-out log loss {best:.5f} at step {best_step} (start {vl0:.5f})"
             + (" (weighted by --focus)" if focus else "") + "; held-out starts:",
             "at the start (init):"] + v3_report(p0, y[va], w_val[va], rows.place[va]) + ["best:"] + \
        v3_report(pb, y[va], w_val[va], rows.place[va])
    if y_aux is not None:  # the auxiliary column's own held-out log loss (P(act 4))
        net.eval()
        za_all = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(va), 1024):
                args = [t[torch.as_tensor(va[i:i + 1024], device=dev)] for t in T]
                h, _ = net.forward_with_h(*args)
                za_all.append(torch.sigmoid(net.head_column(h, args[5], AUX_COL)).float().cpu().numpy())
        pa = np.concatenate(za_all) if za_all else np.zeros(0)
        ok = ~np.isnan(y_aux[va])
        if ok.any():
            la = float(v3_loss(pa[ok], y_aux[va][ok], w_val[va][ok]).sum() / max(w_val[va][ok].sum(), 1e-9))
            lines.append(f"aux P(act 4), best: {int(ok.sum())} rows, predicted {np.average(pa[ok], weights=w_val[va][ok]):.4f}, "
                         f"real {np.average(y_aux[va][ok], weights=w_val[va][ok]):.4f}, log loss {la:.5f}")
    print("\n".join(lines), flush=True)
    (out / "train-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def room_hp_lines(pred: np.ndarray, y: np.ndarray, w: np.ndarray, info: list, other: np.ndarray | None, name: str,
                  vs: str) -> list:
    """Act 2's rows by the room entered and HP band: the real mean and each network's forecast minus it, in points
    (a target's mean times 100)."""
    room = np.array([r or "" for r, _, _ in info], dtype=object)
    hp = np.array([h for _, h, _ in info], float)
    lines = [f"  by room and HP: rows, real (points), {name} minus real" + (f", {vs} minus real" if other is not None else "")]
    for rm in ("ELITE", "MONSTER", "EVENT", "REST", "SHOP", "TREASURE", "BOSS"):
        for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
            sel = (room == rm) & (hp >= lo) & (hp < hi)
            if w[sel].sum() < 30:
                continue
            ww = w[sel]
            real = (y[sel] * ww).sum() / ww.sum()
            se = np.sqrt(real * (1 - real) / ww.sum()) if 0 <= real <= 1 else float("nan")
            txt = (f"    {rm:<8} HP {int(lo * 100):3d}-{min(100, int(hi * 100)):3d}%: {int(ww.sum()):7d}, "
                   f"{100 * real:6.2f} ± {100 * se:4.2f}, {100 * ((pred[sel] * ww).sum() / ww.sum() - real):+6.2f}")
            if other is not None:
                txt += f", {100 * ((other[sel] * ww).sum() / ww.sum() - real):+6.2f}"
            lines.append(txt)
    return lines


def cmd_v3eval(a):
    """V_3 or W_3 networks against playouts: each row predicted by the mean of the networks that learnt its place."""
    from stsbot.strategy import v3net as V
    sets = [[n for n in s.split(",") if n] for s in [a.name] + ([a.vs] if a.vs else [])]
    loaded = [[V.load(MODELS / n / "net.pt", a.device) for n in s] for s in sets]
    places = set().union(*(set(ck["places"]) for s in loaded for _, ck in s))
    need = any(getattr(net, "paths", "none") != "none" for s in loaded for net, _ in s)
    tgt = a.target or loaded[0][0][1].get("target", "heart")  # what the networks predict (v3 --target)
    info = [] if a.act in (1, 2) else None  # each row's (room, HP share, option entry) for the table by room and HP
    if a.act in (1, 2):  # V_2 or W_2 against scripts/act2_play.py's playouts (V_1: act1_play.py's)
        kc = any(getattr(net, "k2c_spec", None) for s in loaded for net, _ in s)  # V_2 with K_2c: each row's chains
        rows, y, w, keys = v2_rows(a.test.split(","), places - ({V.START} if tgt != "heart" or a.act == 1 else set()),
                                   not a.no_branches, row_info=info, target=tgt, map_chains=kc, act=a.act,
                                   with_paths=need)
    else:
        rows, y, w, keys = v3_rows(a.test.split(","), places, [c for c in a.camp_data.split(",") if c],
                                   not a.no_branches, need, target=tgt,
                                   map_chains=any(getattr(net, "k2c_spec", None) for ss in loaded for net, _ in ss))
    if a.held:  # the starts the first network held out in training
        ck0 = loaded[0][0][1]
        sel = np.where(held_keys(split_keys(keys, ck0.get("split_by_act2", False)), ck0.get("val", 0.1),
                                 ck0.get("split_seed", 0)))[0]
        rows, y, w, keys = rows.take(sel), y[sel], w[sel], keys[sel]
        info = [info[i] for i in sel] if info is not None else None
    preds = []
    for s in loaded:
        tot, cnt = np.zeros(len(y)), np.zeros(len(y))
        for net, ck in s:
            idx = np.where(np.isin(rows.place, list(ck["places"])))[0]
            if len(idx):
                tot[idx] += V.predict([net], rows.take(idx), a.device)
                cnt[idx] += 1
        preds.append(np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan))
    ok = np.all([~np.isnan(p) for p in preds], 0)
    pred, y, w, keys, place = preds[0][ok], y[ok], w[ok], keys[ok], rows.place[ok]
    info = [info[i] for i in np.where(ok)[0]] if info is not None else None
    lines = [f"{a.test}{' (held-out starts)' if a.held else ''}: {len(y)} rows of {len(set(keys))} starts, "
             f"{int(w.sum())} playouts; networks {a.name}; target {tgt}"] + v3_report(pred, y, w, place)
    if info is not None:
        lines += room_hp_lines(pred, y, w, info, preds[1][ok] if a.vs else None, a.name, a.vs)
    qs = np.quantile(pred, np.linspace(0, 1, 11))
    lines.append("  deciles [lo, hi] predicted / real (playouts):")
    for i in range(10):
        sel = (pred >= qs[i]) & ((pred < qs[i + 1]) if i < 9 else (pred <= qs[i + 1]))
        if sel.any():
            lines.append(f"    [{qs[i]:.4f}, {qs[i + 1]:.4f}] {(pred[sel] * w[sel]).sum() / w[sel].sum():.4f} / "
                         f"{(y[sel] * w[sel]).sum() / w[sel].sum():.4f} ({int(w[sel].sum())})")
    if a.vs:  # the other networks on the same rows, then paired: the log loss per playout, A minus B, clustered by start
        other = preds[1][ok]
        lines.append(f"  the networks {a.vs} on the same rows:")
        lines += v3_report(other, y, w, place)
        qo = np.quantile(other, np.linspace(0, 1, 11))
        lines.append(f"  deciles of {a.vs} [lo, hi] predicted / real (playouts):")
        for i in range(10):
            sel = (other >= qo[i]) & ((other < qo[i + 1]) if i < 9 else (other <= qo[i + 1]))
            if sel.any():
                lines.append(f"    [{qo[i]:.4f}, {qo[i + 1]:.4f}] {(other[sel] * w[sel]).sum() / w[sel].sum():.4f} / "
                             f"{(y[sel] * w[sel]).sum() / w[sel].sum():.4f} ({int(w[sel].sum())})")
        d = v3_loss(pred, y, w) - v3_loss(other, y, w)
        for name, ps in (("all", None),) + V3_GROUPS:
            sel = np.ones(len(y), bool) if ps is None else np.isin(place, list(ps))
            if sel.sum() < 20:
                continue
            ds, ns = {}, {}
            for k_, d_, w_ in zip(keys[sel], d[sel], w[sel]):
                ds[k_] = ds.get(k_, 0.0) + d_
                ns[k_] = ns.get(k_, 0.0) + w_
            dd, nn = np.array(list(ds.values())), np.array(list(ns.values()))
            m = dd.sum() / nn.sum()
            se = np.sqrt(((dd - m * nn) ** 2).sum()) / nn.sum()
            lines.append(f"  {name}: log loss per playout {a.name} minus {a.vs}: {m:+.5f} ± {se:.5f} "
                         f"({len(dd)} starts)")
    text = "\n".join(lines)
    print(text)
    tag = a.test.replace(",", "+") + ("-held" if a.held else "") + (f"-vs-{sets[1][0]}" if a.vs else "")
    (MODELS / sets[0][0] / f"report-{tag}.txt").write_text(text + "\n", encoding="utf-8")


K2C_BANDS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 9.0))


def k2c_tables(z: np.ndarray, hpp: np.ndarray, ch: dict, hp0: np.ndarray, w: np.ndarray, title: str,
               other: tuple | None = None, min_rows: int = 100) -> list:
    """K_2c's gate tables (PLAN.md 14.2, part 11, "Plan K_2c"). z [n, 4]: hazard logits, hpp [n, 4]: HP share after
    each node given survival, ch: the rows' chain targets (k2cnet.chain_targets), hp0: the HP share at the chain's
    start, other: (name, z) of another network in the first table. (1) The death on each node of the chain, among the
    rows alive on entering it, by the node's room and the HP band at the chain's start: real and predicted (points).
    (2) The HP share after each node given survival: real and predicted mean, the mean absolute error, and the error of
    keeping the start's HP share."""
    from stsbot.strategy import k2cnet as K
    rooms, hz, hp = ch["rooms"], ch["hz"], ch["hp"]
    pr = 1 / (1 + np.exp(-z))
    po = 1 / (1 + np.exp(-other[1])) if other else None
    lines = [title, "  death on the node, rows alive on entering it (points): rows, real, predicted (minus real)"
             + (f", {other[0]} (minus real)" if other else "")]
    order = [K.ROOM_CODES[r] for r in ("ELITE", "MONSTER", "EVENT", "BOSS", "REST", "SHOP", "TREASURE")] + [K.BURNING]
    for k in range(K.STEPS):
        for code in order:
            for lo, hi in K2C_BANDS:
                m = (hz[:, k] >= 0) & (rooms[:, k] == code) & (hp0 >= lo) & (hp0 < hi)
                if m.sum() < min_rows:
                    continue
                real = float(np.average(hz[m, k], weights=w[m])) * 100
                pred = float(np.average(pr[m, k], weights=w[m])) * 100
                line = (f"    node {k + 1} {K.ROOM_NAMES[code]:8s} HP {lo * 100:3.0f}-{min(hi, 1.0) * 100:3.0f}%: "
                        f"{int(m.sum()):7d} rows, real {real:5.1f}, predicted {pred:5.1f} ({pred - real:+5.1f})")
                if po is not None:
                    o = float(np.average(po[m, k], weights=w[m])) * 100
                    line += f", {o:5.1f} ({o - real:+5.1f})"
                lines.append(line)
    lines.append("  HP share after the node given survival (rows with a next node): rows, real, predicted, mean absolute "
                 "error; keeping the start's HP share")
    for k in range(K.STEPS):
        for lo, hi in K2C_BANDS:
            m = (hp[:, k] >= 0) & (hp0 >= lo) & (hp0 < hi)
            if m.sum() < min_rows:
                continue
            real, pred = float(np.average(hp[m, k], weights=w[m])), float(np.average(hpp[m, k], weights=w[m]))
            mae = float(np.average(np.abs(hpp[m, k] - hp[m, k]), weights=w[m]))
            keep = float(np.average(np.abs(hp0[m] - hp[m, k]), weights=w[m]))
            lines.append(f"    after node {k + 1}, HP {lo * 100:3.0f}-{min(hi, 1.0) * 100:3.0f}% at the start: {int(m.sum()):7d} "
                         f"rows, real {real:.3f}, predicted {pred:.3f}, error {mae:.3f}; keep {keep:.3f}")
    return lines


def k2c_predict(net, rows, rooms: np.ndarray, device: str, idx=None, chunk: int = 1024) -> tuple:
    """K_2c's hazard logits and HP shares [n, 4] for these rows (idx: a subset) and their chains."""
    import torch
    idx = np.arange(len(rows)) if idx is None else np.asarray(idx)
    zs, hs = [], []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            part = idx[i:i + chunk]
            T = rows.tensors(device, part)
            z, hp = net(*T[:6], torch.as_tensor(rooms[part], device=device))
            zs.append(z.float().cpu().numpy())
            hs.append(hp.float().cpu().numpy())
    if not zs:
        return np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)
    return np.concatenate(zs), np.concatenate(hs)


def cmd_k2c(a):
    """K_2c (stsbot/strategy/k2cnet.py): the death hazard on each of the next four nodes of the line actually taken
    and the HP share after each given survival, from V_2's act 2 rows (v2_rows with chains), started from K_2."""
    import torch

    from stsbot.progress import Progress
    from stsbot.strategy import k2cnet as K
    from stsbot.strategy import v3net as V
    torch.manual_seed(a.seed)
    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out, a.steps, unit="steps", name=a.name)
    places = v3_places(a.places)
    if V.START in places:
        raise SystemExit("k2c: rows and boss only (--places rows,boss1)")
    if a.act == 1 and a.option_entries:
        raise SystemExit("k2c --act 1: path options already record their entry node; omit --option-entries")
    ch, info = {}, []
    if a.act == 3:
        rows, _, w, keys = v3_rows(a.data.split(","), places, branches=not a.no_branches, chains=ch, row_info=info)
    else:
        rows, _, w, keys = (v2_rows if a.no_cache else v2_rows_cached)(
            a.data.split(","), places, branches=not a.no_branches, row_info=info, option_entries=a.option_entries,
            chains=ch, act=a.act)
    hp0 = np.array([h for _, h, _ in info], np.float32)
    del info
    has = (ch["hz"] >= 0).any(1)
    held = held_keys(split_keys(keys, a.split_by_act2), a.val, a.split_seed)
    tr, va = np.where(~held & has)[0], np.where(held & has)[0]
    dev = torch.device(a.device)
    if a.name == a.init:
        raise SystemExit("k2c: candidate name must differ from its initializer")
    if a.init_chain:
        net, base_ck = K.load(MODELS / a.init / "net.pt", "cpu")
        if int(base_ck.get("act", 2)) != a.act:
            raise SystemExit("k2c --init-chain: initializer belongs to another act")
        if (base_ck.get("val", 0.1), base_ck.get("split_seed", 0), bool(base_ck.get("split_by_act2"))) != (
                a.val, a.split_seed, bool(a.split_by_act2)):
            raise SystemExit("k2c --init-chain: preserve the initializer's held-out split")
    else:
        base, base_ck = V.load(MODELS / a.init / "net.pt", "cpu")
        if a.act == 1 and (base_ck.get("act") != 1 or base_ck.get("target") != "death0"):
            raise SystemExit("k2c --act 1: initialize from an act 1 --target death0 network")
        net = K.from_v3(base, arch=a.arch)
    if not len(tr) or not len(va):
        raise SystemExit("k2c: both training and held-out chain targets are required")
    net = net.to(dev)
    T = rows.tensors(dev)
    trooms = torch.as_tensor(ch["rooms"], device=dev)
    thz, thp = torch.as_tensor(ch["hz"], device=dev), torch.as_tensor(ch["hp"], device=dev)
    tw = torch.as_tensor(np.asarray(w, np.float32), device=dev)
    if a.trunk_lr_scale != 1.0:
        trunk_params = [p for n, p in net.named_parameters() if n.startswith("v.")]
        head_params = [p for n, p in net.named_parameters() if not n.startswith("v.")]
        opt = torch.optim.AdamW([
            {"params": trunk_params, "lr": a.lr * a.trunk_lr_scale},
            {"params": head_params, "lr": a.lr},
        ], weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    print(time.strftime("%H:%M:%S"), f"{len(keys)} rows ({len(tr)} train, {len(va)} held out with a chain target; "
          f"{len(set(keys))} starts); node targets: {int((ch['hz'] >= 0).sum())} deaths/lives, "
          f"{int((ch['hp'] >= 0).sum())} HP shares; init {a.init}", flush=True)

    def losses(idx):
        ii = torch.as_tensor(idx, device=dev)
        z, hp = net(*(t[ii] for t in T[:6]), trooms[ii])
        y = thz[ii]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z, y.clamp(min=0), reduction="none") * (y >= 0)
        mse = (hp - thp[ii]) ** 2 * (thp[ii] >= 0)
        ww = tw[ii]
        return (bce.sum(1) * ww).sum(), (mse.sum(1) * ww).sum(), ww.sum()

    def held_loss():
        net.eval()
        b = m = n = 0.0
        with torch.no_grad():
            for i in range(0, len(va), 1024):
                lb, lm, lw = losses(va[i:i + 1024])
                b, m, n = b + float(lb), m + float(lm), n + float(lw)
        held_loss.parts = (b / max(n, 1e-9), m / max(n, 1e-9))
        return (b + a.hp_weight * m) / max(n, 1e-9)

    z0, h0 = k2c_predict(net, rows, ch["rooms"], dev, va)
    vl0 = held_loss()
    print(time.strftime("%H:%M:%S"), f"step 0: held out {vl0:.5f} (deaths {held_loss.parts[0]:.5f}, HP {held_loss.parts[1]:.5f})",
          flush=True)
    best, best_step, log = vl0, 0, [{"step": 0, "val": vl0, "val_death": held_loss.parts[0], "val_hp": held_loss.parts[1]}]
    early_stop(prog, a, best_step)
    meta = {"data": a.data, "init": a.init, "places": sorted(places), "val": a.val, "split_seed": a.split_seed,
            "split_by_act2": a.split_by_act2, "act": a.act, "hp_weight": a.hp_weight, "init_chain": a.init_chain,
            "arch": getattr(net, "arch", "v1"), "trunk_lr_scale": a.trunk_lr_scale}
    K.save(net, out / "net.pt", {**meta, "step": 0})
    rng = np.random.default_rng(a.seed)
    for step in range(1, a.steps + 1):
        net.train()
        lb, lm, lw = losses(tr[rng.integers(0, len(tr), size=min(a.batch, len(tr)))])
        loss = (lb + a.hp_weight * lm) / lw
        opt.zero_grad()
        loss.backward()
        opt.step()
        prog.step(1)
        if step % a.val_every == 0 or step == a.steps:
            vl = held_loss()
            log.append({"step": step, "train": float(loss.item()), "val": vl, "val_death": held_loss.parts[0],
                        "val_hp": held_loss.parts[1]})
            if vl < best:
                best, best_step = vl, step
                early_stop(prog, a, best_step)
                K.save(net, out / "net.pt", {**meta, "step": step})
            print(time.strftime("%H:%M:%S"), f"step {step}: train {loss.item():.5f}, held out {vl:.5f} (deaths "
                  f"{held_loss.parts[0]:.5f}, HP {held_loss.parts[1]:.5f}; best {best:.5f} at {best_step})", flush=True)
            if step - best_step >= a.patience:
                break
    prog.finish()
    with open(out / "log.jsonl", "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")
    net, _ = K.load(out / "net.pt", dev)
    z1, h1 = k2c_predict(net, rows, ch["rooms"], dev, va)
    sub = {k: v[va] for k, v in ch.items()}
    lines = [f"{a.name}: best held-out loss {best:.5f} at step {best_step} (start {vl0:.5f}); held-out rows "]
    lines += k2c_tables(z1, h1, sub, hp0[va], np.asarray(w)[va], "best, against the start (K_2's logit on every node):",
                        other=(a.init, z0))
    print("\n".join(lines), flush=True)
    (out / "train-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_k3h(a):
    """K_3h (stsbot/strategy/k3hnet.py; research/2026-12-10-k-serce/projekt.md): the chance to beat the Heart along a
    given path of act 3's map. From V_3's act 3 rows with chains (v3_rows, the main lines only): each row's chain is the
    line's next four nodes; the hazards and HP learn from every row with a chain, H_k (the Heart given the chain's first
    k nodes lived through; --heads step, the default since 2026-12-10 11:52) from every node k the line entered and lived
    through (H_k sees only the first k rooms, so a later death is no leak), on rows that can still hold the three keys
    (since 2026-12-10 11:42; k3h1a1 learnt H on those rows too). --heads last: H only after the fourth node, from rows
    whose line did not die inside its chain (k3h1a1, k3h1b1, k3h1b2). Starts from
    a learnt V_3 (--init), frozen unless --trunk-lr-scale is above 0. The report sets the held-out log loss of the Heart
    along the line's own chain (survival * H) beside V_3's on the same rows: K_3h sees the path the line took and V_3 does
    not, so this measures the fit, not the choices (research/2026-12-10-k-serce/k3h_options.py measures those)."""
    import torch

    from stsbot.progress import Progress
    from stsbot.strategy import k3hnet as K
    from stsbot.strategy import v3net as V
    torch.manual_seed(a.seed)
    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out, a.steps, unit="steps", name=a.name)
    places = v3_places(a.places)
    if V.START in places:
        raise SystemExit("k3h: rows and bosses only (--places rows,boss)")
    if a.name == a.init:
        raise SystemExit("k3h: candidate name must differ from its initializer")
    base, base_ck = V.load(MODELS / a.init / "net.pt", "cpu")
    ch, info, ok = {}, [], []
    rows, y, w, keys = v3_rows(a.data.split(","), places, branches=False, with_paths=base.paths != "none", chains=ch,
                               row_info=info, row_ok=ok)
    del info
    y = np.asarray(y, np.float32)
    has = (ch["hz"] >= 0).any(1)
    # H's rows: no death inside the chain, and the three keys still to be had (else the policy values the place 0 by
    # the game's rule and V_3 never learnt it; those rows teach the hazards only)
    ok = np.asarray(ok, bool)
    lived = has & ~(ch["hz"] == 1).any(1) & ok  # --heads last: H after the fourth node, chains lived through
    held = held_keys(split_keys(keys, a.split_by_act2), a.val, a.split_seed)
    tr, va = np.where(~held & has)[0], np.where(held & has)[0]
    if not len(tr) or not len(va):
        raise SystemExit("k3h: both training and held-out rows with a chain are required")
    dev = torch.device(a.device)
    net = K.from_v3(base, freeze=a.trunk_lr_scale <= 0).to(dev)
    T = rows.tensors(dev)
    trooms = torch.as_tensor(ch["rooms"], device=dev)
    thz, thp = torch.as_tensor(ch["hz"], device=dev), torch.as_tensor(ch["hp"], device=dev)
    ty, tl, tok = (torch.as_tensor(y, device=dev), torch.as_tensor(lived, device=dev),
                   torch.as_tensor(ok, device=dev))
    step_heads = a.heads == "step"  # H_k after each node k the line lived through (the user's idea 2026-12-10 11:48)
    n_h = [int(((ch["hz"][idx, k] == 0) & ok[idx]).sum()) for idx in (tr, va) for k in range(K.STEPS)]
    tw = torch.as_tensor(np.asarray(w, np.float32), device=dev)
    head_params = [p for n_, p in net.named_parameters() if not n_.startswith("v.")]
    groups = [{"params": head_params, "lr": a.lr}]
    if a.trunk_lr_scale > 0:
        groups.append({"params": [p for n_, p in net.named_parameters() if n_.startswith("v.")],
                       "lr": a.lr * a.trunk_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    h_rows = (f"H after nodes 1-4: train {n_h[:K.STEPS]}, held out {n_h[K.STEPS:]}" if step_heads else
              f"H rows (lived through the chain): {int(lived[tr].sum())} train, {int(lived[va].sum())} held out")
    print(time.strftime("%H:%M:%S"), f"{len(keys)} rows ({len(tr)} train, {len(va)} held out with a chain; "
          f"{len(set(keys))} starts); {h_rows}; heads {a.heads}; init {a.init} "
          f"({'frozen' if a.trunk_lr_scale <= 0 else 'learning'})", flush=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def run(ii):
        return net(*(t[ii] for t in T[:9]), trooms[ii])

    def losses(idx):
        ii = torch.as_tensor(idx, device=dev)
        z, hp, heart = run(ii)
        yz, yh, ww = thz[ii], thp[ii], tw[ii]
        lz = (bce(z, yz.clamp(min=0), reduction="none") * (yz >= 0)).sum(1)
        lh = ((hp - yh) ** 2 * (yh >= 0)).sum(1)
        if step_heads:  # every node k the line entered and lived through, the keys still to be had at the start
            m = ((yz == 0) & tok[ii][:, None]).float()
            lH = (bce(heart, ty[ii][:, None].expand_as(heart), reduction="none") * m).sum(1)
            nH = m.sum(1)
        else:
            nH = tl[ii].float()
            lH = bce(heart[:, K.STEPS - 1], ty[ii], reduction="none") * nH
        return (lz * ww).sum(), (lh * ww).sum(), (lH * ww).sum(), ww.sum(), (nH * ww).sum()

    def held_loss():
        net.eval()
        tot = np.zeros(5)
        with torch.no_grad():
            for i in range(0, len(va), 1024):
                tot += np.array([float(x) for x in losses(va[i:i + 1024])])
        lz, lh, lH, n, nl = tot
        held_loss.parts = (lz / max(n, 1e-9), lh / max(n, 1e-9), lH / max(nl, 1e-9))
        return (lz + a.hp_weight * lh) / max(n, 1e-9) + a.heart_weight * lH / max(nl, 1e-9)

    def path_ll(idx):
        """(K_3h along the line's own chain, V_3) log loss of the Heart on these rows, weighted."""
        net.eval()
        pk, pv = [], []
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                ii = torch.as_tensor(idx[i:i + 1024], device=dev)
                z, _, heart = run(ii)
                pk.append(K.path_value(z, heart, trooms[ii], a.heads).cpu().numpy())
                pv.append(torch.sigmoid(net.v(*(t[ii] for t in T[:9])).float()).cpu().numpy())
        yy, ww = y[idx], np.asarray(w, np.float64)[idx]

        def ll(p):
            p = np.clip(np.concatenate(p), 1e-6, 1 - 1e-6)
            return float(np.sum(ww * -(yy * np.log(p) + (1 - yy) * np.log(1 - p))) / ww.sum())
        return ll(pk), ll(pv)

    vl0 = held_loss()
    k0, v0 = path_ll(va)
    print(time.strftime("%H:%M:%S"), f"step 0: held out {vl0:.5f} (deaths {held_loss.parts[0]:.5f}, HP "
          f"{held_loss.parts[1]:.5f}, H {held_loss.parts[2]:.5f}); Heart along the own chain {k0:.5f}, V_3 {v0:.5f}",
          flush=True)
    best, best_step = vl0, 0
    log = [{"step": 0, "val": vl0, "val_death": held_loss.parts[0], "val_hp": held_loss.parts[1],
            "val_h": held_loss.parts[2], "path_ll": k0, "v3_ll": v0}]
    early_stop(prog, a, best_step)
    meta = {"data": a.data, "init": a.init, "places": sorted(places), "val": a.val, "split_seed": a.split_seed,
            "split_by_act2": a.split_by_act2, "hp_weight": a.hp_weight, "heart_weight": a.heart_weight,
            "trunk_lr_scale": a.trunk_lr_scale, "heads": a.heads}
    K.save(net, out / "net.pt", {**meta, "step": 0})
    rng = np.random.default_rng(a.seed)
    for step in range(1, a.steps + 1):
        net.train()
        net.v.eval()  # the base's dropout stays off even when it learns
        lz, lh, lH, n, nl = losses(tr[rng.integers(0, len(tr), size=min(a.batch, len(tr)))])
        loss = (lz + a.hp_weight * lh) / n + a.heart_weight * lH / nl.clamp(min=1e-9)
        opt.zero_grad()
        loss.backward()
        opt.step()
        prog.step(1)
        if step % a.val_every == 0 or step == a.steps:
            vl = held_loss()
            log.append({"step": step, "train": float(loss.item()), "val": vl, "val_death": held_loss.parts[0],
                        "val_hp": held_loss.parts[1], "val_h": held_loss.parts[2]})
            if vl < best:
                best, best_step = vl, step
                early_stop(prog, a, best_step)
                K.save(net, out / "net.pt", {**meta, "step": step})
            print(time.strftime("%H:%M:%S"), f"step {step}: train {loss.item():.5f}, held out {vl:.5f} (deaths "
                  f"{held_loss.parts[0]:.5f}, HP {held_loss.parts[1]:.5f}, H {held_loss.parts[2]:.5f}; best {best:.5f} "
                  f"at {best_step})", flush=True)
            if step - best_step >= a.patience:
                break
    prog.finish()
    net, _ = K.load(out / "net.pt", dev)
    k1, v1 = path_ll(va)
    log.append({"best_step": best_step, "path_ll": k1, "v3_ll": v1})
    with open(out / "log.jsonl", "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")
    lines = [f"{a.name}: best held-out loss {best:.5f} at step {best_step} (start {vl0:.5f}); held-out log loss of the "
             f"Heart along the line's own chain {k1:.5f} (start {k0:.5f}), V_3 {v1:.5f} on the same rows"]
    print("\n".join(lines), flush=True)
    (out / "train-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_k2ceval(a):
    """K_2c's gate tables on act 2 data sets (data/act2/<test>/parts), against K_2 (--vs: its logit on every node)."""
    import torch

    from stsbot.strategy import k2cnet as K
    from stsbot.strategy import v3net as V
    dev = torch.device(a.device)
    net, ck = K.load(MODELS / a.name / "net.pt", dev)
    places = set(ck.get("places") or v3_places("rows,boss1"))
    act = int(ck.get("act", 2))
    if act == 1 and a.option_entries:
        raise SystemExit("k2ceval: act 1 path options already record their entry node")
    vs = None
    if a.vs:  # another K_2c (e.g. k2c2 against k2c1), or K_2 from a V_3-style network
        try:
            vs = K.load(MODELS / a.vs / "net.pt", dev)[0]
        except ValueError:
            vs = K.from_v3(V.load(MODELS / a.vs / "net.pt", "cpu")[0]).to(dev)
    for test in a.test.split(","):
        ch, info = {}, []
        if act == 3:
            rows, _, w, keys = v3_rows([test], places, branches=not a.no_branches, row_info=info, chains=ch)
        else:
            rows, _, w, keys = v2_rows([test], places, branches=not a.no_branches, row_info=info,
                                     option_entries=a.option_entries, chains=ch, act=act)
        hp0 = np.array([h for _, h, _ in info], np.float32)
        idx = np.where((ch["hz"] >= 0).any(1))[0]
        if a.held:
            idx = idx[held_keys(split_keys(keys[idx], ck.get("split_by_act2", False)), ck.get("val", 0.1),
                                ck.get("split_seed", 0))]
        z, hp = k2c_predict(net, rows, ch["rooms"], dev, idx)
        other = (a.vs, k2c_predict(vs, rows, ch["rooms"], dev, idx)[0]) if vs is not None else None
        sub = {k: v[idx] for k, v in ch.items()}
        print("\n".join(k2c_tables(z, hp, sub, hp0[idx], np.asarray(w)[idx], f"{a.name} on {test}: {len(idx)} rows with "
                                   f"a chain target", other)), flush=True)


def cmd_act4(a):
    """Act 4's starts of act 3 data as scripts/act4_data.py lines (data/act4/<name>/parts), for scripts/act4_value.py
    eval: W_4 at the start (--point start) and, from playouts with act 4's value policy trace, the shop, elite and Heart
    networks at their points. Takes scripts/act3_rest.py's option lines (a playout: [reached act 4, its state, ...,
    act 4's fights]) and scripts/act3_play.py's playouts (also act2_play.py a3data's: a dict with act4, a4 and trace)."""
    out = ROOT / "data" / "act4" / a.name / "parts"
    out.mkdir(parents=True, exist_ok=True)
    n = won = 0
    for name in a.data.split(","):
        for part in sorted((DATA / name / "parts").glob("*.jsonl")):
            recs = []
            with open(part, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    w4c = iter(x.get("w4c") or [])
                    for k, p in enumerate(x["playouts"]):
                        if isinstance(p, dict):  # act3_play.py's playout
                            if p.get("error") or p.get("act4") is None or p.get("a4") is None:
                                continue
                            recs.append({"seed": int(x["seed"]), "v": len(recs), "kind": "a3", "ops": [],
                                         "state": p["act4"], "w4": 0.0, "fast": [], "bot": a.bot,
                                         "playouts": [p["a4"]], "trace": [p.get("trace")],
                                         "policy": x.get("act4_policy"), "human": x.get("human"),
                                         "act3": {"v": x["v"], "option": None, "playout": k}})
                            n, won = n + 1, won + p["a4"][0]
                            continue
                        if not p[0]:
                            continue
                        w4 = next(w4c, 0.0)
                        if len(p) < 4 or p[3] is None or p[1] is None:
                            continue
                        recs.append({"seed": int(x["seed"]), "v": len(recs), "kind": "a3", "ops": [], "state": p[1],
                                     "w4": w4, "fast": [], "bot": a.bot, "playouts": [p[3]],
                                     "policy": x.get("policy"), "human": x.get("human"),
                                     "act3": {"v": x["v"], "option": x["option"], "playout": k}})
                        n, won = n + 1, won + p[3][0]
            if recs:
                with open(out / f"{name}-{part.name}", "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
    print(f"{n} act 4 starts, {won} Hearts beaten ({won / max(n, 1):.4f}) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="act3_rest.py data sets, comma-separated (data/act3/<name>/parts)")
    t.add_argument("--name", required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--init", default="", help="start from a learnt W_4 (data/act4/models/<name>) or an earlier B_3")
    t.add_argument("--init-judge", default="", help="start from this fight judge's trunk")
    t.add_argument("--val", type=float, default=0.1)
    t.add_argument("--split-seed", type=int, default=0, help="the held-out starts' split (the same for all networks of "
                   "an ensemble, so that eval --held sees starts none of them learnt)")
    t.add_argument("--d", type=int, default=96)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--val-every", type=int, default=250)
    t.add_argument("--patience", type=int, default=3000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--pair-weight", type=float, default=0.0)
    t.add_argument("--pair-batch", type=int, default=512)
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--name", required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--held", action="store_true", help="only the starts held out in the first network's training")
    e.add_argument("--vs", default="", help="other networks: their measures and deciles on the same rows and the paired log "
                                            "loss difference, clustered by start")
    e.add_argument("--device", default="cpu")
    e.set_defaults(func=cmd_eval)
    v = sub.add_parser("v3", help="learn V_3 (any act 3 place) or W_3 (--places start) on act3_play.py's playouts; "
                       "with --act 2 V_2 or W_2 on act2_play.py's")
    v.add_argument("--data", required=True, help="act3_play.py data sets (data/act3/<name>/parts), comma-separated")
    v.add_argument("--camp-data", default="", help="act3_rest.py data sets for the first boss's start (B_3's data)")
    v.add_argument("--name", required=True)
    v.add_argument("--init", required=True, help="a B_3 or V_3 (data/act3/models) or W_4 (data/act4/models), or "
                   "scratch[:d=192,layers=4,heads=6] for random weights of that build (default d=96, layers=3, heads=4)")
    v.add_argument("--places", default="rows,boss", help="rows,boss (V_3), start (W_3), boss1, boss2, lo-hi (rows)")
    v.add_argument("--act", type=int, default=3, choices=(1, 2, 3),
                   help="2: V_2 and W_2 on act2_play.py's playouts (data/act2/<name>/parts; places rows,boss1 and start); "
                   "1: V_1 on act1_play.py's (data/act1/<name>/parts; places rows,boss1)")
    v.add_argument("--no-branches", action="store_true", help="leave the option sets' lines out (main lines only)")
    v.add_argument("--no-cache", action="store_true", help="--act 2: build the rows from the part files, without "
                   "data/act3/cache (v2_rows_cached: the first training on a set of data saves its rows, the next read them)")
    v.add_argument("--pair-weight", type=float, default=0.0, help="also learn the twins' differences: each twin (a start with "
                                                                  "one change) against its start on shared playout seeds, "
                                                                  "at the start row and each main playout's first place")
    v.add_argument("--pair-batch", type=int, default=512, help="twin pairs a step")
    v.add_argument("--boot-w", default="", help="act 2: W_3 networks (comma-separated, data/act3/models) for a "
                   "target that mixes in W_3 at each playout's act 3 start, a3 (0 for a line that died in act 2): "
                   "(1 - --boot-alpha) * Heart + --boot-alpha * that; the held-out loss and the early stop stay on the "
                   "Heart (Gemini audit 2026-12-10, 6.2: less label noise far from the Heart); option lines keep the Heart")
    v.add_argument("--boot-alpha", type=float, default=0.0, help="--boot-w's share (0: rows built alike, the Heart "
                   "learnt: the control)")
    v.add_argument("--aux-weight", type=float, default=0.0, help="act 3: also learn P(act 4) on the heads' spare "
                   "act4 column (act_judge.OUTPUTS, v3net head_column), this weight times its log loss; the policies read only column 0, the "
                   "early stop stays on the Heart (Gemini audit 2026-12-10, 5.4: a denser target than the Heart bit)")
    v.add_argument("--data-half", type=int, choices=(0, 1), default=None,
                   help="learn on one half of the training starts only (a hash of the start, apart from --split-seed): "
                        "an ensemble's halves on disjoint data, for est=double (name them so that every other network "
                        "is of one half: v2x1, v2x3 half 0; v2x2, v2x4 half 1)")
    v.add_argument("--pair-data", default="", help="the pair loss only on these sets of --data, comma-separated (e.g. "
                   "the map twins h25mt; default every set)")
    v.add_argument("--allow-bad", default="", help="these --data sets may be marked as made from wrong act 2 starts "
                   "(stsbot/bad_data.py): their games are real, only the starts were unusual; each needs a --set-weight "
                   "below 1 (the user's decision of 2026-12-04 08:12)")
    v.add_argument("--set-weight", default="", help="name=factor,...: those --data (or --camp-data) sets' rows weigh "
                   "factor times as much in training (e.g. the current policy's rounds among older ones)")
    v.add_argument("--recency-decay", type=float, default=1.0,
                   help="exponential training weight decay per older round (e.g. 0.7; 1.0 off, val stays unweighted)")
    v.add_argument("--round-groups", default="",
                   help="optional semicolon-separated round groups oldest->newest for --recency-decay / --val-current-round")
    v.add_argument("--val-current-round", action="store_true",
                   help="restrict held-out early stopping strictly to the newest round's datasets")
    v.add_argument("--target", default="heart", choices=("heart", "death0", "death4"),
                   help="what the network learns (act 2): the game's Heart, or the row's own line dying on this node "
                        "(death0) or on it or the next three (death4): the short-horizon network K_2")
    v.add_argument("--k2c", default="", help="act 1/2: a matching-act chain network (data/act3/models, act3_value.py k2c), frozen inside "
                   "V_2 on the chains of four nodes from each row's node (v3net.with_k2c); its new parts start at zero")
    v.add_argument("--k2c-mode", default="sum", choices=("sum", "set"), help="--k2c: sum (the least and the mean death "
                   "within 4 over the chains and the best expected HP into the trunk) or set (each chain scored, the "
                   "soft maximum added to the logit)")
    v.add_argument("--k2", default="", help="K_2 networks (data/act3/models, learnt with --target death0|death4), "
                   "e.g. k2d0: frozen, their logits for the same row are a new input at zero (v3net.with_k2)")
    v.add_argument("--focus", default="", help="act 2: rows that decide the elite's price weigh more in training and in the "
                   "early stop (the report stays unweighted): ROOM<HP=W, e.g. ELITE<0.4=10 (rows entering an ELITE node "
                   "below 40%% of max HP weigh 10), and entries=W (each path option's own node, with --option-entries)")
    v.add_argument("--val-data", default="", help="the early stop (best held-out step) and the report on these sets' "
                   "held-out starts only, comma-separated (e.g. the current policy's rounds); the other sets' held-out "
                   "starts stay out of training")
    v.add_argument("--option-entries", action="store_true", help="--act 2: also each path option's own node (the state "
                   "on entering it) with each seed's Heart, 0 for a line that died there; rebuilt from the option's label "
                   "and the act 2 map of our own starts where the set did not record it (before 2026-11-26)")
    v.add_argument("--split-by-act2", action="store_true", help="the held-out split (and --data-half) by the act 2 "
                   "seed of our starts: every act 3 line from one act 2 start on one side (they share the act 3 map, the "
                   "boss and the replays' play seeds); people's and the generator's starts as before")
    v.add_argument("--exclude-starts", default="", help="state sets of held-out starts (e.g. o3at): every row of ours "
                   "from their act 2 starts is left out of training (it shares the act 3 map, boss and play seeds with "
                   "those starts' test playouts)")
    v.add_argument("--pair-kinds", default="twins", help="the pairs of --pair-weight, comma-separated: twins (a twin and "
                   "its start), options (an option set's options on one seed, each with the set's rest or first option, "
                   "where both lines enter the same node), paths (act 2 with --option-entries: a path option set's "
                   "options on one seed, each with the first option, at their own nodes, a death there as 0)")
    v.add_argument("--path-pair-weight", type=float, default=None, help="act 3 --pair-kinds paths: the path option "
                   "pairs' weight (default --pair-weight); they teach the whole network even with --counter-term")
    v.add_argument("--path-pair-state", choices=("arrival", "choice"), default="arrival", help="act 3 --pair-kinds paths: "
                   "each option's pair row from its first point after entering its node (arrival) or from the state "
                   "before the choice at that node, as the policy values it (choice: an extra row of weight 0)")
    v.add_argument("--path-lr", type=float, help="the path parts' learning rate (default: --lr); they start at zero")
    v.add_argument("--counter-term", action="store_true", help="a learnt number per relic counter token added to the "
                   "logit (v3net make_v3 cterm), at zero at first; with --pair-weight and --pair-twins counter it learns "
                   "the counters' price from their twins (2026-12-09, after v3zu/v3zv in PLAN.md 2.2)")
    v.add_argument("--counter-lr", type=float, default=1e-2, help="--counter-term's learning rate")
    v.add_argument("--feature-term", default="", help="short paths from a state's numbers to the logit, learnt from the "
                   "twin pairs only like the counter term (v3net fterm; 2026-12-10): gold (a piecewise linear function "
                   "of the gold); give the twins with --pair-weight and --pair-twins (e.g. gold)")
    v.add_argument("--feature-lr", type=float, default=None, help="--feature-term's learning rate (default --counter-lr)")
    v.add_argument("--counter-only-term", action="store_true", help="--counter-term: the --counter-relics' counters "
                   "reach the logit only through the term, the rest of the network sees their plain tokens (round 4 of "
                   "the 2026-12-09 test: else the rest learnt them from the rows' correlations and the two pulled apart)")
    v.add_argument("--counter-relics", default="", help="--counter-term: the relics whose numbers learn, comma-separated "
                   "(default those with counter twins, variants.COUNTER_FLIPS); the others stay at zero")
    v.add_argument("--counter-rows", action="store_true", help="--counter-term learns from the rows too, and the pairs "
                   "move the whole network (the first test, v3cc: the term took the rows' correlations and overshot); "
                   "default: the twin pairs teach the term only and the rows the rest")
    v.add_argument("--pair-twins", default="", help="the pair loss's twins only of these kinds (their ops, e.g. "
                   "counter or counter,potion,unpotion); default every kind")
    v.add_argument("--train-only", choices=("counters", "chains"), help="chains: learn only sum-adapter weights with frozen backbone/K1/bias; counters: learn relic counter rows of the "
                   "relic tables, the rest frozen (with --pair-weight and data with counter twins, e.g. o3ra)")
    v.add_argument("--paths", default="none", choices=("none", "stats", "set"),
                   help="the map's paths in the input (stsbot.strategy.v3net; needs act3_maps.py's maps.jsonl)")
    v.add_argument("--heads", type=int, default=18, help="18: a head per place; 1: one head, the place an input")
    v.add_argument("--device", default="cpu")
    v.add_argument("--val", type=float, default=0.1)
    v.add_argument("--split-seed", type=int, default=0)
    v.add_argument("--lr", type=float, default=1e-4)
    v.add_argument("--wd", type=float, default=0.01)
    v.add_argument("--batch", type=int, default=512)
    v.add_argument("--steps", type=int, default=20000)
    v.add_argument('--min-best-step', type=int, default=0,
                   help='experimental: select only checkpoints at or after this step, even if step 0 is better; default 0')
    v.add_argument("--val-every", type=int, default=50)
    v.add_argument("--patience", type=int, default=1500)
    v.add_argument("--grad-clip", type=float, default=1.0, help="clip gradient norm (<= 0 disables)")
    v.add_argument("--ema", type=float, default=0.0, help="EMA weight decay for held-out eval/saving (e.g. 0.995; 0 off)")
    v.add_argument("--importance-sampling", action="store_true",
                   help="sample training rows proportional to their weight with unweighted batch BCE (lower variance with --focus/--set-weight)")
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(func=cmd_v3)
    ve = sub.add_parser("v3eval", help="V_3 or W_3 networks against act3_play.py's playouts")
    ve.add_argument("--name", required=True, help="networks (comma-separated): each row by those that learnt its place")
    ve.add_argument("--vs", default="", help="other networks: the paired log loss difference, clustered by start")
    ve.add_argument("--test", required=True)
    ve.add_argument("--camp-data", default="")
    ve.add_argument("--no-branches", action="store_true", help="leave the option sets' lines out")
    ve.add_argument("--held", action="store_true", help="only the starts held out in the first network's training")
    ve.add_argument("--act", type=int, default=3, choices=(1, 2, 3), help="2: V_2 or W_2 against act2_play.py's playouts "
                    "(data/act2); 1: V_1 against act1_play.py's (data/act1)")
    ve.add_argument("--target", default="", choices=("", "heart", "death0", "death4"),
                    help="what is predicted (default: the first network's v3 --target)")
    ve.add_argument("--device", default="cpu")
    ve.set_defaults(func=cmd_v3eval)
    kc = sub.add_parser("k2c", help="K_2c: death on each of the next four nodes and the HP after each (act 2)")
    kc.add_argument("--act", type=int, default=2, choices=(1, 2, 3), help="3: K_3c; 1: K_1c on act1_play data; 2: K_2c (default)")
    kc.add_argument("--data", required=True, help="act1_play.py or act2_play.py data sets, comma-separated")
    kc.add_argument("--name", required=True)
    kc.add_argument("--init", required=True, help="K_2 (data/act3/models, v3 --target death0), its trunk and heads")
    kc.add_argument("--init-chain", action="store_true", help="fine-tune an existing chain checkpoint, keeping its held-out split")
    kc.add_argument("--places", default="rows,boss1")
    kc.add_argument("--option-entries", action="store_true", help="also each path option's own node (as v3)")
    kc.add_argument("--no-branches", action="store_true", help="leave the option sets' lines out")
    kc.add_argument("--no-cache", action="store_true", help="build the rows without data/act3/cache")
    kc.add_argument("--split-by-act2", action="store_true")
    kc.add_argument("--hp-weight", type=float, default=5.0, help="the HP shares' squared error in the loss, times this")
    kc.add_argument("--arch", default="v1", choices=("v1", "v2"), help="chain head architecture (v1: legacy, v2: HP residual + step-isolated base logit)")
    kc.add_argument("--trunk-lr-scale", type=float, default=1.0, help="LR multiplier for the initialized trunk net.v parameters")
    kc.add_argument("--device", default="cpu")
    kc.add_argument("--val", type=float, default=0.1)
    kc.add_argument("--split-seed", type=int, default=0)
    kc.add_argument("--lr", type=float, default=1e-4)
    kc.add_argument("--wd", type=float, default=0.01)
    kc.add_argument("--batch", type=int, default=512)
    kc.add_argument("--steps", type=int, default=20000)
    kc.add_argument("--val-every", type=int, default=50)
    kc.add_argument("--patience", type=int, default=1500)
    kc.add_argument("--seed", type=int, default=0)
    kc.set_defaults(func=cmd_k2c)
    kh = sub.add_parser("k3h", help="K_3h: the chance to beat the Heart along a given act 3 path (survival * H)")
    kh.add_argument("--data", required=True, help="act 3 data sets (act3_play.py), comma-separated")
    kh.add_argument("--name", required=True)
    kh.add_argument("--init", required=True, help="a learnt V_3 (data/act3/models): the base of H and the chains' state")
    kh.add_argument("--places", default="rows,boss")
    kh.add_argument("--split-by-act2", action="store_true")
    kh.add_argument("--hp-weight", type=float, default=5.0, help="the HP shares' squared error in the loss, times this")
    kh.add_argument("--heart-weight", type=float, default=1.0, help="H's log loss in the loss, times this")
    kh.add_argument("--heads", default="step", choices=("step", "last"), help="step: H after each of the chain's nodes "
                    "the line lived through (the user's idea 2026-12-10 11:48); last: H only after the fourth node, from "
                    "chains lived through (the first networks)")
    kh.add_argument("--trunk-lr-scale", type=float, default=0.0, help="0: V_3 frozen (default); above 0: it learns at "
                    "--lr times this")
    kh.add_argument("--device", default="cpu")
    kh.add_argument("--val", type=float, default=0.1)
    kh.add_argument("--split-seed", type=int, default=0)
    kh.add_argument("--lr", type=float, default=1e-3)
    kh.add_argument("--wd", type=float, default=1e-4)
    kh.add_argument("--batch", type=int, default=512)
    kh.add_argument("--steps", type=int, default=6000)
    kh.add_argument("--val-every", type=int, default=50)
    kh.add_argument("--patience", type=int, default=800)
    kh.add_argument("--seed", type=int, default=0)
    kh.set_defaults(func=cmd_k3h)
    ke = sub.add_parser("k2ceval", help="K_2c's gate tables on act 2 data sets")
    ke.add_argument("--name", required=True)
    ke.add_argument("--test", required=True, help="act 2 data sets, comma-separated")
    ke.add_argument("--vs", default="", help="for comparison: another K_2c, or K_2 (a V_3-style network: its logit on every node)")
    ke.add_argument("--option-entries", action="store_true")
    ke.add_argument("--no-branches", action="store_true")
    ke.add_argument("--held", action="store_true", help="only the starts held out in the network's training")
    ke.add_argument("--device", default="cpu")
    ke.set_defaults(func=cmd_k2ceval)
    c = sub.add_parser("act4")
    c.add_argument("--data", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--bot", default="tm", help="the bot of the data's playouts (act3_rest.py --bot; data from before 2026-11-29 played tm_ufast by default)")
    c.set_defaults(func=cmd_act4)
    a = ap.parse_args(argv)
    if a.cmd in ("train", "v3", "k2c", "k3h"):  # learning never from data made from wrong act 2 starts, but --allow-bad
        from stsbot import bad_data
        act_ = getattr(a, "act", 3) if a.cmd in ("v3", "k2c") else 3
        root = ROOT / "data" / {1: "act1", 2: "act2"}.get(act_, "act3")
        names = [n for n in a.data.split(",") + getattr(a, "camp_data", "").split(",") if n]
        allow = {n for n in getattr(a, "allow_bad", "").split(",") if n}
        if allow:  # the user's decision of 2026-12-04 08:12: those games learn, at a lower weight than clean ones
            weight = {k: float(v) for k, v in (x.split("=") for x in getattr(a, "set_weight", "").split(",") if x)}
            if allow - set(names):
                raise SystemExit(f"--allow-bad: not in --data: {sorted(allow - set(names))}")
            heavy = sorted(n for n in allow if weight.get(n, 1.0) >= 1.0)
            if heavy:
                raise SystemExit(f"--allow-bad: give {', '.join(heavy)} a --set-weight below 1 (data made from wrong act 2 "
                                 "starts learn only at a lower weight than clean data)")
        bad_data.refuse(*[root / n for n in names if n not in allow])
        bad_data.refuse_simulated(*[root / n for n in names])  # simulated acts never learn (docs/todo.md 40)
    a.func(a)


if __name__ == "__main__":
    main()
