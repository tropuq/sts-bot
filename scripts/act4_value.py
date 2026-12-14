"""A learnt W_4 for learning from the end (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, step B): the
chance of killing the Heart from act 4's start, learnt on the real playouts of scripts/act4_data.py and measured on a
test set of the same kind (a4t: 16 playouts a state) against the state's true chance.

The network is the act judge's (stsbot.strategy.act_judge, its first output) on the state at act 4's start. With --base
it learns a correction on a predictor's logit (fast: the mean of the variant's fast playouts; w4: the computed W_4;
none): P = sigmoid(logit(base) + net(state)), so it starts where the predictor is. With --init-judge (and --base
none) the network starts from a fight judge's trunk, giving that judge's P(win) against the Heart at the state, and
learns what act 4's campfire, shop, elite and rewards add. Targets per variant: the share of
its playouts that killed the Heart, weighted by their number; with --soft a playout that won the elite counts the
fight judge's P(win) at its Heart's start instead of the Heart's result (less noise; right when the judge is right at
the Heart, which the report of act4_data.py checks). Variants are split by game: --val of the games are held out, and
the weights of the lowest held-out loss are kept.

    python -u scripts/act4_value.py train --data a4a,a4b --name w4a --device cuda [--base fast] [--soft]
    python -u scripts/act4_value.py eval --name w4a --test a4t       (--name w4a,w4b: the mean of their P)

Output: data/act4/models/<name>/net.pt, log.jsonl; eval: report.txt there (the network, the computed W_4 and the fast
playouts on the test set: scripts/act4_data.py's measures, by kind of variant).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from act4_data import KINDS, accuracy, fmt_acc, load, paired_log_loss  # noqa: E402

MODELS = ROOT / "data" / "act4" / "models"
EPS = 1e-4


def base_of(rows: list, kind: str) -> np.ndarray:
    if kind == "none":
        return np.full(len(rows), 0.5)
    if kind == "w4":
        return np.array([x["w4"] for x in rows])
    return np.array([np.mean(x["fast"]) if x.get("fast") else x["w4"] for x in rows])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def point_rows(rows: list, point: str) -> list:
    """The rows of one point of act 4 (stsbot.strategy.value_policy: shop, elite, heart) from variants played with a value
    policy: each real playout's state at that point (its trace) with that playout's result, as a row of its own (the
    state shaped by value_policy.point_state, the variant's seed and kind kept for the split and the report; pair: the
    start and the playout's index, so that only playouts on one seed pair up). "start" keeps the rows as they are.
    Option sets (scripts/human_act4.py --branch4, step A4.6): each option of a decision whose next point is this one
    gives a row per seed (kind "option": the state right after the option, its result on that seed), paired only with
    the decision's other options on the same seed; their playouts' later points give rows of kind "option_trace"."""
    if point == "start":
        return rows
    from stsbot.strategy.value_policy import POINTS, point_state
    out = []
    for x in rows:
        for k, (pl, tr) in enumerate(zip(x["playouts"], x.get("trace") or [])):
            s = (tr or {}).get(point)
            if s is not None:
                out.append({"seed": x["seed"], "v": x["v"], "kind": x["kind"], "state": point_state(s, point),
                            "playouts": [pl], "w4": x["w4"], "fast": [],
                            "pair": ("main", x["seed"], x.get("bot"), str(x.get("policy")),
                                     str((x.get("human") or {}).get("id")), k)})
        for kind, b in (x.get("branch4") or {}).items():
            own = b.get("point") == point
            later = POINTS.index(point) > POINTS.index(b.get("point", point)) if b.get("point") in POINTS else False
            for o in b["options"]:
                for n, res in enumerate(o["out"]):
                    if res is None:
                        continue
                    if own:
                        out.append({"seed": x["seed"], "v": x["v"], "kind": "option", "state": point_state(o["state"], point),
                                    "playouts": [res], "w4": x["w4"], "fast": [], "pair": ("option", x["seed"], kind, n)})
                    elif later:
                        s = ((o.get("trace") or [None] * (n + 1))[n] or {}).get(point)
                        if s is not None:
                            out.append({"seed": x["seed"], "v": x["v"], "kind": "option_trace",
                                        "state": point_state(s, point), "playouts": [res], "w4": x["w4"], "fast": []})
    return out


def encode(rows: list):
    from stsbot.strategy import act_judge as A
    r = A.empty(len(rows))
    for i, x in enumerate(rows):
        A.put_state(r, i, {**x["state"], "point": "act_start"})
    return r


def init_from_judge(net, path: str):
    """The fight judge's trunk into the act judge's network (both share tokens, layers and width): the card, relic and
    kind embeddings, the layers and the norm as they are; the boss token from the judge's encounter embedding (the act
    judge's boss id is the encounter's + 1); the scalar token's shared columns (act, floor, HP share, max HP, HP, deck
    size, potions) with the boss room folded into its bias, the other columns (point, keys, gold) at 0; output 0 from
    the judge's win logit. At the start the network gives the fight judge's P(win) against the state's boss with the
    state's deck, HP and potions; learning adds what lies between (act 4's campfire, shop, elite and its rewards)."""
    import torch

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import judge as J
    jn = J.load(path, "cpu")
    if jn.cfg["d"] != net.cfg["d"] or jn.cfg["layers"] != net.cfg["layers"] or jn.cfg["heads"] != net.cfg["heads"]:
        raise SystemExit(f"--init-judge needs the judge's shape {jn.cfg}, the network has {net.cfg}")
    nr, P, npot = len(J.ROOMS), len(A.POINTS), J.N_POTIONS
    # the fight judge's scalar columns -> the act judge's (judge.scalars and act_judge.scalars)
    cols = list(zip(range(4), range(4)))  # act
    cols += [(4 + nr + i, 4 + P + 3 + i) for i in range(5)]  # floor / 55, HP share, max HP, HP, deck size
    cols += [(4 + nr + 6 + i, 4 + P + 4 + 4 + 3 + 1 + 2 + i) for i in range(1 + npot)]  # potions held, per potion id
    with torch.no_grad():
        for name in ("card", "kind"):
            getattr(net, name).weight.copy_(getattr(jn, name).weight)
        net.relic.weight[:J.N_RELICS + 1].copy_(jn.relic.weight)  # the plain tokens; the counter tokens as copies
        A.copy_counter_rows(net.relic.weight)
        net.layers.load_state_dict(jn.layers.state_dict())
        net.norm.load_state_dict(jn.norm.state_dict())
        net.boss.weight[1:].copy_(jn.enc.weight)
        net.scal.weight.zero_()
        for fj, fa in cols:
            net.scal.weight[:, fa] = jn.scal.weight[:, fj]
        net.scal.bias.copy_(jn.scal.bias + jn.scal.weight[:, 4 + J.ROOMS.index("boss")])
        net.head[0].load_state_dict(jn.head[0].state_dict())
        net.head[2].weight[0] = jn.head[2].weight[0]
        net.head[2].bias[0] = jn.head[2].bias[0]


def targets(rows: list, soft: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per variant: the target (the playouts' mean of the Heart's result, or with soft of the elite's result times the
    judge's P(win) at the Heart) and the weight (the number of playouts)."""
    y, w = [], []
    for x in rows:
        ps = x["playouts"]
        if soft:
            vals = [(p[2][0] if p[2] is not None and p[2][0] == p[2][0] else float(p[0])) if p[1] and p[1][1] else 0.0
                    for p in ps]
        else:
            vals = [float(p[0]) for p in ps]
        y.append(float(np.mean(vals)))
        w.append(float(len(ps)))
    return np.array(y), np.array(w)


def pair_index(rows: list, idx: np.ndarray, y: np.ndarray, w: np.ndarray, w_raw: np.ndarray | None = None) -> tuple:
    """Pairs of variants of one starting point among rows idx (the same seed, bot, policy and person: shared playout
    seeds, so their difference is far less noisy than two independent results) with the same number of playouts (w_raw,
    defaulting to w): the two rows, the real difference of their targets (second minus first) and its weight. A row
    with "pair" (point_rows: a playout's index, an option set's decision and seed) pairs only within that key; a row of
    kind "option_trace" pairs with none (before 2026-11-23 18:00 a point's rows paired across playout seeds too)."""
    wr = w if w_raw is None else w_raw
    groups = {}
    for i in idx:
        x = rows[i]
        if x.get("kind") == "option_trace":
            continue
        key = x.get("pair") or (x["seed"], x.get("bot"), str(x.get("policy")), str((x.get("human") or {}).get("id")))
        groups.setdefault(key, []).append(int(i))
    I, J = [], []
    for g in groups.values():
        for a_ in range(len(g)):
            for b_ in range(a_ + 1, len(g)):
                if wr[g[a_]] == wr[g[b_]] > 0:
                    I.append(g[a_])
                    J.append(g[b_])
    I, J = np.array(I, np.int64), np.array(J, np.int64)
    return I, J, (y[J] - y[I]) if len(I) else np.zeros(0), np.maximum(w[I], w[J]) if len(I) else np.zeros(0)


def cmd_train(a):
    import torch

    from stsbot.progress import Progress
    from stsbot.strategy import act_judge as A
    torch.manual_seed(a.seed)
    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(out, a.steps, unit="steps", eval_every=a.val_every, name=a.name)
    factor = {k: float(v) for k, v in (x.split("=") for x in a.set_weight.split(",") if x)}
    multi = a.point == "all"
    pts_list = list(A.V4_HEADS) if multi else [a.point]
    rows, mult, src, head_col = [], [], [], []
    for name in a.data.split(","):  # per set, so that --set-weight can scale a set's weight
        loaded = [x for x in load([name]) if x["playouts"]]
        for pt in pts_list:
            part = point_rows(loaded, pt)
            col = A.V4_HEADS.index(pt) if multi else 0
            rows += part
            mult += [factor.get(name.partition(":")[0], 1.0)] * len(part)
            src += [name.partition(":")[0]] * len(part)
            head_col += [col] * len(part)
    sets = {n.partition(":")[0] for n in a.data.split(",")}
    unknown = set(factor) - sets
    if unknown:
        raise SystemExit(f"--set-weight: not in --data: {sorted(unknown)}")
    val_sets = {x for x in a.val_data.split(",") if x}
    if val_sets - sets:
        raise SystemExit(f"--val-data: not in --data: {sorted(val_sets - sets)}")
    rec_mult = np.ones(len(rows), dtype=np.float64)
    if getattr(a, "recency_decay", 1.0) != 1.0 or getattr(a, "round_groups", "") or getattr(a, "val_current_round", False):
        from stsbot.strategy import estimate as E
        rec_w, rec_val = E.recency_weights(a.data.split(","), a.recency_decay, a.round_groups)
        if a.recency_decay != 1.0:
            rec_mult = np.array([rec_w.get(s, 1.0) for s in src], dtype=np.float64)
            print(time.strftime("%H:%M:%S"), f"--recency-decay {a.recency_decay:g}: newest={sorted(rec_val)}", flush=True)
        if getattr(a, "val_current_round", False) and not val_sets:
            val_sets = set(rec_val)
    import zlib
    split_seed = a.seed if a.split_seed is None else a.split_seed
    seeds = np.array([x["seed"] for x in rows])
    held = (np.array([zlib.crc32(f"{int(s)}:{split_seed}".encode()) % 1000 for s in seeds]) < a.val * 1000)
    if val_sets:  # the early stop only on these sets' held-out games; the other sets learn whole
        held &= np.array([s in val_sets for s in src])
    enc = encode(rows)
    y, w = targets(rows, a.soft)
    w_raw = w.copy()
    w = w * np.array(mult) * rec_mult  # --set-weight and --recency-decay (1 for every set by default)
    off = logit(base_of(rows, a.base)) if a.base != "none" else np.zeros(len(rows))
    dev = torch.device(a.device)
    tensors = A.to_device(enc, dev)
    ty, tw, to = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (y, w, off))
    th = torch.tensor(head_col, dtype=torch.long, device=dev)
    tr, va = np.where(~held)[0], np.where(held)[0]
    pairs_tr = pairs_va = None
    if a.pair_weight > 0:  # the pair loss (PLAN.md 14.2, part 11, 2026-11-17 13:37)
        pairs_tr, pairs_va = (tuple(torch.as_tensor(v, device=dev, dtype=torch.long if k < 2 else torch.float32)
                                    for k, v in enumerate(pair_index(rows, ix, y, w, w_raw))) for ix in (tr, va))
        print(time.strftime("%H:%M:%S"), f"pairs: {len(pairs_tr[0])} train, {len(pairs_va[0])} held out, "
              f"weight {a.pair_weight}", flush=True)
    if a.init:  # the next round from the previous one's weights (the user's decision of 2026-11-17 00:36)
        if a.init_judge:
            raise SystemExit("--init and --init-judge: one start, not both")
        ck = torch.load(MODELS / a.init / "net.pt", map_location="cpu", weights_only=False)
        if ck.get("base", "fast") != a.base:
            raise SystemExit(f"--init {a.init} learnt with --base {ck.get('base')}, not {a.base}")
        cfg = dict(ck["cfg"])
        if multi:
            cfg["multi_v4"] = True
        net = A.make_act_judge(**cfg)
        st = A.upgrade_state(ck["state"])
        if multi and not ck["cfg"].get("multi_v4"):
            st["head.2.weight"] = st["head.2.weight"][:1].repeat(len(A.V4_HEADS), 1)
            st["head.2.bias"] = st["head.2.bias"][:1].repeat(len(A.V4_HEADS))
        net.load_state_dict(st)
    else:
        net = A.make_act_judge(d=a.d, layers=a.layers, multi_v4=multi)
        if a.init_judge:
            init_from_judge(net, a.init_judge)
    net = net.to(dev)
    train = [x for x in a.train.split(",") if x]
    params = [q for nm, q in net.named_parameters() if not train or any(nm.startswith(x) for x in train)]
    for nm, q in net.named_parameters():
        q.requires_grad_(not train or any(nm.startswith(x) for x in train))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    print(time.strftime("%H:%M:%S"), f"{len(rows)} variants ({len(tr)} train, {len(va)} held out), base {a.base}, "
          f"soft {a.soft}, mean target {np.average(y, weights=w):.4f}", flush=True)

    def loss_on(idx, train: bool, weighted: bool = True):
        ii = torch.as_tensor(idx, device=dev)
        out_z = net(*(t[ii] for t in tensors))
        z = out_z[torch.arange(len(ii), device=dev), th[ii]] + to[ii]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z, ty[ii], reduction="none")
        if not weighted:
            return bce.mean()
        return (bce * tw[ii]).sum() / tw[ii].sum()

    def pair_loss(pairs, sel):
        I, J, D, W = (v[sel] for v in pairs)
        both = torch.cat([I, J])
        out_z = net(*(t[both] for t in tensors))
        pr = torch.sigmoid(out_z[torch.arange(len(both), device=dev), th[both]] + to[both])
        return (((pr[len(I):] - pr[:len(I)] - D) ** 2) * W).sum(), W.sum()

    def val_pairs():
        if pairs_va is None or not len(pairs_va[0]):
            return 0.0
        s = n = 0.0
        for i in range(0, len(pairs_va[0]), 2048):
            a_, b_ = pair_loss(pairs_va, slice(i, i + 2048))
            s, n = s + a_.item(), n + b_.item()
        return s / max(n, 1e-9)

    def held_eval():
        net.eval()
        with torch.no_grad():
            vl_rows = float(sum(loss_on(va[i:i + 4096], False).item() * tw[torch.as_tensor(va[i:i + 4096], device=dev)].sum().item()
                                for i in range(0, len(va), 4096)) / max(1e-9, float(w[va].sum())))
            vp = val_pairs() if pairs_tr is not None else 0.0
        return vl_rows, vp, vl_rows + a.pair_weight * vp

    meta = {"base": a.base, "soft": a.soft, "data": a.data, "init_judge": a.init_judge, "init": a.init,
            "point": a.point, "split_seed": split_seed}
    vl_rows0, vp0, vl0 = held_eval()
    best, best_step, log = vl0, 0, [{"step": 0, "val": vl0, "val_rows": vl_rows0, "val_pairs": vp0}]
    A.save(net, out / "net.pt", {**meta, "step": 0})
    print(time.strftime("%H:%M:%S"), f"step 0: held out {vl0:.5f}"
          + (f"; rows {vl_rows0:.5f}, pairs {vp0:.5f}" if pairs_tr is not None else ""), flush=True)
    rng = np.random.default_rng(a.seed)
    grad_clip = float(getattr(a, "grad_clip", 1.0) or 0.0)
    ema_decay = float(getattr(a, "ema", 0.0) or 0.0)
    use_is = bool(getattr(a, "importance_sampling", False))
    tr_cdf = None
    if use_is and len(tr):
        tr_cdf = np.cumsum(w[tr].astype(np.float64))
        tr_cdf /= max(tr_cdf[-1], 1e-12)
        tr_cdf[-1] = 1.0
    ema_params = [q for q in params if q.requires_grad] if ema_decay > 0 else []
    ema_shadow = [q.detach().clone() for q in ema_params] if ema_decay > 0 else []
    for step in range(1, a.steps + 1):
        net.train()
        bs = min(a.batch, len(tr))
        if tr_cdf is not None:
            idx = tr[np.searchsorted(tr_cdf, rng.random(bs))]
            loss = loss_on(idx, True, weighted=False)
        else:
            idx = rng.choice(tr, size=bs, replace=False)
            loss = loss_on(idx, True)
        if pairs_tr is not None and len(pairs_tr[0]):
            sel = torch.as_tensor(rng.choice(len(pairs_tr[0]), size=min(a.pair_batch, len(pairs_tr[0])), replace=False),
                                  device=dev)
            ps, pn = pair_loss(pairs_tr, sel)
            loss = loss + a.pair_weight * ps / pn
        opt.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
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
                vl_rows, vp, vl = held_eval()  # early stop on both parts
                log.append({"step": step, "train": float(loss.item()), "val": vl, "val_rows": vl_rows, "val_pairs": vp})
                if vl < best:
                    best, best_step = vl, step
                    A.save(net, out / "net.pt", {**meta, "step": step})
            finally:
                if saved_w is not None:
                    with torch.no_grad():
                        for q, sw in zip(ema_params, saved_w):
                            q.copy_(sw)
            print(time.strftime("%H:%M:%S"), f"step {step}: train {loss.item():.5f}, held out {vl:.5f} (best {best:.5f} "
                  f"at {best_step})" + (f"; rows {vl_rows:.5f}, pairs {vp:.5f}" if pairs_tr is not None else ""), flush=True)
            if step - best_step >= a.patience:
                break
    prog.finish()
    with open(out / "log.jsonl", "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")
    print(time.strftime("%H:%M:%S"), f"done: best held-out loss {best:.5f} at step {best_step} -> {out / 'net.pt'}", flush=True)


def predict(name: str, rows: list, device: str, point: str = "start") -> np.ndarray:
    import torch

    from stsbot.strategy import act_judge as A
    ck = torch.load(MODELS / name / "net.pt", map_location="cpu", weights_only=False)
    net = A.make_act_judge(**ck["cfg"]).to(device)
    net.load_state_dict(A.upgrade_state(ck["state"]))
    net.eval()
    col = A.V4_HEADS.index(point) if bool(ck["cfg"].get("multi_v4")) and point in A.V4_HEADS else 0
    enc = encode(rows)
    off = logit(base_of(rows, ck["base"])) if ck["base"] != "none" else np.zeros(len(rows))
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 2048):
            part = A.to_device(enc.take(slice(i, i + 2048)), device)
            out.append(net(*part)[:, col].float().cpu().numpy())
    z = np.concatenate(out) + off
    return 1 / (1 + np.exp(-z))


def cmd_eval(a):
    rows = point_rows([x for x in load(a.test.split(",")) if x["playouts"]], a.point)
    k = np.array([len(x["playouts"]) for x in rows], dtype=float)
    wins = np.array([sum(p[0] for p in x["playouts"]) for x in rows], dtype=float)
    kinds = np.array([x["kind"] for x in rows])
    cats = np.array([(x.get("human") or {}).get("cat") or "" for x in rows])
    names = [x for x in a.name.split(",") if x]  # several: the mean of their P (an ensemble)
    net_p = np.mean([predict(nm, rows, a.device, point=a.point) for nm in names], 0)
    vs = [x for x in a.vs.split(",") if x]
    vs_p = np.mean([predict(nm, rows, a.device, point=a.point) for nm in vs], 0) if vs else None
    preds = [(f"the network {a.name}", net_p)] + ([(f"the networks {a.vs}", vs_p)] if vs else []) + [
        ("the computed W_4", base_of(rows, "w4")), ("the fast playouts", base_of(rows, "fast"))]
    lines = [f"{a.test}: {len(rows)} variants, {int(k.sum())} playouts, {int(wins.sum())} Hearts won"]
    for title, pr in preds:
        lines.append("")
        lines.append(title + ":")
        lines.append("  " + fmt_acc("all", accuracy(pr, wins, k)))
        for kind in KINDS:
            sel = kinds == kind
            if sel.sum() >= 20:
                lines.append("  " + fmt_acc(kind, accuracy(pr[sel], wins[sel], k[sel])))
        for cat in sorted(set(cats) - {""}):  # people's starting points (scripts/dump77.py): by where the run ended
            sel = cats == cat
            if sel.sum() >= 20:
                lines.append("  " + fmt_acc(cat, accuracy(pr[sel], wins[sel], k[sel])))
        qs = np.quantile(pr, np.linspace(0, 1, 11))
        for i in range(10):
            sel = (pr >= qs[i]) & ((pr < qs[i + 1]) if i < 9 else (pr <= qs[i + 1]))
            if sel.any():
                lines.append(f"    [{qs[i]:.4f}, {qs[i + 1]:.4f}] {(pr[sel] * k[sel]).sum() / k[sel].sum():.4f} / "
                             f"{wins[sel].sum() / k[sel].sum():.4f} ({int(k[sel].sum())})")
    if vs:
        m, se, n = paired_log_loss(net_p, vs_p, wins, k, [x["seed"] for x in rows])
        lines.append("")
        lines.append(f"  all: log loss per playout {a.name} minus {a.vs}: {m:+.5f} ± {se:.5f} ({n} starts)")
    text = "\n".join(lines)
    print(text)
    (MODELS / names[0] / f"report-{a.test.replace(',', '+')}{'-ens' + str(len(names)) if len(names) > 1 else ''}.txt") \
        .write_text(text + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--point", default="start", choices=("start", "shop", "elite", "heart", "all"),
                   help="the value of act 4's start (W_4), a later point, or all (unified 4-head V_4)")
    t.add_argument("--name", required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--base", default="fast", choices=("fast", "w4", "none"))
    t.add_argument("--soft", action="store_true")
    t.add_argument("--val", type=float, default=0.1)
    t.add_argument("--val-data", default="", help="hold out --val of the games of only these --data sets (comma-separated) "
                   "and stop early on them; the other sets learn whole (e.g. the present bot's sets, when older bots' "
                   "sets with another level learn beside them)")
    t.add_argument("--d", type=int, default=96)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--val-every", type=int, default=250)
    t.add_argument("--patience", type=int, default=3000)
    t.add_argument("--grad-clip", type=float, default=1.0, help="clip gradient norm (<= 0 disables)")
    t.add_argument("--ema", type=float, default=0.0, help="EMA weight decay for held-out eval/saving (e.g. 0.995; 0 off)")
    t.add_argument("--importance-sampling", action="store_true",
                   help="sample training rows proportional to their weight with unweighted batch BCE (lower variance with --set-weight)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--split-seed", type=int, default=None, help="seed of the train/held-out split (default: --seed; "
                   "set a fixed value across ensemble members so every member shares the same held-out starts)")
    t.add_argument("--pair-weight", type=float, default=0.0, help="also learn the differences between variants of one "
                   "starting point (shared playout seeds): weight of their squared error in P; 0: off")
    t.add_argument("--pair-batch", type=int, default=512, help="pairs a step")
    t.add_argument("--set-weight", default="", help="scale the weight of some data sets' variants (in the loss and the "
                   "held-out loss), e.g. vp3u=3,h77e=2 (PLAN.md 14.2, part 11, 2026-11-19 00:25); default 1")
    t.add_argument("--recency-decay", type=float, default=1.0,
                   help="exponential training weight decay per older round (e.g. 0.7; 1.0 off)")
    t.add_argument("--round-groups", default="",
                   help="optional semicolon-separated round groups oldest->newest for --recency-decay / --val-current-round")
    t.add_argument("--val-current-round", action="store_true",
                   help="restrict held-out early stopping strictly to the newest round's datasets")
    t.add_argument("--train", default="", help="only parameters whose names start with these learn (comma-separated, "
                   "e.g. head,scal,boss with --init-judge: the judge's embeddings and layers stay); default all")
    t.add_argument("--init-judge", default="", help="start from this fight judge's trunk (its P(win) against the "
                   "state's boss); use with --base none")
    t.add_argument("--init", default="", help="start from this network's weights (a name in data/act4/models, its d and "
                   "layers; the same --base): the next round of W_4 or of a point's network from the previous one, "
                   "trained on all data while the new bot's data take over (the user's decision of 2026-11-17 00:36)")
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--name", required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--point", default="start", choices=("start", "shop", "elite", "heart"))
    e.add_argument("--vs", default="", help="other networks (the mean of their P): their measures on the same rows and the "
                                            "paired log loss difference, clustered by start")
    e.add_argument("--device", default="cpu")
    e.set_defaults(func=cmd_eval)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
