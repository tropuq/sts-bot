"""The double estimator of the value policies (PLAN.md 14.2 part 11, the user's decision of 2026-11-24 14:32).

An option whose worth is the best of several variants inside it (the card select after smithing, a removal, a
transform) gets the maximum of noisy values, so it comes out too high next to an option without a choice inside (a
rest): the winner's curse. Measured on act 2's campfires (h25oc, h25ob: 531 campfires), V_2 put the card it picked
4.3 points of Heart above a random card, and the card was 0.6 points below it; rest minus the policy's card was
-1.7 points by V_2 and +2.4 really. With the option est=double in a policy's spec ("v2=...;est=double"), half A of the
ensemble picks the variant and half B values it, and the other way round, the worth the mean of both (van Hasselt
2010's double estimator); an option without a choice inside is worth the mean of all the networks, as before. With one
network both halves are that network and nothing changes.

The double estimator does not help a random card select (Astrolabe, Augmenter's and Transmorgrifier's transforms): there
each card has its own random draws, shared by both halves, so the best card's mean over three draws is still the best
of many noisy means (the Gemini audit of 2026-12-02 on B32-a2). With "transform=split" (options.fresh_select) the
draws only pick the card, and new draws of that card value the option.

Policy options ride in the networks' spec (act2_policy.load_nets, act3_policy.load_nets, value_policy.load_nets):
"est" ("single", the default, or "double"), "transform" ("max", the default, or "split") and, for act 3, "camp" ("b3",
the default, or "v3": act 3's last campfire by V_3 at the first boss's start instead of B_3, the user's decision of
2026-11-24 14:32), and for all three "potions" ("take" or "swap"; stsbot.strategy.potion_options). They come back from the loader under OPTS and the policy takes them out (take_opts).
"""
from __future__ import annotations

import numpy as np

OPTS = "_opts"
KNOWN = {"est": ("single", "double"), "camp": ("b3", "v3", "v"), "transform": ("max", "split"),
         "potions": ("take", "swap"), "thompson": ("none", "member", "dirichlet"),
         "evsims": ("120", "400")}  # evsims: an event battle's lookahead searches (options.settle_event_battle; 2026-12-11)


def split_spec(spec: str, *, act2: bool = False) -> tuple[str, dict]:
    """("key=names;..." without the policy options, {option: value}). Raises on an unknown value of a known option."""
    known = {**KNOWN, "skull": ("exit",)} if act2 else KNOWN
    keep, opts = [], {}
    for part in [x for x in spec.split(";") if x.strip()]:
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if key in known:
            if value not in known[key]:
                raise ValueError(f"policy option {key}={value!r}: one of {known[key]}")
            opts[key] = value
        else:
            keep.append(part)
    return ";".join(keep), opts


def take_opts(nets: dict) -> dict:
    """The policy options load_nets put in nets (removed from it, so that nets holds only networks)."""
    return dict(nets.pop(OPTS, None) or {})


def halves(nets) -> tuple[list, list]:
    """The two halves of an ensemble: every other network (one network: itself twice)."""
    nets = list(nets)
    return (nets[0::2], nets[1::2]) if len(nets) >= 2 else (nets, nets)


def best(rows, va, vb):
    """The double estimate of the best of rows (indexes into va and vb, the halves' values): A's pick valued by B and
    B's pick valued by A, averaged; None without rows."""
    rows = list(rows)
    if not rows:
        return None
    ra = max(rows, key=lambda r: va[r])
    rb = max(rows, key=lambda r: vb[r])
    return 0.5 * (float(vb[ra]) + float(va[rb]))


def worth(per: list, va, vb, mode, empty: float = 0.0) -> float:
    """An option's worth from its leads: per holds, for each lead (a copy the option leads to), the rows of the places
    or states it can go on to, of which the policy takes the best; mode "best": the option is worth its best lead (a
    card select: the leads are its variants), ("best_mean", g): each group of g leads is averaged first (random
    transforms) and the option is worth the best group, "mean": the mean of its leads (an event's random outcomes).
    Every max is a double estimate; a lead without rows is worth empty."""
    if mode == "best":
        b = best([r for rows in per for r in rows], va, vb)
        return empty if b is None else b
    if isinstance(mode, tuple) and mode[0] == "best_mean":
        g = max(1, int(mode[1]))
        ga, gb = [], []
        for i in range(0, len(per), g):
            grp = per[i:i + g]
            a_vals = [float(max((va[r] for r in rows), default=empty)) for rows in grp]
            b_vals = [float(max((vb[r] for r in rows), default=empty)) for rows in grp]
            ga.append(float(np.mean(a_vals)))
            gb.append(float(np.mean(b_vals)))
        if not ga:
            return empty
        ia = int(np.argmax(ga))
        ib = int(np.argmax(gb))
        return 0.5 * (gb[ia] + ga[ib])
    vals = [best(rows, va, vb) for rows in per]
    vals = [empty if x is None else x for x in vals]
    return float(np.mean(vals)) if vals else empty


def sample_weights(mode: str, n: int, rng) -> np.ndarray | None:
    """Per-game Thompson Sampling weights over an ensemble of n networks (None when off or n <= 1)."""
    if not mode or mode == "none" or n <= 1:
        return None
    if mode == "member":
        w = np.zeros(n, dtype=np.float64)
        w[rng.randrange(n)] = 1.0
        return w
    if mode == "dirichlet":
        g = np.array([rng.gammavariate(1.0, 1.0) for _ in range(n)], dtype=np.float64)
        s = float(g.sum())
        return g / s if s > 0 else np.full(n, 1.0 / n, dtype=np.float64)
    raise ValueError(f"unknown thompson mode {mode!r}")


def weighted_predict(nets: list, predict_fn, weights: np.ndarray | None) -> np.ndarray:
    """Ensemble prediction with optional per-game Thompson weights (zero overhead when weights is None)."""
    if weights is None or len(nets) <= 1:
        return predict_fn(nets)
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != len(nets):
        return predict_fn(nets)
    nz = np.flatnonzero(w > 0)
    if len(nz) == 1:
        return predict_fn([nets[int(nz[0])]])
    out = None
    for i in nz:
        p = np.asarray(predict_fn([nets[int(i)]]), dtype=np.float64) * float(w[int(i)])
        out = p if out is None else out + p
    return out


def branch_weight(mode: str, worth: dict | None, spread: dict | None = None) -> float:
    """Reservoir-sampling priority weight for Active Branching ('uniform', 'margin', 'uncertainty')."""
    if not mode or mode == "uniform":
        return 1.0
    vals = sorted((float(v) for v in (worth or {}).values() if v is not None), reverse=True)
    margin = (vals[0] - vals[1]) if len(vals) >= 2 else 1.0
    margin = max(0.0, margin)
    if mode == "margin":
        return 1.0 / (margin + 0.01)
    if mode == "uncertainty":
        sp = max((float(s) for s in (spread or {}).values() if s is not None), default=0.0)
        return max(1e-4, sp + 0.5 / (margin + 0.02))
    raise ValueError(f"unknown branch mode {mode!r}")


def recency_weights(set_names: list[str], decay: float = 1.0, round_groups: str = "") -> tuple[dict[str, float], set[str]]:
    """Exponential recency weights per dataset and the set of newest-round datasets (for clean validation).

    round_groups: optional semicolon-separated groups oldest -> newest (e.g. 'a1n0,a1h0;a1n1,a1h1').
    Without round_groups, groups datasets by trailing integer round index (e.g. a1n0 -> 0, a1n2 -> 2)."""
    import re
    clean = [s.partition(":")[0].strip() for s in set_names if s.strip()]
    if not clean:
        return {}, set()
    if round_groups and round_groups.strip():
        groups = [[x.partition(":")[0].strip() for x in g.split(",") if x.strip()]
                  for g in round_groups.split(";") if g.strip()]
        n = len(groups)
        weights = {s: 1.0 for s in clean}
        for i, grp in enumerate(groups):
            w = float(decay) ** (n - 1 - i)
            for s in grp:
                weights[s] = w
        return weights, set(groups[-1]) if groups else set(clean)
    by_round: dict[int, list[str]] = {}
    fallback = []
    for s in clean:
        m = re.search(r"(\d+)$", s)
        if m:
            by_round.setdefault(int(m.group(1)), []).append(s)
        else:
            fallback.append(s)
    if not by_round:
        n = len(clean)
        weights = {s: float(decay) ** (n - 1 - i) for i, s in enumerate(clean)}
        return weights, {clean[-1]}
    rounds = sorted(by_round)
    newest_r = rounds[-1]
    weights = {}
    for idx, r in enumerate(rounds):
        w = float(decay) ** (len(rounds) - 1 - idx)
        for s in by_round[r]:
            weights[s] = w
    for s in fallback:
        weights[s] = 1.0
    return weights, set(by_round[newest_r])
