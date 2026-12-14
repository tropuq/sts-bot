"""Act 4's decisions by learnt values (the user's rule of 2026-11-16 09:26: no heuristics in what we learn; PLAN.md
14.2, "Nauka sieci strategicznej od końca", part 11).

Every decision of act 4 with more than one option (the campfire, the shop, the card selects they open, the elite's
rewards) is made here, before any rule or heuristic of stsbot.strategy.play: each option is played on an honest copy
(slaythespire.bot.resampled_copy, never gc.copy()) and valued by the learnt network of the point that comes next (after
the campfire: the shop; in the shop: the elite, as if leaving after the option; after the elite: the Heart). An option
that opens a card select (smithing, a removal) is worth its best card. In data the choice is a softmax over the logits
of those values (tau; 0: the best); without networks (iteration 0 of the policy iteration) every legal option is
equally likely.

The game notes the state at each point it reaches (GameResult.points: "shop" on entering the shop, "elite" and "heart"
at those fights' start, stsbot.strategy.boundary.state's dicts), so the same playouts teach the next iteration's
networks of every point (scripts/act4_value.py --point).

Option sets (the user's decision of 2026-11-23 17:22; PLAN.md 14.2, part 11): with start_capture the policy keeps an
honest copy of the state before a playout's first decision of each kind asked for (KEEP: the campfire, the shop's first
purchase, the elite's rewards); branch_options then lists that decision's options, and scripts/human_act4.py --branch4
plays each of them to the game's end on one shared seed, so that the states after every option get a real outcome.
"""
from __future__ import annotations

import math

import numpy as np
import slaythespire as sts

from stsbot.strategy.potion_options import PotionOptions

POINTS = ("shop", "elite", "heart")
FLOOR = {"shop": 54, "elite": 55, "heart": 56}
COPY_SEED = 0x5EEDA4
SCREEN = sts.ScreenState
NEXT = {SCREEN.REST_ROOM: "shop", SCREEN.SHOP_ROOM: "elite", SCREEN.REWARDS: "heart"}
KEEP = {SCREEN.REST_ROOM: "rest", SCREEN.SHOP_ROOM: "shop", SCREEN.REWARDS: "rewards"}  # option sets' decision kinds
KEEP_SEED = {"rest": COPY_SEED + 81, "shop": COPY_SEED + 82, "rewards": COPY_SEED + 83}
RAT = sts.GameAction.RewardsActionType if hasattr(sts.GameAction, "RewardsActionType") else getattr(
    sts, "RewardsActionType", None)


def point_state(s: dict, point: str) -> dict:
    """A state (stsbot.strategy.boundary.state's dict) as the network of a point sees it: act 4, the point's floor, all
    keys, the gold only at the shop (nothing is bought after it), the Heart as the boss (as at act 4's start: a network
    started from a fight judge's trunk then begins from the judge's P(win) against the Heart; without it, before
    2026-11-16 10:40, the networks of the shop, the elite and the Heart began far off, a held-out loss of 0.48-0.66
    against the start's 0.24, and stayed worse than the start's). The same function shapes the states the networks
    learn from (GameResult.points) and the states they value here."""
    out = {**s, "act": 4, "point": "act_start", "floor": FLOOR[point], "keys": {"green": 1, "red": 1, "blue": 1},
           "boss": "THE_HEART"}
    if point != "shop":
        out["gold"] = None
    return out


def take_free(c):
    """Take a rewards screen's gold, relics and keys one at a time (as scripts/act3_play.py does), so that a card's
    options differ only in the card."""
    for _ in range(12):
        nxt = next((a for a in sts.GameAction.getAllActionsInState(c)
                    if a.rewards_action_type in (RAT.GOLD, RAT.RELIC, RAT.KEY) and a.isValidAction(c)), None)
        if nxt is None:
            return
        nxt.execute(c)


V4_COL = {"start": 0, "shop": 1, "elite": 2, "heart": 3}


def load_nets(spec: str, device: str = "cpu") -> dict:
    """'shop=w5s1,w5s2;elite=w5e1;heart=w5h1' or unified multi-head 'v4=v4a1,v4a2,v4a3,v4a4' -> {point: [networks]}."""
    from pathlib import Path

    import torch

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import estimate as E
    models = Path(__file__).resolve().parent.parent.parent / "data" / "act4" / "models"
    spec, opts = E.split_spec(spec)  # est=double, thompson=member|dirichlet (stsbot.strategy.estimate)
    nets = {}
    for part in [x for x in spec.split(";") if x.strip()]:
        point, names = part.split("=", 1)
        point = point.strip()
        if point == "v4":
            loaded = []
            for name in [x.strip() for x in names.split(",") if x.strip()]:
                ck = torch.load(models / name / "net.pt", map_location="cpu", weights_only=False)
                if ck.get("base", "none") != "none":
                    raise ValueError(f"{name}: the value policy takes networks trained with --base none")
                loaded.append(A.load(models / name / "net.pt", device))
            for p in POINTS:
                nets[p] = loaded
            continue
        if point not in POINTS:
            raise ValueError(f"unknown point {point!r} (one of {POINTS} or 'v4')")
        nets[point] = []
        for name in [x.strip() for x in names.split(",") if x.strip()]:
            ck = torch.load(models / name / "net.pt", map_location="cpu", weights_only=False)
            if ck.get("base", "none") != "none":
                raise ValueError(f"{name}: the value policy takes networks trained with --base none")
            nets[point].append(A.load(models / name / "net.pt", device))
    missing = [p for p in POINTS if p not in nets]
    if nets and missing:
        raise ValueError(f"networks for every point or none (missing {missing})")
    if opts and nets:
        nets[E.OPTS] = opts
    return nets


class ValuePolicy:
    """nets: {point: [act judge networks]} (load_nets), or {} for the random policy of iteration 0. tau: the softmax's
    temperature on logit(value) (0: the best option)."""

    def __init__(self, nets: dict | None = None, device: str = "cpu", tau: float = 0.0):
        from stsbot.strategy import estimate as E
        opts = E.take_opts(nets) if nets else {}
        self.nets = nets or {}
        self.double = opts.get("est") == "double"  # the double estimator (stsbot.strategy.estimate)
        self.thompson = opts.get("thompson", "none")
        self._tweights = None
        self.potions = PotionOptions(opts.get("potions"))
        self.device = device
        self.tau = float(tau)
        self._point = None  # the point of a card select opened by the last decision (smithing, a removal)
        self.capture = None  # start_capture's kinds for this playout, or None
        self.snaps = {}  # kind -> {"gc": an honest copy before the decision, "point", "chosen": the action's bits}

    @property
    def random(self) -> bool:
        return not self.nets

    def reset(self, seed: int | None = None) -> None:
        """A new game: forget any pending card-select point from a prior game and redraw Thompson weights if enabled."""
        import random
        from stsbot.strategy import estimate as E
        self._point = None
        self.potions = self.potions.fresh()
        primary = self.nets.get("shop") or ()
        self._tweights = E.sample_weights(self.thompson, len(primary),
                                          random.Random(seed) if seed is not None else random.Random())

    def start_capture(self, kinds) -> None:
        """Keep an honest copy of the state before this playout's first decision of each of these kinds (KEEP's
        values: "rest", "shop", "rewards")."""
        self.capture = set(kinds)
        self.snaps = {}

    def stop_capture(self) -> dict:
        """The kept copies ({kind: {"gc", "point", "chosen"}}); capture off."""
        out, self.capture, self.snaps = self.snaps, None, {}
        return out

    def _keep(self, gc, screen, point: str, choice):
        kind = KEEP.get(screen)
        if kind is None or kind not in self.capture or kind in self.snaps:
            return
        self.snaps[kind] = {"gc": sts.bot.resampled_copy(gc, KEEP_SEED[kind]), "point": point,
                            "chosen": int(choice.bits) if choice is not None else None}

    def branch_options(self, gc, kind: str, point: str, smiths: int, rng) -> list:
        """The options of a kept decision (gc: its copy) for an option set: [{"steps", "best", "v"}]. steps: what to run
        in order on an honest copy, GameAction bits or "free" (at the elite's rewards: first the gold, relics and keys,
        so that the options differ only in the card: each card and the skip); an option that opens a card select
        (smithing, Peace Pipe, a removal, a bottle) once with the pick this policy values most (best) and with up to
        smiths - 1 other picks drawn by rng; v: this policy's value of the state after the option (its best pick's) at
        the next point, so that the policy's own choice is the option of the largest v."""
        from stsbot.strategy import boundary as B
        seed = KEEP_SEED.get(kind, COPY_SEED)
        prefix = ["free"] if kind == "rewards" else []
        c0 = sts.bot.resampled_copy(gc, seed)
        if prefix:
            take_free(c0)
        acts = list(sts.GameAction.getAllActionsInState(c0))
        if kind == "rewards":
            acts = [a for a in acts if a.rewards_action_type in (RAT.CARD, RAT.SKIP)]
        out, states = [], []
        for a in acts:
            c = sts.bot.resampled_copy(gc, seed)
            if prefix:
                take_free(c)
            if not a.isValidAction(c):
                continue
            a.execute(c)
            if c.screen_state == SCREEN.CARD_SELECT:
                picks = []
                for b in sts.GameAction.getAllActionsInState(c):
                    d = sts.bot.resampled_copy(c, seed)
                    if b.isValidAction(d):
                        b.execute(d)
                        picks.append((b, B.state(d, "act4")))
                if not picks:
                    continue
                v = self.values(point, [s for _, s in picks]) if self.nets else np.zeros(len(picks))
                order = [int(i) for i in np.argsort(-v, kind="stable")]
                extra = rng.sample(order[1:], min(max(int(smiths) - 1, 0), len(order) - 1))
                for i in [order[0]] + extra:
                    out.append({"steps": prefix + [int(a.bits), int(picks[i][0].bits)], "best": i == order[0]})
                    states.append(picks[i][1])
            else:
                out.append({"steps": prefix + [int(a.bits)], "best": True})
                states.append(B.state(c, "act4"))
        if out:
            v = self.values(point, states) if self.nets else np.zeros(len(out))
            for o, x in zip(out, v):
                o["v"] = round(float(x), 7)
        return out

    @staticmethod
    def _col(nets: list, point: str) -> int:
        return V4_COL[point] if nets and bool(nets[0].cfg.get("multi_v4")) else 0

    def values(self, point: str, states: list) -> np.ndarray:
        from stsbot.strategy import act_judge as A
        from stsbot.strategy import estimate as E
        rows = A.empty(len(states))
        for i, s in enumerate(states):
            A.put_state(rows, i, point_state(s, point))
        col = self._col(self.nets[point], point)
        return E.weighted_predict(self.nets[point], lambda ns: A.predict(ns, rows, self.device)[:, col], self._tweights)

    def values_halves(self, point: str, states: list) -> tuple[np.ndarray, np.ndarray]:
        """values() by each half of the point's ensemble (stsbot.strategy.estimate.halves)."""
        from stsbot.strategy import act_judge as A
        from stsbot.strategy import estimate as E
        rows = A.empty(len(states))
        for i, s in enumerate(states):
            A.put_state(rows, i, point_state(s, point))
        col = self._col(self.nets[point], point)
        a, b = E.halves(self.nets[point])
        va = A.predict(a, rows, self.device)[:, col]
        return va, (va if b is a else A.predict(b, rows, self.device)[:, col])

    def note(self, gc, res):
        """GameResult.points: the state on entering act 4's shop (its first decision there)."""
        if gc.screen_state == SCREEN.SHOP_ROOM and "shop" not in res.points:
            from stsbot.strategy import boundary as B
            res.points["shop"] = B.state(gc, "act4")

    def decide(self, gc, actions, rng, res):
        """The action for this act 4 screen (rng: the game's own random.Random), or None when it is not one of act 4's
        decisions (the caller then counts a miss)."""
        if int(gc.act) != 4:
            return None
        self.note(gc, res)
        a = self.potions.forced(gc, actions)
        if a is not None:
            return a
        if len(actions) < 2:
            return None
        screen = gc.screen_state
        if screen == SCREEN.CARD_SELECT:
            point = self._point or ("elite" if int(gc.floor_num) >= FLOOR["shop"] else "shop")
        else:
            point = NEXT.get(screen)
            if point is None:
                return None
        self._point = point if screen != SCREEN.CARD_SELECT else None
        if self.random:
            choice = actions[rng.randrange(len(actions))]
            if self.capture is not None:
                self._keep(gc, screen, point, choice)
            return choice
        from stsbot.strategy import boundary as B
        from stsbot.strategy.options import copy_seed, settle_card_select, settle_free_rewards
        base_seed = copy_seed(gc, COPY_SEED)
        options = []  # (its actions, [(state, alive)] it can lead to): an option worth its best alive state
        for _, macro in self.potions.options(gc, actions):
            a = macro[-1]
            c = sts.bot.resampled_copy(gc, base_seed)
            for b in macro[:-1]:
                b.execute(c)
            if not a.isValidAction(c):
                continue
            a.execute(c)
            if c.outcome == sts.GameOutcome.UNDECIDED and screen != SCREEN.REWARDS and c.screen_state == SCREEN.REWARDS:
                settle_free_rewards(c)
            if c.outcome == sts.GameOutcome.UNDECIDED and c.screen_state == SCREEN.CARD_SELECT:
                if screen != SCREEN.CARD_SELECT:
                    sub = []
                    for bi, b in enumerate(sts.GameAction.getAllActionsInState(c)):
                        d = sts.bot.resampled_copy(c, copy_seed(c, base_seed + bi + 1))
                        if b.isValidAction(d):
                            b.execute(d)
                            settle_card_select(d)
                            sub.append((B.state(d, "act4"), d.outcome != sts.GameOutcome.PLAYER_LOSS))
                    options.append((macro, sub or [(B.state(c, "act4"), c.outcome != sts.GameOutcome.PLAYER_LOSS)]))
                    continue
                settle_card_select(c)
            options.append((macro, [(B.state(c, "act4"), c.outcome != sts.GameOutcome.PLAYER_LOSS)]))
        if not options:
            return None
        flat = [s for _, ss in options for s, ok in ss if ok]
        pos, p = [], 0
        for _, ss in options:
            for _, ok in ss:
                if ok:
                    pos.append(p)
                    p += 1
                else:
                    pos.append(-1)
        k, worth = 0, []
        if self.double:  # an option worth its best state: the double estimate of that max
            from stsbot.strategy import estimate as E
            va, vb = self.values_halves(point, flat) if flat else (np.zeros(0), np.zeros(0))
            for _, ss in options:
                worth.append(E.worth([[pos[k + i]] if pos[k + i] >= 0 else [] for i in range(len(ss))], va, vb, "best"))
                k += len(ss)
        else:
            v = self.values(point, flat) if flat else np.zeros(0)
            for _, ss in options:
                vals = [float(v[pos[k + i]]) if pos[k + i] >= 0 else 0.0 for i in range(len(ss))]
                worth.append(max(vals) if vals else 0.0)
                k += len(ss)
        if self.tau <= 0:
            choice = options[int(np.argmax(worth))][0]
        else:
            z = np.array([math.log(max(w, 1e-6) / max(1 - w, 1e-6)) for w in worth]) / self.tau
            p = np.exp(z - z.max())
            p /= p.sum()
            u, acc = rng.random(), 0.0
            choice = options[-1][0]
            for (a, _), q in zip(options, p):
                acc += q
                if u <= acc:
                    choice = a
                    break
        if self.capture is not None and len(choice) == 1:  # (a swap is no option of the sets)
            self._keep(gc, screen, point, choice[0])
        return self.potions.chose(gc, choice)
