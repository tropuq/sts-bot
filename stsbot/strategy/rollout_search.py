"""Judged rollouts at the main game's decisions: the bot's choice from the act policies' values and from what
rollouts of the options show (the user's idea 2026-12-12 13:47 and 13:56; research/2026-12-12-dogrywki-w-bocie/plan.md;
docs/todo.md 57).

At a decision of the main game in acts 1-3 (Neow, paths, card rewards, shops, events, campfires, card selects, boss
relics) the act policy values every option as usual (its _keep hook hands the values over). When the best two values
are within `margin` (a key decision: the nets are not sure; `margin` < 0 searches every decision), the `top` best options
play rollouts: an honest copy of the game with a new seed (slaythespire.bot.resampled_copy), the option taken, then the
rest of the run by the same policies (helper twins sharing the nets) to act 4's start, with every fight drawn from the
fight outcome model as a win (GameConfig.fights "judge_win": the HP after the win from the model's HP head, the potions
used with their chances; fights inside events taken as hallways). A rollout's value is the product of its fights'
P(win), its chance to be alive at act 4's start, times W_4 there (the act 3 policy's "w4" nets): the chance to kill the
Heart along that line, without the noise of drawn deaths and of act 4 (2026-11-02: with drawn deaths the choice was
nearly random, docs/plan-archive/02-etap2-obozy-walka-builder.md, "Etap 2 planu AlphaZero").

Every option of one decision plays the same seeds (common random numbers; the outcome model draws a fight's HP from the
game's seed and floor, so two options meet the same draws): seed k is mix(crc32 of the visible state, k), never the run's
own seed, so nothing hidden reaches the bot. Rounds (a key decision gets more rollouts: the user's question 2026-12-12
14:15, like Sequential Halving in tm's root): every option starts with `seeds0` seeds; an option is out of the race once
it cannot beat the policy's choice by more than `delta` (mean + z SE < delta in pairs), and it wins once it beats the
choice by more than `z` standard errors of the paired differences; while some option is neither, the options still in
the race play as many seeds again, up to `seeds_max`. The policy's choice stays unless an option wins (2026-11-02, v2's
rule); among winners the best mean. `budget` caps a game's rollouts: past it the policy decides alone.

    spec "judge=data/judge/fo2a/judge.pt;top=3;margin=0.03;seeds=8-32;z=2;delta=0.005;budget=3000;members=1;single=1"
    (members, single: cheaper policies in the rollouts only: one net of each ensemble, the single estimator;
    horizon=next ends a rollout at the next act's start, valued by that act's W: shorter and less noisy, but the end
    valued by a net)
    (scripts/act1_play.py play --search SPEC)
"""
from __future__ import annotations

import json
import math
import time
import zlib
from dataclasses import dataclass, field

KINDS = ("neow", "path", "cards", "shop", "card_select", "event", "rest", "boss_relic")
CARD_KEYS = ("CARD", "SKIP")


@dataclass
class Settings:
    judge: str
    kinds: tuple = KINDS
    top: int = 3
    margin: float = 0.03
    seeds0: int = 8
    seeds_max: int = 32
    z: float = 2.0
    delta: float = 0.005
    budget: int = 3000
    members: int = 0      # rollouts' policies: only the first k nets of each ensemble (0: all, as the main game)
    single: bool = False  # rollouts' policies: the single estimator (est=single) instead of the main game's
    horizon: str = "act4"  # act4: to act 4's start, valued by W_4; next: to the next act's start, valued by its W
    legacy: bool = False   # a1rs1's valuation, for a paired test of the 2026-12-13 fixes: the act start healed again in
    #                        W's input, the horizon from the state after the option (a boss relic played the next act)


def parse(spec: str) -> Settings:
    """Settings from "key=value;..." (seeds=LO-HI; kinds=a,b,c)."""
    kw = {}
    for part in (x for x in spec.split(";") if x.strip()):
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k == "judge":
            kw["judge"] = v
        elif k == "kinds":
            kw["kinds"] = tuple(x for x in v.split(",") if x)
        elif k == "seeds":
            lo, _, hi = v.partition("-")
            kw["seeds0"], kw["seeds_max"] = int(lo), int(hi or lo)
        elif k in ("top", "budget", "members"):
            kw[k] = int(v)
        elif k in ("single", "legacy"):
            kw[k] = v not in ("0", "false", "no", "")
        elif k == "horizon":
            if v not in ("act4", "next"):
                raise ValueError("--search: horizon act4 or next")
            kw[k] = v
        elif k in ("margin", "z", "delta"):
            kw[k] = float(v)
        else:
            raise ValueError(f"--search: unknown key {k!r}")
    if "judge" not in kw:
        raise ValueError("--search needs judge=<fight outcome model>")
    s = Settings(**kw)
    if s.top < 2 or s.seeds0 < 2 or s.seeds_max < s.seeds0:
        raise ValueError("--search: top >= 2, seeds LO >= 2 and HI >= LO")
    return s


def _key(a) -> tuple:
    return int(a.idx1), int(a.idx2), str(a.rewards_action_type).split(".")[-1]


def _paired(a: list, b: list) -> tuple[float, float, int]:
    """Mean and standard error of a - b over the seeds both have (None: a failed rollout)."""
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    n = len(d)
    if n < 2:
        return 0.0, float("inf"), n
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    return m, math.sqrt(var / n), n


@dataclass
class Searcher:
    """One worker's rollouts: its own game slot and policy twins (scripts/act1_rest.clone_worker), the outcome model,
    the game's rollout count and the log of its searched decisions."""
    ctx: dict
    settings: Settings
    rctx: dict = None
    judge: object = None
    used: int = 0
    log: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    def __post_init__(self):
        import act1_rest as R1  # scripts/ (on sys.path in the play scripts)

        from stsbot.strategy import judge as J
        self.rctx = R1.clone_worker(self.ctx)
        self.judge = J.load(self.settings.judge)
        for k in ("act1_policy", "act2_policy", "act3_policy"):  # cheaper rollouts: twins with fewer nets
            p = self.rctx[k]
            if self.settings.members > 0:
                p.nets = {n: (v[:self.settings.members] if isinstance(v, list) else v) for n, v in p.nets.items()}
            if self.settings.single:
                p.double = False

    def new_game(self):
        self.used, self.log, self.counts = 0, [], {}

    def _count(self, key: str, n: int = 1):
        self.counts[key] = self.counts.get(key, 0) + n

    def rollout(self, gc, action, seed: int):
        """The value of one rollout: action on an honest copy of gc with this seed, then the run to act 4's start with
        judged fights (None when it failed)."""
        import act1_rest as R1
        import act4_data as D
        import slaythespire as sts

        from stsbot.strategy import boundary as B
        # the horizon from the state before the choice, so that every option of it ends at the same boundary: a boss
        # relic moves to the next act at once, one opening a selection (Astrolabe, Empty Cage) not yet (2026-12-13)
        legacy = self.settings.legacy
        stop = "act4" if self.settings.horizon == "act4" else f"act{min(4, int(gc.act) + 1)}"
        c = sts.bot.resampled_copy(gc, seed)
        key = _key(action)
        b = next((x for x in sts.GameAction.getAllActionsInState(c) if _key(x) == key), None)
        if b is None or not b.isValidAction(c):
            return None
        b.execute(c)
        if c.outcome != sts.GameOutcome.UNDECIDED:
            return 1.0 if c.outcome == sts.GameOutcome.PLAYER_VICTORY else 0.0
        self.used += 1
        if legacy and self.settings.horizon != "act4":
            stop = f"act{min(4, int(c.act) + 1)}"  # from the state after the option (a1rs1)
        elif B.boundary(c) == stop:  # the option reached the boundary itself (Game.play never stops at its start's)
            return self._act_start_value(stop, B.state(c, stop))
        rctx = self.rctx
        slot = rctx["slot"]
        slot.cfg.fights, slot.cfg.judge_play, slot.cfg.win_play = "judge_win", (), frozenset()
        slot.fight_judge = self.judge
        slot.price_weights = None  # the fight is drawn: no prices for tm
        slot.value_policy = R1.chain(rctx)
        r = D.play_games(slot, rctx, [(seed, c)], f"rs:{seed}", stop_at={stop})[0]
        if r is None or r.error:
            return None
        alive = 1.0
        for f in r.fights:
            if len(f) > 7 and f[6] == "outcome" and f[7] is not None:
                alive *= float(f[7])
            elif not f[1]:
                return 0.0  # a played fight lost (none under judge_win; kept for safety)
        if r.stopped != stop or r.stop_gc is None:
            return 1.0 * alive if r.won else 0.0
        return alive * self._act_start_value(stop, B.state(r.stop_gc, stop), heal_again=legacy)

    def _act_start_value(self, stop: str, st: dict, heal_again: bool = False) -> float:
        """W of the act that starts at the boundary stop (W_2, W_3 or W_4 of the rollout's policies) for a state there.
        The engine healed at the act transition already, and the W input shapes (w2_state, w3_state, w4_state) heal
        a state from before it: their HP is replaced by the state's own (until 2026-12-13 the heal counted twice, a
        median 8 HP and 1.9 pp of W_2 at act 2's start; research/2026-12-12-dogrywki-w-bocie/wyniki-tymczasowe.md)."""
        from stsbot.strategy import act1_policy as P1
        from stsbot.strategy import act2_policy as P2
        from stsbot.strategy import act3_policy as P3
        from stsbot.strategy import act_judge as A
        from stsbot.strategy import v3net as V
        hp = {} if heal_again else {"hp": int(st["hp"])}  # heal_again: a1rs1's double heal (Settings.legacy)
        if stop == "act4":
            pol = self.rctx["act3_policy"]
            rows = A.empty(1)
            A.put_state(rows, 0, {**P3.w4_state(st), **hp})
            return float(A.predict(pol.nets["w4"], rows, pol.device)[0, 0])
        pol = self.rctx["act1_policy" if stop == "act2" else "act2_policy"]  # W_2 sits under the key "w3" there too
        shaped = {**(P1.w2_state(st) if stop == "act2" else P2.w3_state(st)), **hp}
        rows = V.Rows(1)
        rows.put(0, shaped, V.START, shaped.get("keys") or {}, None, False, False)
        return float(V.predict(pol.nets["w3"], rows, pol.device)[0])

    def choose(self, gc, actions, chosen: int, worth: dict | None):
        """The index in actions to play instead of the policy's `chosen`, or None to keep it."""
        from stsbot.strategy import boundary as B
        from stsbot.strategy.options import mix
        from stsbot.strategy.ziegler import decision_kind
        s = self.settings
        kind = decision_kind(gc, actions)
        if kind not in s.kinds or not worth:
            return None
        w = {j: float(v) for j, v in worth.items() if v is not None and 0 <= int(j) < len(actions)}
        if kind == "cards":  # the card itself (a free reward first comes back to the same choice)
            w = {j: v for j, v in w.items() if _key(actions[j])[2] in CARD_KEYS}
        if chosen not in w or len(w) < 2:
            return None
        self._count(f"{kind}:decisions")
        order = sorted(w, key=lambda j: -w[j])
        if s.margin >= 0 and w[order[0]] - w[order[1]] > s.margin:
            return None
        if self.used >= s.budget:
            self._count("over_budget")
            return None
        cand = [chosen] + [j for j in order if j != chosen][:s.top - 1]
        st = B.state(gc)
        base = zlib.crc32(json.dumps([st, int(gc.screen_state), int(gc.cur_map_node_x), int(gc.cur_map_node_y)],
                                     sort_keys=True, default=str).encode())
        vals = {j: [] for j in cand}
        alive = list(cand)
        t0, n, decided = time.time(), 0, {}
        while True:
            target = s.seeds0 if n == 0 else min(s.seeds_max, 2 * n)
            for k in range(n, target):
                seed = mix(base, k)
                for j in alive:
                    vals[j].append(self.rollout(gc, actions[j], seed))
            n = target
            open_ = False
            for j in [x for x in alive if x != chosen]:
                m, se, _ = _paired(vals[j], vals[chosen])
                if m - s.z * se > 0:
                    decided[j] = "wins"
                elif m + s.z * se < s.delta:
                    decided[j] = "out"
                    alive.remove(j)
                else:
                    decided[j] = "open"
                    open_ = True
            if not open_ or n >= s.seeds_max:
                break
            alive = [chosen] + [j for j in alive if j != chosen and decided.get(j) != "out"]
        stats = {j: _paired(vals[j], vals[chosen]) for j in cand if j != chosen}
        winners = [j for j in cand if decided.get(j) == "wins"]
        pick = max(winners, key=lambda j: stats[j][0]) if winners else None
        self._count(f"{kind}:searched")
        if pick is not None:
            self._count(f"{kind}:changed")
        means = {j: (sum(x for x in vals[j] if x is not None) / max(1, sum(x is not None for x in vals[j])))
                 for j in cand}
        self.log.append({"act": int(gc.act), "floor": int(gc.floor_num), "kind": kind, "n": len(w),
                         "worth": {str(j): round(w[j], 4) for j in cand}, "chosen": chosen, "pick": pick,
                         "seeds": {str(j): len(vals[j]) for j in cand},
                         "mean": {str(j): round(means[j], 4) for j in cand},
                         "diff": {str(j): [round(stats[j][0], 4), round(stats[j][1], 4) if stats[j][1] != float("inf")
                                           else None] for j in stats},
                         "label": {str(j): "{},{} {}".format(*_key(actions[j])) for j in cand},
                         # each rollout's value by seed number k (seed mix(base, k)), for pairs and replays
                         "base": base, "vals": {str(j): [None if x is None else round(x, 4) for x in vals[j]]
                                                for j in cand},
                         "s": round(time.time() - t0, 1)})
        return pick


class SearchChain:
    """The main game's decision policy: the act policies (act3_policy.Chain) with judged rollouts at acts 1-3."""

    def __init__(self, chain, searcher: Searcher):
        self.chain, self.searcher, self.policies = chain, searcher, chain.policies

    def covers(self, gc) -> bool:
        return self.chain.covers(gc)

    def reset(self):
        self.chain.reset()
        self.searcher.new_game()

    def observe(self, gc, res):
        self.chain.observe(gc, res)

    def decide(self, gc, actions, rng, res):
        from stsbot.strategy.act3_policy import _covers
        pol = next((p for p in self.policies if _covers(p, gc)), None)
        if pol is None or int(gc.act) > 3 or not hasattr(pol, "_keep") or len(actions) < 2:
            return self.chain.decide(gc, actions, rng, res)
        saved, pol.capture = pol.capture, {"search": None}
        try:
            a = pol.decide(gc, actions, rng, res)
            got = pol.capture.get("search") if pol.capture is not None else None
        finally:
            pol.capture = saved
        if a is None or got is None:
            return a
        chosen, worth = got
        j = self.searcher.choose(gc, actions, int(chosen), worth)
        return a if j is None else actions[j]


def wrap(ctx, chain, spec: str) -> SearchChain:
    """chain with the worker's searcher (one per game slot: helper threads have slots of their own)."""
    cache = ctx.setdefault("_searchers", {})
    key = (id(ctx["slot"]), spec)
    if key not in cache:
        cache[key] = Searcher(ctx, parse(spec))
    s = cache[key]
    s.new_game()
    return SearchChain(chain, s)
