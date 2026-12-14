"""Many full games at once in one process (PLAN.md 14.2): one network call per kind of request.

run_games() drives one game per Game slot (stsbot.strategy.play) until next_game() runs dry. Every
round each game runs to its next request; then all strategic requests go to the strategic network
in one call, all hint requests to the hint model (stsbot.strategy.hint) and all battle requests to
the battle network in one call, each battle row under its own fight's utility; the forecasts of the
search's fight model (stsbot.strategy.search) go to the battle network in one call too. A network call costs about 3 ms however small it is (PLAN.md 6.6), so this is
what keeps the GPU busy and the workers fast.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

from stsbot.battle import LAYOUT as BATTLE_LAYOUT
from stsbot.battle import concat_inputs
from stsbot.strategy.encode import concat


class BattleEvaluator:
    """The battle network for rows of many fights, each row under its fight's utility (a win, an
    HP and a potion price, and potions_if_won: stsbot.nn.battle_net.utility with a price per row).
    None for net: the hand-made heuristic, under the fixed utility."""

    def __init__(self, net, device: str = "cpu", max_rows: int = 1024):
        import torch
        from stsbot.nn.battle_net import FeatureIndex
        self.torch = torch
        self.net = net
        self.device = torch.device(device)
        self.amp = self.device.type == "cuda"
        self.max_rows = max_rows
        self.fi = FeatureIndex(BATTLE_LAYOUT)
        self.calls = 0
        self.rows = 0
        self.seconds = 0.0

    def evaluate_battle(self, x: dict, util) -> tuple[np.ndarray, np.ndarray | None]:
        return self.evaluate_many([(x, util)])[0]

    def outcomes(self, x: dict, keep: bool = False) -> tuple:
        """(P(win), expected HP fraction after the fight, 0 when lost) of every row; with keep also P(the potion in each slot
        is still there at the end) [n, max_potions], from the potion head."""
        from stsbot.nn.battle_net import HP_BINS, to_torch
        torch = self.torch
        n = len(x["cards"])
        p_win, frac, kept = [], [], []
        for i in range(0, n, self.max_rows):
            self.calls += 1
            with torch.no_grad():
                t = to_torch({k: a[i:i + self.max_rows] for k, a in x.items()}, self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    out = self.net(t)
                p = torch.softmax(out["hp"].float(), -1)
                f = (p[:, 1:] * torch.linspace(0.0, 1.0, HP_BINS, device=p.device)).sum(-1)
                both = torch.stack([1.0 - p[:, 0], f]).cpu().numpy()
                if keep:
                    kept.append(torch.sigmoid(out["potions"].float()).cpu().numpy())
            p_win.append(both[0])
            frac.append(both[1])
        res = (np.concatenate(p_win), np.concatenate(frac))
        return res + (np.concatenate(kept),) if keep else res

    def forecast(self, x: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """stsbot.nn.battle_net.forecast of every row (TD(lambda) targets); None for the heuristic."""
        if self.net is None:
            return None
        from stsbot.nn.battle_net import forecast
        return forecast(self.net, x, self.device, self.amp, self.max_rows)

    def evaluate_many(self, parts: list) -> list:
        """parts: [(rows, Utility)] -> [(values, P(win) or None)], in order."""
        sizes = [len(x["cards"]) for x, _ in parts]
        n = sum(sizes)
        if n == 0:
            return [(np.zeros(0, np.float32), np.zeros(0, np.float32)) for _ in parts]
        t0 = time.perf_counter()
        x = concat_inputs([p[0] for p in parts]) if len(parts) > 1 else parts[0][0]
        prices = np.array([[u.win_value, u.hp_value, u.potion_value, u.potions_if_won, u.heal_after_boss]
                           for _, u in parts], np.float32)
        prices = np.repeat(prices, sizes, axis=0)
        values, p_win = [], []
        for i in range(0, n, self.max_rows):
            v, w = self._rows({k: a[i:i + self.max_rows] for k, a in x.items()}, prices[i:i + self.max_rows])
            values.append(v)
            if w is not None:
                p_win.append(w)
        values = np.concatenate(values)
        p_win = np.concatenate(p_win) if p_win else None
        self.seconds += time.perf_counter() - t0
        out, off = [], 0
        for s in sizes:
            out.append((values[off:off + s], None if p_win is None else p_win[off:off + s]))
            off += s
        return out

    def _rows(self, x: dict, prices: np.ndarray):
        from stsbot.nn.battle_net import Utility, heuristic_utility, to_torch, utility
        torch = self.torch
        self.calls += 1
        self.rows += len(prices)
        with torch.no_grad():
            t = to_torch(x, self.device)
            pr = torch.from_numpy(prices).to(self.device)
            u = Utility(win_value=pr[:, 0], hp_value=pr[:, 1], potion_value=pr[:, 2],
                        potions_if_won=pr[:, 3] > 0, heal_after_boss=pr[:, 4] > 0)
            if self.net is None:
                return heuristic_utility(t, self.fi, Utility()).float().cpu().numpy(), None
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                out = self.net(t)
            v = utility(out, t, self.fi, u)
            p_win = 1.0 - torch.softmax(out["hp"].float(), -1)[:, 0]
            both = torch.stack([v.float(), p_win]).cpu().numpy()
            return both[0], both[1]


def run_games(slots: list, strategic, battle: BattleEvaluator, next_game, on_done, stop=None,
              on_round=None, hint=None, cpu_threads: int = 0) -> None:
    """Play games on every slot (stsbot.strategy.play.Game) until next_game() runs dry or stop().

    next_game() -> (key, seed, run_id, info) or None, optionally with a fifth item: keyword arguments
    for Game.play (a state bank game's start and on_phase, a branch game's start and branch, an
    ordinary game's on_branch); on_done(key, GameResult); strategic(batch)
    -> outcome distributions; hint: a HintModel for the games' hint requests (None: zeros); on_round()
    is called once per round (checkpoint reloads, heartbeats). A game's "cpu" request (a search that
    holds no GIL) runs in a thread pool of cpu_threads threads (0: one per CPU) while the other games
    go on.
    """
    active: list = [None] * len(slots)   # (generator, key, pending request)
    jobs = {}                            # slot -> the future of its "cpu" request
    pool = None
    dry = False

    def advance(i, gen, key, send, exc=None):
        try:
            req = gen.throw(exc) if exc is not None else gen.send(send)
        except StopIteration as e:
            active[i] = None
            on_done(key, e.value)
            return
        active[i] = (gen, key, req)

    try:
        while True:
            if on_round is not None:
                on_round()
            if stop is not None and stop():
                dry = True
            for i, slot in enumerate(slots):
                if active[i] is None and not dry:
                    nxt = next_game()
                    if nxt is None:
                        dry = True
                        continue
                    key, seed, run_id, info, *more = nxt
                    advance(i, slot.play(seed, run_id, info, **(more[0] if more else {})), key, None)
            live = [i for i in range(len(slots)) if active[i] is not None]
            if not live:
                if dry:
                    return
                continue
            for i in live:
                if active[i][2][0] == "cpu" and i not in jobs:
                    pool = pool or ThreadPoolExecutor(cpu_threads or os.cpu_count())
                    jobs[i] = pool.submit(active[i][2][1])
            strat = [i for i in live if active[i][2][0] == "strategic"]
            fights = [i for i in live if active[i][2][0] == "battle"]
            hints = [i for i in live if active[i][2][0] == "hint"]
            casts = [i for i in live if active[i][2][0] == "forecast"]
            answers = {}
            errors = {}
            if jobs and not (strat or fights or hints or casts):  # only searches left: wait for one
                wait(jobs.values(), return_when=FIRST_COMPLETED)
            for i in [i for i, f in jobs.items() if f.done()]:
                fut = jobs.pop(i)
                exc = fut.exception()
                if exc is not None:
                    errors[i] = exc
                else:
                    answers[i] = fut.result()
                fut = None  # it holds the result too: the tree would live on beside the slot's next search's tree
            if hints:
                ctx = [c for i in hints for c in active[i][2][1]]
                if hint is not None:
                    got = hint.features(ctx)
                else:
                    from stsbot.strategy.hint import N_HINT
                    net = getattr(strategic, "net", None)
                    got = np.zeros((len(ctx), net.cfg.hint if net is not None else N_HINT), np.float32)
                off = 0
                for i in hints:
                    n = len(active[i][2][1])
                    answers[i] = got[off:off + n]
                    off += n
            if strat:
                parts = [active[i][2][1] for i in strat]
                probs = strategic(concat(parts))
                off = 0
                for i, p in zip(strat, parts):
                    n = len(p["cards"])
                    answers[i] = probs[off:off + n]
                    off += n
            if fights:
                got = battle.evaluate_many([(active[i][2][1], active[i][2][2]) for i in fights])
                for i, g in zip(fights, got):
                    answers[i] = g
            if casts:
                parts = [active[i][2][1] for i in casts]
                hp, pot = battle.forecast(concat_inputs(parts))
                off = 0
                for i, p in zip(casts, parts):
                    n = len(p["cards"])
                    answers[i] = (hp[off:off + n], pot[off:off + n])
                    off += n
            for i in live:
                if i in errors:
                    gen, key, _ = active[i]
                    advance(i, gen, key, None, exc=errors[i])
                elif i in answers:
                    gen, key, _ = active[i]
                    advance(i, gen, key, answers[i])
            # A search's result holds its whole tree (hundreds of MB after tm at a boss): drop it now, before the
            # next round submits the slot's next search, so the engine reuses its nodes instead of building a second
            # tree beside it (2026-11-29; the same moves either way)
            answers.clear()
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
