"""Act 3's decisions by learnt values (the sketch of W_3 and V_3, the user's decision of 2026-11-18 17:47; the user's
rule of 2026-11-16 09:26: no heuristics in what we learn; PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11).

Every decision of act 3 with more than one option is made here, before any rule or heuristic of stsbot.strategy.play,
the way stsbot.strategy.value_policy makes act 4's: each option is played on an honest copy
(slaythespire.bot.resampled_copy, never gc.copy()) and valued by the learnt network of the point that comes next.

- Iteration 0 of the policy iteration (no V_3 yet): B_3, the network of act 3's last campfire (scripts/act3_value.py),
  values the state after the option as if it stood at that campfire (its floor and point, all three keys: B_3 learnt
  with all three). The path is drawn uniformly among the nodes from which the Heart can still be reached. An option that
  opens a card select is worth its best card; an option with a random outcome (an event) is worth the mean over
  EVENT_COPIES copies.
- Iteration 1 and on (a "v3" network in the spec: V_3, scripts/act3_value.py v3, stsbot.strategy.v3net): every option
  is valued by V_3 at the place it leads to. On the map that is the node entered (its row, its room, what is reachable
  from it); within a node, the best of the nodes the map lets the player enter next (V_3 on entering each, with the
  state after the option); after act 3's first boss, the second boss's start.
- At act 3's last campfire B_3 decides in every iteration, unless the spec says camp=v3 (the user's decision of
  2026-11-24 14:32: V_3 at the first boss's start decides there too, B_3 only gave V_3 its first weights); after act
  3's (second) boss the rewards are valued by W_4 at act 4's start (data/act4/models, a --point start network).
- With est=double in the spec, an option with a choice inside (a card select) is valued by the double estimator
  (stsbot.strategy.estimate).
- With transform=split in the spec, an option that opens a random card select (Transmorgrifier's transform) is valued
  on new copies of the card its own copies picked, not by that card's mean over them, the best of many noisy means
  (stsbot.strategy.options.fresh_select; the Gemini audit of 2026-12-02).
- The Heart's reachability is the game's own rule, not a heuristic: a state that can no longer hold all three keys at
  act 3's end is worth 0 (the ruby key needs a rest site ahead, the sapphire key a treasure ahead, the emerald key the
  burning elite ahead, unless the key is already held). So the policy takes a key when no later chance is left.

For option sets (PLAN.md 14.2, part 11, "Jak rozróżniać stany różniące się jedną zmianą") the policy can keep a copy
of the state before one decision of act 3's rows, drawn uniformly among the playout's eligible decisions (reservoir
sampling), and before the last campfire's choice (start_capture, snaps); scripts/act3_play.py then plays every option's
suffix on one shared seed. The game's own random numbers are never drawn for it.

The policy notes the state on entering each act 3 node (GameResult.points["act3"]: the node, its room, the state and
the map ahead) and at the start of each act 3 boss fight (room BOSS: the state after the last campfire's choice, B_3's
point, then the one after the first boss's rewards), so the same playouts teach V_3 at every row (scripts/act3_play.py).
"""
from __future__ import annotations

import math
import random

import numpy as np
import slaythespire as sts

from stsbot.strategy import boundary as B
from stsbot.strategy.builder import burning_elite, map_ahead, map_reach
from stsbot.strategy.options import is_random, map_entering
from stsbot.strategy.potion_options import PotionOptions

SCREEN = sts.ScreenState
COPY_SEED = 0x5EEDA3
EVENT_COPIES = 4
LAST_ROW = 14  # the map's last row: act 3's last campfire, before the boss
B3_FLOOR = 49  # the floor of B_3's states (the last campfire)
ACT4_FLOOR = 52  # the floor of W_4's states (act 4's start)
AHEAD_ROOMS = ("MONSTER", "ELITE", "REST", "SHOP", "TREASURE", "EVENT")


def room_name(m, x: int, y: int) -> str:
    return str(m.get_room_type(x, y)).split(".")[-1]


def path_kept(gc, actions, elite: bool, hp_below) -> bool:
    """Whether start_capture keeps this path decision: with elite, only when one of the next nodes is an elite; with
    hp_below, only below that share of max HP."""
    if hp_below is not None and gc.cur_hp >= hp_below * gc.max_hp:
        return False
    if elite:
        nodes = [map_entering(gc, a) for a in actions]
        return any(y <= LAST_ROW and room_name(gc.map, x, y) == "ELITE" for x, y in nodes)
    return True


def keys_reachable(c, nodes) -> bool:
    """Whether c can still hold all three keys at act 3's end, given the map nodes still ahead of it."""
    if c.red_key and c.green_key and c.blue_key:
        return True
    m = c.map
    rooms = {room_name(m, x, y) for x, y in nodes}
    if not c.red_key and "REST" not in rooms:
        return False
    if not c.blue_key and "TREASURE" not in rooms:
        return False
    if not c.green_key:
        b = burning_elite(m, 0)
        if b is None or b not in nodes:
            return False
    return True


def nodes_ahead(c) -> frozenset:
    """The act 3 map nodes still ahead of c (its own node not among them); none past the last row."""
    if int(c.act) != 3:
        return frozenset()
    return map_ahead(c.map, int(c.cur_map_node_x), int(c.cur_map_node_y), {})


def ahead_counts(m, nodes, green_key: bool) -> dict:
    """The rooms among these nodes by kind, and whether the burning elite is among them (only without the emerald key)."""
    kinds = [room_name(m, x, y) for x, y in nodes]
    out = {k: sum(r == k for r in kinds) for k in AHEAD_ROOMS}
    b = None if green_key else burning_elite(m, 0)
    out["BURNING"] = int(b is not None and b in nodes)
    return out


def b3_state(s: dict) -> dict:
    """A state of act 3 as B_3 sees it: at the last campfire after its option (point boss, its floor), all keys."""
    return {**s, "act": 3, "point": "boss", "floor": B3_FLOOR, "keys": {"green": 1, "red": 1, "blue": 1}}


def w4_state(s: dict) -> dict:
    """A state after act 3's bosses as W_4 sees it: act 4's start, healed by 3/4 of what is missing (A20; no heal with
    Mark of the Bloom, as the engine's transitionToAct)."""
    hp, mx = int(s["hp"]), int(s["max_hp"])
    if "MARK_OF_THE_BLOOM" not in s["relics"]:
        hp = min(mx, hp + round(0.75 * (mx - hp)))
    return {**s, "act": 4, "point": "act_start", "floor": ACT4_FLOOR, "boss": "THE_HEART",
            "keys": {"green": 1, "red": 1, "blue": 1}, "hp": hp}


def load_nets(spec: str, device: str = "cpu") -> dict:
    """'b3=b3w1,b3w2;w4=w4hh1,w4hh2' (B_3: data/act3/models/<name>, W_4: data/act4/models/<name>) -> {key: [nets]}."""
    from pathlib import Path

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import estimate as E
    from stsbot.strategy import v3net as V
    root = Path(__file__).resolve().parent.parent.parent / "data"
    where = {"b3": root / "act3" / "models", "w4": root / "act4" / "models", "v3": root / "act3" / "models"}
    spec, opts = E.split_spec(spec)  # est=double, camp=v3 (stsbot.strategy.estimate)
    nets = {}
    for part in [x for x in spec.split(";") if x.strip()]:
        key, names = part.split("=", 1)
        key = key.strip()
        if key not in where:
            raise ValueError(f"unknown network kind {key!r} (one of {tuple(where)})")
        paths = [where[key] / n.strip() / "net.pt" for n in names.split(",") if n.strip()]
        nets[key] = [V.load(q, device)[0] for q in paths] if key == "v3" else [A.load(q, device) for q in paths]
    for key in ("b3", "w4"):
        if key == "b3" and opts.get("camp") in ("v3", "v") and nets.get("v3"):
            continue  # the last campfire by V_3: B_3 only gave V_3 its first weights
        if not nets.get(key):
            raise ValueError(f"the act 3 policy needs {key} networks (got {spec!r})")
    if opts.get("camp") in ("v3", "v") and not nets.get("v3"):
        raise ValueError(f"camp={opts.get('camp')} needs v3 networks (got {spec!r})")
    if opts:
        nets[E.OPTS] = opts
    return nets


class Act3Policy:
    """nets: {"b3": [B_3 networks], "w4": [W_4 networks]} (load_nets). tau: the softmax's temperature on logit(value)
    (0: the best option)."""

    def __init__(self, nets: dict, device: str = "cpu", tau: float = 0.0):
        from stsbot.strategy import estimate as E
        opts = E.take_opts(nets) if nets else {}
        self.nets = nets
        self.double = opts.get("est") == "double"  # the double estimator (stsbot.strategy.estimate)
        self.camp_v3 = opts.get("camp") in ("v3", "v") and bool((nets or {}).get("v3"))  # the last campfire by V_3
        self.transform_split = opts.get("transform") == "split"  # a random card select valued on fresh copies
        self.thompson = opts.get("thompson", "none")
        self._tweights = None
        self.potions = PotionOptions(opts.get("potions"))
        # evsims (Gemini audit 2026-12-10, 5.4.3): the searches per turn of an event battle's lookahead; 120 until then
        self.ev_sims = int(opts.get("evsims", 120))
        self.device = device
        self.tau = float(tau)
        self._node = None
        self.v3_paths = any(getattr(n, "paths", "none") != "none" for n in (nets or {}).get("v3") or ())
        self._boss_floor = None
        self._bosses = 0  # act 3 boss fights begun in this game
        self.capture = None  # start_capture's settings for this playout, or None
        self.snaps = {}  # "row" and "camp": the copies kept for option sets

    def start_capture(self, row: bool, camp: bool, seed: int, kinds=("cards", "shop", "card_select", "event", "rest"),
                      path_elite: bool = False, path_hp_below: float | None = None, rest_no_ruby: bool = False,
                      mode: str = "uniform"):
        """Keep a copy of the state before one of this playout's act 3 row decisions of these kinds (row), drawn
        uniformly or by weighted reservoir sampling (mode='margin'|'uncertainty') on a generator of its own (seed)."""
        self.capture = {"row": bool(row), "camp": bool(camp), "kinds": set(kinds), "n": 0, "wsum": 0.0,
                        "mode": mode or "uniform", "rng": random.Random(seed),
                        "path_elite": bool(path_elite), "path_hp_below": path_hp_below, "rest_no_ruby": bool(rest_no_ruby)}
        self.snaps = {}

    def stop_capture(self) -> dict:
        """The kept copies ({"row": ..., "camp": ...}); capture off."""
        out, self.capture, self.snaps = self.snaps, None, {}
        return out

    def _keep(self, gc, actions, chosen: int, worth: dict | None = None, spread: dict | None = None):
        from stsbot.strategy.ziegler import decision_kind
        cap = self.capture
        if "search" in cap:  # the main game's rollout search (stsbot.strategy.rollout_search): this decision's values
            cap["search"] = (chosen, worth)
            return
        y = int(gc.cur_map_node_y)
        if gc.screen_state == SCREEN.REST_ROOM and y == LAST_ROW:
            if cap["camp"] and "camp" not in self.snaps:
                self.snaps["camp"] = {"gc": sts.bot.resampled_copy(gc, COPY_SEED + 77)}
            return
        if not cap["row"] or y >= LAST_ROW or gc.cur_room == sts.Room.BOSS:
            return
        kind = decision_kind(gc, actions)
        if kind not in cap["kinds"]:
            return
        if kind == "path" and not path_kept(gc, actions, cap.get("path_elite"), cap.get("path_hp_below")):
            return
        if kind == "rest" and cap.get("rest_no_ruby") and gc.red_key:
            return
        cap["n"] += 1
        mode = cap.get("mode", "uniform")
        if mode == "uniform":
            keep = cap["rng"].random() < 1.0 / cap["n"]
            bw = 1.0
        else:
            from stsbot.strategy import estimate as E
            bw = E.branch_weight(mode, worth, spread)
            cap["wsum"] = float(cap.get("wsum", 0.0)) + bw
            keep = cap["rng"].random() < bw / cap["wsum"]
        if keep:
            self.snaps["row"] = {"gc": sts.bot.resampled_copy(gc, COPY_SEED + 78), "kind": kind, "y": y,
                                 "chosen": chosen, "n": len(actions)}
            if mode != "uniform":
                self.snaps["row"]["branch_weight"] = round(bw, 4)

    @staticmethod
    def covers(gc) -> bool:
        return int(gc.act) == 3

    def reset(self, seed: int | None = None):
        """A new game: its first act 3 node is noted again, and Thompson weights (if enabled) are redrawn."""
        from stsbot.strategy import estimate as E
        self.potions = self.potions.fresh()
        self._node = None
        self._boss_floor = None
        self._bosses = 0
        primary = (self.nets or {}).get("v3") or (self.nets or {}).get("b3") or ()
        self._tweights = E.sample_weights(self.thompson, len(primary),
                                          random.Random(seed) if seed is not None else random.Random())

    def observe(self, gc, res):
        """GameResult.points["act3"]: the state on entering each act 3 node, before its room, and at the start of each
        act 3 boss fight (room BOSS: after the last campfire's choice, then after the first boss's rewards)."""
        if int(gc.act) != 3:
            return
        if gc.screen_state == SCREEN.BATTLE and gc.cur_room == sts.Room.BOSS:
            floor = int(gc.floor_num)
            if floor != getattr(self, "_boss_floor", None):
                self._boss_floor = floor
                self._bosses = getattr(self, "_bosses", 0) + 1
                res.points.setdefault("act3", []).append(
                    {"x": int(gc.cur_map_node_x), "y": int(gc.cur_map_node_y), "room": "BOSS", "floor": floor,
                     "state": B.state(gc), "ahead": {}})
            return
        node = (int(gc.cur_map_node_x), int(gc.cur_map_node_y))
        if node == self._node or node[1] < 0 or node[1] > LAST_ROW:
            return
        self._node = node
        m = gc.map
        s = B.state(gc)
        reach = map_reach(m, node[0], node[1], {})
        from stsbot.strategy.builder import burning_elite
        is_burn = (not gc.green_key) and burning_elite(m, 0) == node
        res.points.setdefault("act3", []).append(
            {"x": node[0], "y": node[1], "room": room_name(m, *node), "state": s,
             "ahead": ahead_counts(m, reach - {node}, bool(gc.green_key)), "burning": bool(is_burn)})

    def values(self, kind: str, states: list) -> np.ndarray:
        from stsbot.strategy import act_judge as A
        rows = A.empty(len(states))
        shape = b3_state if kind == "b3" else w4_state
        for i, s in enumerate(states):
            A.put_state(rows, i, shape(s))
        return A.predict(self.nets[kind], rows, self.device)[:, 0]

    def values_v3(self, items: list) -> np.ndarray:
        """V_3 (the mean or Thompson-weighted combination of its networks) of (state, place, room, ahead) items."""
        from stsbot.strategy import estimate as E
        from stsbot.strategy import v3net as V
        rows = V.Rows(len(items))
        for i, (st, place, room, ahead) in enumerate(items):
            rows.put(i, st, place, st.get("keys") or {}, ahead, True, True, room)
        return E.weighted_predict(self.nets["v3"], lambda ns: V.predict(ns, rows, self.device), self._tweights)

    def values_halves(self, kind: str, states: list) -> tuple[np.ndarray, np.ndarray]:
        """values() by each half of the kind's ensemble (stsbot.strategy.estimate.halves)."""
        from stsbot.strategy import act_judge as A
        from stsbot.strategy import estimate as E
        rows = A.empty(len(states))
        shape = b3_state if kind == "b3" else w4_state
        for i, s in enumerate(states):
            A.put_state(rows, i, shape(s))
        a, b = E.halves(self.nets[kind])
        va = A.predict(a, rows, self.device)[:, 0]
        return va, (va if b is a else A.predict(b, rows, self.device)[:, 0])

    def values_v3_halves(self, items: list) -> tuple[np.ndarray, np.ndarray]:
        """V_3 of the items by each half of its ensemble."""
        from stsbot.strategy import estimate as E
        from stsbot.strategy import v3net as V
        rows = V.Rows(len(items))
        for i, (st, place, room, ahead) in enumerate(items):
            rows.put(i, st, place, st.get("keys") or {}, ahead, True, True, room)
        a, b = E.halves(self.nets["v3"])
        va = V.predict(a, rows, self.device)
        return va, (va if b is a else V.predict(b, rows, self.device))

    def _entering(self, c, x: int, y: int):
        """(place, room, rooms ahead, keys reachable) of entering node (x, y) of c's act 3 map."""
        from stsbot.strategy.builder import burning_elite
        m = c.map
        reach = map_reach(m, x, y, {})
        ok = keys_reachable(c, reach)
        ahead = ahead_counts(m, reach - {(x, y)}, bool(c.green_key))
        ahead["_burning"] = (not c.green_key) and burning_elite(m, 0) == (x, y)
        if any(getattr(n, 'k2c_spec', None) for n in self.nets.get('v3', [])):
            from stsbot.strategy import k2cnet as K
            ahead['_chains'] = K.node_chains(m, x, y, bool(c.green_key), bosses=2)
        if self.v3_paths:  # a V_3 with the map's paths (stsbot.strategy.v3net): the node's paths go with its row
            from stsbot.strategy import map_paths as MP
            ahead["_paths"] = MP.engine_paths(m).get((x, y))
        return y, room_name(m, x, y), ahead, ok

    def _next_places(self, c) -> list:
        """The places c's next step leads to, as (place, room, ahead, keys reachable): the nodes the map lets it enter
        next (before act 3's first node, every node of row 0), at the last row the first boss, after the first boss the
        second one; [] past act 3's bosses (W_4's part)."""
        from stsbot.strategy import v3net as V
        from stsbot.strategy import k2cnet as K
        def boss_ahead(stage):
            return {'_chains': K.node_chains(c.map, 0, 15 + stage, bool(c.green_key), bosses=2)} if any(
                getattr(n, 'k2c_spec', None) for n in self.nets.get('v3', [])) else {}
        if c.cur_room == sts.Room.BOSS:
            return [(V.BOSS2, None, boss_ahead(1), bool(c.red_key and c.green_key and c.blue_key))] if self._bosses == 1 else []
        y, x = int(c.cur_map_node_y), int(c.cur_map_node_x)
        if y >= LAST_ROW:
            return [(V.BOSS1, None, boss_ahead(0), bool(c.red_key and c.green_key and c.blue_key))]
        m = c.map
        xs = ([nx for nx in range(7) if room_name(m, nx, 0) != "NONE"] if y < 0 else list(m.edges(x, y)))
        return [self._entering(c, nx, y + 1) for nx in xs]

    def _worth_v3(self, options: list) -> list:
        """Each option's worth: per lead, the best of the places it leads to (0 when none keeps the keys reachable); then
        the lead's mean or best as in iteration 0."""
        items, idx = [], []  # V_3 rows, and per (option, lead) the row numbers of its next places
        for _, _, ls, _ in options:
            per = []
            for st, ok, nxt in ls:
                rows = []
                for place, room, ahead, reach in (nxt or ()):
                    if ok and reach:
                        rows.append(len(items))
                        items.append((st, place, room, ahead))
                per.append(rows)
            idx.append(per)
        if self.double:
            from stsbot.strategy import estimate as E
            va, vb = self.values_v3_halves(items) if items else (np.zeros(0), np.zeros(0))
            return [E.worth(per, va, vb, mode) for (_, _, _, mode), per in zip(options, idx)]
        v = self.values_v3(items) if items else np.zeros(0)
        worth = []
        for (_, _, _, mode), per in zip(options, idx):
            vals = [max((float(v[r]) for r in rows), default=0.0) for rows in per]
            if mode == "best":
                worth.append(max(vals) if vals else 0.0)
            elif isinstance(mode, tuple) and mode[0] == "best_mean":
                g = max(1, int(mode[1]))
                worth.append(max(float(np.mean(vals[m:m + g])) for m in range(0, len(vals), g)) if vals else 0.0)
            else:
                worth.append(float(np.mean(vals)) if vals else 0.0)
        return worth

    def _lead_values(self, leads: list, kind: str) -> list:
        """Each lead's value as decide() takes it, by the whole ensemble (V_3: the best of its next places that keep the
        keys reachable; else the kind's network; 0 when the keys are out of reach): what transform=split picks a
        random card select's card by."""
        if kind == "v3":
            items, per = [], []
            for st, ok, nxt in leads:
                rows = []
                for place, room, ahead, reach in (nxt or ()):
                    if ok and reach:
                        rows.append(len(items))
                        items.append((st, place, room, ahead))
                per.append(rows)
            v = self.values_v3(items) if items else np.zeros(0)
            return [max((float(v[r]) for r in rows), default=0.0) for rows in per]
        v = self.values(kind, [st for st, _, _ in leads])
        return [float(v[i]) if ok else 0.0 for i, (_, ok, _) in enumerate(leads)]

    def _pick(self, worth: list, rng) -> int:
        if self.tau <= 0:
            return int(np.argmax(worth))
        z = np.array([math.log(max(w, 1e-6) / max(1 - w, 1e-6)) for w in worth]) / self.tau
        p = np.exp(z - z.max())
        p /= p.sum()
        u, acc = rng.random(), 0.0
        for i, q in enumerate(p):
            acc += q
            if u <= acc:
                return i
        return len(worth) - 1

    def decide(self, gc, actions, rng, res):
        """The action for this act 3 screen (rng: the game's own random.Random), or None when it is not a decision
        (the caller then counts a miss when there was more than one action)."""
        if int(gc.act) != 3:
            return None
        self.observe(gc, res)
        if gc.screen_state != SCREEN.BATTLE:
            a = self.potions.forced(gc, actions)
            if a is not None:
                return a
        if len(actions) < 2 or gc.screen_state == SCREEN.BATTLE:
            return None
        v3 = bool(self.nets.get("v3"))
        if gc.screen_state == SCREEN.MAP_SCREEN:
            self._path_worth = None
            a = self._path_v3(gc, actions, rng) if v3 else self._path(gc, actions, rng)
            if self.capture is not None and a is not None:  # a path option set (--branch-kinds path); else a no-op
                j = next((i for i, b in enumerate(actions) if b is a or (int(b.idx1) == int(a.idx1)
                                                                         and int(b.idx2) == int(a.idx2))), None)
                if j is not None:
                    path_worth = getattr(self, "_path_worth", None) if "search" in self.capture else None
                    self._keep(gc, actions, j, worth=path_worth)
            return a
        after_boss = gc.cur_room == sts.Room.BOSS
        camp = int(gc.cur_map_node_y) == LAST_ROW and not after_boss  # the last campfire and its card select
        # iteration 0: B_3 (W_4 after the bosses); from iteration 1: V_3 at the next place, B_3 at the last campfire
        # (with camp=v3 V_3 there too, at the first boss's start), W_4 after the second boss
        kind = ("w4" if after_boss else "b3") if not v3 else (("v3" if self.camp_v3 else "b3") if camp
                                                              else "w4" if after_boss and self._bosses >= 2 else "v3")
        from stsbot.strategy.options import (RANDOM_SELECT, SEL_COPIES, copy_seed, fresh_select, settle_card_select,
                                             settle_event_battle, settle_free_rewards)
        base_seed = copy_seed(gc, COPY_SEED)
        options = []  # (index in actions (-1: a potion swap), its actions, [(state, reachable, next places)] it can lead to, mean or best)

        def lead(c):
            alive = c.outcome != sts.GameOutcome.PLAYER_LOSS
            return B.state(c), alive and keys_reachable(c, nodes_ahead(c)), (self._next_places(c) if kind == "v3" and alive else None)

        for j, macro in self.potions.options(gc, actions):
            a = macro[-1]
            copies = EVENT_COPIES if is_random(gc, a) else 1
            leads, mode = [], "mean"
            for k in range(copies):
                c = sts.bot.resampled_copy(gc, copy_seed(gc, base_seed, k))
                for b in macro[:-1]:
                    b.execute(c)
                if not a.isValidAction(c):
                    continue
                a.execute(c)
                if c.outcome == sts.GameOutcome.UNDECIDED and gc.screen_state == SCREEN.EVENT_SCREEN and c.screen_state == SCREEN.BATTLE:
                    settle_event_battle(c, self.ev_sims)
                if c.outcome == sts.GameOutcome.UNDECIDED and gc.screen_state != SCREEN.REWARDS and c.screen_state == SCREEN.REWARDS:
                    settle_free_rewards(c)
                if c.outcome == sts.GameOutcome.UNDECIDED and c.screen_state == SCREEN.CARD_SELECT:
                    if gc.screen_state != SCREEN.CARD_SELECT:
                        rand_sel = c.screen_state_info.select_screen_type in RANDOM_SELECT
                        sel_copies = SEL_COPIES if rand_sel else 1
                        mode = ("best_mean", sel_copies) if rand_sel else "best"
                        groups = []  # (index, action) of each card with all its copies in leads
                        for bi, b in enumerate(sts.GameAction.getAllActionsInState(c)):
                            sub = []
                            for sk in range(sel_copies):
                                d = sts.bot.resampled_copy(c, copy_seed(c, base_seed + bi + 1, sk))
                                if b.isValidAction(d):
                                    b.execute(d)
                                    settle_card_select(d)
                                    sub.append(lead(d))
                            if len(sub) == sel_copies:
                                leads.extend(sub)
                                groups.append((bi, b))
                        if leads and rand_sel and self.transform_split:
                            fresh = fresh_select(c, groups, self._lead_values(leads, kind), base_seed, sel_copies)
                            if fresh:
                                leads, mode = [lead(d) for d in fresh], "mean"
                        if leads:
                            break
                    else:
                        settle_card_select(c)
                leads.append(lead(c))
            if leads:
                options.append((j, macro, leads, mode))
        if not options:
            return None
        if kind == "v3":
            worth = self._worth_v3(options)
        elif self.double:
            from stsbot.strategy import estimate as E
            flat = [s for _, _, ls, _ in options for s, _, _ in ls]
            va, vb = self.values_halves(kind, flat)
            k, worth = 0, []
            for _, _, ls, mode in options:
                worth.append(E.worth([[k + i] if ok else [] for i, (_, ok, _) in enumerate(ls)], va, vb, mode))
                k += len(ls)
        else:
            flat = [s for _, _, ls, _ in options for s, _, _ in ls]
            v = self.values(kind, flat)
            k, worth = 0, []
            for _, _, ls, mode in options:
                vals = [float(v[k + i]) if ok else 0.0 for i, (_, ok, _) in enumerate(ls)]
                if mode == "best":
                    worth.append(max(vals))
                elif isinstance(mode, tuple) and mode[0] == "best_mean":
                    g = max(1, int(mode[1]))
                    worth.append(max(float(np.mean(vals[m:m + g])) for m in range(0, len(vals), g)))
                else:
                    worth.append(float(np.mean(vals)))
                k += len(ls)
        res.decisions["act3_value"] = res.decisions.get("act3_value", 0) + 1
        j, macro, _, _ = options[self._pick(worth, rng)]
        if self.capture is not None and j >= 0:
            self._keep(gc, actions, j, worth={o[0]: w for o, w in zip(options, worth) if o[0] >= 0})
        return self.potions.chose(gc, macro)

    def _path_v3(self, gc, actions, rng):
        """From iteration 1: the node whose entering V_3 values most (0 for a node from which the keys cannot all be
        held); a step past the last row (the boss) is the only one there is."""
        opts = []
        for a in actions:
            x, y = map_entering(gc, a)
            if y > LAST_ROW:
                return a  # the boss: the only step there is
            opts.append((a, self._entering(gc, x, y)))
        st = B.state(gc)
        items = [(st, place, room, ahead) for _, (place, room, ahead, ok) in opts if ok]
        v = iter(self.values_v3(items)) if items else iter(())
        worth = [float(next(v)) if ok else 0.0 for _, (_, _, _, ok) in opts]
        self._path_worth = dict(enumerate(worth))  # opts follow actions one to one (a step to the boss returned above)
        return opts[self._pick(worth, rng)][0]

    def _path(self, gc, actions, rng):
        """Iteration 0: uniform among the next nodes from which the Heart can still be reached (all, when none can)."""
        m = gc.map
        ok = []
        for a in actions:
            x, y = map_entering(gc, a)
            if y > LAST_ROW or keys_reachable(gc, map_reach(m, x, y, {})):
                ok.append(a)
        pool = ok or list(actions)
        return pool[rng.randrange(len(pool))]


class Chain:
    """Several value policies, each for the acts it covers (Act3Policy, value_policy.ValuePolicy)."""

    def __init__(self, *policies):
        self.policies = [p for p in policies if p is not None]

    def covers(self, gc) -> bool:
        return any(_covers(p, gc) for p in self.policies)

    def reset(self):
        for p in self.policies:
            rst = getattr(p, "reset", None)
            if rst is not None:
                rst()

    def observe(self, gc, res):
        for p in self.policies:
            obs = getattr(p, "observe", None)
            if obs is not None:
                obs(gc, res)

    def decide(self, gc, actions, rng, res):
        for p in self.policies:
            if _covers(p, gc):
                return p.decide(gc, actions, rng, res)
        return None


def _covers(p, gc) -> bool:
    cov = getattr(p, "covers", None)
    return cov(gc) if cov is not None else int(gc.act) == 4
