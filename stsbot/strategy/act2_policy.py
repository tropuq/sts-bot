"""Act 2's decisions by learnt values (learning from the end, act 2 after act 3: the user's decision of 2026-11-21 09:15,
"kod teraz"; the user's rule of 2026-11-16 09:26: no heuristics in what we learn; PLAN.md 14.2, "Nauka sieci
strategicznej od końca", part 11).

Every decision of act 2 with more than one option is made here, before any rule or heuristic of stsbot.strategy.play,
the way stsbot.strategy.act3_policy makes act 3's: each option is played on an honest copy
(slaythespire.bot.resampled_copy, never gc.copy()) and valued by a learnt network.

- Iteration 0 (no V_2 yet), with a "b2" network in the spec: B_2, the network of act 2's boss fight start (learnt by
  scripts/act3_value.py train on act2_play.py b2data: the state at the boss fight's start, after the last campfire's
  choice, against whether the playout went on to beat the Heart; PLAN.md 14.2, part 11, "B_2"), values the state
  after the option as if it stood at that fight's start (act 2, point boss): as act 3's iteration 0 values by B_3 as
  if at the last campfire. The fights still ahead before the boss are not priced. The path is drawn uniformly among the
  next nodes (no key forces anything in act 2: every key can still be taken in act 3). An option that opens a card
  select is worth its best card; an option with a random outcome (an event) is worth the mean over EVENT_COPIES copies.
- Without a "b2" network (the first pilot, h25a): W_3, the network of act 3's start (scripts/act3_value.py v3 --places
  start, its map and boss unseen; stsbot.strategy.v3net), values the state after the option as if it stood at act 3's
  start, healed as the act transition heals (3/4 of what is missing at A20, nothing with Mark of the Bloom). It prices
  neither act 2's fights nor its boss, so HP is nearly worthless to it: the pilot rested little and died in act 2 in
  70% of its playouts.
- Iteration 1 and on (a "v2" network in the spec: V_2, scripts/act3_value.py v3 --act 2, the network of every act 2
  place, stsbot.strategy.v3net): every option is valued by V_2 at the place it leads to, as act 3's policy values by
  V_3. On the map that is the node entered (its row, its room, what is reachable from it); within a node, the best of
  the nodes the map lets the player enter next (V_2 on entering each, with the state after the option); at the last
  row, act 2's boss fight's start. At act 2's last campfire B_2 decides (its own point), as B_3 does in act 3.
- After act 2's boss (its rewards and the boss chest) the options are valued by W_3: that is W_3's own point.

The policy notes the state on entering each act 2 node (GameResult.points["act2"]: the node, its room, the state and the
rooms ahead) and at the start of act 2's boss fight (room BOSS), so the same playouts can teach V_2 at every row later.

An option that opens a random card select (Astrolabe after the boss, Augmenter's and Transmorgrifier's transforms) is
worth its best card's mean over three copies of each card, the best of many noisy means: in B32-a2 the policy took
Astrolabe in 90 of 135 offers and Augmenter's transform in 133 of 134 (the Gemini audit of 2026-12-02). With
transform=split in the spec the copies only pick the card and new copies of it value the option
(stsbot.strategy.options.fresh_select); without it the policy plays as before.

Option sets (step A2.3 of the plan from act 4 back, AFK decision of 2026-11-23 19:10; PLAN.md 14.2, part 11): under
start_capture the policy keeps an honest copy of the state before one of the playout's act 2 row decisions of the given
kinds (the path too: whether to enter an elite is act 2's big question), drawn uniformly by reservoir sampling, and
before act 2's last campfire's choice (B_2's decision, with the card its smith then picked), each with the policy's own
value of every option; scripts/act2_play.py --branch-share then plays every option to the game's end on shared seeds.
Capture changes no decision: games without it are the same as before, bit for bit.
"""
from __future__ import annotations

import math
import random

import numpy as np
import slaythespire as sts

from stsbot.strategy import boundary as B
from stsbot.strategy.act3_policy import AHEAD_ROOMS, EVENT_COPIES, LAST_ROW, room_name
from stsbot.strategy.builder import burning_elite, map_reach
from stsbot.strategy.options import is_random, map_entering
from stsbot.strategy.potion_options import PotionOptions

SCREEN = sts.ScreenState
COPY_SEED = 0x5EEDA2
CAPTURE_KINDS = ("path", "cards", "shop", "card_select", "event", "rest")  # row decisions start_capture keeps by default


def _path_kept(gc, actions, elite: bool, hp_below) -> bool:
    """Whether start_capture keeps this path decision: with elite, only when one of the next nodes is an elite; with
    hp_below, only below that share of max HP."""
    if hp_below is not None and gc.cur_hp >= hp_below * gc.max_hp:
        return False
    if elite:
        nodes = [map_entering(gc, a) for a in actions]
        return any(y <= LAST_ROW and room_name(gc.map, x, y) == "ELITE" for x, y in nodes)
    return True


def ahead_counts(m, nodes, green_key: bool) -> dict:
    kinds = [room_name(m, x, y) for x, y in nodes]
    out = {k: sum(r == k for r in kinds) for k in AHEAD_ROOMS}
    b = None if green_key else burning_elite(m, 0)
    out["BURNING"] = int(b is not None and b in nodes)
    return out


def w3_state(s: dict) -> dict:
    """A state of act 2 as W_3 sees it: act 3's start, healed by 3/4 of what is missing (A20; no heal with Mark of the
    Bloom, as the engine's transitionToAct)."""
    hp, mx = int(s["hp"]), int(s["max_hp"])
    if "MARK_OF_THE_BLOOM" not in s["relics"]:
        hp = min(mx, hp + round(0.75 * (mx - hp)))
    return {**s, "act": 3, "point": "act_start", "hp": hp}


B2_FLOOR = 33  # the floor of B_2's states (act 2's boss)


def b2_state(s: dict) -> dict:
    """A state of act 2 as B_2 sees it: at act 2's boss fight's start (point boss, its floor), with its own keys."""
    return {**s, "act": 2, "point": "boss", "floor": B2_FLOOR}


def w3_values(nets, states: list, device: str = "cpu", heal: bool = False) -> np.ndarray:
    """W_3 (the mean of its networks) of these states at act 3's start (heal: first healed as the act transition heals,
    for a state still in act 2)."""
    from stsbot.strategy import v3net as V
    rows = V.Rows(len(states))
    for i, st in enumerate(states):
        rows.put(i, w3_state(st) if heal else st, V.START, st.get("keys") or {}, None, False, False)
    return V.predict(nets, rows, device)


def load_nets(spec: str, device: str = "cpu") -> dict:
    """'b2=b2x1,b2x2;w3=w3x1,w3x2;v2=v2a1,v2a2' (B_2: act judge networks, W_3: V_3 networks learnt with --places start,
    V_2: V_3 networks learnt with --act 2; all in data/act3/models/<name>) -> {key: [nets]}."""
    from pathlib import Path

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import estimate as E
    from stsbot.strategy import v3net as V
    root = Path(__file__).resolve().parent.parent.parent / "data"
    where = {"w3": root / "act3" / "models", "b2": root / "act3" / "models", "v2": root / "act3" / "models"}
    spec, opts = E.split_spec(spec, act2=True)
    nets = {}
    for part in [x for x in spec.split(";") if x.strip()]:
        key, names = part.split("=", 1)
        key = key.strip()
        if key not in where:
            raise ValueError(f"unknown network kind {key!r} (one of {tuple(where)})")
        paths = [where[key] / n.strip() / "net.pt" for n in names.split(",") if n.strip()]
        nets[key] = [V.load(q, device)[0] for q in paths] if key in ("w3", "v2") else [A.load(q, device) for q in paths]
    if not nets.get("w3"):
        raise ValueError(f"the act 2 policy needs w3 networks (got {spec!r})")
    if opts:
        nets[E.OPTS] = opts
    return nets


class Act2Policy:
    """nets: {"w3": [W_3 networks], optionally "b2": [B_2], "v2": [V_2]} (load_nets). tau: the softmax's temperature on
    logit(value) (0: the best option)."""

    ACT = 2
    POINTS = "act2"  # GameResult.points' key of observe's states (stsbot.strategy.act1_policy: act 1's own)

    def __init__(self, nets: dict, device: str = "cpu", tau: float = 0.0):
        from stsbot.strategy import estimate as E
        opts = E.take_opts(nets)
        self.nets = nets
        self.double = opts.get("est") == "double"  # the double estimator (stsbot.strategy.estimate)
        self.skull_exit = opts.get("skull") == "exit"
        self.transform_split = opts.get("transform") == "split"  # a random card select valued on fresh copies
        # evsims (Gemini audit 2026-12-10, 5.4.3): the searches per turn of an event battle's lookahead; 120 until then
        self.ev_sims = int(opts.get("evsims", 120))
        self.camp_v = opts.get("camp") in ("v", "v3") or (not nets.get("b2") and bool(nets.get("v2")))
        self.thompson = opts.get("thompson", "none")
        self._tweights = None
        self.potions = PotionOptions(opts.get("potions"))
        self.device = device
        self.tau = float(tau)
        self._node = None
        self._boss_floor = None
        self.v2_paths = any(getattr(n, "paths", "none") != "none" for n in (nets or {}).get("v2") or ())
        self.capture = None  # start_capture's settings for this playout, or None
        self.snaps = {}  # "row" and "camp": the copies kept for option sets

    def start_capture(self, row: bool, camp: bool, seed: int, kinds=CAPTURE_KINDS, path_elite: bool = False,
                      path_hp_below: float | None = None, mode: str = "uniform", judge=None):
        """Keep a copy of the state before one of this playout's act 2 row decisions of these kinds (row), drawn
        uniformly (mode='uniform') or by weighted reservoir sampling (mode='margin'|'uncertainty') on a generator
        of its own (seed), and before act 2's last campfire's choice (camp). mode='disagree' (with judge, another
        Act2Policy): only decisions of these kinds where the judge's V_2 picks another option than this policy, drawn
        uniformly among them, and only those two options are played (paths: the drift test of 2026-12-10; the other
        row decisions, valued by the judge on the policy's own copies after each option, from 2026-12-12)."""
        if mode == "disagree" and judge is None:
            raise ValueError("start_capture: mode 'disagree' needs a judge policy")
        self.capture = {"row": bool(row), "camp": bool(camp), "kinds": set(kinds), "n": 0, "wsum": 0.0,
                        "mode": mode or "uniform", "rng": random.Random(seed),
                        "path_elite": bool(path_elite), "path_hp_below": path_hp_below, "judge": judge,
                        "agree": 0}
        self.snaps = {}

    def stop_capture(self) -> dict:
        """The kept copies ({"row": ..., "camp": ...}; the row's "of": how many decisions of the kinds the playout had,
        so that a kept decision's loss times "of" estimates the playout's whole loss at those kinds; under mode
        'disagree' also "disagree" and "agree": the path decisions where the judge picked otherwise and alike);
        capture off."""
        out, cap, self.capture, self.snaps = self.snaps, self.capture, None, {}
        if cap is not None and "row" in out:
            out["row"]["of"] = cap["n"]
            if cap.get("mode") == "disagree":
                out["row"]["disagree"], out["row"]["agree"] = int(cap["wsum"]), int(cap.get("agree", 0))
        if cap is not None and cap.get("mode") == "disagree":  # every playout's counts, a set kept or not
            out["stats"] = {"agree": int(cap.get("agree", 0)), "disagree": int(cap["wsum"])}
        return out

    def path_values(self, gc, actions) -> list | None:
        """V_2 of each next node of a path decision, as _path_v2 values them (None when a step leads past the last
        row): a judge's view under start_capture(mode='disagree')."""
        opts = []
        for a in actions:
            x, y = map_entering(gc, a)
            if y > LAST_ROW:
                return None
            opts.append(self._entering(gc, x, y))
        st = B.state(gc)
        return [float(q) for q in self.values_v2([(st, place, room, ahead) for place, room, ahead in opts])]

    def _keep(self, gc, actions, chosen: int, worth: dict, alt: dict | None = None, judge_pick: int | None = None):
        """Under start_capture: note this decision (chosen: the index in actions of the policy's choice; worth: {index
        in actions: the policy's value of that option}; alt: with the double estimator, the single one's worth, kept
        as "worth_alt"; judge_pick: the judge's choice under mode 'disagree'). Act 2's boss rewards (W_3's point) are
        not kept."""
        from stsbot.strategy.ziegler import decision_kind
        cap = self.capture
        if "search" in cap:  # the main game's rollout search (stsbot.strategy.rollout_search): this decision's values
            cap["search"] = (chosen, worth)
            return
        if gc.cur_room in (sts.Room.BOSS, sts.Room.BOSS_TREASURE):
            return
        y = int(gc.cur_map_node_y)
        ids = [[int(a.idx1), int(a.idx2), str(a.rewards_action_type).split(".")[-1]] for a in actions]
        if y == LAST_ROW and gc.screen_state != SCREEN.MAP_SCREEN:  # act 2's last campfire and its card select
            camp = self.snaps.get("camp")
            if not cap["camp"]:
                return
            if gc.screen_state == SCREEN.REST_ROOM and camp is None:
                self.snaps["camp"] = {"gc": sts.bot.resampled_copy(gc, COPY_SEED + 77), "chosen": ids[chosen],
                                      "worth": [[*ids[j], w] for j, w in worth.items()]}
                if alt is not None:
                    self.snaps["camp"]["worth_alt"] = [[*ids[j], w] for j, w in alt.items()]
            elif gc.screen_state == SCREEN.CARD_SELECT and camp is not None and "pick" not in camp:
                camp["pick"] = ids[chosen][:2]
            return
        if not cap["row"]:
            return
        kind = decision_kind(gc, actions)
        if kind not in cap["kinds"]:
            return
        if kind == "path" and not _path_kept(gc, actions, cap.get("path_elite"), cap.get("path_hp_below")):
            return
        free = []
        if kind == "cards":  # the screen where the policy takes a card or skips: with its gold, relics, keys still there
            if ids[chosen][2] not in ("CARD", "SKIP"):  # or not (a policy that wants a card takes it before the gold)
                return  # a free reward first: the card choice comes on a later screen
            free = [i for i in ids if i[2] not in ("CARD", "SKIP")]
            worth = {j: w for j, w in worth.items() if ids[j][2] in ("CARD", "SKIP")}
            alt = None if alt is None else {j: w for j, w in alt.items() if ids[j][2] in ("CARD", "SKIP")}
        cap["n"] += 1
        mode = cap.get("mode", "uniform")
        if mode == "disagree":
            if judge_pick is None or judge_pick == chosen or judge_pick not in worth:
                cap["agree"] = int(cap.get("agree", 0)) + int(judge_pick is not None and judge_pick == chosen)
                return
            cap["wsum"] = float(cap.get("wsum", 0.0)) + 1.0
            if cap["rng"].random() < 1.0 / cap["wsum"]:
                pair = {chosen: worth[chosen], judge_pick: worth[judge_pick]}
                self.snaps["row"] = {"gc": sts.bot.resampled_copy(gc, COPY_SEED + 78), "kind": kind, "y": y,
                                     "chosen": ids[chosen], "n": len(actions), "free": free,
                                     "worth": [[*ids[j], w] for j, w in pair.items()], "judge": ids[judge_pick],
                                     "worth_all": [[*ids[j], w] for j, w in worth.items()]}
            return
        if mode == "uniform":
            keep = cap["rng"].random() < 1.0 / cap["n"]
            bw = 1.0
        else:
            from stsbot.strategy import estimate as E
            spread = None
            if alt is not None and worth:
                spread = {j: abs(float(worth[j]) - float(alt[j])) for j in worth if j in alt}
            bw = E.branch_weight(mode, worth, spread)
            cap["wsum"] = float(cap.get("wsum", 0.0)) + bw
            keep = cap["rng"].random() < bw / cap["wsum"]
        if keep:
            self.snaps["row"] = {"gc": sts.bot.resampled_copy(gc, COPY_SEED + 78), "kind": kind, "y": y,
                                 "chosen": ids[chosen], "n": len(actions), "free": free,
                                 "worth": [[*ids[j], w] for j, w in worth.items()]}
            if mode != "uniform":
                self.snaps["row"]["branch_weight"] = round(bw, 4)
            if alt is not None:
                self.snaps["row"]["worth_alt"] = [[*ids[j], w] for j, w in alt.items()]

    @classmethod
    def covers(cls, gc) -> bool:
        return int(gc.act) == cls.ACT

    def reset(self, seed: int | None = None):
        """A new game: its first act 2 node is noted again, and Thompson weights (if enabled) are redrawn."""
        from stsbot.strategy import estimate as E
        self.potions = self.potions.fresh()
        self._node = None
        self._boss_floor = None
        primary = self.nets.get("v2") or self.nets.get("w3") or ()
        self._tweights = E.sample_weights(self.thompson, len(primary),
                                          random.Random(seed) if seed is not None else random.Random())

    def observe(self, gc, res):
        """GameResult.points["act2"]: the state on entering each act 2 node, before its room, and at the start of act
        2's boss fight (room BOSS)."""
        if int(gc.act) != self.ACT:
            return
        if gc.screen_state == SCREEN.BATTLE and gc.cur_room == sts.Room.BOSS:
            floor = int(gc.floor_num)
            if floor != self._boss_floor:
                self._boss_floor = floor
                res.points.setdefault(self.POINTS, []).append(
                    {"x": int(gc.cur_map_node_x), "y": int(gc.cur_map_node_y), "room": "BOSS", "floor": floor,
                     "state": B.state(gc), "ahead": {}})
            return
        node = (int(gc.cur_map_node_x), int(gc.cur_map_node_y))
        if node == self._node or node[1] < 0 or node[1] > LAST_ROW:
            return
        self._node = node
        m = gc.map
        reach = map_reach(m, node[0], node[1], {})
        from stsbot.strategy.builder import burning_elite
        is_burn = (not gc.green_key) and burning_elite(m, 0) == node
        res.points.setdefault(self.POINTS, []).append(
            {"x": node[0], "y": node[1], "room": room_name(m, *node), "state": B.state(gc),
             "ahead": ahead_counts(m, reach - {node}, bool(gc.green_key)), "burning": bool(is_burn)})

    def values(self, states: list, kind: str = "w3") -> np.ndarray:
        """W_3 of these states as at act 3's start (healed), or B_2 as at act 2's boss fight's start."""
        if kind == "b2":
            from stsbot.strategy import act_judge as A
            rows = A.empty(len(states))
            for i, st in enumerate(states):
                A.put_state(rows, i, b2_state(st))
            return A.predict(self.nets["b2"], rows, self.device)[:, 0]
        return w3_values(self.nets["w3"], states, self.device, heal=True)

    def values_v2(self, items: list) -> np.ndarray:
        """V_2 (the mean or Thompson-weighted combination of its networks) of (state, place, room, ahead) items."""
        from stsbot.strategy import estimate as E
        from stsbot.strategy import v3net as V
        rows = V.Rows(len(items))
        for i, (st, place, room, ahead) in enumerate(items):
            rows.put(i, st, place, st.get("keys") or {}, ahead, True, True, room)
        return E.weighted_predict(self.nets["v2"], lambda ns: V.predict(ns, rows, self.device), self._tweights)

    def values_v2_halves(self, items: list) -> tuple[np.ndarray, np.ndarray]:
        """V_2 of the items by each half of its ensemble (stsbot.strategy.estimate.halves)."""
        from stsbot.strategy import estimate as E
        from stsbot.strategy import v3net as V
        rows = V.Rows(len(items))
        for i, (st, place, room, ahead) in enumerate(items):
            rows.put(i, st, place, st.get("keys") or {}, ahead, True, True, room)
        a, b = E.halves(self.nets["v2"])
        va = V.predict(a, rows, self.device)
        return va, (va if b is a else V.predict(b, rows, self.device))

    def values_halves(self, states: list, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """values() by each half of the kind's ensemble."""
        from stsbot.strategy import estimate as E
        a, b = E.halves(self.nets[kind])
        if kind == "b2":
            from stsbot.strategy import act_judge as A
            rows = A.empty(len(states))
            for i, st in enumerate(states):
                A.put_state(rows, i, b2_state(st))
            va = A.predict(a, rows, self.device)[:, 0]
            return va, (va if b is a else A.predict(b, rows, self.device)[:, 0])
        va = w3_values(a, states, self.device, heal=True)
        return va, (va if b is a else w3_values(b, states, self.device, heal=True))

    def _want_chains(self) -> bool:
        """Whether a V_2 network has K_2c inside (v3net.with_k2c): its rows then need each node's chains."""
        if getattr(self, "_chains_needed", None) is None:
            nets = self.nets.get("v2")
            nets = nets if isinstance(nets, (list, tuple)) else ([nets] if nets is not None else [])
            self._chains_needed = any(getattr(n, "k2c_spec", None) for n in nets)
        return self._chains_needed

    def _entering(self, c, x: int, y: int):
        """(place, room, rooms ahead) of entering node (x, y) of c's act 2 map; with K_2c in V_2, ahead also carries the
        node's chains of four nodes ("_chains", k2cnet.node_chains)."""
        from stsbot.strategy.builder import burning_elite
        m = c.map
        reach = map_reach(m, x, y, {})
        ahead = ahead_counts(m, reach - {(x, y)}, bool(c.green_key))
        ahead["_burning"] = (not c.green_key) and burning_elite(m, 0) == (x, y)
        if self._want_chains():
            from stsbot.strategy import k2cnet as K
            ahead["_chains"] = K.node_chains(m, x, y, bool(c.green_key))
        if self.v2_paths:
            from stsbot.strategy import map_paths as MP
            ahead["_paths"] = MP.engine_paths(m).get((x, y))
        return y, room_name(m, x, y), ahead

    def _next_places(self, c) -> list:
        """The places c's next step leads to, as (place, room, ahead): the nodes the map lets it enter next (before act
        2's first node, every node of row 0); at the last row act 2's boss fight's start."""
        from stsbot.strategy import v3net as V
        y, x = int(c.cur_map_node_y), int(c.cur_map_node_x)
        if y >= LAST_ROW:
            if self._want_chains():
                from stsbot.strategy import k2cnet as K
                from stsbot.strategy.builder import MAP_FLOORS
                return [(V.BOSS1, None, {"_chains": K.node_chains(c.map, 0, MAP_FLOORS, bool(c.green_key))})]
            return [(V.BOSS1, None, {})]
        m = c.map
        xs = [nx for nx in range(7) if room_name(m, nx, 0) != "NONE"] if y < 0 else list(m.edges(x, y))
        return [self._entering(c, nx, y + 1) for nx in xs]

    def _path_v2(self, gc, actions, rng):
        """From iteration 1: the node whose entering V_2 values most; a step past the last row (the boss) is the only one
        there is."""
        opts = []
        for a in actions:
            x, y = map_entering(gc, a)
            if y > LAST_ROW:
                return a
            opts.append((a, self._entering(gc, x, y)))
        st = B.state(gc)
        v = self.values_v2([(st, place, room, ahead) for _, (place, room, ahead) in opts])
        i = self._pick([float(q) for q in v], rng)
        if self.capture is not None:  # opts follow actions one to one (a step to the boss returned above)
            jp = None
            judge = self.capture.get("judge")
            if judge is not None:
                jv = judge.path_values(gc, actions)
                jp = None if not jv else max(range(len(jv)), key=lambda q: jv[q])
            self._keep(gc, actions, i, {j: float(q) for j, q in enumerate(v)}, judge_pick=jp)
        return opts[i][0]

    def _option_items(self, options: list) -> tuple[list, list]:
        """V_2's items of a row decision's options ((index, macro, copies, mode) each): per copy after the option the
        places its next step leads to, built with this policy's own inputs (path statistics, K_2c chains); idx: per
        option per copy the item rows (none for a lost copy)."""
        items, idx = [], []
        for _, _, ls, _ in options:
            per = []
            for c in ls:
                if c.outcome == sts.GameOutcome.PLAYER_LOSS:
                    per.append([])
                    continue
                st, rows = B.state(c), []
                for place, room, ahead in self._next_places(c):
                    rows.append(len(items))
                    items.append((st, place, room, ahead))
                per.append(rows)
            idx.append(per)
        return items, idx

    def judge_worth(self, options: list, agg) -> list:
        """Each option's worth by this policy's V_2 on another policy's copies after each option (options as decide()
        builds them), with this policy's own next-place inputs, aggregated as decide() does: a judge's view of a row
        decision under start_capture(mode='disagree'). (Until 2026-12-12 10:30 the judge got the playing policy's
        rows, without the path statistics v2nb does not use: GPT Astra's audit of 2026-12-12.)"""
        items, idx = self._option_items(options)
        if not items:
            return [0.0 for _ in options]
        modes = [o[3] for o in options]
        if self.double:
            from stsbot.strategy import estimate as E
            va, vb = self.values_v2_halves(items)
            return [E.worth(per, va, vb, mode) for per, mode in zip(idx, modes)]
        v = self.values_v2(items)
        return [agg([max((float(v[r]) for r in rows), default=0.0) for rows in per], mode) for per, mode in zip(idx, modes)]

    def _lead_values(self, copies: list, kind: str) -> list:
        """Each copy's value as decide() takes it, by the whole ensemble (V_2: the best of its next places; else the
        kind's network; 0 for a lost game): what transform=split picks a random card select's card by."""
        if kind == "v2":
            items, per = [], []
            for c in copies:
                rows = []
                if c.outcome != sts.GameOutcome.PLAYER_LOSS:
                    st = B.state(c)
                    for place, room, ahead in self._next_places(c):
                        rows.append(len(items))
                        items.append((st, place, room, ahead))
                per.append(rows)
            v = self.values_v2(items) if items else np.zeros(0)
            return [max((float(v[r]) for r in rows), default=0.0) for rows in per]
        alive = [c.outcome != sts.GameOutcome.PLAYER_LOSS for c in copies]
        states = [B.state(c) for c, ok in zip(copies, alive) if ok]
        v = iter(self.values(states, kind)) if states else iter(())
        return [float(next(v)) if ok else 0.0 for ok in alive]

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
        """The action for this act 2 screen (rng: the game's own random.Random), or None when it is not a decision."""
        if int(gc.act) != self.ACT:
            return None
        self.observe(gc, res)
        if gc.screen_state != SCREEN.BATTLE:
            a = self.potions.forced(gc, actions)
            if a is not None:
                return a
        if len(actions) < 2 or gc.screen_state == SCREEN.BATTLE:
            return None
        v2 = bool(self.nets.get("v2"))
        if gc.screen_state == SCREEN.MAP_SCREEN:
            if v2:
                return self._path_v2(gc, actions, rng)
            i = rng.randrange(len(actions))  # iteration 0: the path uniformly
            if self.capture is not None:  # an option set may keep it, with no value of the policy's (act 1's a1e, 2026-12-04)
                self._keep(gc, actions, i, {j: None for j in range(len(actions))})
            return actions[i]
        after_boss = gc.cur_room in (sts.Room.BOSS, sts.Room.BOSS_TREASURE)  # the boss's rewards, its chest
        camp = int(gc.cur_map_node_y) == LAST_ROW and not after_boss  # the last campfire and its card select
        if v2:  # iteration 1 and on: V_2 at the next place, B_2 at the last campfire (unless camp=v), W_3 after the boss
            kind = "w3" if after_boss else "b2" if camp and self.nets.get("b2") and not self.camp_v else "v2"
        else:
            kind = "b2" if self.nets.get("b2") and not after_boss else "w3"
        from stsbot.strategy.options import (RANDOM_SELECT, SEL_COPIES, copy_seed, fresh_select, settle_card_select,
                                             settle_event_battle, settle_free_rewards)
        base_seed = copy_seed(gc, COPY_SEED)
        exit_action = None
        if self.skull_exit and gc.screen_state == SCREEN.EVENT_SCREEN and gc.cur_event == sts.Event.KNOWING_SKULL:
            exit_action = next(a for a in sts.GameAction.getAllActionsInState(gc) if a.idx1 == 3)
        options = []  # (index in actions (-1: a potion swap), its actions, [the copies it can lead to], mean or best)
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
                if exit_action is not None and c.outcome == sts.GameOutcome.UNDECIDED and c.screen_state == SCREEN.EVENT_SCREEN:
                    # The next map node is reachable only after paying to leave. The real game can choose again.
                    exit_action.execute(c)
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
                                    sub.append(d)
                            if len(sub) == sel_copies:
                                leads.extend(sub)
                                groups.append((bi, b))
                        if leads and rand_sel and self.transform_split:
                            fresh = fresh_select(c, groups, self._lead_values(leads, kind), base_seed, sel_copies)
                            if fresh:
                                leads, mode = fresh, "mean"
                        if leads:
                            break
                    else:
                        settle_card_select(c)
                leads.append(c)
            if leads:
                options.append((j, macro, leads, mode))
        if not options:
            return None
        alt = None  # with the double estimator: the single one's worth too, for an option set's record

        def _agg(vals, mode):
            if not vals:
                return 0.0
            if mode == "best":
                return max(vals)
            if isinstance(mode, tuple) and mode[0] == "best_mean":
                g = max(1, int(mode[1]))
                return max(float(np.mean(vals[m:m + g])) for m in range(0, len(vals), g))
            return float(np.mean(vals))

        if kind == "v2":  # per lead the best of its next places
            items, idx = self._option_items(options)
            if self.double:
                from stsbot.strategy import estimate as E
                va, vb = self.values_v2_halves(items) if items else (np.zeros(0), np.zeros(0))
                worth = [E.worth(per, va, vb, mode) for (_, _, _, mode), per in zip(options, idx)]
                v = 0.5 * (va + vb)
            else:
                v = self.values_v2(items) if items else np.zeros(0)
            single = []
            for (_, _, _, mode), per in zip(options, idx):
                vals = [max((float(v[r]) for r in rows), default=0.0) for rows in per]
                single.append(_agg(vals, mode))
            if self.double:
                alt = single
            else:
                worth = single
        else:
            alive = [c.outcome != sts.GameOutcome.PLAYER_LOSS for _, _, ls, _ in options for c in ls]
            states = [B.state(c) for _, _, ls, _ in options for c in ls if c.outcome != sts.GameOutcome.PLAYER_LOSS]
            pos = []
            p = 0
            for ok in alive:
                if ok:
                    pos.append(p)
                    p += 1
                else:
                    pos.append(-1)
            if self.double:
                from stsbot.strategy import estimate as E
                va, vb = self.values_halves(states, kind) if states else (np.zeros(0), np.zeros(0))
                v = 0.5 * (va + vb)
                k, worth = 0, []
                for _, _, ls, mode in options:
                    worth.append(E.worth([[pos[k + i]] if pos[k + i] >= 0 else [] for i in range(len(ls))], va, vb, mode))
                    k += len(ls)
            else:
                v = self.values(states, kind) if states else np.zeros(0)
            k, single = 0, []
            for _, _, ls, mode in options:
                vals = [float(v[pos[k + i]]) if pos[k + i] >= 0 else 0.0 for i in range(len(ls))]
                single.append(_agg(vals, mode))
                k += len(ls)
            if self.double:
                alt = single
            else:
                worth = single
        res.decisions[f"{self.POINTS}_value"] = res.decisions.get(f"{self.POINTS}_value", 0) + 1
        i = self._pick(worth, rng)
        if self.capture is not None and options[i][0] >= 0:  # (a swap is no option of the sets)
            jp = None
            judge = self.capture.get("judge")
            if judge is not None and kind == "v2" and items:  # mode 'disagree': the judge's pick on the same copies
                jw = judge.judge_worth(options, _agg)
                jo = max(range(len(jw)), key=lambda q: jw[q])
                jp = options[jo][0] if options[jo][0] >= 0 else None
            self._keep(gc, actions, options[i][0], {o[0]: float(w) for o, w in zip(options, worth) if o[0] >= 0},
                       None if alt is None else {o[0]: float(w) for o, w in zip(options, alt) if o[0] >= 0},
                       judge_pick=jp)
        return self.potions.chose(gc, options[i][1])
