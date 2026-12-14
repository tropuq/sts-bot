"""V_3 and W_3, act 3's value networks (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, "Szkic sieci
aktu 3"; the user's decision of 2026-11-18 17:47): the chance of killing the Heart from any place of act 3 (V_3) and
from act 3's start with its boss and map not yet seen (W_3), when the rest of the game is played by our policy and bot.

The network is the act judge's (stsbot.strategy.act_judge) trunk, started from B_3's weights (the last campfire's
network), so that at the start V_3 tells at every place what B_3 tells of the state: the trunk sees the state shaped as
B_3's (the boss point at the last campfire's floor, all three keys). What B_3 never saw goes into a new input that
starts at zero, added to the scalar token: the place, the keys held, the rooms of each kind still reachable on the map
(PLAN.md's "map ahead": monsters, elites, rest sites, shops, treasures, events) and whether the burning elite is among
them, whether the map is known (W_3: not yet), the room of the node itself and whether it is the burning elite (an elite
entered without the emerald key while no burning elite is left ahead: the policy enters such an elite only when it is
the burning one, since every other choice keeps the keys reachable). One head (the last two layers) per place, each started as B_3's,
or one head for all (heads=1, the place then only an input).

Places: the map's rows 0-14 (on entering a node, before its room), act 3's first boss (its fight's start: after the
last campfire's choice, B_3's point), the second boss (after the first one's rewards) and act 3's start (W_3).

V_2 (act 2; the user's request of 2026-11-21 09:15, act 2 after act 3) is the same network on act 2's places,
started from B_2: rows 0-14, act 2's boss (place "boss 1": its fight's start) and act 2's start (W_2, place "start").

Paths (the user's idea of 2026-11-19 10:05; stsbot.strategy.map_paths): the rooms of the whole subtree do not tell what
lies on one path. paths="stats" adds the min and max of each path feature over the paths the state can still hold the
keys on, as another zero-started input of the scalar token; paths="set" scores every such path from the node with the
trunk's output (a small network on the path's description and the state) and adds their soft maximum (log-mean-exp at
a learnt temperature, its last layer started at zero) to the head's logit, so that a node is worth about its best path
(E6's shape). paths="none" (every network before): neither, and the same numbers as before.
"""
from __future__ import annotations

import copy
import threading

import numpy as np

from stsbot.strategy import act_judge as A
from stsbot.strategy import map_paths as MP

ROWS = 15
BOSS1, BOSS2, START = 15, 16, 17
PLACES = 18
PLACE_NAMES = [f"row {y}" for y in range(ROWS)] + ["boss 1", "boss 2", "start"]
AHEAD = ("MONSTER", "ELITE", "REST", "SHOP", "TREASURE", "EVENT")
# fterm "gold" (2026-12-10): a piecewise linear function of the gold, GOLD_SEGMENTS segments of GOLD_STEP gold from 0,
# flat beyond; one learnt slope per segment, at zero at first (twin gold goes 0-700: variants.GOLD_RANGE)
FTERMS = ("gold",)
GOLD_SEGMENTS, GOLD_STEP = 7, 100.0
N_EXTRA = PLACES + 3 + len(AHEAD) + 1 + 1 + len(AHEAD) + 1  # place, keys, rooms ahead, burning ahead, map known,
# the node's own room, the node is the burning elite
B3_FLOOR = 49
B2_FLOOR = 33  # act 2's boss floor (B_2's states)
B1_FLOOR = 16  # act 1's boss floor (B_1's states)


def trunk_state(s: dict, boss_known: bool = True) -> dict:
    """The state as the trunk sees it: B_3's shape (act 3, the boss point at the last campfire's floor, all keys); the
    boss hidden for W_3. A state of act 2 (V_2 and W_2, the same network on act 2's places: scripts/act3_value.py v3
    --act 2) takes B_2's shape instead (act 2, the boss point at act 2's boss floor, its own keys: every key can still
    be taken in act 3), as stsbot.strategy.act2_policy.b2_state; a state of act 1 (V_1) B_1's the same way."""
    if int(s.get("act", 3)) == 1:
        return {**s, "act": 1, "point": "boss", "floor": B1_FLOOR, "boss": s.get("boss") if boss_known else None}
    if int(s.get("act", 3)) == 2:
        return {**s, "act": 2, "point": "boss", "floor": B2_FLOOR, "boss": s.get("boss") if boss_known else None}
    return {**s, "act": 3, "point": "boss", "floor": B3_FLOOR, "keys": {"green": 1, "red": 1, "blue": 1},
            "boss": s.get("boss") if boss_known else None}


def burning_here(room: str | None, keys: dict, ahead: dict | None, act: int = 3,
                 is_burning: bool | None = None) -> bool:
    """Whether the node entered is the burning elite. Uses explicit is_burning or ahead['_burning'] when present;
    otherwise infers it only in act 3 (where keys-reachable implies an elite with no green key and no burning elite
    ahead must be the burning one — false in act 2, where most ordinary elites have no burning elite ahead)."""
    if is_burning is not None:
        return bool(is_burning)
    if ahead and ahead.get("_burning") is not None:
        return bool(ahead["_burning"])
    if int(act) != 3:
        return False
    return room == "ELITE" and not (keys or {}).get("green") and not (ahead or {}).get("BURNING", 0)


def extra(place: int, keys: dict, ahead: dict | None, map_known: bool, room: str | None = None,
          act: int = 3, is_burning: bool | None = None) -> np.ndarray:
    """The new input: the place (one-hot), the keys held, the rooms ahead by kind (/ 8), the burning elite ahead,
    whether the map is known, the node's own room (one-hot; none at a boss or the start) and whether it is the burning
    elite."""
    v = np.zeros(N_EXTRA, np.float32)
    v[place] = 1.0
    k = keys or {}
    v[PLACES:PLACES + 3] = [float(bool(k.get("green"))), float(bool(k.get("red"))), float(bool(k.get("blue")))]
    a = ahead or {}
    o = PLACES + 3
    v[o:o + len(AHEAD)] = [float(a.get(r, 0)) / 8.0 for r in AHEAD]
    v[o + len(AHEAD)] = float(bool(a.get("BURNING", 0)))
    v[o + len(AHEAD) + 1] = float(bool(map_known))
    r = o + len(AHEAD) + 2
    if room in AHEAD:
        v[r + AHEAD.index(room)] = 1.0
    v[r + len(AHEAD)] = float(burning_here(room, keys, ahead, act=act, is_burning=is_burning))
    return v


def keys_reachable(keys: dict, room: str, ahead: dict) -> bool:
    """Whether all three keys can still be held at act 3's end from a node entered (its room) with these rooms ahead:
    the ruby key needs a rest site, the sapphire key a treasure, the emerald key the burning elite (the node itself
    counts; an elite node may be the burning one)."""
    k = keys or {}
    a = ahead or {}
    return ((bool(k.get("red")) or a.get("REST", 0) > 0 or room == "REST")
            and (bool(k.get("blue")) or a.get("TREASURE", 0) > 0 or room == "TREASURE")
            and (bool(k.get("green")) or a.get("BURNING", 0) > 0 or room == "ELITE"))


PATH_HIDDEN = 64


def make_v3(cfg: dict, heads: int, paths: str = "none", k2: dict | None = None, k2c: dict | None = None,
            cterm: bool = False, cterm_relics: list | None = None, fterm: list | None = None):
    """k2: frozen short-horizon networks (K_2: V_3 networks learnt with --target death0 or death4) whose logits are
    a new input at zero ({"cfg", "heads", "paths", "names"}, see with_k2). k2c: a frozen K_2c (stsbot.strategy.k2cnet)
    on the chains of four nodes from each row's node ({"cfg", "heads", "mode", "name"}, see with_k2c): mode "sum" gives
    the trunk the least and the mean death within 4 over the chains and the best expected HP, "set" scores each chain
    (its rooms, death within k, expected HP) with a small network and adds their soft maximum to the logit; both start
    at zero."""
    import torch
    from torch import nn

    from stsbot.strategy import judge as J
    if paths not in ("none", "stats", "set"):
        raise ValueError(f"paths: none, stats or set, not {paths!r}")
    if set(fterm or ()) - set(FTERMS):
        raise ValueError(f"fterm: only {FTERMS}, not {sorted(set(fterm) - set(FTERMS))}")

    class V3(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = dict(cfg)
            self.n_heads = int(heads)
            self.paths = paths
            self.judge = A.make_act_judge(**cfg)
            d = self.cfg["d"]
            self.extra = nn.Linear(N_EXTRA, d)
            nn.init.zeros_(self.extra.weight)
            nn.init.zeros_(self.extra.bias)
            self.k2_spec = dict(k2) if k2 else None
            if k2:  # the same rows go through the frozen K_2 networks first; their logits enter like the new input
                self.k2nets = nn.ModuleList([make_v3(k2["cfg"], k2["heads"], k2.get("paths", "none"))
                                             for _ in k2["names"]])
                for q in self.k2nets.parameters():
                    q.requires_grad_(False)
                self.k2 = nn.Linear(len(k2["names"]), d)
                nn.init.zeros_(self.k2.weight)
                nn.init.zeros_(self.k2.bias)
            self.k2c_spec = dict(k2c) if k2c else None
            if k2c:
                from stsbot.strategy import k2cnet as K
                if k2c["mode"] not in ("sum", "set"):
                    raise ValueError(f"k2c mode: sum or set, not {k2c['mode']!r}")
                self.k2cnet = K.make_k2c(k2c["cfg"], k2c["heads"], arch=k2c.get("arch", "v1"))
                for q in self.k2cnet.parameters():
                    q.requires_grad_(False)
                if k2c["mode"] == "sum":
                    self.c_sum = nn.Linear(K.N_SUM, d)
                    nn.init.zeros_(self.c_sum.weight)
                    nn.init.zeros_(self.c_sum.bias)
                else:
                    self.c_in = nn.Linear(K.N_TOKEN, PATH_HIDDEN)
                    self.c_mid = nn.Linear(PATH_HIDDEN, PATH_HIDDEN)
                    self.c_state = nn.Linear(d, PATH_HIDDEN)
                    self.c_out = nn.Linear(PATH_HIDDEN, 1)
                    nn.init.zeros_(self.c_out.weight)
                    nn.init.zeros_(self.c_out.bias)
                    self.c_tau = nn.Parameter(torch.tensor(-1.0))
            # cterm (2026-12-09): one learnt number per relic counter token (act_judge.RELIC_COUNTERS) added straight to
            # the logit, at zero at first. Through the trunk the counters drowned in the games' noise (PLAN.md 2.2,
            # v3zu/v3zv); this short path learns their price from the twin pairs (act3_value.py --counter-term).
            self.cterm = bool(cterm)
            self.cterm_relics = list(cterm_relics or [])
            if self.cterm:
                self.cnt_bias = nn.Parameter(torch.zeros(A.N_RELIC_TOKENS))
                # cterm_relics (2026-12-09, round 4): for these relics the counter reaches the logit only through the
                # term; the rest of the network sees their plain token. Otherwise the rest learnt the counter from the
                # rows (a correlation: a spent Lizard Tail also means a game that nearly died) while the term learnt
                # it from the pairs, and the two pulled each other apart (v3cm: Lizard Tail +22 against the real +11)
                on = torch.zeros(A.N_RELIC_TOKENS, dtype=torch.bool)
                src = torch.arange(A.N_RELIC_TOKENS)
                for r in self.cterm_relics:
                    t, k = A.COUNTER_TOKENS[r]
                    on[t:t + k] = True
                    src[t:t + k] = torch.as_tensor(A.COUNTER_SOURCE[t - J.N_RELICS - 1:t - J.N_RELICS - 1 + k])
                self.register_buffer("cnt_on", on, persistent=False)
                self.register_buffer("cnt_src", src, persistent=False)
            # fterm (2026-12-10): short paths from a state's numbers to the logit, learnt from the twin pairs like the
            # counter term (act3_value.py --feature-term); "gold": V_2 priced 100 gold at +2.6 Heart points, the games
            # at +3.8 (research/2026-12-10-co-po-liczniku). The rest of the network still sees the gold.
            self.fterm = sorted(set(fterm or ()))
            if "gold" in self.fterm:
                self.gold_w = nn.Parameter(torch.zeros(GOLD_SEGMENTS))
            self._tls = threading.local()  # thread-local _ctab/_ptab so multi-threaded predict needs no lock
            self._ctab = None  # set_chain_table: the rows' nodes' chains, not saved with the network
            self.heads = nn.ModuleList([copy.deepcopy(self.judge.head) for _ in range(self.n_heads)])
            if paths == "stats":
                self.path_stats = nn.Linear(MP.N_STATS, d)
                nn.init.zeros_(self.path_stats.weight)
                nn.init.zeros_(self.path_stats.bias)
            if paths == "set":
                self.p_in = nn.Linear(MP.DIM, PATH_HIDDEN)
                self.p_mid = nn.Linear(PATH_HIDDEN, PATH_HIDDEN)
                self.p_state = nn.Linear(d, PATH_HIDDEN)
                self.p_out = nn.Linear(PATH_HIDDEN, 1)
                nn.init.zeros_(self.p_out.weight)
                nn.init.zeros_(self.p_out.bias)
                self.p_tau = nn.Parameter(torch.tensor(-1.0))  # softplus: about 0.31
                self.register_buffer("p_scale", torch.from_numpy(MP.SCALE.copy()), persistent=False)
            self._ptab = None  # set_path_table: the data's path descriptions, not saved with the network

        @property
        def _ctab(self):
            return getattr(self._tls, "ctab", None)

        @_ctab.setter
        def _ctab(self, value):
            self._tls.ctab = value

        @property
        def _ptab(self):
            return getattr(self._tls, "ptab", None)

        @_ptab.setter
        def _ptab(self, value):
            self._tls.ptab = value

        def set_chain_table(self, tab, off, cnt):
            """The chains of four nodes of the rows' nodes (Rows.chain_index): tab [n chains, 4] (int8), off and cnt per node."""
            self._ctab = (tab, off, cnt)

        def k2c_chains(self, cards, relics, pots, info, ext, place, cnode):
            """K_2c on each row's chains: (rooms [n, top, 4], mask [n, top], death within k [n, top, 4], expected HP after
            k [n, top, 4]), or None when no row has chains."""
            from stsbot.strategy import k2cnet as K
            if cnode is None or self._ctab is None:
                return None
            tab, off, cnt = self._ctab
            has = cnode >= 0
            if len(cnt) == 0 or not bool(has.any()):
                return None
            nid = cnode.clamp(min=0)
            length = torch.where(has, cnt[nid], torch.zeros_like(cnt[nid]))
            top = int(length.max().item()) if len(length) else 0
            if top == 0:
                return None
            ar = torch.arange(top, device=cards.device)
            mask = ar[None, :] < length[:, None]
            idx = (off[nid][:, None] + ar[None, :]).clamp(max=max(len(tab) - 1, 0))
            rooms = tab[idx].long() * mask[..., None]
            with torch.no_grad():  # frozen, and always in eval mode
                kn = as_eval(self.k2cnet)
                h, base = kn.state(cards, relics, pots, info, ext, place)
                hp0 = info[:, 3].float() / info[:, 4].float().clamp(min=1.0)
                z, hp = kn.chains(h, base, rooms, hp0=hp0)
                d, e = K.chain_features(z, hp, rooms)
            return rooms, mask, d, e

        def chain_sum(self, ch):
            """[n, 3]: the least and the mean death within 4 over a row's chains, the best expected HP (0 without chains)."""
            rooms, mask, d, e = ch
            d4, e4 = d[..., -1], e[..., -1]
            m = mask.float()
            n = m.sum(1).clamp(min=1)
            dmin = torch.where(mask, d4, torch.full_like(d4, 9.0)).min(1).values
            emax = torch.where(mask, e4, torch.full_like(e4, -9.0)).max(1).values
            anyc = mask.any(1)
            z0 = torch.zeros_like(dmin)
            return torch.stack([torch.where(anyc, dmin, z0), (d4 * m).sum(1) / n, torch.where(anyc, emax, z0)], 1)

        def chain_term(self, h, ch):
            """[n] the soft maximum of the chains' scores (0 for a row without chains)."""
            from stsbot.strategy import k2cnet as K
            rooms, mask, d, e = ch
            onehot = nn.functional.one_hot(rooms, K.N_ROOMS).float().flatten(-2)
            tok = torch.cat([onehot, d, e], -1)
            f = torch.relu(self.c_in(tok))
            z = self.c_out(torch.tanh(self.c_mid(f) + self.c_state(h.float())[:, None, :]))[..., 0]
            tau = nn.functional.softplus(self.c_tau) + 1e-3
            zz = torch.where(mask, z / tau, torch.full_like(z, -1e9))
            n = mask.sum(1).clamp(min=1).float()
            pooled = tau * (torch.logsumexp(zz, 1) - torch.log(n))
            return torch.where(mask.any(1), pooled, torch.zeros_like(pooled))

        def set_path_table(self, tab, off, cnt):
            """The path descriptions of the rows' nodes: tab [n paths, DIM] (int8), off and cnt per node."""
            self._ptab = (tab, off, cnt)

        def path_term(self, h, ext, pnode):
            """[n] the soft maximum of the feasible paths' scores (0 for a row without them)."""
            tab, off, cnt = self._ptab
            has = pnode >= 0
            nid = pnode.clamp(min=0)
            length = torch.where(has, cnt[nid], torch.zeros_like(cnt[nid]))
            top = int(length.max().item()) if len(length) else 0
            if top == 0:
                return torch.zeros(len(pnode), device=h.device)
            ar = torch.arange(top, device=h.device)
            mask = ar[None, :] < length[:, None]
            idx = (off[nid][:, None] + ar[None, :]).clamp(max=max(len(tab) - 1, 0))
            v = tab[idx].float()  # [n, top, DIM]
            keys = ext[:, PLACES:PLACES + 3].float() > 0.5
            mask = mask & (keys[:, None, 0] | (v[..., 6] > 0)) & (keys[:, None, 1] | (v[..., 2] > 0)) \
                & (keys[:, None, 2] | (v[..., 4] > 0))
            f = torch.relu(self.p_in(v * self.p_scale))
            z = self.p_out(torch.tanh(self.p_mid(f) + self.p_state(h.float())[:, None, :]))[..., 0]
            tau = nn.functional.softplus(self.p_tau) + 1e-3
            zz = torch.where(mask, z / tau, torch.full_like(z, -1e9))
            n = mask.sum(1).clamp(min=1).float()
            pooled = tau * (torch.logsumexp(zz, 1) - torch.log(n))
            return torch.where(mask.any(1), pooled, torch.zeros_like(pooled))

        def forward(self, cards, relics, pots, info, ext, place, pstat=None, pnode=None, cnode=None):
            """[n] logits of P(Heart)."""
            return self.forward_with_h(cards, relics, pots, info, ext, place, pstat, pnode, cnode)[1]

        def forward_with_h(self, cards, relics, pots, info, ext, place, pstat=None, pnode=None, cnode=None):
            """(h [n, d], [n] logits of P(Heart)): forward's logit beside the trunk's state vector (K_3h's chains start
            from it: stsbot/strategy/k3hnet.py)."""
            relics_in = relics
            if self.cterm and self.cterm_relics:  # those relics' counters only through the term
                relics = self.cnt_src[relics.long()]
            ch = self.k2c_chains(cards, relics, pots, info, ext, place, cnode) if self.k2c_spec else None
            csum = self.chain_sum(ch) if ch is not None and self.k2c_spec["mode"] == "sum" else None
            h, out = self.trunk(cards, relics, pots, info, ext, place, pstat, csum)
            if self.paths == "set" and pnode is not None and self._ptab is not None:
                out = out + self.path_term(h, ext, pnode)
            if ch is not None and self.k2c_spec["mode"] == "set":
                out = out + self.chain_term(h, ch)
            c = None
            if self.cterm:
                r = relics_in.long()
                keep = (r > J.N_RELICS) if not self.cterm_relics else self.cnt_on[r]
                c = torch.where(keep, self.cnt_bias[r], torch.zeros((), dtype=self.cnt_bias.dtype, device=r.device))
                c = c.sum(1).to(out.dtype)
            if self.fterm:
                f = self.feature_term(info).to(out.dtype)
                c = f if c is None else c + f
            if c is not None:
                # cnt_mode (act3_value.py --counter-term, --feature-term): "rows" lets the rows teach the rest and not
                # the terms, "pairs" lets the twin pairs teach the terms only. In the rows a spent Lizard Tail also
                # means a game that nearly died (a correlation), so a term learnt from rows overshot (v3cc, 2026-12-09)
                mode = getattr(self, "cnt_mode", None)
                out = out + c.detach() if mode == "rows" else out.detach() + c if mode == "pairs" else out + c
            return h, out

        def head_column(self, h, place, col: int):
            """[n] output column col of each row's place head on the trunk's state h (forward_with_h). The heads keep
            the act judge's spare outputs (act_judge.OUTPUTS: column 0 is P(Heart), the policies read only it), so an
            auxiliary target can train another column without a new part (act3_value.py --aux-weight trains the
            judge's "act4" column, 2026-12-11)."""
            if self.n_heads == 1:
                return self.heads[0](h)[:, col].float()
            out = torch.stack([hd(h)[:, col] for hd in self.heads], 1)
            return out.gather(1, place.long().clamp(0, self.n_heads - 1)[:, None])[:, 0].float()

        def feature_term(self, info):
            """[n] the fterm part of the logit (0 without fterm)."""
            total = torch.zeros(info.shape[0], device=info.device)
            if "gold" in self.fterm:
                g = info[:, A.GOLD].float().clamp(0.0, GOLD_SEGMENTS * GOLD_STEP)
                k = torch.arange(GOLD_SEGMENTS, device=info.device, dtype=torch.float32)
                seg = ((g[:, None] - GOLD_STEP * k) / GOLD_STEP).clamp(0.0, 1.0)  # [n, GOLD_SEGMENTS]
                total = total + info[:, A.GOLD_KNOWN].float() * (seg @ self.gold_w.float())
            return total

        def trunk(self, cards, relics, pots, info, ext, place, pstat=None, csum=None):
            """(h [n, d], the place's head logit [n]): the state vector after the layers and P(Heart)'s logit without the
            path set (K_2c, stsbot.strategy.k2cnet, builds on h)."""
            j = self.judge
            cards, relics = cards.long(), relics.long()
            dev = cards.device.type
            dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
            s = (j.scal(A.scalars(info, pots, cards)) + j.boss(info[:, A.BOSS].long().clamp(0, J.N_ENC))
                 + self.extra(ext.float()))
            if self.k2_spec:
                with torch.no_grad():  # frozen, and always in eval mode
                    kz = torch.stack([as_eval(kn)(cards, relics, pots, info, ext, place) for kn in self.k2nets], 1)
                s = s + self.k2(kz.float())
            if self.paths == "stats":
                s = s + self.path_stats(pstat.float())
            if csum is not None:
                s = s + self.c_sum(csum.float())
            x = torch.cat([s[:, None] + j.kind.weight[0], j.card(cards) + j.kind.weight[1],
                           j.relic(relics) + j.kind.weight[2]], 1).to(dt)
            keep = torch.cat([torch.ones_like(cards[:, :1], dtype=torch.bool), cards != 0, relics != 0], 1)
            for layer in j.layers:
                x = layer(x, keep)
            h = j.norm(x[:, 0])
            if self.n_heads == 1:
                out = self.heads[0](h)[:, 0].float()
            elif h.device.type == "cpu":
                p = place.long().clamp(0, self.n_heads - 1)
                uniq = torch.unique(p)
                if len(uniq) == 1:
                    out = self.heads[int(uniq[0])](h)[:, 0].float()
                else:
                    out = torch.empty(len(h), dtype=torch.float32, device=h.device)
                    for u in uniq.tolist():
                        m = p == u
                        out[m] = self.heads[u](h[m])[:, 0].float()
            else:
                out = torch.stack([hd(h)[:, 0] for hd in self.heads], 1)
                out = out.gather(1, place.long().clamp(0, self.n_heads - 1)[:, None])[:, 0].float()
            return h, out

    return V3()


def with_paths(net, paths: str):
    """The same network with another paths mode (the new parts at zero, so the same numbers at first)."""
    if net.paths == paths:
        return net
    v = make_v3(net.cfg, net.n_heads, paths, getattr(net, "k2_spec", None), getattr(net, "k2c_spec", None),
                getattr(net, "cterm", False), getattr(net, "cterm_relics", None), getattr(net, "fterm", None))
    v.load_state_dict({k: t for k, t in net.state_dict().items() if not k.startswith(("path_stats.", "p_"))},
                      strict=False)
    return v


def with_k2(net, names, models_dir):
    """The same network with frozen short-horizon networks (K_2, data/act3/models/<name>) whose logits are a new
    input at zero, so the same numbers at first. A network that already has these K_2 inputs comes back as it is."""
    from pathlib import Path

    names = [n for n in names if n]
    old = getattr(net, "k2_spec", None)
    if not names or (old and list(old["names"]) == names):
        return net
    if old:
        raise ValueError(f"the network already has the K_2 inputs {old['names']}, not {names}")
    ks = [load(Path(models_dir) / n / "net.pt")[0] for n in names]
    for n, k in zip(names, ks):
        if k.paths != "none" or getattr(k, "k2_spec", None):
            raise ValueError(f"K_2 {n}: only networks with paths none and without K_2 inputs of their own")
        if (k.cfg, k.n_heads) != (ks[0].cfg, ks[0].n_heads):
            raise ValueError(f"K_2 {n}: another shape than {names[0]}")
    v = make_v3(net.cfg, net.n_heads, net.paths, {"cfg": ks[0].cfg, "heads": ks[0].n_heads, "paths": "none",
                                                  "names": names}, getattr(net, "k2c_spec", None),
                getattr(net, "cterm", False), getattr(net, "cterm_relics", None), getattr(net, "fterm", None))
    missing, unexpected = v.load_state_dict(net.state_dict(), strict=False)
    if unexpected or not all(m.startswith(("k2nets.", "k2.")) for m in missing):
        raise ValueError(f"with_k2: unexpected {unexpected}, missing {missing}")
    for kn, k in zip(v.k2nets, ks):
        kn.load_state_dict(k.state_dict())
    return v


def with_k2c(net, name: str, mode: str, models_dir):
    """The same network with a frozen K_2c (data/act3/models/<name>, act3_value.py k2c) on each row's chains, its new
    parts at zero, so the same numbers at first (mode: sum or set, see make_v3). A network that already has another
    K_2c of the same mode and shape takes the new one's weights and keeps its own parts on top (a newer K_2c under a
    learnt V_2, e.g. k2c2 after the audit's fix of the burning elite's codes)."""
    from pathlib import Path

    from stsbot.strategy import k2cnet as K
    old = getattr(net, "k2c_spec", None)
    if old:
        if (old["name"], old["mode"]) == (name, mode):
            return net
        kc = K.load(Path(models_dir) / name / "net.pt")[0]
        arch = getattr(kc, "arch", "v1")
        if old["mode"] != mode or (kc.cfg, kc.n_heads) != (old["cfg"], old["heads"]):
            raise ValueError(f"the network has K_2c {old['name']} ({old['mode']}); {name} ({mode}) has another mode "
                             f"or shape")
        v = make_v3(net.cfg, net.n_heads, net.paths, getattr(net, "k2_spec", None),
                    {**old, "name": name, "arch": arch}, getattr(net, "cterm", False), getattr(net, "cterm_relics", None),
                    getattr(net, "fterm", None))
        v.load_state_dict({k: t for k, t in net.state_dict().items() if not k.startswith("k2cnet.")}, strict=False)
        v.k2cnet.load_state_dict(kc.state_dict())
        return v
    kc = K.load(Path(models_dir) / name / "net.pt")[0]
    v = make_v3(net.cfg, net.n_heads, net.paths, getattr(net, "k2_spec", None),
                {"cfg": kc.cfg, "heads": kc.n_heads, "mode": mode, "name": name, "arch": getattr(kc, "arch", "v1")},
                getattr(net, "cterm", False), getattr(net, "cterm_relics", None), getattr(net, "fterm", None))
    missing, unexpected = v.load_state_dict(net.state_dict(), strict=False)
    if unexpected or not all(m.startswith(("k2cnet.", "c_")) for m in missing):
        raise ValueError(f"with_k2c: unexpected {unexpected}, missing {missing}")
    v.k2cnet.load_state_dict(kc.state_dict())
    return v


def with_cterm(net, relics: list | None = None):
    """The same network with the counter term (make_v3's cterm) at zero; with relics, those relics' counters reach the
    logit only through it (the rest sees their plain tokens, so the numbers change a little at first)."""
    if getattr(net, "cterm", False):
        return net
    v = make_v3(net.cfg, net.n_heads, net.paths, getattr(net, "k2_spec", None), getattr(net, "k2c_spec", None), True,
                relics, getattr(net, "fterm", None))
    missing, unexpected = v.load_state_dict(net.state_dict(), strict=False)
    if unexpected or list(missing) != ["cnt_bias"]:
        raise ValueError(f"with_cterm: unexpected {unexpected}, missing {missing}")
    return v


def with_fterm(net, terms: list):
    """The same network with these feature terms (make_v3's fterm) added at zero, so the same numbers at first; the
    terms it already has keep their numbers."""
    have = list(getattr(net, "fterm", None) or [])
    want = sorted(set(have) | set(terms))
    if want == sorted(have):
        return net
    v = make_v3(net.cfg, net.n_heads, net.paths, getattr(net, "k2_spec", None), getattr(net, "k2c_spec", None),
                getattr(net, "cterm", False), getattr(net, "cterm_relics", None), want)
    missing, unexpected = v.load_state_dict(net.state_dict(), strict=False)
    new = {"gold_w"} if "gold" in set(want) - set(have) else set()
    if unexpected or set(missing) != new:
        raise ValueError(f"with_fterm: unexpected {unexpected}, missing {missing}")
    return v


def from_judge(net, heads: int, paths: str = "none"):
    """A V_3 from a learnt act judge (B_3, or W_4): its trunk, every head a copy of its head, the new input at zero."""
    v = make_v3(net.cfg, heads, paths)
    v.judge.load_state_dict(net.state_dict())
    for hd in v.heads:
        hd.load_state_dict(net.head.state_dict())
    return v


def save(net, path, extra_info: dict | None = None):
    import torch
    torch.save({"kind": "v3", "cfg": net.cfg, "heads": net.n_heads, "paths": net.paths, "state": net.state_dict(),
                "k2": getattr(net, "k2_spec", None), "k2c": getattr(net, "k2c_spec", None),
                "cterm": bool(getattr(net, "cterm", False)), "cterm_relics": list(getattr(net, "cterm_relics", None) or []),
                "fterm": list(getattr(net, "fterm", None) or []), **(extra_info or {})}, path)


def load(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != "v3":
        raise ValueError(f"{path}: not a V_3 network")
    net = make_v3(ck["cfg"], ck["heads"], ck.get("paths", "none"), ck.get("k2"), ck.get("k2c"),
                  bool(ck.get("cterm", False)), ck.get("cterm_relics"), ck.get("fterm")).to(device)
    net.load_state_dict(A.upgrade_state(ck["state"]))  # networks from before the relic counters (act_judge)
    net.eval()
    return net, ck


class Rows:
    """Encoded rows: the act judge's Rows of the trunk states, the new input and the place; and the paths of the
    node entered (map_paths.node_paths' array of the node, shared by the rows of one node; None at a boss, the start
    or without a map) with their statistics for the state's keys."""

    def __init__(self, n: int):
        self.base = A.empty(n)
        self.ext = np.zeros((n, N_EXTRA), np.float32)
        self.place = np.zeros(n, np.int16)
        self.pstat = np.zeros((n, MP.N_STATS), np.float32)
        self.paths = [None] * n
        self.chains = [None] * n  # K_2c: the chains of four nodes from the node entered (k2cnet.node_chains, shared by its rows)

    def __len__(self):
        return len(self.place)

    def put(self, i: int, s: dict, place: int, keys: dict, ahead: dict | None, map_known: bool, boss_known: bool,
            room: str | None = None, paths: np.ndarray | None = None, chains: np.ndarray | None = None,
            is_burning: bool | None = None):
        """paths: the node's path descriptions (map_paths.node_paths), or None for ahead's "_paths" (the policy's).
        chains: the node's chains of four nodes for K_2c (k2cnet.node_chains)."""
        if chains is None and ahead:
            chains = ahead.get("_chains")  # the policy's (act2_policy._entering)
        if chains is not None:
            self.chain_list()[i] = chains
        A.put_state(self.base, i, trunk_state(s, boss_known))
        self.ext[i] = extra(place, keys, ahead, map_known, room, act=int(s.get("act", 3)), is_burning=is_burning)
        self.place[i] = place
        if paths is None and ahead:
            paths = ahead.get("_paths")
        if paths is not None and place < ROWS:
            self.paths[i] = paths
            self.pstat[i] = MP.stats(paths, keys)

    def take(self, idx) -> "Rows":
        r = Rows(0)
        r.base, r.ext, r.place, r.pstat = self.base.take(idx), self.ext[idx], self.place[idx], self.pstat[idx]
        sel = np.arange(len(self.place))[idx]
        r.paths = [self.paths[i] for i in sel]
        ch = self.chain_list()
        r.chains = [ch[i] for i in sel]
        return r

    def chain_list(self) -> list:
        """The rows' chains (rows pickled before K_2c have none)."""
        if getattr(self, "chains", None) is None or len(self.chains) != len(self.place):
            self.chains = [None] * len(self.place)
        return self.chains

    def chain_index(self):
        """(tab [n chains, 4] int8, off, cnt per distinct chain array, the rows' node numbers, -1 without chains)."""
        ids, arrays, node = {}, [], np.full(len(self.place), -1, np.int64)
        for i, a in enumerate(self.chain_list()):
            if a is None or not len(a):
                continue
            k = id(a)
            if k not in ids:
                ids[k] = len(arrays)
                arrays.append(a)
            node[i] = ids[k]
        cnt = np.array([len(a) for a in arrays], np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64) if len(cnt) else np.zeros(0, np.int64)
        tab = np.concatenate(arrays).astype(np.int8) if arrays else np.zeros((1, 4), np.int8)
        return tab, off, cnt, node

    def path_index(self):
        """(tab [n paths, DIM] int8, off, cnt per distinct path array, the rows' node numbers, -1 without paths)."""
        ids, arrays, node = {}, [], np.full(len(self.place), -1, np.int64)
        for i, a in enumerate(self.paths):
            if a is None or not len(a):
                continue
            k = id(a)
            if k not in ids:
                ids[k] = len(arrays)
                arrays.append(a)
            node[i] = ids[k]
        cnt = np.array([len(a) for a in arrays], np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64) if len(cnt) else np.zeros(0, np.int64)
        tab = np.concatenate(arrays).astype(np.int8) if arrays else np.zeros((1, MP.DIM), np.int8)
        return tab, off, cnt, node

    def tensors(self, device, idx=None, node=None, cnode=None, trim: bool = False):
        """The forward's inputs; node: the rows' numbers in path_index's table, cnode in chain_index's (all -1 when not
        given). trim: cut padded card/relic tokens (multiple of 16 on CUDA to avoid allocator fragmentation)."""
        import torch
        b = self.base if idx is None else self.base.take(idx)
        if trim:
            b = A.trim(b, multiple=16 if torch.device(device).type == "cuda" else 1)
        e = self.ext if idx is None else self.ext[idx]
        p = self.place if idx is None else self.place[idx]
        ps = self.pstat if idx is None else self.pstat[idx]
        nd = np.full(len(p), -1, np.int64) if node is None else (node if idx is None else node[idx])
        return (*A.to_device(b, device), torch.from_numpy(np.ascontiguousarray(e)).to(device),
                torch.from_numpy(np.ascontiguousarray(p.astype(np.int64))).to(device),
                torch.from_numpy(np.ascontiguousarray(ps)).to(device),
                torch.from_numpy(np.ascontiguousarray(nd)).to(device),
                torch.from_numpy(np.ascontiguousarray(np.full(len(p), -1, np.int64) if cnode is None
                                                      else (cnode if idx is None else cnode[idx]))).to(device))


def set_paths(nets, rows: "Rows", device) -> np.ndarray | None:
    """Give the path-set networks among nets the rows' path table; the rows' node numbers (None when no net needs
    them)."""
    import torch
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    if not any(getattr(n, "paths", "none") == "set" for n in nets):
        return None
    tab, off, cnt, node = rows.path_index()
    t = (torch.from_numpy(tab).to(device), torch.from_numpy(off).to(device), torch.from_numpy(cnt).to(device))
    for n in nets:
        if getattr(n, "paths", "none") == "set":
            n.set_path_table(*t)
    return node


def concat(parts: list) -> Rows:
    r = Rows(0)
    if parts:
        r.base = A.concat([p.base for p in parts])
        r.ext = np.concatenate([p.ext for p in parts])
        r.place = np.concatenate([p.place for p in parts])
        r.pstat = np.concatenate([p.pstat for p in parts])
        r.paths = [a for p in parts for a in p.paths]
        r.chains = [a for p in parts for a in p.chain_list()]
    return r


def set_chains(nets, rows: "Rows", device) -> np.ndarray | None:
    """Give the networks with K_2c among nets the rows' chain table; the rows' chain node numbers (None when no net
    needs them)."""
    import torch
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    if not any(getattr(n, "k2c_spec", None) for n in nets):
        return None
    tab, off, cnt, node = rows.chain_index()
    t = (torch.from_numpy(tab).to(device), torch.from_numpy(off).to(device), torch.from_numpy(cnt).to(device))
    for n in nets:
        if getattr(n, "k2c_spec", None):
            n.set_chain_table(*t)
    return node


def as_eval(net):
    """net in eval mode: Module.eval() walks every submodule (about 18 ms a call for a V net, 9% of a judged act's time
    in the 2026-12-12 profile), so only when it is in training mode; the same mode either way."""
    if net.training:
        net.eval()
    return net


def predict(nets, rows: Rows, device="cpu", chunk: int = 1024) -> np.ndarray:
    """[n] P(Heart), the mean over nets."""
    import torch
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    if not len(rows):
        return np.zeros(0, np.float64)
    node = set_paths(nets, rows, device)
    cnode = set_chains(nets, rows, device)
    cuda = torch.device(device).type == "cuda"
    for net in nets:
        as_eval(net)
    total = np.zeros(len(rows), np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        for i in range(0, len(rows), chunk):
            sl = slice(i, min(i + chunk, len(rows)))
            batch = rows.tensors(device, sl, node, cnode, trim=True)
            for net in nets:
                total[sl] += torch.sigmoid(net(*batch)).float().cpu().numpy()
    return total / len(nets)
