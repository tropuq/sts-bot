"""K_2c, the short-horizon chain network (PLAN.md 14.2, part 11, "Plan K_2c", 2026-11-27).

For a state on entering an act 2 node and a chain of the next four nodes along one path of the map (the node itself
first), K_2c gives the death hazard on each node of the chain (the chance to die on it, having survived the nodes
before it) and the HP share after each node given survival (HP on entering the next node over the max HP at the
chain's start). From them: the chance to die within k nodes, 1 - prod(1 - hazard), and the expected HP after k nodes
with a death counted as 0, survival times the HP given survival.

V_2's trunk (stsbot.strategy.v3net, started from K_2's weights, scripts/act3_value.py v3 --target death0) gives the
state vector once; a small GRU over the chain's rooms gives each step, so that many chains of one state cost about one
trunk. Step k sees only rooms 1..k: a line that died gives no rooms after its death, so later rooms never enter an
earlier step (the death would leak into the input through them otherwise). Every step starts from K_2's logit for the
node entered (step 1 is K_2's own target), plus the GRU's part, which starts at zero.
"""
from __future__ import annotations

import numpy as np

from stsbot.strategy import v3net as V

STEPS = 4
ROOM_CODES = {"MONSTER": 1, "ELITE": 2, "REST": 3, "SHOP": 4, "TREASURE": 5, "EVENT": 6, "BOSS": 7}
BURNING = 8  # the burning elite (V.burning_here)
N_ROOMS = 9  # 0: no node (the line or the act ended before it)
ROOM_NAMES = {0: "-", **{v: k for k, v in ROOM_CODES.items()}, BURNING: "BURNING"}
HIDDEN = 64
HP_MAX = 1.25  # the HP share after a node (of the max HP at the chain's start) is at most this


def room_code(point: dict, burning: tuple[int, int] | None = None) -> int:
    """A node's room as K_2c sees it: its kind, the burning elite apart."""
    room = str(point.get("room") or "").upper()
    s = point.get("state") or {}
    if point.get("burning") is not None:
        if bool(point["burning"]):
            return BURNING
        return ROOM_CODES.get(room, 0)
    if burning is not None and room == "ELITE" and not (s.get("keys") or {}).get("green"):
        px, py = point.get("x"), point.get("y")
        if px is not None and py is not None and (int(px), int(py)) == burning:
            return BURNING
        return ROOM_CODES["ELITE"]
    if V.burning_here(room, s.get("keys") or {}, point.get("ahead") or {}, act=int(s.get("act", 2))):
        return BURNING
    return ROOM_CODES.get(room, 0)


def chain_targets(points: list, reached_act3: bool, complete: bool = True,
                  burning: tuple[int, int] | None = None) -> list:
    """For each point of one line (its act 2 nodes in order, to its death or to act 2's boss): (rooms, hazard, hp),
    four values each, for the chain from that point: the room codes of the line's next four nodes (0 after the line's
    end); the death target on each node the line entered (1 on the node it died on, else 0; -1 after the end); the HP
    share after each node given survival (HP on entering the next node over the max HP at the chain's start; -1 when
    there is no next node: on a death, and after act 2's boss). complete=False: an option line cut after its first
    places (act2_play.py SUFFIX_POINTS), which went on: it survived every recorded node but the last, and on the last
    one its death is known only when it reached act 3 (then 0; else -1, no target)."""
    n = len(points)
    codes = [room_code(p, burning=burning) for p in points]
    out = []
    for i in range(n):
        mx = max(1.0, float((points[i].get("state") or {}).get("max_hp") or 1))
        rooms, hz, hp = [0] * STEPS, [-1.0] * STEPS, [-1.0] * STEPS
        for k in range(STEPS):
            j = i + k
            if j >= n:
                break
            rooms[k] = codes[j]
            last = j == n - 1
            if last and not complete:  # the line went on past its recorded places
                hz[k] = 0.0 if reached_act3 else -1.0
                break
            hz[k] = 1.0 if last and not reached_act3 else 0.0
            if last:
                break
            hp[k] = float((points[j + 1].get("state") or {}).get("hp") or 0) / mx
        out.append((rooms, hz, hp))
    return out


def chain_arrays(items: list) -> dict:
    """The chain_targets tuples of many rows as arrays: rooms [n, 4] int8, hz and hp [n, 4] float32."""
    if not items:
        return {"rooms": np.zeros((0, STEPS), np.int8), "hz": np.zeros((0, STEPS), np.float32),
                "hp": np.zeros((0, STEPS), np.float32)}
    rooms, hz, hp = zip(*items)
    return {"rooms": np.array(rooms, np.int8), "hz": np.array(hz, np.float32), "hp": np.array(hp, np.float32)}


NO_CHAIN = ([0] * STEPS, [-1.0] * STEPS, [-1.0] * STEPS)  # a row without a chain (act 2's start): no targets


def make_k2c(cfg: dict, heads: int, arch: str = "v1"):
    import torch
    from torch import nn

    if arch not in ("v1", "v2"):
        raise ValueError(f"k2c arch: v1 or v2, not {arch!r}")

    class K2C(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg, self.n_heads, self.arch = dict(cfg), int(heads), arch
            self.v = V.make_v3(cfg, heads)  # the trunk and K_2's heads
            d = self.cfg["d"]
            if arch == "v1":
                self.room = nn.Embedding(N_ROOMS, HIDDEN)
                self.init_s = nn.Linear(d, HIDDEN)
                self.gru = nn.GRUCell(HIDDEN, HIDDEN)
                self.hz = nn.Linear(HIDDEN, 1)
                self.hp = nn.Linear(HIDDEN, 1)
                for lin in (self.hz, self.hp):
                    nn.init.zeros_(lin.weight)
                nn.init.zeros_(self.hz.bias)
                nn.init.constant_(self.hp.bias, 0.4)  # sigmoid(0.4) * 1.25 = 0.75, about the mean HP share
            else:
                # v2: step-by-step HP residual from hp0, current HP fed into GRU, and step-1 base logit isolated to k=0.
                hdim = max(HIDDEN, d)
                self.room = nn.Embedding(N_ROOMS, hdim)
                self.init_s = nn.Linear(d, hdim)
                self.hp_in = nn.Linear(2, hdim)
                self.step_emb = nn.Embedding(STEPS, hdim)
                self.gru = nn.GRUCell(hdim, hdim)
                self.hz = nn.Linear(hdim, 1)
                self.hz_next = nn.Linear(hdim, 1)
                self.room_hz = nn.Embedding(N_ROOMS, 1)
                self.hp = nn.Linear(hdim, 1)
                for lin in (self.hz, self.hz_next, self.hp):
                    nn.init.zeros_(lin.weight)
                nn.init.zeros_(self.hz.bias)
                nn.init.constant_(self.hz_next.bias, -3.5)
                nn.init.zeros_(self.room_hz.weight)
                nn.init.zeros_(self.hp.bias)

        def state(self, cards, relics, pots, info, ext, place):
            """(h, K_2's logit for the node entered) of each row."""
            return self.v.trunk(cards, relics, pots, info, ext, place)

        def chains(self, h, base, rooms, hp0=None):
            """rooms [n, c, 4]: c chains of each row's state -> (hazard logits, hp) [n, c, 4]."""
            n, c, _ = rooms.shape
            b = base.float()[:, None].expand(n, c).reshape(n * c)
            hz, hp = [], []
            if self.arch == "v1":
                s = torch.tanh(self.init_s(h.float()))[:, None, :].expand(n, c, HIDDEN).reshape(n * c, HIDDEN)
                for k in range(STEPS):
                    s = self.gru(self.room(rooms[:, :, k].reshape(n * c).long()), s)
                    hz.append(self.hz(s)[:, 0] + b)
                    hp.append(torch.sigmoid(self.hp(s)[:, 0]) * HP_MAX)
            else:
                if hp0 is None:
                    raise ValueError("K2C arch v2 requires hp0 (initial HP share)")
                hdim = self.gru.hidden_size
                s = torch.tanh(self.init_s(h.float()))[:, None, :].expand(n, c, hdim).reshape(n * c, hdim)
                cur_hp = hp0.float()[:, None].expand(n, c).reshape(n * c).clamp(0.0, HP_MAX)
                for k in range(STEPS):
                    rk = rooms[:, :, k].reshape(n * c).long()
                    real_k = (rk != 0).float()
                    hp_feat = torch.stack([cur_hp, cur_hp * cur_hp], -1)
                    x = self.room(rk) + self.hp_in(hp_feat) + self.step_emb.weight[k]
                    s = self.gru(x, s)
                    if k == 0:
                        hz.append(self.hz(s)[:, 0] + b)
                    else:
                        hz.append(self.hz_next(s)[:, 0] + self.room_hz(rk)[:, 0])
                    cur_hp = (cur_hp + self.hp(s)[:, 0] * real_k).clamp(0.0, HP_MAX)
                    hp.append(cur_hp)
            return torch.stack(hz, 1).view(n, c, STEPS), torch.stack(hp, 1).view(n, c, STEPS)

        def forward(self, cards, relics, pots, info, ext, place, rooms):
            """rooms [n, 4], one chain a row -> (hazard logits [n, 4], hp given survival [n, 4])."""
            h, base = self.state(cards, relics, pots, info, ext, place)
            hp0 = info[:, 3].float() / info[:, 4].float().clamp(min=1.0)
            z, hp = self.chains(h, base, rooms[:, None, :], hp0=hp0)
            return z[:, 0], hp[:, 0]

    return K2C()


def from_v3(net, arch: str = "v1"):
    """K_2c on a learnt V_3/V_2 network's trunk and heads (K_2, paths none, without K_2 inputs of its own)."""
    if net.paths != "none" or getattr(net, "k2_spec", None):
        raise ValueError("K_2c starts from a network with paths none and without K_2 inputs")
    k = make_k2c(net.cfg, net.n_heads, arch=arch)
    k.v.load_state_dict(net.state_dict())
    return k


def survival(z, steps: int = STEPS):
    """[..., 4] hazard logits -> [..., 4] the chance to be alive after each node."""
    import torch
    return torch.cumprod(1 - torch.sigmoid(z[..., :steps]), -1)


def save(net, path, extra_info: dict | None = None):
    import torch
    torch.save({"kind": "k2c", "cfg": net.cfg, "heads": net.n_heads, "arch": getattr(net, "arch", "v1"),
                "state": net.state_dict(), **(extra_info or {})}, path)


def load(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != "k2c":
        raise ValueError(f"{path}: not a K_2c network")
    net = make_k2c(ck["cfg"], ck["heads"], arch=ck.get("arch", "v1")).to(device)
    from stsbot.strategy import act_judge as A
    net.load_state_dict(A.upgrade_state(ck["state"]))  # networks from before the relic counters (act_judge)
    net.eval()
    return net, ck


def node_chains(m, x: int, y: int, green: bool, bosses: int = 1) -> np.ndarray:
    """All distinct chains of four nodes from (x, y) on an act 2 map, the node first, then along the map's edges, past
    its last row act 2's boss and then nothing (y = MAP_FLOORS: the boss itself): room codes [c, 4] int8, the map's
    burning elite apart unless green (the emerald key taken)."""
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import MAP_FLOORS, burning_elite
    burn = None if green else burning_elite(m, 0)

    def code(nx: int, ny: int) -> int:
        if ny >= MAP_FLOORS:
            return ROOM_CODES["BOSS"]
        r = room_name(m, nx, ny)
        return BURNING if r == "ELITE" and burn == (nx, ny) else ROOM_CODES.get(r, 0)

    out = []

    def walk(nx: int, ny: int, prefix: list):
        prefix = prefix + [code(nx, ny)]
        if len(prefix) == STEPS:
            out.append(prefix)
        elif ny >= MAP_FLOORS + bosses - 1:
            out.append(prefix + [0] * (STEPS - len(prefix)))
        elif ny >= MAP_FLOORS - 1:
            walk(0, ny + 1, prefix)
        else:
            for ex in m.edges(nx, ny):
                walk(int(ex), ny + 1, prefix)

    walk(int(x), int(y), [])
    return np.unique(np.array(out, np.int8), axis=0) if out else np.zeros((0, STEPS), np.int8)


def encoded_node_chains(m, x, y, green, bosses=2):
    """The same public-map inputs from act3_maps.encode, without reconstructing hidden state."""
    class Map:
        def edges(self, nx, ny):
            return m['edges'].get(f'{nx},{ny}', [])
    letters = {'M': 1, 'E': 2, 'R': 3, 'S': 4, 'T': 5, 'Q': 6}
    out = []
    def walk(nx, ny, prefix):
        code = 7 if ny >= 15 else letters[m['rooms'][ny][nx]]
        if code == 2 and not green and m.get('burning') == [nx, ny]:
            code = BURNING
        prefix = prefix + [code]
        if len(prefix) == STEPS or ny >= 15 + bosses - 1:
            out.append(prefix + [0] * (STEPS - len(prefix)))
        elif ny >= 14:
            walk(0, ny + 1, prefix)
        else:
            for ex in Map().edges(nx, ny):
                walk(ex, ny + 1, prefix)
    walk(int(x), int(y), [])
    return np.unique(np.asarray(out, dtype=np.int8), axis=0)


def act3_survived(q):
    """None censors an ambiguous terminal; missing keys are never a death label."""
    if q['out'][1]:
        return True
    fights = q.get('bosses') or []
    if any(not f[1] for f in fights):
        return False
    if len(fights) >= 2:
        return True
    return False if not q['out'][0] else None


def chain_features(z, hp, rooms):
    """From K_2c's outputs on chains ([..., 4] hazard logits and HP shares given survival; rooms [..., 4], 0: no node):
    (death within k, expected HP share after k with a death as 0), [..., 4] each; a step without a node adds no risk
    and keeps the HP of the step before."""
    import torch
    real = rooms != 0
    h = torch.sigmoid(z.float()) * real
    alive = torch.cumprod(1 - h, -1)
    hpk = torch.where(real, hp.float(), torch.zeros_like(hp, dtype=torch.float32))
    last, outs = hpk[..., 0], [hpk[..., 0]]
    for k in range(1, STEPS):
        last = torch.where(real[..., k], hpk[..., k], last)
        outs.append(last)
    return 1 - alive, alive * torch.stack(outs, -1)


N_SUM = 3  # the summaries V_2 gets (mode "sum"): the least and the mean death within 4 over the node's chains, the best expected HP
N_TOKEN = STEPS * N_ROOMS + 2 * STEPS  # a chain token (mode "set"): its rooms one-hot, death within k and expected HP after k
