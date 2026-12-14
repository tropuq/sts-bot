"""K_3h: the chance to beat the Heart along one given path of act 3's map (the user's idea of 2026-12-10 10:54; the
design and its variants: research/2026-12-10-k-serce/projekt.md).

For a state on entering an act 3 node and a chain of the next four nodes along one path (the node itself first, as
stsbot/strategy/k2cnet.py), K_3h gives the death hazard on each node of the chain, the HP share after each given
survival, and H_k: the chance to beat the Heart given the line went through the chain's first k nodes alive, after each
node k (the user's idea of 2026-12-10 11:48: the Heart chance after 1, 2, 3 and 4 steps, each its own value, in place of
the HP). Along that path the chance is (the chance to live through the chain) * H at its last node (path_value);
joint_values gives it after every node: U_k, the chance to reach node k alive and beat the Heart.

H's logits are the full V_3's (its paths and counter term; frozen by default) plus a part from the chain that starts at
zero, so at first every H_k is V_3's number and the chain's parts learn only what the path changes (the way the counter
term learnt only its own part, research/2026-12-09-czlon-licznikow). H_k sees only the chain's first k rooms, so a line
that died at a later node teaches H_k with its outcome and a line that died at node k or before does not teach it (its
rooms after the death are padding). The first networks (k3h1a1, k3h1b1, k3h1b2; checkpoint "heads" missing or "last")
learnt H only after the fourth node, from lines that lived through the whole chain.
"""
from __future__ import annotations

from stsbot.strategy import k2cnet as K2
from stsbot.strategy import v3net as V

STEPS, N_ROOMS, HP_MAX = K2.STEPS, K2.N_ROOMS, K2.HP_MAX
HIDDEN = 96


def make_k3h(v3):
    """K_3h around a V_3 network (its weights are K_3h's v.*)."""
    import torch
    from torch import nn

    class K3H(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = v3
            d = int(v3.cfg["d"])
            hdim = max(HIDDEN, d)
            self.room = nn.Embedding(N_ROOMS, hdim)
            self.init_s = nn.Linear(d, hdim)
            self.hp_in = nn.Linear(2, hdim)
            self.step_emb = nn.Embedding(STEPS, hdim)
            self.gru = nn.GRUCell(hdim, hdim)
            self.hz = nn.Linear(hdim, 1)
            self.room_hz = nn.Embedding(N_ROOMS, 1)
            self.hp = nn.Linear(hdim, 1)
            self.heart = nn.Linear(hdim, 1)
            for lin in (self.hz, self.hp, self.heart):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            nn.init.constant_(self.hz.bias, -3.5)  # about a 3% death chance a node at first
            nn.init.zeros_(self.room_hz.weight)

        def base(self, cards, relics, pots, info, ext, place, pstat=None, pnode=None, cnode=None):
            """(h [n, d], V_3's logit [n]) of each row."""
            return self.v.forward_with_h(cards, relics, pots, info, ext, place, pstat, pnode, cnode)

        def chains(self, h, z, info, rooms):
            """rooms [n, c, 4]: c chains of each row's state -> (hazard logits [n, c, 4], HP shares given survival
            [n, c, 4], H's logits after each node [n, c, 4])."""
            n, c, _ = rooms.shape
            hdim = self.gru.hidden_size
            s = torch.tanh(self.init_s(h.float()))[:, None, :].expand(n, c, hdim).reshape(n * c, hdim)
            hp0 = (info[:, 3].float() / info[:, 4].float().clamp(min=1.0)).clamp(0.0, HP_MAX)
            cur = hp0[:, None].expand(n, c).reshape(n * c)
            zz = z.float()[:, None].expand(n, c).reshape(n * c)
            hz, hp, heart = [], [], []
            for k in range(STEPS):
                rk = rooms[:, :, k].reshape(n * c).long()
                real = (rk != 0).float()
                x = self.room(rk) + self.hp_in(torch.stack([cur, cur * cur], -1)) + self.step_emb.weight[k]
                s = self.gru(x, s)
                hz.append(self.hz(s)[:, 0] + self.room_hz(rk)[:, 0])
                cur = (cur + self.hp(s)[:, 0] * real).clamp(0.0, HP_MAX)
                hp.append(cur)
                heart.append(zz + self.heart(s)[:, 0])
            return tuple(torch.stack(x, 1).view(n, c, STEPS) for x in (hz, hp, heart))

        def forward(self, cards, relics, pots, info, ext, place, pstat, pnode, cnode, rooms):
            """rooms [n, 4], one chain a row -> (hazard logits [n, 4], HP [n, 4], H's logits after each node [n, 4])."""
            h, z = self.base(cards, relics, pots, info, ext, place, pstat, pnode, cnode)
            hz, hp, heart = self.chains(h, z, info, rooms[:, None, :])
            return hz[:, 0], hp[:, 0], heart[:, 0]

    return K3H()


def from_v3(v3, freeze: bool = True):
    """K_3h on a learnt V_3 (the full network: paths, counter term); with freeze its weights do not learn."""
    k = make_k3h(v3)
    if freeze:
        for p in k.v.parameters():
            p.requires_grad_(False)
    return k


def joint_values(hz, heart, rooms):
    """U_k [..., 4]: the chance to reach the chain's node k alive AND beat the Heart, if one takes the chain's first k
    rooms (the user's reading of 2026-12-10 12:00: the value at node 4 means "get to node 4 and win", nothing left to
    multiply). U_k = (the chance to live through nodes 1..k) * H_k: the network learns the two parts apart, because a line
    that died at node 2 does not show the rooms it would have entered at nodes 3 and 4, and U_4 needs exactly those lines
    (as zeros); learnt only from lines with all four rooms, U_4 would become the chance given one survives. A step without
    a node (the act ended) keeps the value of the node before it."""
    import torch
    real = rooms != 0
    alive = torch.cumprod(1 - torch.sigmoid(hz.float()) * real, -1)
    u = alive * torch.sigmoid(heart.float())
    out = [u[..., 0]]
    for k in range(1, STEPS):
        out.append(torch.where(real[..., k], u[..., k], out[-1]))
    return torch.stack(out, -1)


def path_value(hz, heart, rooms, heads: str = "step"):
    """P(beat the Heart along the chain): the chance to live through its nodes times H at its last node (heads "step";
    "last": H after the fourth step, the first networks'). hz [..., 4] hazard logits, heart [..., 4] H's logits after
    each node, rooms [..., 4] (a step without a node adds no risk; a chain the act ends inside stops at its last node)."""
    import torch
    real = rooms != 0
    alive = torch.prod(1 - torch.sigmoid(hz.float()) * real, -1)
    if heads == "last":
        h = heart[..., STEPS - 1]
    else:
        last = (real.long().sum(-1) - 1).clamp(min=0)
        h = torch.gather(heart, -1, last[..., None])[..., 0]
    return alive * torch.sigmoid(h.float())


def save(net, path, extra_info: dict | None = None):
    import torch
    v = net.v
    spec = {"cfg": v.cfg, "heads": v.n_heads, "paths": v.paths, "k2": getattr(v, "k2_spec", None),
            "k2c": getattr(v, "k2c_spec", None), "cterm": bool(getattr(v, "cterm", False)),
            "cterm_relics": list(getattr(v, "cterm_relics", None) or []), "fterm": list(getattr(v, "fterm", None) or [])}
    torch.save({"kind": "k3h", "v3": spec, "state": net.state_dict(), **(extra_info or {})}, path)


def load(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != "k3h":
        raise ValueError(f"{path}: not a K_3h network")
    s = ck["v3"]
    v = V.make_v3(s["cfg"], s["heads"], s.get("paths", "none"), s.get("k2"), s.get("k2c"), bool(s.get("cterm")),
                  s.get("cterm_relics") or None, s.get("fterm") or None)
    net = make_k3h(v).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck
