"""Act 1's decisions by learnt values (learning from the end, a rough working act 1 network: the user's decisions of
2026-12-02 16:50 and 16:56; PLAN.md 2.2): stsbot.strategy.act2_policy one act earlier, the same code.

- Iteration 0: B_1, the network of act 1's boss fight start (learnt on scripts/act1_rest.py's campfire options), values
  the state after the option as if it stood at that fight's start; the path is drawn uniformly. B_1 is learnt first and
  V_1 from its weights (16:56), and no game of the old network is in the data.
- With a "v1" network: V_1 at the place an option leads to, including the last campfire when b1 is omitted.
  Historical specs with b1 still use B_1 at that campfire; new act 1 loop specs omit it.
- After act 1's boss (its card reward and the boss chest): W_2, the network of act 2's start (its map and boss unseen).

The spec's keys are b1, w2, v1 and est, transform, as act 2's b2, w3, v2. skull is an act 2 event and not taken here.
"""
from __future__ import annotations

import numpy as np

from stsbot.strategy import act2_policy as P2
from stsbot.strategy.v3net import B1_FLOOR

KEYS = {"w2": "w3", "b1": "b2", "v1": "v2"}  # this spec's network kinds -> the ones Act2Policy's code names


def b1_state(s: dict) -> dict:
    """A state of act 1 as B_1 sees it: at act 1's boss fight's start (point boss, its floor), with its own keys."""
    return {**s, "act": 1, "point": "boss", "floor": B1_FLOOR}


def w2_state(s: dict) -> dict:
    """A state of act 1 after its boss as W_2 sees it: act 2's start, healed as the act transition heals (w3_state)."""
    return {**P2.w3_state(s), "act": 2}


def w2_values(nets, states: list, device: str = "cpu") -> np.ndarray:
    """W_2 (the mean of its networks) of these act 1 states, first healed as the act transition heals."""
    from stsbot.strategy import v3net as V
    rows = V.Rows(len(states))
    for i, st in enumerate(states):
        st = w2_state(st)
        rows.put(i, st, V.START, st.get("keys") or {}, None, False, False)
    return V.predict(nets, rows, device)


def load_nets(spec: str, device: str = "cpu") -> dict:
    """'w2=w2a1,w2a2;b1=b1a1;v1=v1a1' (all in data/act3/models/<name>) -> {key: [nets]} under Act2Policy's keys."""
    from pathlib import Path

    from stsbot.strategy import act_judge as A
    from stsbot.strategy import estimate as E
    from stsbot.strategy import v3net as V
    root = Path(__file__).resolve().parent.parent.parent / "data" / "act3" / "models"
    spec, opts = E.split_spec(spec)
    nets = {}
    for part in [x for x in spec.split(";") if x.strip()]:
        key, names = part.split("=", 1)
        key = key.strip()
        if key not in KEYS:
            raise ValueError(f"unknown network kind {key!r} (one of {tuple(KEYS)})")
        paths = [root / n.strip() / "net.pt" for n in names.split(",") if n.strip()]
        nets[KEYS[key]] = [A.load(q, device) for q in paths] if key == "b1" else [V.load(q, device)[0] for q in paths]
    if not nets.get("w3"):
        raise ValueError(f"the act 1 policy needs w2 networks (got {spec!r})")
    if opts:
        nets[E.OPTS] = opts
    return nets


class Act1Policy(P2.Act2Policy):
    """Act2Policy on act 1 (nets: load_nets)."""

    ACT = 1
    POINTS = "act1"

    def values(self, states: list, kind: str = "w3") -> np.ndarray:
        if kind == "b2":
            from stsbot.strategy import act_judge as A
            rows = A.empty(len(states))
            for i, st in enumerate(states):
                A.put_state(rows, i, b1_state(st))
            return A.predict(self.nets["b2"], rows, self.device)[:, 0]
        return w2_values(self.nets["w3"], states, self.device)

    def values_halves(self, states: list, kind: str) -> tuple[np.ndarray, np.ndarray]:
        from stsbot.strategy import estimate as E
        a, b = E.halves(self.nets[kind])
        half = [Act1Policy({**self.nets, kind: x}, self.device) for x in (a, b)]  # not self.nets in place: spread.twin's
        va = half[0].values(states, kind)  # copies share that dict between threads
        return va, (va if b is a else half[1].values(states, kind))
