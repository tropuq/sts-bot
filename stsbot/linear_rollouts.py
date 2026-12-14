"""The linear rollout policy of one fight (scripts/rollout_policy.py's weights JSON), so search tests and full games pick it
the same way (PLAN.md 14.2, part 10: different rules for different bosses, the user's decision 2026-11-19 16:08).

The JSON: "weights" (the shared policy), optionally "by_encounter" {encounter: weights}, "by_encounter_turn"
{encounter: {bucket: weights}} with "turn_buckets" (e.g. "0,1,2,3,4,5,6-7,8-"; 0 = the fight's first turn), and
"only_listed": true, with which a boss missing from by_encounter plays SimpleAgent (no linear policy) instead of the
shared weights.
"""
from __future__ import annotations


def turn_buckets(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in filter(None, spec.split(",")):
        lo, _, hi = part.partition("-")
        out.append((int(lo), int(hi) if hi else (10 ** 6 if "-" in part else int(lo))))
    return out


def per_fight(d: dict) -> bool:
    """Whether the policy depends on the fight (else one set_linear_rollouts call at the start is enough)."""
    return bool(d.get("by_encounter") or d.get("by_encounter_turn") or d.get("only_listed"))


def apply(sts, d: dict | None, encounter: str) -> None:
    """Set the engine's linear rollout policy for a fight against encounter (None: SimpleAgent)."""
    if d is None:
        sts.bot.set_linear_rollouts(None)
        return
    by = d.get("by_encounter") or {}
    w = by.get(encounter)
    if w is None:
        if d.get("only_listed"):
            sts.bot.set_linear_rollouts(None)
            return
        w = d["weights"]
    tables = (d.get("by_encounter_turn") or {}).get(encounter)
    if tables and d.get("turn_buckets"):
        firsts, ws = [], []
        for lo, hi in turn_buckets(d["turn_buckets"]):
            name = f"{lo}-{hi}" if hi != lo else str(lo)  # as rollout_policy.py names them
            firsts.append(lo)
            ws.append(tables.get(name, w))
        sts.bot.set_linear_rollouts(w, ws, firsts)
    else:
        sts.bot.set_linear_rollouts(w)
