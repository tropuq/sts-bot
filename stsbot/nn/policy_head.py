"""A policy head on the battle network (PLAN.md 14.2, "Policy head for MCTS"): one score per legal
action of a decision, from the network's trunk, the hand card the action plays, the potion it uses
and its target monster. It is kept apart from BattleNet, so battle checkpoints stay as they are; it
learns from the root visit counts of a search (AlphaZero's policy target), scripts/policy_head.py.

An action is three numbers (action_features): its kind (KIND_*), its source (hand index of the
card, potion slot) and its target plus one (0: no target). Card-select decisions are not covered.

A head built with hint_inputs=True also reads, per action, which of the two cheap hints picks it
(hint_flags: bit 0 the rollout agent by the fixed card table, bit 1 by the fight's tuned table), so it
learns where the search leaves the table rather than the table itself (PLAN.md 14.2, "Czy polityka ma sens")."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

KIND_CARD, KIND_POTION, KIND_DISCARD, KIND_END = 0, 1, 2, 3


def action_features(bc, actions) -> np.ndarray:
    """[A, 3] int16 (kind, source, target + 1) of a PLAYER_NORMAL decision's actions (sts.Action)."""
    import slaythespire as sts
    hand = None
    pots = None
    out = np.zeros((len(actions), 3), np.int16)
    for i, a in enumerate(actions):
        t = a.get_action_type()
        src, tgt = a.get_source_idx(), a.get_target_idx()
        if t == sts.ActionType.CARD:
            if hand is None:
                hand = bc.cards.hand
            out[i] = KIND_CARD, src, tgt + 1 if hand[src].requiresTarget() else 0
        elif t == sts.ActionType.POTION:
            if pots is None:
                pots = bc.potion_slots
            if tgt > 5:
                out[i] = KIND_DISCARD, src, 0
            else:
                out[i] = KIND_POTION, src, tgt + 1 if sts.potion_requires_target(pots[src]) else 0
        elif t == sts.ActionType.END_TURN:
            out[i] = KIND_END, 0, 0
        else:
            raise ValueError(f"no policy feature for action type {t}")
    return out


def hint_flags(n: int, fixed: int, tuned: int) -> np.ndarray:
    """[n] int64: per action, bit 0 when the fixed-table hint picks it, bit 1 when the tuned-table hint does
    (a hint index -1: that hint's move is not among the actions)."""
    out = np.zeros(n, np.int64)
    if 0 <= fixed < n:
        out[fixed] |= 1
    if 0 <= tuned < n:
        out[tuned] |= 2
    return out


def pad_actions(acts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Decisions' action lists as [B, A, 3] with a [B, A] mask (A: the longest list)."""
    n = max(len(a) for a in acts)
    out = np.zeros((len(acts), n, 3), np.int64)
    mask = np.zeros((len(acts), n), bool)
    for i, a in enumerate(acts):
        out[i, :len(a)] = a
        mask[i, :len(a)] = True
    return out, mask


class PolicyHead(nn.Module):
    def __init__(self, layout: dict, width: int, d: int, k: int = 128, hint_inputs: bool = False):
        super().__init__()
        self.hint_inputs = hint_inputs
        if hint_inputs:
            self.hint = nn.Embedding(4, k)
        self.q = nn.Linear(width, k)
        self.card = nn.Linear(d, k)
        self.mon = nn.Linear(d, k)
        self.no_target = nn.Parameter(torch.zeros(k))
        self.potion = nn.Embedding(layout["potion_vocab"], k)
        self.kind = nn.Embedding(4, k)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(k, k), nn.GELU(), nn.Linear(k, 1))

    def forward(self, feats: dict[str, torch.Tensor], potions: torch.Tensor, acts: torch.Tensor,
                mask: torch.Tensor, hints: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B, A] (-inf past each decision's actions). feats: BattleNet(x, features=True),
        potions: x["potions"] [B, P], acts: [B, A, 3] long, mask: [B, A] bool, hints: [B, A] long
        (hint_flags, 0 past the actions), needed exactly when the head has hint_inputs."""
        kind, src, tgt = acts.unbind(-1)
        trunk, hand, mons = (feats[k].float() for k in ("trunk", "hand", "monsters"))
        z = self.q(trunk).unsqueeze(1) + self.kind(kind)
        card = torch.gather(hand, 1, src.clamp(0, hand.shape[1] - 1).unsqueeze(-1).expand(-1, -1, hand.shape[2]))
        z = z + self.card(card) * (kind == KIND_CARD).unsqueeze(-1)
        pid = torch.gather(potions.long(), 1, src.clamp(0, potions.shape[1] - 1))
        z = z + self.potion(pid) * ((kind == KIND_POTION) | (kind == KIND_DISCARD)).unsqueeze(-1)
        t = (tgt - 1).clamp(0, mons.shape[1] - 1)
        mon = torch.gather(mons, 1, t.unsqueeze(-1).expand(-1, -1, mons.shape[2]))
        z = z + torch.where((tgt > 0).unsqueeze(-1), self.mon(mon), self.no_target)
        if self.hint_inputs:
            if hints is None:
                raise ValueError("this policy head reads the hints' flags (hint_inputs): pass hints")
            z = z + self.hint(hints)
        return self.out(z).squeeze(-1).masked_fill(~mask, float("-inf"))


def policy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy with a target distribution over each decision's actions (0 past them)."""
    logp = torch.log_softmax(logits, -1).masked_fill(target == 0, 0.0)
    return -(target * logp).sum(-1).mean()


def save_head(path, head: PolicyHead, meta: dict):
    torch.save({"state_dict": head.state_dict(), "meta": meta}, path)


def load_head(path, layout: dict, device="cpu") -> tuple[PolicyHead, dict]:
    d = torch.load(path, map_location=device, weights_only=False)
    m = d["meta"]
    head = PolicyHead(layout, m["width"], m["d"], m["k"], m.get("hint_inputs", False)).to(device)
    head.load_state_dict(d["state_dict"])
    head.eval()
    return head, m
