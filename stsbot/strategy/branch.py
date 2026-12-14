"""Branches (PLAN.md 6.2, 14.2 "Akt 3, rozgałęzienia"): at a share of the card rewards of acts 1-2 a
game is played on from the decision more than once, with the chosen option and with another one,
each on an honest copy with one new seed, to the end of the run. The ends say which option was the
better one.

Why: the strategic network learns from its own games (TD(lambda) targets), so it sees only what its
own choices lead to, and cards it seldom takes (Feel No Pain, Corruption) it never gets to know. A
branch plays the option it turned down too, on the same new seed (common random numbers: the same
fights, card rewards and maps for as long as the two games stay alike), so the difference of the two
ends is mostly the decision's doing. The trainer learns from thousands of such pairs (a loss on the
difference of the two options' values, stsbot.train.strategic_trainer): distillation, as in
AlphaZero, so that the network picks what the branches would show without playing them. A branch
plays to the end of the run, not of the act, since what a card of act 1 does at the act-3 bosses is
what the network's value at the end of act 1 gets wrong.

Rules:
  - only ordinary games branch (full ones and the state bank's). A branch game plays on without
    branching, else the cost would grow exponentially and a lineage of games would become a tree,
  - a branch game keeps no snapshots for the state bank, which would fill up with near twins,
  - every side starts on an honest copy (slaythespire.bot.resampled_copy) with the branching's new
    seed, never gc.copy() nor the run's own seed, and its exploration draws come from one policy
    seed too. With `independent`, that share of the branchings gives each side seeds of its own:
    those pairs measure what the common seed gives (PLAN.md 5.7: it has to be measured),
  - a branch game carries the lineage of the game it comes from, so the trainer holds out a whole
    lineage (a full game, the bank's games from its snapshots and all their branches) at once.

A Brancher keeps a worker's branchings: offer() at a decision of an ordinary game, next_start() for
the worker's next game (branch games go first), done() when a branch game ends. Once every side of a
branching has ended, done() gives its pair rows: one per alternative, the chosen option's side (a)
against that alternative's (b), with the state before the decision, both states after it (as the
network valued them while playing), both ends of the run and both values the network gave.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import slaythespire as sts

from stsbot.strategy.encode import encode, same_state
from stsbot.strategy.options import mix, single_leaf

SCREEN = sts.ScreenState
RAT = sts.RewardsActionType
UNDECIDED = sts.GameOutcome.UNDECIDED
SKIP_CODE, BOWL_CODE = -1, -2   # option codes besides card ids: skip the reward, Singing Bowl's max HP
PICKS = ("second", "random")


@dataclass
class Branch:
    """What a branch game knows of itself (stsbot.strategy.play.Game.play's branch)."""
    pair: int                   # its branching (the worker's number)
    side: int                   # 0: the chosen option, 1..: an alternative
    policy_seed: int            # its exploration's random draws (the same on every side with the common seed)
    first: tuple | None = None  # (state after its option, the network's distribution of it): its first sample


@dataclass
class _Branching:
    before: dict    # the state before the decision (without the hint)
    after: list     # per side: the state after its option, as the network valued it
    values: list    # per side: its option's value at the decision (expected reward)
    codes: list     # per side: (card id or SKIP_CODE / BOWL_CODE, upgrades)
    ranks: list     # per side: its option's rank by value among the eligible options (0: the best)
    options: int    # eligible options of the decision
    act: int
    floor: int
    crn: bool       # one seed for every side
    parent: dict    # group, start, policy_step of the game it comes from
    ends: list = field(default_factory=list)  # per side: the class the run ended in (None: playing)


def card_choice(gc, d, acts) -> tuple[int, list] | None:
    """(the chosen option, the other options) of a decision a branch can play, or None: a reward
    screen with a card on it in one of acts. The options a branch plays take a card (or Singing
    Bowl's max HP) or skip; each must be one state after the decision with the run not over, and an
    alternative must lead to another state than the chosen option (two Strikes are one option)."""
    if gc.screen_state != SCREEN.REWARDS or gc.act not in acts or d.values is None or d.leaves is None:
        return None
    ok, cards = [], 0
    for i, o in enumerate(d.options):
        if len(o.actions) != 1 or o.actions[0].rewards_action_type not in (RAT.CARD, RAT.SKIP):
            continue
        leaf = single_leaf(o.node)
        if leaf is None or not isinstance(d.leaves.items[leaf], dict):
            continue
        ok.append(i)
        cards += o.actions[0].rewards_action_type == RAT.CARD
    if d.chosen not in ok or not cards:
        return None
    mine = after_state(d, d.chosen)
    others = [i for i in ok if i != d.chosen and not same_state(after_state(d, i), mine)]
    return (d.chosen, others) if others else None


def after_state(d, i) -> dict:
    """The state after option i of a decision, as the network valued it (with the hint, if on)."""
    return d.leaves.items[single_leaf(d.options[i].node)]


def option_code(gc, option) -> tuple[int, int]:
    """(card id, upgrades) of the card an option takes; SKIP_CODE or BOWL_CODE for the others."""
    a = option.actions[0]
    if a.rewards_action_type == RAT.SKIP:
        return SKIP_CODE, 0
    cards = gc.screen_state_info.rewards_container.cards
    if a.idx1 < len(cards) and a.idx2 < len(cards[a.idx1]):
        c = cards[a.idx1][a.idx2]
        return int(c.id), int(c.upgrade_count)
    return BOWL_CODE, 0


def play_option(gc, option, seed: int):
    """An honest copy of gc with the seed, the option played on it; None when it cannot be played."""
    c = sts.bot.resampled_copy(gc, seed)
    for a in option.actions:
        if c.outcome != UNDECIDED or not a.isValidAction(c):
            return None
        a.execute(c)
    return c


class Brancher:
    """A worker's branchings (see the module docstring). rng draws which decisions branch, the
    alternatives (with pick "random") and the seeds."""

    def __init__(self, share: float, acts, alternatives: int, pick: str, independent: float, max_pending: int,
                 rng: random.Random, td_samples: bool = True):
        self.share = float(share)
        self.acts = {int(a) for a in acts}
        self.alternatives = int(alternatives)   # per branching; 0: every other option
        self.pick = pick
        self.independent = float(independent)
        self.max_pending = int(max_pending)     # branch games waiting to start, at most
        self.rng = rng
        self.td_samples = td_samples            # branch games start their samples with their option's state
        self.queue: deque = deque()             # (honest copy, Branch, parent) of branch games to start
        self.open: dict[int, _Branching] = {}   # branchings with sides still playing
        self.pairs_made = 0
        self.counts = {"eligible": 0, "branched": 0, "crn": 0, "skipped": 0, "failed": 0, "sides": 0, "pairs": 0,
                       "dropped": 0}

    def offer(self, gc, d, parent: dict) -> int:
        """A decision of an ordinary game, before it is played (gc is the real game: only honest
        copies of it are made). Branches at `share` of the eligible decisions; -> branch games queued."""
        got = card_choice(gc, d, self.acts)
        if got is None:
            return 0
        chosen, others = got
        self.counts["eligible"] += 1
        if self.rng.random() >= self.share:
            return 0
        if len(self.queue) >= self.max_pending:
            self.counts["skipped"] += 1
            return 0
        k = len(others) if self.alternatives <= 0 else min(self.alternatives, len(others))
        if self.pick == "random":
            alts = self.rng.sample(others, k)
        else:  # "second": the best of the others by the network's values (the best one if it explored)
            alts = sorted(others, key=lambda i: -float(d.values[i]))[:k]
        sides = [chosen] + alts
        crn = self.rng.random() >= self.independent
        seed, policy = self.rng.getrandbits(63), self.rng.getrandbits(63)
        starts = []
        for j, i in enumerate(sides):
            s, p = (seed, policy) if crn else (mix(seed, j), mix(policy, j))
            c = play_option(gc, d.options[i], s)
            if c is None:
                self.counts["failed"] += 1
                return 0
            starts.append((c, p))
        eligible = [chosen] + others
        n = self.pairs_made
        self.pairs_made += 1
        after = [after_state(d, i) for i in sides]
        dists = [d.dists[single_leaf(d.options[i].node)] for i in sides]
        self.open[n] = _Branching(
            before=encode(gc), after=after, values=[float(d.values[i]) for i in sides],
            codes=[option_code(gc, d.options[i]) for i in sides],
            ranks=[sum(float(d.values[e]) > float(d.values[i]) for e in eligible) for i in sides],
            options=len(eligible), act=gc.act, floor=gc.floor_num, crn=crn, parent=dict(parent),
            ends=[None] * len(sides))
        for j, (c, p) in enumerate(starts):
            first = (after[j], dists[j]) if self.td_samples else None
            self.queue.append((c, Branch(n, j, p, first), parent))
        self.counts["branched"] += 1
        self.counts["crn"] += crn
        self.counts["sides"] += len(sides)
        return len(sides)

    def next_start(self):
        """(honest copy, Branch, parent) of the next branch game, or None."""
        return self.queue.popleft() if self.queue else None

    def done(self, branch: Branch, res) -> dict | None:
        """A branch game ended (res: its GameResult). -> the pair rows of its branching once every
        side has ended (see pair_rows), else None. A side that failed drops its branching."""
        b = self.open.get(branch.pair)
        if b is None:
            return None
        if res.error is not None:
            del self.open[branch.pair]
            self.counts["dropped"] += 1
            return None
        b.ends[branch.side] = res.final_class
        if any(e is None for e in b.ends):
            return None
        del self.open[branch.pair]
        self.counts["pairs"] += len(b.ends) - 1
        return pair_rows(b, branch.pair)

    def stats(self) -> dict:
        return {**self.counts, "queued": len(self.queue), "open": len(self.open)}


def pair_rows(b: _Branching, pair: int) -> dict:
    """The rows of a finished branching, one per alternative: x_* the state before the decision, a_*
    the chosen option's state after it, b_* the alternative's; ra and rb the classes their runs
    ended in, va and vb the values the network gave the two options while playing."""
    n = len(b.ends) - 1
    rows = {}
    for k, v in b.before.items():
        rows[f"x_{k}"] = np.repeat(v[None], n, 0)
    for k in b.after[0]:
        rows[f"a_{k}"] = np.repeat(np.asarray(b.after[0][k])[None], n, 0)
        rows[f"b_{k}"] = np.stack([np.asarray(s[k]) for s in b.after[1:]])
    rows.update(
        ra=np.full(n, b.ends[0], np.int16), rb=np.array(b.ends[1:], np.int16),
        va=np.full(n, b.values[0], np.float32), vb=np.array(b.values[1:], np.float32),
        card_a=np.full(n, b.codes[0][0], np.int16), up_a=np.full(n, b.codes[0][1], np.int8),
        card_b=np.array([c[0] for c in b.codes[1:]], np.int16), up_b=np.array([c[1] for c in b.codes[1:]], np.int8),
        rank_a=np.full(n, b.ranks[0], np.int8), rank_b=np.array(b.ranks[1:], np.int8),
        options=np.full(n, b.options, np.int8), act=np.full(n, b.act, np.int8), floor=np.full(n, b.floor, np.int16),
        crn=np.full(n, b.crn, np.int8), pair=np.full(n, pair, np.int32), side=np.arange(1, n + 1, dtype=np.int8),
        group=np.full(n, b.parent.get("group", 0), np.int32), start=np.full(n, b.parent.get("start", 0), np.int8),
        policy_step=np.full(n, b.parent.get("policy_step", -1), np.int32))
    return rows
