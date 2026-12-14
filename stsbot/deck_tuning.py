"""A plan for this deck against this enemy, tuned just before the fight (PLAN.md 14.2, "Metody bez AlphaZero
i MCTS", idea C, and "Rollouty strojonego agenta"). The rollout agent plays by a fixed table of card priorities
and one rule for "enough block". The cross-entropy method tunes the priorities of the deck's cards and that rule
on simulated fights of this very fight, in the spirit of PEGASUS: all candidates of a generation play the same
seeds. Seeds come from the caller's generator, so nothing depends on the fight's real rng.

The engine comes in as arguments, so scripts can import this without loading it.
"""
import numpy as np

BLOCK_OFFSET = 4


def deck_cards(bc, BOT) -> list:
    cards = BOT.encode(bc, False)["cards"][0]
    return sorted({int(c) for c in cards[:, 0] if c > 0})


def table_of(x, ids, base) -> list:
    table = list(base)
    for i, v in zip(ids, x):
        # np.clip on one number costs a numpy call each (about 11 s of a 1500 s act 2 playthrough); the same value
        table[i] = int(min(max(round(v), 1), 4000))
    return table


def set_policy(sts, x, ids, base, calm=False) -> None:
    """Sets the rollouts' table of this thread from x: the deck's priorities, then (calm) their priorities for a turn
    in which no enemy attacks, then the block offset."""
    n = len(ids)
    if calm:
        sts.bot.set_play_policy(table_of(x[:n], ids, base), int(round(x[-1])), calm=table_of(x[n:2 * n], ids, base))
    else:
        sts.bot.set_play_policy(table_of(x[:n], ids, base), int(round(x[-1])))


def goal_attack(sts, bc, seeds) -> float:
    """A plan that hits now: the enemies' HP gone after 3 turns."""
    return -float(sts.bot.policy_horizons(bc, seeds, [3], True, False, False)[0][:, 0, 3].mean())


def goal_defend(sts, bc, seeds) -> float:
    """A plan that holds on: our HP after 3 turns."""
    return float(sts.bot.policy_horizons(bc, seeds, [3], True, False, False)[0][:, 0, 1].mean())


def goal_scale(sts, bc, seeds) -> float:
    """A plan that sets up: the damage it deals in turns 3 to 6."""
    a = sts.bot.policy_horizons(bc, seeds, [3, 6], True, False, False)[0]
    return float((a[:, 0, 3] - a[:, 1, 3]).mean())


GOALS = (goal_attack, goal_defend, goal_scale)


def tune(sts, bc, ids, base, rng, pop, elite, gens, k, sigma0, start=None, goal=None, calm=False, potion_mode=None):
    """Cross-entropy on the priorities and the block rule, from the fixed table or from start, for the fight's
    value or for a goal -> (priorities and block offset, rollouts). The last candidate's table stays set in this
    thread. calm: two tables, one for turns under attack and one for turns in which no enemy attacks (an engine
    with set_play_policy(..., calm=)); x is then both tables' priorities and the block offset. potion_mode: the
    playouts' potion policy (policy_playouts' potion_mode, as the search's rollout_potion_mode); None: the default."""
    extra = {} if potion_mode is None else {"potion_mode": int(potion_mode)}
    prio = [base[i] for i in ids]
    mu = np.array(prio + (prio if calm else []) + [BLOCK_OFFSET], float) if start is None else np.array(start, float)
    sigma = np.array([sigma0] * (len(mu) - 1) + [5.0])
    batch = getattr(sts.bot, "tuning_values", None) if goal is None and not calm else None
    for _ in range(gens):
        seeds = [int(s) for s in rng.integers(1, 1 << 62, k)]
        xs = mu + sigma * rng.standard_normal((pop, len(mu)))
        xs[0] = mu
        if batch is not None:
            tables = [table_of(x[:-1], ids, base) for x in xs]
            offsets = [int(round(x[-1])) for x in xs]
            values = batch(bc, tables, offsets, seeds, **extra)
            scores = [row.mean() for row in values]
            sts.bot.set_play_policy(tables[-1], offsets[-1])
        else:
            scores = []
            for x in xs:
                set_policy(sts, x, ids, base, calm)
                scores.append(goal(sts, bc, seeds) if goal else sts.bot.policy_playouts(bc, seeds, **extra)[0].mean())
        best = xs[np.argsort(scores)[-elite:]]
        mu = 0.3 * mu + 0.7 * best.mean(0)
        sigma = 0.3 * sigma + 0.7 * best.std(0) + 0.02 * sigma0
    return mu, pop * gens * k
