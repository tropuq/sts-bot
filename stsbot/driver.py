"""Plays one game with an agent and records it.

The loop is the same for every agent:
  battle screen  -> the agent picks in-battle actions until the fight ends
  other screens  -> rules from PLAN.md 5.9 first, then the agent
"""
from __future__ import annotations

import slaythespire as sts

from stsbot.agents import Agent
from stsbot.game import enum_name, potion_id
from stsbot.recorder import RunRecorder

MAX_DECISIONS = 5000
MAX_BATTLE_ACTIONS = 4000

RAT = sts.RewardsActionType


def rule_action(gc, actions, agent: Agent):
    """Actions that are right in every state (PLAN.md 5.9), or None.

    Gold is always taken. A relic is taken unless a key sits on the same screen: at a chest the
    sapphire key competes with the relic, so that stays a decision. A potion goes into a free slot.
    """
    if gc.screen_state != sts.ScreenState.REWARDS:
        return None
    has_key = any(a.rewards_action_type == RAT.KEY for a in actions)
    for a in actions:
        if a.rewards_action_type == RAT.GOLD:
            return a
    if not has_key:
        for a in actions:
            if a.rewards_action_type == RAT.RELIC:
                return a
    if agent.auto_potions and gc.potion_count < gc.potion_capacity:
        for a in actions:
            if a.rewards_action_type == RAT.POTION:
                return a
    return None


def play_battle(gc, agent: Agent, rec: RunRecorder):
    bc = gc.create_battle_context()
    rec.battle_begin(gc, bc)
    n_actions = 0
    cards_played = 0
    potions_used = []
    plan = agent.plan_battle(gc)
    while bc.outcome == sts.BattleOutcome.UNDECIDED:
        if n_actions >= MAX_BATTLE_ACTIONS:
            raise RuntimeError(f"battle action limit in {enum_name(gc.encounter)}")
        if plan is not None:
            if n_actions >= len(plan):
                raise RuntimeError(f"the planned fight ended early in {enum_name(gc.encounter)}")
            action = plan[n_actions]
        else:
            action = agent.battle_action(bc)
        if action is None:
            raise RuntimeError(f"no legal battle action in {enum_name(gc.encounter)}")
        kind = action.get_action_type()
        if kind == sts.ActionType.POTION:
            potions_used.append(potion_id(bc.potion_slots[action.get_source_idx()]))
        elif kind == sts.ActionType.CARD:
            cards_played += 1
        if rec.detail:
            rec.battle_step(bc, action)
        action.execute(bc)
        n_actions += 1
    hp_end = bc.player.curHp
    turns = bc.turn
    won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
    gc.sync_from_battle_context(bc)
    rec.battle_end(gc, hp_end=hp_end, turns=turns, won=won, n_actions=n_actions,
                   cards_played=cards_played, potions_used=potions_used)


def play_game(seed: int, agent: Agent, ascension: int = 20, run_id: str | None = None,
              info: dict | None = None, detail: bool = False) -> RunRecorder:
    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, seed, ascension)
    rec = RunRecorder(run_id or str(seed), info or {}, detail=detail)
    error = None
    decisions = 0
    try:
        while gc.outcome == sts.GameOutcome.UNDECIDED:
            rec.observe(gc)
            if gc.screen_state == sts.ScreenState.BATTLE:
                play_battle(gc, agent, rec)
                continue
            actions = sts.GameAction.getAllActionsInState(gc)
            if not actions:
                raise RuntimeError(f"no actions on {enum_name(gc.screen_state)}")
            action = rule_action(gc, actions, agent)
            meta = {"policy": "rule"}
            if action is None:
                action, meta = agent.overworld(gc, actions)
            rec.decision(gc, actions, action, meta)
            action.execute(gc)
            rec.decision_done(gc)
            decisions += 1
            if decisions > MAX_DECISIONS:
                raise RuntimeError("decision limit")
    except Exception as e:  # keep the worker alive; the run is stored with outcome 'error'
        error = f"{type(e).__name__}: {e}"
    rec.finish(gc, error)
    return rec
