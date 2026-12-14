"""Ziegler's heart1 network outside battle in our full games (a reference, PLAN.md 8 and 14.2).

With GameConfig.ziegler a game (stsbot.strategy.play) makes every out-of-combat decision as
Ziegler's own games do (silverbot.rl_train.run_episode): gold, and a relic with no key beside it,
are taken by rule (take_free_rewards); a screen with more than one option the network encodes goes
to the network, greedily; the rest to the engine's C++ heuristic. Our rules (PLAN.md 5.9) and
planners stay out, so the fights are ours and everything else is Ziegler's.

With GameConfig.ziegler_decisions only those kinds of decisions (decision_kind) go to the network,
after our rules (PLAN.md 5.9), and so does a card select right after one of its decisions (the card a
rest site upgrades, a shop removes, an event transforms); our planners make the others. This shows
which decisions make the difference between the two strategic networks (PLAN.md 14.2, stage 0).

One network per process, shared by every game slot: decide() runs in the game runner's thread
pool and the network batches the requests of all games (silverbot.playouts.NNService).
"""
from __future__ import annotations

import math
import random
import threading

import slaythespire as sts

RAT = sts.RewardsActionType
SCREEN = sts.ScreenState
# Kinds of decisions (decision_kind) the network can be given alone (GameConfig.ziegler_decisions).
KINDS = ("neow", "cards", "rewards", "path", "rest", "shop", "boss_relic", "event", "card_select", "other")

_POLICIES: dict = {}
_LOCK = threading.Lock()


def free_reward(gc, actions):
    """take_free_rewards' action: gold, or a relic when no key sits on the same screen (None: none)."""
    if gc.screen_state != sts.ScreenState.REWARDS:
        return None
    has_key = any(a.rewards_action_type == RAT.KEY for a in actions)
    for a in actions:
        if a.rewards_action_type == RAT.GOLD or (a.rewards_action_type == RAT.RELIC and not has_key):
            return a
    return None


def decision_kind(gc, actions) -> str:
    """The kind of an out-of-combat decision, one of KINDS."""
    screen = gc.screen_state
    if screen == SCREEN.EVENT_SCREEN:
        return "neow" if gc.floor_num == 0 else "event"
    if screen == SCREEN.REWARDS:
        return "cards" if any(a.rewards_action_type == RAT.CARD for a in actions) else "rewards"
    return {SCREEN.MAP_SCREEN: "path", SCREEN.REST_ROOM: "rest", SCREEN.SHOP_ROOM: "shop",
            SCREEN.BOSS_RELIC_REWARDS: "boss_relic", SCREEN.CARD_SELECT: "card_select"}.get(screen, "other")


class ZieglerPolicy:
    def __init__(self, model_path: str, device: str = "cpu", batch: int = 16):
        import torch
        from silverbot.playouts import NNService, load_net
        self.model_path = model_path
        net = load_net(model_path, device=torch.device(device), torch_compile_mode="no", use_value_head=True)
        self.service = NNService(net, batch_size=batch, batch_size_factor=1, max_wait_time=0.002,
                                 torch_compile_mode="no")
        self.rng = random.Random(0)  # greedy: never drawn from

    def decide(self, gc, actions, cpp) -> tuple:
        """(GameAction, meta) for a screen with these actions; cpp: the slot's sts.Agent."""
        from silverbot.playouts import choose_overworld_action, construct_choice
        choice = construct_choice(gc, sts.getNNRepresentation(gc), actions)
        total = 0 if choice is None else (
            len(choice.cards_offered) + len(choice.relics_offered) + len(choice.potions_offered)
            + len(choice.fixed_actions) + len(choice.paths_offered))
        if total > 1:
            action, _desc, _path, _idx, logp, value = choose_overworld_action(
                self.service, choice, gc, self.rng, temperature=0.0)
            return action, {"policy": "net", "value": float(value), "prob": math.exp(logp)}
        return cpp.pick_gameaction(gc), {"policy": "heuristic"}


    def pick_card(self, c, cards: list, floor: int, boss) -> int:
        """The network's choice in the small game's card reward (stsbot.strategy.builder), as a real reward screen
        would ask it: the index of a card, or len(cards) for none. The small game has no screen, map or gold of
        its own, so the network sees c's deck, relics and HP on this floor before this boss. Evaluation only."""
        from silverbot.network import FixedAction
        from silverbot.playouts import Choice, choose_overworld_action
        kept = c.floor_num, c.boss
        c.floor_num, c.boss = floor, boss
        obs = sts.getNNRepresentation(c)
        c.floor_num, c.boss = kept
        n = len(cards)
        choice = Choice(obs, cards_offered=list(cards), card_actions=list(range(n)), paths_offered=[], path_actions=[],
                        relics_offered=[], relic_actions=[], potions_offered=[], potion_actions=[],
                        fixed_actions=[{"action": FixedAction.SKIP}], fixed_actions_list=[n],
                        screen_state=int(SCREEN.REWARDS), select_screen_type=int(c.screen_state_info.select_screen_type))
        return choose_overworld_action(self.service, choice, c, self.rng, temperature=0.0)[0]


def policy(model_path: str, device: str = "cpu") -> ZieglerPolicy:
    """The process's policy for this checkpoint (loaded once)."""
    with _LOCK:
        key = (model_path, device)
        if key not in _POLICIES:
            _POLICIES[key] = ZieglerPolicy(model_path, device)
        return _POLICIES[key]
