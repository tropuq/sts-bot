"""Agents that play the game for the driver.

An agent makes two kinds of decisions:
  overworld(gc, actions) -> (GameAction, meta)   every out-of-combat screen
  battle_action(bc)      -> search.Action | None  one in-battle action at a time
  plan_battle(gc)        -> [search.Action] | None  optionally, a whole fight at once (played on a
                                                    copy of the game, replayed by the driver)

`meta` is a dict stored with the decision: policy ('random', 'heuristic', 'net', ...) and,
when the agent has them, the network's value estimate and the chosen option's probability.
This is the plug-in point for our own networks in the next stage.

Built-in agents:
  random   uniform over legal actions; a floor to compare against
  mcts     the engine's C++ heuristic outside combat + its honest battle MCTS
  heart1   Ziegler's published heart1 network outside combat + the same battle MCTS
           (a reference agent only; never used to train ours, see PLAN.md 8)
  net      our battle network with the turn planner in combat (stsbot.battle), the engine's
           C++ heuristic outside it until the strategic network exists (PLAN.md 5.3)
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import slaythespire as sts


class Agent:
    name = "base"
    version = "1"
    # Plan 5.9: a potion into a free slot is always taken by rule. Off for reference agents,
    # so they play as published.
    auto_potions = True

    def overworld(self, gc, actions):
        raise NotImplementedError

    def battle_action(self, bc):
        raise NotImplementedError

    def plan_battle(self, gc):
        """The actions of the whole coming fight, or None to decide them one at a time."""
        return None

    def config(self) -> dict:
        return {"name": self.name, "version": self.version}

    def close(self):
        pass


def _root_actions(bc):
    """Legal actions in a battle state: a one-simulation search expands the root."""
    searcher = sts.BattleSearcher(bc)
    searcher.search(1)
    return [e.action for e in searcher.get_root_edges()]


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def overworld(self, gc, actions):
        return self.rng.choice(actions), {"policy": "random"}

    def battle_action(self, bc):
        actions = _root_actions(bc)
        return self.rng.choice(actions) if actions else None


class MctsAgent(Agent):
    """C++ heuristic outside combat, honest expectimax MCTS in combat (Ziegler's engine).

    reuse_tree plays each fight as Ziegler's own games do (SearchAgent::playoutBattle): one searcher
    for the whole fight, each decision starting from the subtree of the state reached, so its visits
    carry over. The fight is played on a copy of the game and the driver replays its actions."""
    name = "mcts"

    def __init__(self, sims: int = 500, reuse_tree: bool = False):
        self.sims = sims
        self.reuse_tree = reuse_tree
        self.cpp = sts.Agent()
        self.cpp.simulation_count_base = sims
        self.cpp.verbosity_level = 0
        self.leaf = None  # (evaluate, mix, batch): new leaves valued by a model too (sts.bot.set_leaf_eval)

    def config(self) -> dict:
        return {**super().config(), "sims": self.sims, **({"reuse_tree": True} if self.reuse_tree else {})}

    def plan_battle(self, gc):
        if not self.reuse_tree:
            return None
        self.cpp.record_actions = True
        self.cpp.game_action_history = []
        self.cpp.playout_battle(gc.copy())  # a value copy: the same fight, rng included
        return [sts.Action(b & 0xFFFFFFFF) for b in self.cpp.game_action_history]

    def overworld(self, gc, actions):
        return self.cpp.pick_gameaction(gc), {"policy": "heuristic"}

    def battle_action(self, bc):
        from stsbot.battle import single_move
        searcher = single_move(bc)  # a root with one move: the same move without the search
        if searcher is None:
            searcher = sts.BattleSearcher(bc)
            sims = self.cpp.configure_searcher(searcher, bc)
            if self.leaf is not None:
                sts.bot.set_leaf_eval(searcher, *self.leaf)
            searcher.search(sims)
        if not searcher.get_root_edges():
            return None
        return searcher.get_best_action()


class Heart1Agent(MctsAgent):
    """Ziegler's heart1 transformer for out-of-combat screens with more than one option."""
    name = "heart1"
    auto_potions = False

    def __init__(self, model_path: str, sims: int = 500, temperature: float = 0.0,
                 device: str = "cpu", seed: int = 0, reuse_tree: bool = False):
        super().__init__(sims, reuse_tree)
        import torch
        from silverbot.playouts import NNService, load_net

        torch.set_num_threads(1)
        self.model_path = model_path
        self.temperature = temperature
        self.rng = random.Random(seed)
        net = load_net(model_path, device=torch.device(device), torch_compile_mode="no",
                       use_value_head=True)
        self.service = NNService(net, batch_size=1, batch_size_factor=1, torch_compile_mode="no")

    def config(self) -> dict:
        return {**super().config(), "model": self.model_path, "temperature": self.temperature}

    def overworld(self, gc, actions):
        from silverbot.playouts import choose_overworld_action, construct_choice

        choice = construct_choice(gc, sts.getNNRepresentation(gc), actions)
        total = 0 if choice is None else (
            len(choice.cards_offered) + len(choice.relics_offered) + len(choice.potions_offered)
            + len(choice.fixed_actions) + len(choice.paths_offered))
        if choice is not None and total > 1:
            action, _desc, _path, _idx, logp, value = choose_overworld_action(
                self.service, choice, gc, self.rng, temperature=self.temperature)
            return action, {"policy": "net", "value": float(value), "prob": math.exp(logp)}
        return self.cpp.pick_gameaction(gc), {"policy": "heuristic"}

    def close(self):
        self.service.stop()


class NetAgent(MctsAgent):
    """Our battle network + turn planner in combat; the C++ heuristic out of combat."""
    name = "net"

    def __init__(self, model_path: str, device: str = "cpu", planner: dict | None = None, seed: int = 0):
        super().__init__(sims=1)
        import torch
        from stsbot.battle import LAYOUT, HeuristicEvaluator, NetBattle, NetEvaluator
        from stsbot.nn.battle_net import load_checkpoint

        torch.set_num_threads(1)
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.model_path = model_path
        net, self.meta = load_checkpoint(model_path, LAYOUT, device)
        beta = float(self.meta.get("beta", 0.0))
        ev = HeuristicEvaluator() if beta >= 1.0 else NetEvaluator(net, device, beta=beta)
        self.planner = planner
        self.battle = NetBattle(ev, planner=planner, temperature=0.0, seed=seed)

    def config(self) -> dict:
        return {"name": self.name, "version": self.version, "model": self.model_path,
                "run": self.meta.get("run"), "step": self.meta.get("step"), "beta": self.meta.get("beta"),
                "planner": self.planner}

    def battle_action(self, bc):
        return self.battle.battle_action(bc)


def resolve_model(path: str) -> str:
    """A checkpoint file, a run directory or a run name -> a checkpoint file (the run's newest)."""
    from stsbot.train.common import Run, read_json
    p = Path(path)
    if p.is_file():
        return str(p)
    latest = read_json(p / "checkpoints" / "latest.json") if p.is_dir() else Run(path).latest()
    if not latest:
        raise FileNotFoundError(f"no checkpoint at {path!r}")
    return latest["path"]


def make_agent(spec: dict, seed: int = 0) -> Agent:
    """Build an agent from a plain dict (picklable, so worker processes can build their own)."""
    kind = spec["name"]
    if kind == "random":
        return RandomAgent(seed)
    if kind == "mcts":
        return MctsAgent(spec.get("sims", 500), spec.get("reuse_tree", False))
    if kind == "heart1":
        return Heart1Agent(spec.get("model", "models/heart1.pt"), spec.get("sims", 500),
                           spec.get("temperature", 0.0), spec.get("device", "cpu"), seed,
                           spec.get("reuse_tree", False))
    if kind == "net":
        return NetAgent(spec["model"], spec.get("device", "cpu"), spec.get("planner"), seed)
    raise ValueError(f"unknown agent {kind!r}")
