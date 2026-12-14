"""Shared parts of the joint training on full games (PLAN.md 14.2): settings, paths, game slots,
and the writers for samples and dashboard rows.

A joint run is a battle-camp run directory with a strategic part beside it:

    runs/<run>/config.json              the battle camp's settings, plus "games" (GAME_DEFAULTS)
    runs/<run>/checkpoints/, samples/   the battle network's trainer, as in a camp
    runs/<run>/strategic/checkpoints/   the strategic network's checkpoints (latest.json)
    runs/<run>/strategic/samples/       strategic samples (.npz shards) from the game workers
    runs/<run>/strategic/pairs/         the branches' pairs (.npz shards, stsbot.strategy.branch)
    runs/<run>/strategic/workers/       game workers' heartbeats
    runs/<run>/strategic/evals.jsonl    full-game evaluations, one line per checkpoint
    logs/train/<run>-strategic.jsonl    the strategic trainer's learning curves
    data/runs/<run>-games/              training games (RunRecorder tables) for the dashboard
    data/runs/<run>-games-bank/         training games that started from the state bank's snapshots
    data/runs/<run>-games-branch/       branch games (from a card reward of another game to its run's end)
    data/runs/<run>-games-<step>/       a checkpoint's evaluation games
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path

import numpy as np

from stsbot.fileio import replace_file
from stsbot.train.common import DATA, LOGS, Run, read_json

GAME_DEFAULTS = {
    # train_battle: the battle trainer goes on learning from the games' fights; off, the games play
    # with the battle checkpoint the run started from (trainer.init_from), frozen. battle_eval: the
    # battle evaluator (camp-v1 and the extra test sets) runs beside the full-game one.
    "train_battle": True,
    "battle_eval": True,
    "concurrent": 12,             # games a worker plays at once (one network call per kind for all)
    "camp_workers": 1,            # battle-camp workers beside the game workers (act-4 fights, human decks)
    "ascension": 20,
    # The ascension modifiers, bit k-1 for level k's (None: 1..ascension). The networks are still
    # told the level (PLAN.md 6.3): a game_eval variant without one modifier measures its cost.
    "ascension_flags": None,
    "temperature": 0.005,         # exploration over option values, in reward units (a floor is 0.009)
    "card_temperature": None,     # the same on reward screens with cards (None: temperature), in training
    "path_temperature": None,     # the same on the map (None: temperature), in training
    # "model": fights are not played but drawn from the battle network's forecast at their start
    # (stsbot.strategy.play, PLAN.md 14.2, "Luka w aktach 1–2", step C); in training and evaluation.
    # "judge": drawn from the fight judge's forecast instead (fight_judge: its judge.pt; N2 step e's gate,
    # Game._judge_fight); game_eval only.
    "fights": "played",
    "fight_judge": None,
    # with "judge": "dist" draws the HP after a won fight from the judge's HP head when it has one
    # (scripts/fight_judge.py hp-head), "mean" ends every win at its mean (GameConfig.judge_hp)
    "judge_hp": "dist",
    # with "judge": these kinds of fight are played, not drawn (GameConfig.judge_play: the judge never saw "4-elite")
    "judge_play": [],
    # Directed exploration toward elites (PLAN.md 14.2, "Ustawienia joint8"): in this share of the
    # ordinary training games (from Neow and from the bank, not branch games), amount (reward units, a
    # floor is 0.009) is added to the value of the map options that enter an elite node when the
    # network picks. The samples keep the network's own values; evaluations never get it.
    "elite_bonus": {"amount": 0.0, "share": 0.0},
    "battle_temperature": 1.0,    # exploration in fights, in HP units (the camp's)
    "frozen_battle_temperature": 0.0,  # the same with train_battle off (nothing to learn from exploring)
    "td_lambda": 0.9,
    "samples": 4,                 # honest copies of a random option
    "depth": 2,                   # choices inside an option expanded
    "shop_sets": 300,
    "shop_items": 3,
    "currency": "fixed",          # or "strategic": the locally linear currency (PLAN.md 5.4)
    # The first act-3 boss on A20 priced without the act heal, which comes only after the second one
    # (stsbot.strategy.play.no_heal_prices; off: HP in that fight is worth a quarter, PLAN.md 14.2).
    "act3_no_heal": False,
    # Potions kept count in a fight's utility only as far as it is won (battle_net.Utility.potions_if_won;
    # off: the potion head's "still there at the end" counts lost fights too, PLAN.md 14.2).
    "potions_if_won": False,
    "deep_kinds": [],             # kinds of fights ("4-boss") with the deeper search in training
    # The share of those fights that get it (by a hash of the game's seed and floor; 1: all of them).
    # Evaluations play it in every fight of eval.deep_kinds.
    "deep_share": 1.0,
    # The deeper search's settings in those fights (stsbot.battle.deep_settings: {} its defaults,
    # {"mcts": {}} the turn-level MCTS, PLAN.md 5.1; {"ziegler": {}} Ziegler's search with the
    # network's vote, zm1, PLAN.md 14.2); eval.deep_search in evaluations.
    "deep_search": {},
    # A strategy of its own for some kinds of fights, over deep_kinds and deep_search: kind -> settings
    # or a name, "plain", "deep", "zm1" or "roll" (stsbot.battle.DEEP_NAMES), as --set
    # games.eval.deep_by_kind.4-boss=zm1; eval.deep_by_kind in evaluations.
    "deep_by_kind": {},
    # The state bank, first version (PLAN.md 6.2, stsbot.strategy.bank): this share of the training
    # games starts from snapshots of the workers' own games (0: only full games, as before). Each
    # snapshot is played `repeats` times, every time on an honest copy with a new seed, to the end of
    # the run. phases: the phase points' shares of the games from the bank (a point with no snapshot
    # at the moment leaves its games to the others); capacity: snapshots a worker keeps per point.
    "bank": {"share": 0.0, "repeats": 4, "capacity": 64,
             "phases": {"act2": 0.1, "act2-boss": 0.3, "act3": 0.25, "act3-boss": 0.2, "act4": 0.15}},
    # The enemy-strength knob alpha (PLAN.md 6.3, GameContext.enemy_strength): training games play
    # with what A2-A4 and A7-A9 add to enemies scaled by alpha (0: base enemies, 1: A20's), the rest
    # of A20 as it is. Evaluations always play at 1. start: alpha until the strategic trainer's first
    # checkpoint, and its lowest value after a resume. auto: the strategic trainer raises alpha by step
    # once full games at the current alpha get to act pass_act in pass_share of them, over the last
    # min_games of them at least (Automatic Domain Randomization; act 4: past the act 3 bosses with the
    # keys). anchor_share of the training games play at 1 whatever alpha is (a measure and an anchor;
    # full games from Neow and games from the bank alike, unless bank_anchor_share gives the games from
    # the bank a share of their own: A20's late acts for a bot that does not get there yet). spread:
    # every other game draws its alpha evenly from [alpha - spread, alpha] (not below 0), so the
    # networks see a range instead of one value; it counts as a game at alpha. At alpha 1 every game
    # plays at 1.
    "alpha": {"start": 1.0, "auto": False, "step": 0.1, "pass_share": 0.5, "min_games": 3000,
              "anchor_share": 0.15, "pass_act": 3, "bank_anchor_share": None, "spread": 0.0},
    # Branches (stsbot.strategy.branch, PLAN.md 6.2 and 14.2): at this share of the card rewards in
    # `acts` of the ordinary games (0: none, as before), honest copies with one new seed play the
    # chosen option and `alternatives` others (0: all of them) to the end of the run; the pairs of
    # ends teach the strategic network which option was the better one (games.trainer.pair_*). pick:
    # the alternative is the best of the others by the network ("second") or a random one ("random").
    # independent: the share of branchings whose sides get seeds of their own (what the common seed
    # gives). max_pending: branch games waiting to start, at most (more branchings are skipped).
    # td_samples: branch games give TD(lambda) samples too, the first one their option's state.
    "branch": {"share": 0.0, "acts": [1, 2], "alternatives": 1, "pick": "second", "independent": 0.0,
               "max_pending": 48, "td_samples": True},
    # The battle network's hint on the strategic network's input (PLAN.md 5.3), from a frozen battle
    # checkpoint: hint_from, or the one the battle trainer started from (trainer.init_from).
    # hint_bosses: the bosses of later acts in the hint too (stsbot.strategy.hint, PLAN.md 14.2); a
    # strategic network trained without them starts with zero weights for them (trainer.init_from).
    # hint_projection (with hint_bosses): the same bosses fought by the deck a few rewards ahead, the
    # mean of `draws` futures (0: off); per act `rewards` hallway rewards (the shop counted in),
    # `elites`, `upgrades`, `removals` and `relics` (besides the boss relic); `table`: the pick model
    # (scripts/pick_table.py; None: every card the same). See stsbot.strategy.projection.
    "hint": False,
    "hint_from": None,
    "hint_bosses": False,
    "hint_projection": {"draws": 0, "rewards": 8.5, "elites": 1.0, "upgrades": 3.0, "removals": 0.8, "relics": 2.0,
                        "table": None},
    "record_battles": True,       # fights of full games give the battle trainer samples
    # Every n-th training game (full or from the bank; branch games never) also records its decisions
    # and offers; the others only runs, rooms and battles.
    "tables_every": 50,
    "shard_samples": 4096,
    "shard_seconds": 300,
    "games_per_file": 200,
    "file_seconds": 900,
    "reward": {"progress": 0.5},
    "net": {"d": 128, "layers": 3, "heads": 4, "ffn": 512, "width": 512, "depth": 2},
    "trainer": {"lr": 3e-4, "batch": 128, "capacity": 500_000, "min_samples": 5000, "max_reuse": 2.0,
                "ckpt_minutes": 10, "log_seconds": 60, "warmup": 500, "weight_decay": 1e-4, "clip": 1.0,
                "val_every": 20, "val_capacity": 30_000, "ema_decay": 0.999,
                # The engine's heuristic makes this share of decisions at first and fades out as the
                # samples come (PLAN.md 14.2): 1 at the start, 0 after heuristic_samples.
                "heuristic_samples": 50_000,
                "init_from": None,
                # The branches' pairs (games.branch): the loss on the difference of two options'
                # values against the difference of their runs' rewards, ((dv - dr) / pair_scale)^2,
                # weighted pair_weight, on pair_batch pairs beside a step's samples, once pair_min
                # pairs are in, each pair used pair_max_reuse times on average at most.
                "pair_weight": 1.0, "pair_scale": 0.1, "pair_batch": 64, "pair_min": 256, "pair_max_reuse": 4.0,
                "pair_capacity": 50_000, "pair_val_capacity": 10_000,
                # GPU memory (PLAN.md 14.2, joint3): batches, pairs' too, pad their card and relic
                # tokens to a multiple of pad_tokens, so PyTorch caches blocks of few sizes (the
                # trainer grew to 5-6 GB in joint2 without it). gpu_fraction (0: none) caps the
                # process's share of the card, but off by default: on Windows the HIP runtime keeps the
                # blocks under about 1 GiB that PyTorch frees at the cap and does not reuse them for
                # other sizes, so each time the cap is hit the process grows.
                "pad_tokens": 16, "gpu_fraction": 0.0},
    # Full-game evaluation: the dev seeds first_seed.. (the heart1 batch's seeds), greedily, with the
    # deeper search in the Heart fight (rare, and +13 wins of 120 on act4-human-v1, PLAN.md 14.2).
    # The next full-game evaluation waits interval_factor times the last one's length, within
    # min_minutes..max_minutes; every_minutes is the fixed wait with interval_factor 0. A joint run's
    # launcher (from the run after joint4) plays evaluation rounds instead: every round_minutes both evaluators play
    # the checkpoints of the same moment, and one report goes to Telegram when both are in, or after
    # report_timeout_minutes (stsbot.train.rounds). round_minutes 0 brings back the clocks above.
    # search_threads: threads for the searches that hold no GIL (Ziegler's, deep_search "ziegler";
    # 0: one per CPU). search: rollouts with a fight model at some kinds of decisions outside battle
    # (stsbot.strategy.search.SEARCH_DEFAULTS; no kinds: off), e.g. eval.search.kinds=cards,path.
    # builder: deck decisions by the battle network's judgement of the deck (stsbot.strategy.deckjudge.
    # JUDGE_DEFAULTS; no kinds: off), e.g. eval.builder.kinds=cards,card_select.
    # cost_fights: a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass
    # (stsbot.strategy.play.COST_MONSTERS) whose kind deep_by_kind leaves out ("": as their kind).
    # mcts_weights: with game_eval --mcts, the search's end-state weights over Ziegler's (sts.EvalWeights fields),
    # e.g. eval.mcts_weights.escape_elite_penalty=30 (the Smoke Bomb escape penalties; engine from 2026-11-10 on).
    "eval": {"seeds": 200, "first_seed": 1, "every_minutes": 180, "interval_factor": 5, "min_minutes": 20,
             "max_minutes": 90, "concurrent": 16, "deep_kinds": ["4-boss"], "deep_search": {}, "deep_by_kind": {},
             "heart1_batch": "dev-heart1-500-a20-fixed",
             "round_minutes": 90, "report_timeout_minutes": 75, "search_threads": 0, "search": {}, "builder": {},
             "mcts_weights": {}, "cost_fights": ""},
}


def game_settings(cfg: dict) -> dict:
    """The run's "games" settings over the defaults."""
    return _merge(GAME_DEFAULTS, cfg.get("games") or {})


def _merge(defaults: dict, given: dict) -> dict:
    """given over defaults, nested dicts merged at every level: a run started before a setting
    existed gets its default, and --set games.bank.phases.act3=0.4 keeps the other phases."""
    out = {}
    for k, v in defaults.items():
        if isinstance(v, dict):
            g = given.get(k)
            out[k] = _merge(v, g if isinstance(g, dict) else {})
        else:
            out[k] = given[k] if k in given else v
    for k, v in given.items():
        out.setdefault(k, v)
    return out


FIGHT_KIND = re.compile(r"[1-4]-(hallway|elite|boss|event)")


def fight_kinds(v) -> tuple:
    """A list of fight kinds ("2-boss"), or the "2-boss,4-boss" / "[2-boss,4-boss]" string --set gives
    through start-train.ps1, which drops the JSON quotes; ValueError for a kind no fight has."""
    if isinstance(v, str):
        v = [k.strip().strip("'\"") for k in v.strip().strip("[]").split(",")]
    kinds = tuple(k for k in v if k)
    bad = [k for k in kinds if not isinstance(k, str) or not FIGHT_KIND.fullmatch(k)]
    if bad:
        raise ValueError(f"fight kinds {bad}: act-kind, as 2-boss or 3-elite")
    return kinds


def deep_by_kind(v: dict) -> dict:
    """games.deep_by_kind: fight kind -> deeper search settings (None: the plain planner); ValueError
    for a kind no fight has or settings deep_settings refuses."""
    from stsbot.battle import deep_settings
    if not isinstance(v, dict):
        raise ValueError(f"deep_by_kind {v!r}: a dict of fight kind -> settings or name")
    fight_kinds(list(v))
    return {k: deep_settings(s) for k, s in v.items()}


def make_bank(gs: dict, rng):
    """A worker's state bank from games.bank (None with share 0); ValueError for settings it cannot use."""
    from stsbot.strategy.bank import StateBank
    b = gs["bank"]
    share = float(b["share"])
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share {share}: from 0 to 1")
    bank = StateBank(b["phases"], b["capacity"], b["repeats"], rng)
    if share > 0 and not any(bank.shares.values()):
        raise ValueError("no phase point has a share")
    return bank if share > 0 else None


def alpha_settings(gs: dict) -> dict:
    """games.alpha, checked; ValueError for settings it cannot use."""
    a = gs["alpha"]
    for k in ("start", "step", "pass_share", "anchor_share", "spread"):
        if not 0.0 <= float(a[k]) <= 1.0:
            raise ValueError(f"games.alpha.{k} {a[k]}: from 0 to 1")
    if a["bank_anchor_share"] is not None and not 0.0 <= float(a["bank_anchor_share"]) <= 1.0:
        raise ValueError(f"games.alpha.bank_anchor_share {a['bank_anchor_share']}: from 0 to 1, or null")
    if a["pass_act"] not in (2, 3, 4):
        raise ValueError(f"games.alpha.pass_act {a['pass_act']}: 2, 3 or 4")
    if a["auto"] and float(a["step"]) <= 0:
        raise ValueError("games.alpha.auto needs a step above 0")
    return a


def elite_bonus_settings(gs: dict) -> dict:
    """games.elite_bonus, checked; ValueError for settings it cannot use."""
    e = gs["elite_bonus"]
    if float(e["amount"]) < 0:
        raise ValueError(f"games.elite_bonus.amount {e['amount']}: 0 or more")
    if not 0.0 <= float(e["share"]) <= 1.0:
        raise ValueError(f"games.elite_bonus.share {e['share']}: from 0 to 1")
    return e


def game_elite_bonus(ec: dict, rng) -> float:
    """The elite bonus of one training game (games.elite_bonus, checked); no draw when it is off, so
    the games stay as they were."""
    if float(ec["amount"]) <= 0 or float(ec["share"]) <= 0:
        return 0.0
    return float(ec["amount"]) if rng.random() < float(ec["share"]) else 0.0


def game_alpha(ac: dict, alpha: float, from_bank: bool, rng) -> float:
    """The enemy strength of a training game while the schedule is at alpha (games.alpha, checked):
    1 for an anchor, else alpha, or with spread an even draw from [alpha - spread, alpha]."""
    if alpha >= 1.0:
        return 1.0
    share = ac["anchor_share"] if not from_bank or ac["bank_anchor_share"] is None else ac["bank_anchor_share"]
    if rng.random() < float(share):
        return 1.0
    spread = float(ac["spread"])
    return max(0.0, alpha - spread * rng.random()) if spread > 0 else alpha


def alpha_key(alpha: float) -> str:
    """The key of an alpha in the workers' counts per alpha."""
    return f"{alpha:.3f}"


def make_brancher(gs: dict, rng):
    """A worker's Brancher from games.branch (None with share 0, and then rng is not touched);
    ValueError for settings it cannot use."""
    from stsbot.strategy.branch import PICKS, Brancher
    b = gs["branch"]
    share, independent = float(b["share"]), float(b["independent"])
    if not (0.0 <= share <= 1.0 and 0.0 <= independent <= 1.0):
        raise ValueError(f"share {share} and independent {independent}: each from 0 to 1")
    acts = b["acts"] if isinstance(b["acts"], list) else [b["acts"]]
    if not acts or not set(acts) <= {1, 2, 3, 4}:
        raise ValueError(f"acts {b['acts']}: a list of acts 1-4")
    if b["pick"] not in PICKS:
        raise ValueError(f"pick {b['pick']!r}: one of {', '.join(PICKS)}")
    if int(b["alternatives"]) < 0 or int(b["max_pending"]) < 1:
        raise ValueError(f"alternatives {b['alternatives']} (0: all) and max_pending {b['max_pending']} (1 or more)")
    if share <= 0:
        return None
    return Brancher(share, acts, int(b["alternatives"]), b["pick"], independent, int(b["max_pending"]),
                    random.Random(rng.getrandbits(64)), td_samples=bool(b["td_samples"]))


def net_config(gs: dict) -> dict:
    """The strategic network's shape: games.net, with room for the hint when it is on."""
    from stsbot.strategy.hint import hint_width
    projected = bool((gs.get("hint_projection") or {}).get("draws"))
    return {**gs["net"], "hint": hint_width(bool(gs.get("hint_bosses")), projected) if gs.get("hint") else 0}


def hint_model(cfg: dict, gs: dict, device: str):
    """The hint model of a run (None when the hint is off): the frozen battle checkpoint's network."""
    if not gs.get("hint"):
        return None
    from stsbot.strategy.hint import HintModel
    from stsbot.strategy.runner import BattleEvaluator
    path = gs.get("hint_from") or (cfg.get("trainer") or {}).get("init_from")
    if not path:
        raise SystemExit("games.hint needs a battle checkpoint: games.hint_from or trainer.init_from")
    p = Path(path)
    if not p.is_absolute():
        from stsbot.train.common import REPO
        p = REPO / p
    return HintModel(BattleEvaluator(load_battle(str(p), device), device), bosses=bool(gs.get("hint_bosses")),
                     projection=gs.get("hint_projection"))


class StrategicRun:
    def __init__(self, run: Run):
        self.run = run
        self.dir = run.dir / "strategic"
        self.checkpoints = self.dir / "checkpoints"
        self.samples = self.dir / "samples"
        self.pairs = self.dir / "pairs"
        self.workers = self.dir / "workers"
        self.evals = self.dir / "evals.jsonl"
        self.log = LOGS / f"{run.name}-strategic.jsonl"
        self.train_batch = DATA / f"{run.name}-games"
        self.bank_batch = DATA / f"{run.name}-games-bank"
        self.branch_batch = DATA / f"{run.name}-games-branch"

    def latest(self) -> dict | None:
        return read_json(self.checkpoints / "latest.json")

    def eval_batch(self, step: int) -> Path:
        return DATA / f"{self.run.name}-games-{step:08d}"


def game_config(gs: dict, training: bool):
    """stsbot.strategy.play.GameConfig from the games settings; evaluation plays greedily."""
    from stsbot.battle import deep_settings
    from stsbot.strategy.play import GameConfig
    from stsbot.strategy.deckjudge import judge_settings
    from stsbot.strategy.search import search_settings
    return GameConfig(
        ascension=gs["ascension"], ascension_flags=gs["ascension_flags"],
        temperature=gs["temperature"] if training else 0.0,
        card_temperature=gs["card_temperature"] if training else None,
        path_temperature=gs["path_temperature"] if training else None,
        td_lambda=gs["td_lambda"], samples=gs["samples"], depth=gs["depth"], shop_sets=gs["shop_sets"],
        shop_items=gs["shop_items"], currency=gs["currency"], act3_no_heal=bool(gs["act3_no_heal"]),
        potions_if_won=bool(gs["potions_if_won"]),
        deep_kinds=fight_kinds(gs["deep_kinds"] if training else gs["eval"]["deep_kinds"]),
        deep=deep_settings(gs["deep_search"] if training else gs["eval"]["deep_search"]),
        deep_by_kind=deep_by_kind(gs["deep_by_kind"] if training else gs["eval"]["deep_by_kind"]),
        cost_fights=None if training or not gs["eval"].get("cost_fights") else deep_settings(gs["eval"]["cost_fights"]),
        deep_share=float(gs["deep_share"]) if training else 1.0, hint=bool(gs.get("hint")),
        search=None if training else search_settings(gs["eval"].get("search")), fights=gs.get("fights", "played"),
        judge_hp=gs.get("judge_hp", "dist"), judge_play=fight_kinds(gs.get("judge_play") or ()),
        builder=None if training else judge_settings(gs["eval"].get("builder")), tables=("runs", "rooms", "battles") if training else
        ("runs", "rooms", "battles", "decisions", "offers", "steps"))


def make_slots(n: int, gcfg, battle_eval, cfg: dict, reward: np.ndarray, seed: int, record: bool,
               battle_temperature: float) -> list:
    """n game slots, each with its NetBattle (the camp's planner and sample settings)."""
    from stsbot.battle import NetBattle
    from stsbot.strategy.play import FightEvaluator, Game
    slots = []
    for i in range(n):
        fe = FightEvaluator(battle_eval)
        nb = NetBattle(fe, planner=cfg.get("planner"), temperature=battle_temperature, seed=seed * 1000 + i,
                       record=record, decision_rate=cfg.get("decision_rate", 0.3),
                       samples_per_fight=cfg.get("samples_per_fight"), samples_share=cfg.get("samples_share"),
                       samples_max=cfg.get("samples_max"), td_lambda=cfg.get("td_lambda"))
        slots.append(Game(gcfg, nb, fe, reward, seed=seed * 1000 + i))
    return slots


class NpzShards:
    """Collects sample dicts (equal keys) and writes them as compressed .npz shards."""

    def __init__(self, directory: Path, tag: str, every_samples: int, every_s: float):
        self.dir = directory
        self.tag = tag
        self.every_samples = every_samples
        self.every_s = every_s
        self.parts: list[dict] = []
        self.count = 0
        self.seq = 0
        self.last = time.time()
        self.written = 0

    def add(self, samples: dict | None, **const):
        if samples is None:
            return
        n = len(next(iter(samples.values())))
        if n == 0:
            return
        samples = dict(samples)
        for k, v in const.items():
            samples[k] = np.full(n, v, np.int32)
        self.parts.append(samples)
        self.count += n
        if self.count >= self.every_samples or time.time() - self.last >= self.every_s:
            self.flush()

    def flush(self):
        self.last = time.time()
        if not self.parts:
            return
        keys = self.parts[0].keys()
        data = {k: np.concatenate([p[k] for p in self.parts]) for k in keys}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seq += 1
        name = f"{self.tag}-{int(time.time())}-{self.seq:06d}.npz"
        tmp = self.dir / f".{name}.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **data)
        replace_file(tmp, self.dir / name)
        self.written += self.count
        self.parts, self.count = [], 0


class TableSink:
    """RunRecorder rows of many games, written per table as numbered Parquet files (atomic)."""

    def __init__(self, batch_dir: Path, tag: str, every_games: int, every_s: float):
        self.dir = batch_dir
        self.tag = tag
        self.every_games = every_games
        self.every_s = every_s
        self.rows: dict[str, list] = {}
        self.games = 0
        self.last = time.time()
        self.seq = self._last_seq()

    def _last_seq(self) -> int:
        seqs = [p.stem.rpartition("-")[2] for p in self.dir.glob(f"runs/{self.tag}-*.parquet")]
        return max((int(s) for s in seqs if s.isdigit()), default=0)

    def add(self, rows: dict):
        for t, r in rows.items():
            if r:
                self.rows.setdefault(t, []).extend(r)
        self.games += 1
        if self.games >= self.every_games or time.time() - self.last >= self.every_s:
            self.flush()

    def flush(self):
        self.last = time.time()
        if not self.rows:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        from stsbot.schema import SCHEMAS
        self.seq += 1
        for table, rows in self.rows.items():
            d = self.dir / table
            d.mkdir(parents=True, exist_ok=True)
            name = f"{self.tag}-{self.seq:05d}.parquet"
            tmp = d / f".{name}.tmp"
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMAS[table]), tmp, compression="zstd")
            replace_file(tmp, d / name)
        self.rows, self.games = {}, 0


def battle_checkpoint(run: Run, cfg: dict) -> dict | None:
    """The battle checkpoint the games play with: the run's newest, or the frozen one it started from."""
    latest = run.latest()
    if latest:
        return latest
    start = (cfg.get("trainer") or {}).get("init_from")
    if not start:
        return None
    p = Path(start)
    if not p.is_absolute():
        from stsbot.train.common import REPO
        p = REPO / p
    return {"step": 0, "path": str(p), "beta": 0.0, "frozen": True}


def load_battle(path: str | None, device: str):
    """The battle network of a checkpoint file (None: the hand-made heuristic)."""
    if not path:
        return None
    from stsbot.battle import LAYOUT
    from stsbot.nn.battle_net import load_checkpoint
    net, _ = load_checkpoint(path, LAYOUT, device)
    return net


def load_strategic(path: str | None, device: str, hint: int | None = None):
    """The strategic network of a checkpoint file; hint: widen its hint input to this length (the new
    inputs with zero weights, stsbot.nn.strategic_net.widen_hint)."""
    if not path:
        return None
    from stsbot.nn.strategic_net import load_checkpoint
    from stsbot.strategy.encode import LAYOUT
    net, _ = load_checkpoint(path, LAYOUT, device, hint=hint)
    return net
