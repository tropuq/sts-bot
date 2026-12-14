"""Act 4 from human runs' act 4 start (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11; the user's request of
2026-11-16 08:25): a test of the learnt W_4 and of our bot on decks people built (h4a); since the user's decision of
2026-11-16 12:56 also starting points of learning (scripts/dump77.py sample): only the deck at the start, its result by
our own bots, decks changed by variants, a part held out for tests.

    python -u scripts/human_act4.py build --source data/human/top-player-runs.zip --name h4a
    python -u scripts/human_act4.py play --name h4a --cores 11 --playouts 16 --fast 16 \
        --act4-judge data/judge/j4d/judge.pt [--judge-device cuda]

build reads the run files (a folder or a zip, stsbot.human_decks.iter_runs), keeps the Ironclad A20 runs that met Spire
Shield and Spear and rebuilds the state at act 4's start: the final deck and relics with act 4's changes undone (the
elite's card and relic, the shop's purchases and removals, the campfire's upgrade), the HP at the end of act 3 healed by
3/4 of what was missing (A5+'s start of an act), max HP and gold then. The run files keep no potions, so the state has
none. Runs with more than MAX_UNKNOWN cards the engine cannot play are left out, as in stsbot.human_decks.
data/act4/<name>/states.jsonl: one line per run, with the human's own results (the elite and the Heart won).

play puts each state on a frame: a generator game at act 4's start (scripts/act4_data.py's generator, its own seed), whose
deck, relics and potions are replaced (GameContext.clear_deck, remove_relic, add_relic_raw: no pickup effects, since the
run's numbers already have them; counters of COUNTER_RELICS drawn from the state's seed, Girya's lifts from the run),
then plays it as act4_data.py plays a variant: real playouts of act 4 (MCTS 1000), fast ones, act 4's policy by the act 4
judge, every fight logged. data/act4/<name>/parts/*.jsonl in act4_data.py's format (kind "human", the human's results
under "human"), so scripts/act4_value.py eval --test <name> scores the learnt W_4 on them.

ours turns our own act 4 starts into play's states (step G1 of the plan from act 4 back, PLAN.md 14.2, part 11): the
act 4 start of every act 2 or act 3 playout that reached act 4 (scripts/act3_value.py act4's lines, e.g. h25oa34 and
h35otg4), with its potions, which play puts on the frame instead of the frame's (a record with "potions"); relic counters
and bottled cards are not in such a state, so play draws them as for people's runs. A share of the starts, by a hash of
the start, goes to a separate held-out set (--test-name) for the act 4 benchmark and the networks' calibration.

    python -u scripts/human_act4.py ours --data h25oa34,h35otg4 --name o4a --test-name o4at

play --branch4 (option sets of act 4's decisions, step A4.6, the user's decision of 2026-11-23 17:22; PLAN.md 14.2, part
11): in the given share of the base variant's first playouts the value policy keeps the state before the campfire (rest),
the shop's first purchase (shop) and the elite's rewards (rewards); after the playout every option there (the campfire's,
smithing and the like once with the policy's best card and with --branch-smiths - 1 cards drawn at random; each purchase,
the removal and leaving; each card of the reward and the skip, after its gold and relic; at most --branch-max, the
policy's own choice always among them) plays the rest of the game on --branch-seeds seeds shared by the decision's
options, so that the states after every option get real, paired outcomes: data free of the choice's bias for the
networks of the next point, and a measure of how much the policy loses at each decision. A line then has branch4:
{kind: {point, seeds, chosen (the main line's action bits), state (before the decision), options: [{j, steps (action
bits, "free": the rewards' gold, relics and keys first), best (the policy's pick among a card select's), v (the policy's
value of the state after it), label, state (after it), out ([beat the Heart, elite, Heart] per seed), trace (the value
policy's points per seed), seconds}]}}.

The run files are other players' data: they and everything built from them stay in data/ (ignored by git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "data" / "act4"
FRAME_SEED0 = 3900001  # the frames' generator seeds: FRAME_SEED0 + the state's index, + 1 000 000 per retry
OURS_FRAME_SEED0 = 20900001  # the same for our own act 4 starts (ours), clear of people's frames
BASE_POTION_SLOTS = 2  # A11+
# a start with more relics is left out of play: a run past every relic pool (85 relics with Circlets, 2026-11-16) crashes
# the engine in its fights, and no game of ours gets near it
MAX_PLAY_RELICS = 40
SHIELD_SPEAR, HEART = "Shield and Spear", "The Heart"


def act4_start(run: dict, unknown: Counter) -> dict | None:
    """The state at act 4's start of one run file, or None (not an Ironclad A20 run that met the elite, or unreadable)."""
    if run.get("ascension_level") != 20 or not run.get("is_ascension_mode", True):
        return None
    rec = rebuild(run, unknown)
    return rec if rec is not None and rec["floor_elite"] is not None else None


def category(run: dict, fs: int | None) -> str:
    """Where a run ended: heart_won, heart_lost, elite_lost, act4_other (act 4 met, ended elsewhere or abandoned there),
    no_keys (act 3's boss beaten without the three keys: the run ends as a victory), died_act1..3, abandoned."""
    killed = run.get("killed_by")
    if fs is not None:
        if run.get("victory"):
            return "heart_won"
        return {SHIELD_SPEAR: "elite_lost", HEART: "heart_lost"}.get(killed, "act4_other")
    if run.get("victory"):
        return "no_keys"
    if not killed:
        return "abandoned"
    f = int(run.get("floor_reached") or 0)
    return "died_act1" if f <= 17 else "died_act2" if f <= 34 else "died_act3"


def rebuild(run: dict, unknown: Counter, source: str = "run", bottle_any: bool = False,
            max_unknown_relics: int | None = None) -> dict | None:
    """A starting point of act 4 from one Ironclad run file of any ascension and outcome (the user's decision of
    2026-11-16 12:56: people's decks as starting points of learning, results by our bots), or None (another character,
    a daily, endless or custom run, unreadable, more than MAX_UNKNOWN cards or max_unknown_relics relics the engine does
    not know).

    A run that met act 4's elite gives its state at act 4's start (act 4's changes undone; the HP at the end of act 3
    healed by 3/4 of what was missing); any other run gives the deck and relics it ended with and hp None (the frame's
    share of max HP, transplant). Below A10 Ascender's Bane is added: A10+ runs start with it. bottle_any: a bottle whose
    card the run file does not name stays, its card None (transplant bottles a random card of its type); else it is
    left out, as for h4a."""
    from stsbot import human_decks as H
    if run.get("character_chosen") != "IRONCLAD":
        return None
    if run.get("is_daily") or run.get("is_endless") or run.get("is_trial"):
        return None
    asc = int(run.get("ascension_level") or 0) if run.get("is_ascension_mode", True) else 0
    fs = next((int(d["floor"]) for d in run.get("damage_taken") or []
               if isinstance(d, dict) and d.get("enemies") == SHIELD_SPEAR and "floor" in d), None)
    hp, mx, gold = run.get("current_hp_per_floor") or [], run.get("max_hp_per_floor") or [], run.get("gold_per_floor") or []
    if fs is not None:
        rest, last = fs - 2, fs - 3  # act 4: the campfire (fs - 2), the shop (fs - 1), the elite (fs), the Heart
        if last < 1 or last - 1 >= min(len(hp), len(mx), len(gold)):
            return None
    else:
        rest, last = 10 ** 6, None  # nothing to undo: the deck the run ended with
        if not mx or not isinstance(run.get("master_deck"), list):
            return None
    cards, relic_map = H.name_maps()
    deck, relics = list(run.get("master_deck") or []), list(run.get("relics") or [])

    def drop_card(name: str):
        same = [i for i, d in enumerate(deck) if d == name] or \
               [i for i, d in enumerate(deck) if H.split_card(d)[0] == H.split_card(name)[0]]
        if same:
            del deck[same[-1]]

    for c in run.get("card_choices") or []:  # the elite's card (nothing after it but the Heart)
        if H._floor(c) >= rest and c.get("picked") not in (None, "SKIP", "Singing Bowl"):
            drop_card(c["picked"])
    for r in run.get("relics_obtained") or []:  # the elite's relic
        if H._floor(r) >= rest and r.get("key") in relics:
            relics.remove(r["key"])
    for name, f in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or []):
        if int(f) >= rest:
            if name in relics:
                relics.remove(name)
            else:
                drop_card(name)  # a potion matches no card
    for name, f in zip(run.get("items_purged") or [], run.get("items_purged_floors") or []):
        if int(f) >= rest:
            deck.append(name)
    for c in run.get("campfire_choices") or []:
        if H._floor(c) >= rest and c.get("key") == "SMITH" and c.get("data"):
            base = H.split_card(c["data"])[0]
            up = [i for i, d in enumerate(deck) if H.split_card(d)[0] == base and H.split_card(d)[1] > 0]
            if up:
                b, u = H.split_card(deck[up[-1]])
                deck[up[-1]] = f"{b}+{u - 1}" if u > 1 else b
    rec_deck, n_unknown = [], 0
    for s in deck:
        base, ups = H.split_card(s)
        name = cards.get(base) if base in H.IRONCLAD_CARDS else None
        if name is None:
            unknown["card " + base] += 1
            n_unknown += 1
            continue
        rec_deck.append([name, ups])
    if n_unknown > H.MAX_UNKNOWN or not rec_deck:
        return None
    bane = cards.get("AscendersBane")
    if asc < 10 and bane and not any(c[0] == bane for c in rec_deck):
        rec_deck.append([bane, 0])
    rec_relics, bottled, n_unknown_relics = [], {}, 0
    stats = run.get("relic_stats") if isinstance(run.get("relic_stats"), dict) else {}
    for r in relics:
        name = relic_map.get(H._norm(r)) if isinstance(r, str) else None
        if name is None:
            unknown["relic " + str(r)] += 1
            n_unknown_relics += 1
        elif name in H.BOTTLES:
            inside = stats.get(r)
            card = cards.get(H.split_card(inside)[0]) if isinstance(inside, str) else None
            if card is None and not bottle_any:
                unknown["bottle without its card"] += 1
            elif name not in rec_relics:
                rec_relics.append(name)
                bottled[name] = card
        elif name not in H.DROP_RELICS and name not in rec_relics:
            rec_relics.append(name)
    if max_unknown_relics is not None and n_unknown_relics > max_unknown_relics:
        return None
    values = {}
    if "GIRYA" in rec_relics:
        values["GIRYA"] = min(3, sum(1 for c in run.get("campfire_choices") or []
                                     if c.get("key") == "LIFT" and H._floor(c) < rest))
    key = H.run_key(source, run)
    if fs is not None:
        end_hp, max_hp = int(hp[last - 1]), int(mx[last - 1])
        hp_now, gold_now = min(max_hp, end_hp + round(0.75 * (max_hp - end_hp))), int(gold[last - 1])
    else:
        max_hp, hp_now = int(mx[-1]), None
        gold_now = int(run["gold"]) if isinstance(run.get("gold"), (int, float)) else int(gold[-1]) if gold else 0
    if max_hp < 1:
        return None
    return {"id": key, "split": H.split_of(key), "deck": rec_deck, "relics": rec_relics, "relic_values": values,
            "bottled": bottled, "max_hp": max_hp, "hp": hp_now, "gold": max(0, gold_now),
            "won_elite": (run.get("killed_by") != SHIELD_SPEAR) if fs is not None else None,
            "won_heart": bool(run.get("victory")) and fs is not None, "floor_elite": fs,
            "build_version": run.get("build_version"), "cat": category(run, fs), "asc": asc,
            "floor_reached": int(run.get("floor_reached") or 0)}


def cmd_build(a):
    from stsbot import human_decks as H
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    unknown, recs = Counter(), []
    for src in a.source.split(","):
        for run in H.iter_runs(Path(src)):
            rec = act4_start(run, unknown)
            if rec is not None:
                recs.append(rec)
    seen, kept = set(), []
    for r in recs:
        if r["id"] not in seen:
            seen.add(r["id"])
            kept.append(r)
    for i, r in enumerate(kept):
        r["frame_seed"] = FRAME_SEED0 + i
    with open(out / "states.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"{len(kept)} act 4 starts -> {out / 'states.jsonl'}; elite won {sum(r['won_elite'] for r in kept)}, Heart won "
          f"{sum(r['won_heart'] for r in kept)}; unknown: {dict(unknown.most_common(8))}", flush=True)


BOTTLE_TYPES = {"BOTTLED_FLAME": "ATTACK", "BOTTLED_LIGHTNING": "SKILL", "BOTTLED_TORNADO": "POWER"}


def transplant(gc, rec: dict, rng: random.Random, keep_potions: bool = False):
    """The frame game takes the run's state: relics and potions out, the deck, then the relics without pickup effects,
    bottles, counters, HP, max HP and gold. keep_potions: the frame's potions stay (people's starting points of learning:
    the run files keep no potions, the frame's are a generator game's at act 4's start), except with Sozu and beyond the
    slots. A state without HP (a run that ended outside act 4) gets the frame's share of max HP; a bottle without its card
    gets a random card of its type (none: the bottle goes)."""
    import slaythespire as sts

    from stsbot import human_decks as H
    share = gc.cur_hp / max(1, gc.max_hp)
    slots = BASE_POTION_SLOTS + (2 if "POTION_BELT" in rec["relics"] else 0)
    for r in list(gc.relics):
        gc.remove_relic(r.id)
    for i, p in enumerate(gc.potion_slots):
        if p != sts.Potion.EMPTY_POTION_SLOT and (not keep_potions or "SOZU" in rec["relics"] or i >= slots):
            gc.discard_potion(i)
    gc.clear_deck()
    misc_map = {int(idx): int(m) for idx, m in (rec.get("card_misc") or ())}
    for i, (name, ups) in enumerate(rec["deck"]):  # before the relics: no egg, Omamori or Darkstone acts on them
        card = sts.Card(getattr(sts.CardId, name), int(ups))
        if i in misc_map:
            card.misc = misc_map[i]
        gc.obtain_card(card)
    rvals = rec.get("relic_values") or {}
    for name in rec["relics"]:
        rid = getattr(sts.RelicId, name)
        value = rvals.get(name, rng.randrange(H.COUNTER_RELICS[name]) if name in H.COUNTER_RELICS else 0)
        gc.add_relic_raw(rid, int(value))
        if name in rvals and hasattr(gc, "set_relic_data"):
            gc.set_relic_data(rid, int(value))
    for relic, card in (rec.get("bottled") or {}).items():
        if card is None:
            kind = getattr(sts.CardType, BOTTLE_TYPES[relic])
            options = [i for i, c in enumerate(gc.deck) if c.type == kind]
            idx = rng.choice(options) if options else None
        else:
            idx = next((i for i, c in enumerate(gc.deck) if c.id.name == card), None)
        if idx is not None:
            gc.bottle_card(idx)
        elif card is None:
            gc.remove_relic(getattr(sts.RelicId, relic))
    gc.potion_capacity = slots
    gc.max_hp = int(rec["max_hp"])
    hp = rec["hp"] if rec.get("hp") is not None else round(share * int(rec["max_hp"]))
    gc.cur_hp = max(1, min(int(hp), int(rec["max_hp"])))
    gc.gold = int(rec["gold"])


def own_potions(gc, rec: dict):
    """Our own start (a record with "potions", ours): its potions instead of the frame's. People's records unchanged."""
    import slaythespire as sts
    if rec.get("potions") is None:
        return
    for i, p in enumerate(gc.potion_slots):
        if p != sts.Potion.EMPTY_POTION_SLOT:
            gc.discard_potion(i)
    for name in rec["potions"]:
        gc.obtain_potion(getattr(sts.Potion, name))


def setup(judge_path, act4_judge, judge_device, bot="tm", climb_net="", tm_name="tm", value_policy="",
          value_tau=0.3, cost_fights="", danger_fights="", potion_price="", price_weights=""):
    import act4_data as D
    return D.setup(judge_path, True, bot, act4_judge, judge_device, climb_net, value_policy, value_tau, tm_name=tm_name,
                   cost_fights=cost_fights, danger_fights=danger_fights, potion_price=potion_price,
                   price_weights=price_weights)


def _specs(item, s0, judge, rng, climb_value) -> list:
    """The variants of a starting point, as scripts/act4_data.py makes them from a generator game's: the state itself,
    --twins twins, --climbs climbs (each with --climb-twins twins of its own); people's decks may be changed (the user's
    decision of 2026-11-16 12:56)."""
    from act4_data import PERTURB
    from stsbot.strategy import variants as V
    specs = [("base", [], None)]
    specs += [("twin", V.twin(s0, rng, rng.randint(1, 4)), None) for _ in range(item.get("twins", 0))]
    for _ in range(item.get("climbs", 0)):
        ops, path = V.climb(judge, s0, rng, steps=rng.randint(*item["climb_steps"]), value=climb_value)
        ops = ops + V.twin(V.after(s0, ops), rng, rng.randint(0, 2), PERTURB)
        path = [round(x, 7) for x in path]
        specs.append(("climb", ops, path))
        for _ in range(item.get("climb_twins", 0)):
            specs.append(("climb_twin", ops + V.twin(V.after(s0, ops), rng, rng.randint(1, 3)), path))
    # after the others, so that they stay as without them: twins whose one change is the gold (the value of gold for
    # these decks, which W_4 underrated on strong decks; PLAN.md 14.2, part 11, 2026-11-17 13:33)
    specs += [("twin", V.twin(s0, rng, 1, {"gold": 1.0}), None) for _ in range(item.get("gold_twins", 0))]
    # then twins whose one change is of one kind, each change different within a kind (a pair test of campfire-like
    # changes, e.g. the HP or one upgrade; PLAN.md 14.2, part 11, 2026-11-17 15:58)
    hp_range = item.get("hp_range")
    potion_pool = item.get("potion_pool") or None
    for kind, n in (item.get("kind_twins") or {}).items():
        seen = []
        fx = {"potions": potion_pool} if kind == "potion" and potion_pool else None
        for _ in range(n):
            for _ in range(10):
                # --hp-range: the HP twin's share of max HP from a wider range than variants.HP_RANGE (a causal HP
                # effect for W_4, the user's decision of 2026-11-18 10:23)
                ops = ([("hp", round(rng.uniform(*hp_range), 3))] if kind == "hp" and hp_range
                       else V.twin(s0, rng, 1, {kind: 1.0}, fx=fx))
                if ops not in seen:
                    break
            if ops and ops not in seen:
                seen.append(ops)
                specs.append(("twin", ops, None))
    return specs


KINDS4 = ("rest", "shop", "rewards")  # stsbot.strategy.value_policy.KEEP's kinds, in act 4's order


def _game4(team, gc, seed: int, tag: str, state: dict):
    """One option's game on one seed as a task of the piece's team: [result, trace], both None when the game failed."""
    import act4_data as D
    from stsbot import spread

    def play(ctx):
        from stsbot.train.game_common import fight_kinds
        slot, judge = ctx["slot"], ctx["act4_judge"]
        slot.fight_judge, slot.value_policy = judge, ctx["value_policy"]
        slot.cfg.gust, slot.cfg.win_play = D.ACT4_TASTE, fight_kinds(D.PLAY)
        slot.cfg.deep_by_kind = ctx["tm_deep"] if ctx["bot"] != "mcts1000" else {}
        slot.value_policy.reset()
        x = D.play_games(slot, ctx, [(seed, gc)], tag)[0]
        if x is None or x.error:
            return [None, None]
        elite, heart = D.act4_fights(x, judge)
        return [[1 if x.won else 0, elite, heart], x.points]
    return team.submit(f"{tag}|{spread.digest(state, seed)}", play, cache=True)


def branches4(slot, ctx, snaps: dict, seed: int, v: int, item: dict, judge, team=None) -> dict:
    """Every option of the kept act 4 decisions (snaps: ValuePolicy.stop_capture) played to the game's end, each on
    --branch-seeds seeds shared by the decision's options."""
    import numpy as np
    import slaythespire as sts

    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy import value_policy as VP
    from stsbot.strategy.options import mix
    team = team or spread.alone()
    policy = slot.value_policy
    out = {}
    for kind in KINDS4:
        snap = snaps.get(kind)
        if snap is None:
            continue
        g, point = snap["gc"], snap["point"]
        brng = random.Random(mix(mix(seed, 0xB4C), v * 10 + KINDS4.index(kind)))
        opts = policy.branch_options(g, kind, point, int(item.get("branch_smiths", 3)), brng)
        if len(opts) < 2:
            continue
        cap = int(item.get("branch_max", 8))
        if len(opts) > cap:  # the policy's own choice always among them, the rest drawn
            own = int(np.argmax([o["v"] for o in opts]))
            rest = brng.sample([i for i in range(len(opts)) if i != own], cap - 1)
            opts = [opts[i] for i in sorted([own] + rest)]
        sb = mix(mix(seed, 0xB4A), v * 10 + KINDS4.index(kind))
        seeds = [sb] + [mix(sb, n) for n in range(1, max(1, int(item.get("branch_seeds", 1))))]
        rows, sets = [], []
        for j, o in enumerate(opts):
            live, st, label = [], None, []
            for n, s in enumerate(seeds):
                c = sts.bot.resampled_copy(g, s)
                ok = True
                for step in o["steps"]:
                    if step == "free":
                        VP.take_free(c)
                        continue
                    a = sts.GameAction(int(step))
                    if not a.isValidAction(c):
                        ok = False
                        break
                    if n == 0:
                        label.append(a.getDesc(c).strip())
                    a.execute(c)
                if not ok:
                    break
                if st is None:
                    st = B.state(c, "act4")
                live.append(c)
            if not ok or st is None:
                continue
            sets.append((j, o, label, st, [_game4(team, c, x, f"h4b:{seed}:{v}:{kind}:{j}:{n}", st)
                                           for n, (x, c) in enumerate(zip(seeds, live))]))
        for j, o, label, st, its in sets:
            got = [team.get(t, ctx) for t in its]
            rows.append({"j": j, "steps": o["steps"], "best": o["best"], "v": o["v"], "label": " / ".join(label),
                         "state": st, "out": [x[0] for x in got], "trace": [x[1] for x in got],
                         "seconds": round(sum(t.seconds for t in its), 1)})
        if len(rows) >= 2:
            out[kind] = {"point": point, "seeds": seeds, "chosen": snap["chosen"], "state": B.state(g, "act4"),
                         "options": rows}
    return out


def _variant(ctx, team, base, rec, seed: int, v: int, kind: str, ops: list, path, human: dict, item: dict):
    """One variant of a start at act 4: its playouts and, with --branch4, its option sets. Returns [its line, its logged
    fights]. A task of the piece's team (stsbot/spread.py)."""
    import numpy as np
    import slaythespire as sts

    import act4_data as D
    from stsbot.strategy import boss_step
    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    from stsbot.train.game_common import fight_kinds
    from stsbot.train.real_builder import fight_log_lines
    slot, judge, logged = ctx["slot"], ctx["act4_judge"], []
    slot.fight_judge = judge
    slot.cfg.gust, slot.cfg.win_play = D.ACT4_TASTE, fight_kinds(D.PLAY)
    slot.value_policy = ctx.get("value_policy")  # None: act 4's taste decides, as before
    vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xA41), v)) if v else base
    made = V.apply(vgc, ops) if ops else 0
    state = B.state(vgc, "act4")
    w4 = float(boss_step.values_w4(judge, [state])[0])
    fast, fast_f = [], []
    if item["fast"]:
        slot.cfg.win_play = ()
        starts = [(mix(seed, 0xA42), sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA43), k)))
                  for k in range(item["fast"])]
        for r in D.play_games(slot, ctx, starts, f"h4f:{seed}:{v}"):
            if r is not None and not r.error:
                ps = [float(f[7]) for f in r.fights if f[6] == "judge" and f[7] is not None]
                fast.append(round(float(np.prod(ps)) if r.won and ps else 0.0, 7))
                fast_f.append([round(x, 7) for x in ps] if r.won else [])
        slot.cfg.win_play = fight_kinds(D.PLAY)
    # the same playout seeds for every variant of a starting point (and both bots): paired differences
    tm = ctx.get("tm_name", "tm")
    bots = [tm, "mcts1000"] if ctx["bot"] == "both" else ["mcts1000" if ctx["bot"] == "mcts1000" else tm]
    played, trace, misses, snaps = {}, [], 0, {}
    for bot in bots:
        slot.cfg.deep_by_kind = ctx["tm_deep"] if bot != "mcts1000" else {}
        starts = [(mix(seed, 0xA42), sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA43), k)))
                  for k in range(item["playouts"])]
        played[bot] = []
        keep = set()  # --branch4: the base variant's first playout keeps these decisions
        if item.get("branch4") and v == 0 and bot == bots[0] and slot.value_policy is not None and starts:
            krng = random.Random(mix(mix(seed, 0xB49), v))
            keep = {kd for kd in KINDS4 if krng.random() < item["branch4"].get(kd, 0.0)}
        if keep:
            slot.value_policy.start_capture(keep)
            try:
                results = D.play_games(slot, ctx, starts[:1], f"h4p:{seed}:{v}:{bot}")
            finally:
                snaps = slot.value_policy.stop_capture()
            results += D.play_games(slot, ctx, starts[1:], f"h4p:{seed}:{v}:{bot}") if starts[1:] else []
        else:
            results = D.play_games(slot, ctx, starts, f"h4p:{seed}:{v}:{bot}")
        for r in results:
            if r is None or r.error:
                continue
            elite, heart = D.act4_fights(r, judge)
            played[bot].append([1 if r.won else 0, elite, heart])
            if slot.value_policy is not None and bot == bots[0]:
                trace.append(r.points)
                misses += r.decisions.get("value_miss", 0)
            if slot.log_fights:
                logged.extend(fight_log_lines(r, seed, slot.cfg.mcts))
        if bot == bots[0] and snaps:
            slot.cfg.deep_by_kind = ctx["tm_deep"] if bot != "mcts1000" else {}
            snaps = branches4(slot, ctx, snaps, seed, v, item, judge, team)
    line = {"seed": seed, "v": v, "kind": kind if item.get("variants") else "human", "ops": [list(o) for o in ops],
            "made": made, "climb": path, "state": state, "w4": round(w4, 7), "fast": fast,
            "fast_f": fast_f, "seconds": 0.0, "bot": bots[0],
            "playouts": played[bots[0]],
            **({"playouts_mcts": played["mcts1000"]} if len(bots) > 1 else {}), "human": human,
            **({"trace": trace, "policy": ctx["value_spec"], "value_miss": misses}
            if slot.value_policy is not None else {}),
            **({"branch4": snaps} if snaps else {})}
    return [line, logged]


def work(ctx, item):
    import slaythespire as sts

    import act4_data as D
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    gen_judge, judge = ctx["gen_judge"], ctx["act4_judge"]
    lines, logged, todo = [], [], []
    try:
        for rec in item["records"]:
            if len(rec["relics"]) > MAX_PLAY_RELICS:
                continue
            frame = None
            for t in range(4):  # a frame: a generator game at act 4's start
                fseed = rec["frame_seed"] + t * 1_000_000
                slot.fight_judge, slot.value_policy = gen_judge, None  # the generator's games never see the policy
                slot.cfg.gust, slot.cfg.win_play = D.GEN_GUST, ()
                res = D.play_games(slot, ctx, [(fseed, None)], f"h4g:{fseed}", stop_at={"act4"})[0]
                if res is not None and not res.error and res.stopped == "act4" and res.stop_gc is not None:
                    frame = res.stop_gc
                    break
            if frame is None:
                continue
            seed = rec["frame_seed"]
            base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xA41), 0))
            transplant(base, rec, random.Random(mix(seed, 0xC0)), keep_potions=item.get("keep_potions", False))
            own_potions(base, rec)
            s0 = B.state(base, "act4")
            human = {k: rec.get(k) for k in ("id", "split", "won_elite", "won_heart", "floor_elite", "cat", "asc")}
            slot.fight_judge = judge
            specs = _specs(item, s0, judge, random.Random(mix(seed, 0xA4)), ctx.get("climb_value"))
            for v, (kind, ops, path) in enumerate(specs):
                todo.append((base, rec, seed, v, kind, ops, path, human))
        guard = spread.digest({k: x for k, x in item.items() if k not in ("parts", "fights")}, ctx.get("value_spec"),
                              ctx.get("bot"), ctx.get("tm_name"))
        with spread.Team(ctx, D.clone_worker, key=item["key"], guard=guard) as team:
            tasks = [team.submit(f"variant:{x[2]}:{x[3]}", lambda c, x=x: _variant(c, team, *x, item), cache=True) for x in todo]
            for t in tasks:
                line, fights = team.get(t, ctx)
                line["seconds"] = round(t.seconds + sum(o["seconds"] for b in (line.get("branch4") or {}).values()
                                                        for o in b["options"]), 1)
                lines.append(line)
                logged.extend(fights)
    finally:
        slot.fight_judge, slot.value_policy = gen_judge, None
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    if item.get("fights"):
        D._write(Path(item["fights"]) / f"{item['key']}.jsonl", logged)
    return {"states": len(lines), "playouts": sum(len(x["playouts"]) for x in lines),
            "option_sets": sum(len(x.get("branch4") or {}) for x in lines),
            "option_playouts": sum(len([y for y in o["out"] if y is not None]) for x in lines
                                   for b in (x.get("branch4") or {}).values() for o in b["options"]),
            "wins": sum(p[0] for x in lines for p in x["playouts"]),
            "human_hearts": sum(int(bool((x.get("human") or {}).get("won_heart"))) for x in lines),
            "expected": round(sum(x["w4"] * len(x["playouts"]) for x in lines), 3)}


def cmd_ours(a):
    """Our own act 4 starts (scripts/act3_value.py act4's lines in data/act4/<data>/parts) as play's states: the
    training part in data/act4/<name>/states.jsonl, the held-out part (--test-share of the starts, by a hash of the
    start's set, part, seed and variant) in data/act4/<test-name>/states.jsonl."""
    from stsbot import human_decks as H
    train, test = [], []
    for name in a.data.split(","):
        for part in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(part, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    st = x.get("state")
                    if not st or st.get("potions") is None or len(st["relics"]) > MAX_PLAY_RELICS:
                        continue
                    key = f"{name}:{part.stem}:{x['seed']}:{x['v']}"
                    h = int(hashlib.sha1(key.encode()).hexdigest()[:12], 16) % 10000
                    won = (x.get("playouts") or [[0]])[0]
                    rec = {"id": key, "split": "test" if h < a.test_share * 10000 else "train", "deck": st["deck"],
                           "relics": st["relics"], "relic_values": dict(st.get("relic_values") or {}),
                           **({"card_misc": list(st["card_misc"])} if st.get("card_misc") else {}),
                           "bottled": {r: None for r in st["relics"] if r in H.BOTTLES}, "max_hp": int(st["max_hp"]),
                           "hp": int(st["hp"]), "gold": int(st["gold"]), "potions": list(st["potions"]),
                           "won_elite": None, "won_heart": int(bool(won[0])) if won else 0, "floor_elite": None,
                           "cat": "ours", "asc": 20, "source": name}
                    (test if rec["split"] == "test" else train).append(rec)
    for out_name, recs, base in ((a.name, train, OURS_FRAME_SEED0), (a.test_name, test, OURS_FRAME_SEED0 + 500000)):
        if not out_name:
            continue
        out = OUT / out_name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "states.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(recs):
                r["frame_seed"] = base + i
                f.write(json.dumps(r) + "\n")
        print(f"{len(recs)} of our act 4 starts -> {out / 'states.jsonl'}; Heart in their own playout "
              f"{sum(r['won_heart'] for r in recs) / max(1, len(recs)):.3f}", flush=True)


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    st_path = Path(a.states.replace("\\", "/")) if getattr(a, "states", "") else (out / "states.jsonl")
    recs = [json.loads(x) for x in open(st_path, encoding="utf-8") if x.strip()]
    if a.limit:
        recs = recs[:a.limit]
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    kind_twins = {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)}
    VV = __import__("stsbot.strategy.variants", fromlist=["TWIN_KINDS"])
    unknown = set(kind_twins) - set(VV.TWIN_KINDS) - set(VV.POTION_TWINS) - set(VV.COUNTER_TWINS)
    if unknown:
        raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)}")
    potion_pool = [x.strip() for x in a.potion_pool.split(",") if x.strip()]
    unknown_pots = set(potion_pool) - set(VV.POTIONS)
    if unknown_pots:
        raise SystemExit(f"--potion-pool: unknown potions {sorted(unknown_pots)}")
    var = {"twins": a.twins, "climbs": a.climbs, "climb_twins": a.climb_twins, "gold_twins": a.gold_twins,
           "kind_twins": kind_twins, "climb_steps": [int(x) for x in a.climb_steps.split("-")],
           "variants": bool(a.twins or a.climbs or a.gold_twins or kind_twins),
           "keep_potions": a.keep_potions,
           **({"potion_pool": potion_pool} if potion_pool else {}),
           **({"hp_range": [float(x) for x in a.hp_range.split("-")]} if a.hp_range else {})}
    if a.branch4:
        branch4 = {k: float(x) for k, x in (y.split("=") for y in a.branch4.split(",") if y)}
        if set(branch4) - set(KINDS4) or not a.value_policy or a.value_policy == "random":
            raise SystemExit(f"--branch4: kinds of {KINDS4}, and a --value-policy with networks")
        var.update({"branch4": branch4, "branch_seeds": a.branch_seeds, "branch_max": a.branch_max,
                    "branch_smiths": a.branch_smiths})
    # --range: only starts lo..hi-1, with the piece keys of a full run, so one sample split over machines merges by
    # copying the parts together
    lo, hi = (int(x) for x in a.range.split("-")) if a.range else (0, len(recs))
    hi = min(hi, len(recs))
    items = [{"key": f"r{i:05d}", "records": recs[i:min(i + a.per_piece, hi)], "parts": str(parts),
              "playouts": a.playouts, "fast": a.fast, "fights": str(out / "fights"), **var}
             for i in range(lo, hi, a.per_piece)]
    (out / "config.json").write_text(json.dumps({k: v for k, v in vars(a).items() if k != "func"}, indent=1),
                                     encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        sets = sum(r.get("option_sets", 0) for r in res)
        return (f"{sum(r['states'] for r in res)} states, {sum(r['playouts'] for r in res)} playouts: "
                f"{sum(r['wins'] for r in res)} Hearts won (the computed W_4 expected {sum(r['expected'] for r in res):.1f}); "
                f"the humans won {sum(r['human_hearts'] for r in res)} of those Hearts"
                + (f"; {sets} option sets, {sum(r.get('option_playouts', 0) for r in res)} option playouts" if sets else ""))

    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, a.act4_judge, a.judge_device, a.bot, a.climb_net, a.tm_name, a.value_policy,
                            a.value_tau, a.cost_fights, a.danger_fights, a.potion_price, a.price_weights),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} human act 4")
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", required=True, help="run files: folders or zips, comma-separated")
    b.add_argument("--name", required=True)
    b.set_defaults(func=cmd_build)
    o = sub.add_parser("ours", help="our own act 4 starts (act3_value.py act4's lines) as play's states")
    o.add_argument("--data", required=True, help="sets in data/act4, comma-separated (e.g. h25oa34,h35otg4)")
    o.add_argument("--name", required=True, help="the training part's set")
    o.add_argument("--test-name", default="", help="the held-out part's set (empty: not written)")
    o.add_argument("--test-share", type=float, default=0.16)
    o.set_defaults(func=cmd_ours)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--states", default="", help="optional explicit path to a states .jsonl file (default data/act4/<name>/states.jsonl)")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--per-piece", type=int, default=2)
    p.add_argument("--playouts", type=int, default=16)
    p.add_argument("--fast", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="only the first N states (a test)")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"),
                   help="the frames' generator judge (acts 1-3)")
    p.add_argument("--act4-judge", default="", help="act 4's judge (its policy, the computed W_4, fast playouts)")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast", "both"),
                   help="the bot of act 4's fights (scripts/act4_data.py --bot; both: --tm-name's in playouts, MCTS "
                        "1000's in playouts_mcts, on the same seeds)")
    p.add_argument("--tm-name", default="tm", help="the version of tm of --bot tm and --bot both")
    p.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    p.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    p.add_argument("--potion-price", default="", help="tm's potion price times a factor in some fights, as real_builder "
                   "--potion-price, e.g. 1.5@4-elite (the potion plan's M1, PLAN.md 14.2, part 11)")
    p.add_argument("--price-weights", default="", help="CR1, as real_builder --price-weights (e.g. potions): each fight's "
                   "tm weights from the value policy's prices; in act 4 the elite's potions by the Heart's network")
    p.add_argument("--value-policy", default="", help="act 4's decisions by learnt values, as scripts/act4_data.py "
                   "--value-policy (\"shop=..;elite=..;heart=..\"); records then carry trace, policy and value_miss. "
                   "Default: act 4's taste")
    p.add_argument("--value-tau", type=float, default=0.3, help="the policy's softmax temperature over its logits (0: "
                   "the best option)")
    p.add_argument("--twins", type=int, default=0, help="twins of each starting point (scripts/act4_data.py)")
    p.add_argument("--climbs", type=int, default=0, help="climbs from each starting point (scripts/act4_data.py)")
    p.add_argument("--climb-twins", type=int, default=0, help="twins of each climbed deck")
    p.add_argument("--gold-twins", type=int, default=0, help="twins of each starting point whose one change is the "
                   "gold (0-700), made after all other variants")
    p.add_argument("--kind-twins", default="", help="twins whose one change is of one kind, e.g. hp=1,upgrade=2 (kinds of "
                   "stsbot/strategy/variants.py TWIN_KINDS, and unpotion: one held potion taken away; changes differ "
                   "within a kind), made after all other variants")
    p.add_argument("--hp-range", default="", help="the HP twins' (--kind-twins hp) share of max HP, lo-hi (default "
                   "variants.HP_RANGE, 0.75-1: act 4's usual start), e.g. 0.3-1")
    p.add_argument("--range", default="", help="only starts lo..hi-1 (\"lo-hi\"), the same piece keys as a full run")
    p.add_argument("--climb-steps", default="3-16")
    p.add_argument("--climb-net", default="", help="learnt W_4 networks that pick the climbs (scripts/act4_data.py)")
    p.add_argument("--branch4", default="", help="option sets of act 4's decisions (with a --value-policy): kind=share of "
                   "the base variant's first playouts that keep one, e.g. rest=1,shop=0.5,rewards=0.5 (rest: the "
                   "campfire; shop: the shop's first purchase; rewards: the elite's card)")
    p.add_argument("--branch-seeds", type=int, default=1, help="seeds shared by a kept decision's options: each option "
                   "plays the rest of the game once on each")
    p.add_argument("--branch-max", type=int, default=8, help="options of one decision at most (the policy's own choice "
                   "always among them, the others drawn)")
    p.add_argument("--branch-smiths", type=int, default=3, help="card picks of an option that opens a card select: the "
                   "policy's best and up to N - 1 others drawn at random")
    p.add_argument("--keep-potions", action="store_true",
                   help="the frame's potions stay (people's starting points of learning: run files keep no potions)")
    p.add_argument("--potion-pool", default="",
                   help="comma-separated potion names to draw from for kind-twins potion=... (default: all variants.POTIONS)")
    p.set_defaults(func=cmd_play)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
