"""The learned deck builder's network in real games (PLAN.md 14.2, "Pełne gry z siecią budowniczego").

The network (stsbot.strategy.builder) learned in a small game without the map: V(the deck and relics after a
choice, the act, what is left of it). With GameConfig.deck_net it makes the decisions of the kinds in
GameConfig.deck_net_kinds in a full game where Ziegler's network makes the others (stsbot.strategy.ziegler):

  - "cards": which card of a card reward to take, or none (the boss's rares too),
  - "card_select": which card to upgrade or remove, once another bot has decided to do that,
  - "boss_relic": which boss relic to take,
  - "shop": what to buy of the shop's cards, relics and removal, or nothing; a removal is worth the best card to remove,
    and the card itself is then a "card_select". Potions and leaving stay with the other bot. A relic its small game never
    had (builder.known_relics: Prismatic Shard, Cauldron, Dolly's Mirror without dollys_mirror) is not bought: its value
    would be noise. With dollys_mirror the copy of Dolly's Mirror (a "duplicate" card select) is the network's too,
  - with a network of the map world (cfg["map"], PLAN.md 14.2, "Ścieżka w małej grze") also "path": the next room of the map,
    each candidate valued by its room sequences as in HeartEpisode.map_choose (one head picks a node's best sequence, the
    other values it); without the emerald key in act 3 only nodes on the way to the burning elite; and "rest": rest or smith
    at a campfire (other campfire options stay with the other bot, and so does act 3 without the ruby key for a network
    without keys). The other decisions of such a network see the planned path (the play loop's context: the fights of the
    act behind, the plan; use()). A network with keys (cfg["keys"]) also chooses recall, the ruby key, and a chest's
    sapphire key; at their last chance in act 3 (the campfire row before the boss, the chest row) it takes them, as its
    small game does by itself (last_key()).

Every option is executed on an honest copy of the game and the deck after it is valued, so whatever the
engine does with an option (Singing Bowl's max HP, Ceramic Fish's gold, a card a relic upgrades) is in it.
Not taking a card leaves the deck as it is. Fair play: an option's result comes from the copy's new seed,
and the input holds only what the player sees.

A real game has no exact "what is left of the act": a decision there gets the counts the small game was
given per act (the checkpoint's world), times the share of the act's floors still ahead. Out of what the
network knows that is an estimate: its decisions outside the small game's world (other rarities of offers, a
Neow start, an act 4) are the test's subject, not a promise. An upgrade or removal the small game offers
with "none" has no such option here: the screen asks for a card.

One network per process (or several deciding together, DeckEnsemble), shared by every game slot. decide() runs in the game runner's own thread and its
calls are not batched: a game has few such decisions, and a call on the CPU costs milliseconds.
"""
from __future__ import annotations

import threading

import numpy as np
import slaythespire as sts

from stsbot.strategy.builder import (ASC_LEVELS, BOSS, BOSS_FLOOR, BOSSES, ELITE_FLOOR, FIGHT_FLOOR, HP, KEYS, MAP_FLOORS, MAP_SLOTS, N_POTIONS, POTS, PRE, ROOM_TOKEN,
                                     SECOND, asc_scalars, map_key, batch, boss_acts, burning_elite, map_left, map_paths, potion_counts, wide_scalars,
                                     deck_list, events_kept, features, fight_order, boss_index, known_relics, load_builder, make_net,
                                     MID_FLOOR, judge_scalars, map_ahead, map_reach, tree_counts, tree_scalars)
from stsbot.strategy.hint import FIGHTS, HINT_SEED
from stsbot.strategy.projection import _UNREMOVABLE
from stsbot.strategy.ziegler import decision_kind

RAT = sts.RewardsActionType
KINDS = ("cards", "card_select", "boss_relic", "shop", "path", "rest", "neow", "event", "late_rest", "act4_potions",
         "early_ruby", "bandits", "mushrooms", "sphere", "shop_rest", "early_ruby_hp", "portal", "bloom")
# N5 version 3 (PLAN.md 14.2, "Trzecia analiza"; the engine's heuristic smiths above 50 HP and rests only below 15): with
# late_rest (beside rest) the network also takes the campfires it left to that heuristic, act 3's before the ruby key
# (options.rule_action still recalls at the last campfire row) and act 4's; act4_potions is a rule in
# stsbot.strategy.play: at act 4's shop, once the network leaves, the most valuable potions the gold buys; early_ruby
# (options.early_ruby) recalls at act 3's first campfire before the last row, so that the last one can rest before
# the boss (the rule of options.rule_action recalls there, where heart1's games rest: HP 0.82 against 0.77 at act 3's boss);
# bandits (options.bandits_rule) fights the Masked Bandits, whom N5 leaves to the heuristic (a copy meets a fight), which
# pays them all its gold; mushrooms and sphere likewise fight the Hypnotizing Colored Mushrooms (gold, Odd Mushroom, a
# potion and a card, against a heal with the Parasite curse) and open the Mysterious Sphere (a rare relic and gold),
# where the heuristic draws at random; shop_rest: at acts 1-3's shops, once the network leaves, a potion with 50 gold
# kept or leave (the heuristic buys the first relic it can pay and then anything); early_ruby_hp: early_ruby only at a
# campfire with at least 85% of max HP, where resting gives little.
# N5 (PLAN.md 14.2, "Trzecia analiza"): Neow and the events. Each option plays on EVENT_COPIES honest copies (their own
# seeds, the same for every option) until the event is over; an option is worth the mean of where its copies end.
EVENT_COPIES = 4
EVENT_STEPS = 40  # the most screens a copy plays to leave an event
_ROLLOUT_KINDS = ("cards", "card_select", "boss_relic")  # the network's own decisions inside an event's copy
ACT_FLOORS = 16
CHEST_ROW = 8  # the map row where every node is a chest (as MAP_FLOORS - 1 is all campfires)
_EDITS = (sts.CardSelectScreenType.UPGRADE, sts.CardSelectScreenType.REMOVE)
_COPY = sts.CardSelectScreenType.DUPLICATE

_POLICIES: dict = {}
_LOCK = threading.Lock()
_JUDGES: dict = {}  # the fight judges of judge_in networks, by (path, device): loaded once (new weights keep coming in real_builder)
ME = sts.MonsterEncounter
# N2 step c (1): the full game's boss floors (act 3's second boss one floor later, the Heart on 56) and each act's elites
JUDGE_BOSS_FLOOR = {1: 16, 2: 33, 3: 50, 4: 56}
JUDGE_ELITES = {a: [getattr(ME, n) for n in FIGHTS[a][:3]] for a in (1, 2, 3)}
JUDGE_ELITES[4] = [ME.SHIELD_AND_SPEAR]
_CTX = threading.local()  # the play loop's map context of the game this thread plays (DeckPolicy.use)



def explore_kind(v, groups: list, share: float, rng, j: int) -> int:
    """Exploration by kind (stsbot.train.real_builder --explore-kinds, as the small game's explore_kinds): that share of the
    decisions with options of more than one kind takes the best option of a kind drawn uniformly, else j stays. So rest and
    smith, each boss relic and skip, and a shop's cards, relics, removal and leaving are tried in every kind of deck, not only
    where the network already likes them (PLAN.md 14.2, "Pytanie użytkownika: poprawić małą grę")."""
    kinds = sorted(set(groups), key=str)
    if len(kinds) < 2 or rng.random() >= share:
        return j
    g = rng.choice(kinds)
    return int(np.argmax(np.where(np.array([x == g for x in groups]), np.asarray(v, dtype=float), -np.inf)))


def soft_pick(v, temperature: float, rng, groups: list | None = None) -> int:
    """N3 (PLAN.md 14.2, "Sieć poza walką: analiza rn1 i rp1ba"): an option drawn with a chance in proportion to
    v ** (1 / temperature), that is softmax(log v / temperature), so that options of about the same value are tried about
    as often and clearly worse ones almost never (eps draws uniformly, bad options as often as good ones). With groups,
    one label per option, the draw is between the groups, each worth its best option, and that option is taken: a
    campfire's upgrades are a single action (smith), whose card is a decision of its own."""
    v = np.asarray(v, dtype=float).reshape(-1)
    if groups is None:
        idx = np.arange(len(v))
    else:
        idx = np.array([max((i for i, g in enumerate(groups) if g == label), key=lambda i: v[i])
                        for label in dict.fromkeys(groups)])
    if len(idx) == 1:
        return int(idx[0])
    z = np.log(np.maximum(v[idx], 1e-12)) / temperature
    p = np.exp(z - z.max())
    k = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum() * 0.999999))
    return int(idx[min(k, len(idx) - 1)])


def pick(v, eps: float, rng, temperature: float = 0.0, groups: list | None = None) -> tuple[int, bool]:
    """(the option taken, whether eps drew it): the best of v; with temperature (learning games) N3's softmax draw
    instead, else with eps a uniform option that often."""
    if temperature and rng is not None:
        return soft_pick(v, temperature, rng, groups), False
    if eps and rng.random() < eps:
        return rng.randrange(len(v)), True
    return int(np.argmax(v)), False


def option_json(f: dict) -> dict:
    """An input of DeckPolicy.inputs as JSON (stsbot.train.real_builder's samples and option records)."""
    x = {"cards": f["cards"], "relics": f["relics"], "scalars": np.asarray(f["scalars"]).tolist()}
    if "path" in f:
        x["path"], x["head"] = list(f["path"]), int(f.get("head", -1))
    return x


def choice_values(rec: dict) -> tuple[np.ndarray, list | None]:
    """The values a recorded decision (note_options) took its option by, and their groups for soft_pick."""
    return np.asarray(rec.get("choice", rec["values"]), dtype=float).reshape(-1), (rec.get("what") if rec["kind"] == "rest" else None)


def best_chance(v, temperature: float, groups: list | None = None) -> float | None:
    """The chance soft_pick takes the best option (or group) of v at this temperature; None with a single one."""
    v = np.asarray(v, dtype=float).reshape(-1)
    if groups is not None:
        v = np.array([max(v[i] for i, g in enumerate(groups) if g == label) for label in dict.fromkeys(groups)])
    if len(v) < 2:
        return None
    z = np.log(np.maximum(v, 1e-12)) / temperature
    p = np.exp(z - z.max())
    return float(p.max() / p.sum())


def note_options(kind: str, gc, feats: list, values, chosen: int, choice=None, **extra) -> None:
    """N6 (PLAN.md 14.2): a game with a record (GameConfig.deck_net_record) keeps all options of that many of its
    decisions, drawn uniformly (a reservoir, with its own random numbers, so the game is the same with or without it):
    every option's input and the network's values, so that two networks can be compared on the same decisions offline
    (does the other one take the same option?). choice: the values the option was taken by (a path's per node, a
    campfire's after fair_rest), if not values themselves."""
    ctx = getattr(_CTX, "value", None)
    rec = ctx.get("record") if ctx else None
    if rec is None:
        return
    rec["n"] += 1
    if len(rec["items"]) < rec["k"]:
        rec["items"].append(None)
        slot = len(rec["items"]) - 1
    else:
        slot = rec["rng"].randrange(rec["n"])
        if slot >= rec["k"]:
            return
    short = lambda a: [float(f"{x:.6g}") for x in np.asarray(a, dtype=float).reshape(-1)]
    v = np.asarray(values, dtype=float)
    rec["items"][slot] = {"kind": kind, "act": int(gc.act), "floor": int(gc.floor_num), "chosen": int(chosen),
                          "values": [short(r) for r in v] if v.ndim == 2 else short(v),
                          **({"choice": short(choice)} if choice is not None else {}),
                          "options": [option_json(f) for f in feats], **extra}


def shop_kind(a) -> str:
    """The kind of a shop option for explore_kind: a card, a relic, a removal, or leaving (None)."""
    if a is None:
        return "leave"
    return {RAT.CARD: "cards", RAT.RELIC: "relics", RAT.CARD_REMOVE: "removals"}.get(a.rewards_action_type, "other")


def left_of_act(world: dict, act: int, floor: int, held=()) -> tuple[dict, float]:
    """(what is left of the act, all of it and the boss's rares), the small game's counts times the share of
    the act's floors still ahead; held: the relics, for a world with relic_costs."""
    full = {"r": world["rewards"], "e": world["elites"], "u": world["upgrades"], "x": world["removals"],
            "l": world["relics"] / 3 if world.get("relics_timed") else 0.0, **({"s": world["shops"]} if world.get("shops") else {})}
    if world.get("relic_costs"):
        full = {k: v * events_kept(held).get(k, 1.0) for k, v in full.items()}
    share = min(1.0, max(0.0, (BOSS_FLOOR[act] - floor) / ACT_FLOORS))
    return {k: v * share for k, v in full.items()}, sum(full.values()) + 1


class DeckPolicy:
    def __init__(self, path: str, device: str = "cpu"):
        import torch
        self.torch = torch
        self.path = path
        self.device = torch.device(device)
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net = make_net(**ck["cfg"]).to(self.device)
        load_builder(self.net, ck)  # with a joint output also the weight the run decided with
        self.net.eval()
        self.world = ck["heart"]
        self.check = int(self.world.get("checkpoint", 0))
        self.acts = boss_acts(self.world)
        self.elite = bool(self.world.get("act1_elite"))
        self.known = known_relics(self.world)
        self.mirror = bool(self.world.get("dollys_mirror"))
        self.map = bool(self.world.get("map"))
        self.second = bool(self.world.get("act3_second"))
        self.keys = bool(self.world.get("keys"))  # the keys in its input, the burning elite's token, and the keys its choices
        self.potions = bool(self.world.get("potions"))  # the potions held in its input
        self.promise = bool(self.world.get("promise"))  # the path picked at an act's start binds until the act's end
        self.asc = bool(self.net.cfg.get("asc"))  # the ascension modifiers off in the game in its input (N4)
        self.tree_in = bool(self.net.cfg.get("tree_in"))  # the elites, shops and campfires ahead in its input (map worlds)
        self.pol = getattr(self.net, "pol", None)  # S8: the policy head (make_net policy), its bias on log(value) / tau
        self.tau = float(self.net.cfg.get("policy_tau") or 0.06)
        # N2 step c (1): the fight judge's forecasts of the fights ahead in its input (make_net judge_in), with the judge
        # the run named (real_builder --judge-input, kept in the world)
        self.judge_in = None
        if self.net.cfg.get("judge_in"):
            from stsbot.strategy import judge as J
            key = (self.world["judge_in"], str(self.device))
            if key not in _JUDGES:
                _JUDGES[key] = J.load(self.world["judge_in"], self.device)
            self.judge_in = _JUDGES[key]
            self._jcache: dict = {}  # plain dict: games of several threads share it

    @staticmethod
    def use(ctx: dict) -> None:
        """The play loop's map context for the decisions of this thread: {"fights": {act: fights below the boss}, "plan": (act, rooms)}."""
        _CTX.value = ctx

    def map_stage(self, act: int, floor: int) -> float:
        """scalars[PRE] in a map world: the map slots and bosses behind, the act's fights below its boss so far."""
        if act > 3:
            return float(len(fight_order(self.world)))
        ctx = getattr(_CTX, "value", None) or {}
        n = 0
        for a in range(1, act + 1):
            full = MAP_SLOTS + 1 + (a == 3 and self.second)
            if a < act:
                n += full
            elif floor >= BOSS_FLOOR[a] + (a == 3 and self.second):
                n += full
            elif floor >= BOSS_FLOOR[a]:
                n += MAP_SLOTS + 1
            else:
                n += min(MAP_SLOTS, ctx.get("fights", {}).get(a, 0))
        return float(n)

    def plan_tokens(self, act: int) -> list:
        """The rooms still ahead on the planned path of this act and its boss(es), as HeartEpisode.path_tokens."""
        ctx = getattr(_CTX, "value", None) or {}
        plan = ctx.get("plan")
        rooms = list(plan[1][1:]) if plan and plan[0] == act else []
        return rooms + [ROOM_TOKEN["BOSS"]] * (1 + (act == 3 and self.second))

    def before_check(self, act: int, floor: int) -> bool:
        """A decision before the checkpoint fight the network's first output learned (stsbot.strategy.builder.PRE):
        in a real game that fight is the act's boss. Its rewards come after it, still on its floor."""
        return self.check > 0 and (act < self.check or (act == self.check and floor < BOSS_FLOOR[self.check]))

    def stage(self, act: int, floor: int) -> float:
        """What the input's scalars[PRE] says here: whether the checkpoint fight is ahead, or with an output per
        fight how many of those fights are behind. The rewards of a boss come after it, still on its floor. A game's
        first elite is on no fixed floor: counted as behind from the floor it is on the mean of heart1's games, and so are
        its other fights outside the bosses."""
        if self.world.get("hallways") or self.world.get("act_elites") or self.world.get("act3_second"):
            return float(sum(floor >= FIGHT_FLOOR[k] for k in fight_order(self.world)))
        if self.acts:
            elite = self.elite and (act > 1 or floor >= ELITE_FLOOR)
            return float(elite + sum(act > a or (act == a and floor >= BOSS_FLOOR[a]) for a in self.acts))
        return float(self.before_check(act, floor))

    def inputs(self, gc, c) -> dict:
        """The network's input for c, an honest copy of gc after an option (or gc itself: no change)."""
        act = min(gc.act, 3)
        if self.map:
            left, total = map_left(self.plan_tokens(act)[:-1 - (act == 3 and self.second)])
        else:
            left, total = left_of_act(self.world, act, gc.floor_num, {r.id for r in c.relics})
        f = features(deck_list(c), [int(r.id) for r in c.relics], act, left, total, c.max_hp,
                     c.gold if self.world.get("gold_carry") else 0.0)
        f["scalars"][PRE] = self.map_stage(gc.act, gc.floor_num) if self.map else self.stage(gc.act, gc.floor_num)
        if self.world.get("see_boss") and gc.act in self.acts and gc.floor_num < BOSS_FLOOR[gc.act] and gc.boss in BOSSES[gc.act]:
            f["scalars"][BOSS] = boss_index(gc.act, gc.boss)  # what the map shows; its rewards come after it, as in the small game
        if self.world.get("hp_input"):
            f["scalars"][HP] = c.cur_hp / max(1, c.max_hp)
        if self.keys or self.potions:
            wide_scalars(f)
        if self.keys:
            f["scalars"][KEYS:KEYS + 3] = [float(c.red_key), float(c.green_key), float(c.blue_key)]
        if self.potions:
            f["scalars"][POTS:POTS + N_POTIONS] = potion_counts(
                [x.name for x in c.potion_slots if x not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)])
        if self.asc:
            asc_scalars(f, [not gc.asc(k) for k in ASC_LEVELS])
        if self.judge_in is not None:
            judge_scalars(f, self.judge_forecasts(gc, c))
        if self.tree_in and self.map:  # the map ahead of the room the player is in (the plan's rooms after it)
            tree_scalars(f, self.tree_ahead(gc))
        if self.map:
            f["path"], f["head"] = self.plan_tokens(act), -1
        return f

    def judge_forecasts(self, gc, c) -> tuple:
        """N2 step c (1) (PLAN.md 14.2, "Decyzja sesji (09:20)"): the fight judge's P(win) of c, an honest copy of gc after an
        option (or gc itself), as logits / 4: against the boss ahead at c's HP (the one the map shows; at act 3's first boss's
        floor the mean of the other two, as the second is not shown; past the act's boss the mean of the next act's, at the HP
        its start heals to), against the elites of that act (their mean: which one comes is not shown) at that HP too, and
        against the Heart at full HP. Nothing hidden: the deck, relics, potions and HP are c's, the bosses what the map shows
        or the pool. Cached by what the judge sees."""
        from stsbot.strategy import judge as J
        act, floor = int(gc.act), int(gc.floor_num)
        hp, mh = int(c.cur_hp), int(c.max_hp)
        if act >= 4:
            ja, bosses, bfloor = 4, [ME.THE_HEART], JUDGE_BOSS_FLOOR[4]
        elif floor < JUDGE_BOSS_FLOOR[act]:
            ja, bosses, bfloor = act, [gc.boss], JUDGE_BOSS_FLOOR[act]
        elif act == 3 and gc.asc(20) and floor == JUDGE_BOSS_FLOOR[3]:
            ja, bosses, bfloor = 3, [b for b in BOSSES[3] if b != gc.boss], JUDGE_BOSS_FLOOR[3] + 1
        else:  # the act's boss behind (its rewards): the next act's boss is not shown yet; from A5 the act's start heals
            # 75% of the HP missing
            ja = act + 1
            bosses = [ME.THE_HEART] if ja >= 4 else BOSSES[ja]
            bfloor = JUDGE_BOSS_FLOOR[min(ja, 4)]
            hp += int(0.75 * (mh - hp)) if gc.asc(5) else mh - hp
        efloor = floor if ja == act else MID_FLOOR.get(ja, JUDGE_BOSS_FLOOR[4] - 1)
        deck = tuple((int(x.id), int(x.upgrade_count)) for x in c.deck)
        relics = tuple(int(r.id) for r in c.relics)
        pots = tuple(int(p) for p in c.potion_slots)
        key = (deck, relics, pots, hp, mh, ja, tuple(int(b) for b in bosses), bfloor, efloor)
        hit = self._jcache.get(key)
        if hit is not None:
            return hit
        elites = JUDGE_ELITES[min(ja, 4)]
        rows = J.empty(len(bosses) + len(elites) + 1)
        for i, b in enumerate(bosses):
            J.put(rows, i, deck, relics, pots, min(ja, 4), "boss", bfloor, hp, mh, False, int(b))
        for i, e in enumerate(elites):
            J.put(rows, len(bosses) + i, deck, relics, pots, min(ja, 4), "elite", efloor, hp, mh, False, int(e))
        J.put(rows, len(rows) - 1, deck, relics, pots, 4, "boss", JUDGE_BOSS_FLOOR[4], mh, mh, False, int(ME.THE_HEART))
        logit, _ = J.predict(self.judge_in, rows, self.device, raw=True)
        logit = logit.astype(np.float64)
        nb = len(bosses)

        def lg(part) -> float:  # the logit of the mean chance, / 4: a starting deck has far below 0.1% against a boss
            m = float(np.clip(np.mean(1.0 / (1.0 + np.exp(-part))), 1e-7, 1 - 1e-7))
            return float(np.clip(np.log(m) - np.log1p(-m), -16.0, 16.0)) / 4

        out = (lg(logit[:nb]), lg(logit[nb:-1]), lg(logit[-1:]))
        if len(self._jcache) > 50_000:
            self._jcache.clear()
        self._jcache[key] = out
        return out

    def burning(self, gc):
        """(x, y) of the map's burning elite for a network with keys while the emerald key is not held, else None."""
        return burning_elite(gc.map, 0) if self.keys and not gc.green_key else None

    def last_output(self, horizon: int) -> int:
        """The index of the last output up to the boss of act horizon (of act 3: the second one too, not the Heart)."""
        order = fight_order(self.world)
        if horizon >= 3:
            return len(order) - 1
        if self.map:  # a map world's boss is its act's own key, after the act's map slots
            return order.index(horizon)
        return max(i for i, k in enumerate(order) if FIGHT_FLOOR[k] <= BOSS_FLOOR[horizon])

    def values(self, feats: list, horizon: int | None = None) -> np.ndarray:
        """The chance of winning the fights ahead; with horizon only those up to the boss of that act, the network's
        outputs per fight being there for that (a network with one output has nothing to leave out). A map world's
        network has two heads: the mean of both, as its value without a horizon."""
        with self.torch.no_grad():
            x = batch(feats, self.device)
            if horizon is None or self.net.outputs <= 1:
                return self.net(*x).float().cpu().numpy()
            at = self.torch.arange(self.net.outputs, device=x[2].device)
            out = (at < x[2][:, PRE:PRE + 1]) | (at > self.last_output(horizon))
            h = self.net.body(*x[:4])
            heads = [self.net.head] + ([self.net.head2] if self.net.path else [])
            p = sum(self.torch.sigmoid(f(h)).masked_fill(out, 1.0).prod(1) for f in heads) / len(heads)
            return p.float().cpu().numpy()

    def fight_forecast(self, gc, room: str, fights: dict | None = None) -> tuple:
        """N2 step c's test (PLAN.md 14.2, "Pytanie użytkownika (2026-11-12 01:35)"), at a fight's start in a map world:
        (the index of the fight's output, the network's chance of winning it, the mean of both heads), or (None, None) for
        a fight without an output of its own (act 4's elite, an act's map fight past MAP_SLOTS, act 3's second boss in a
        world without it, a network without the map) or when the thread's map context is not the game's (fights: the
        game's res.map_fights, which is that context's). room: fight_kind's "boss", "elite", "hallway" or "event".
        A fight below the boss is valued from the input its room had at the path decision that chose it (the plan from
        that room on, the room first, as path_input); the play loop counts the fight before it starts, so it is the act's
        fights[act]-th. A boss and the Heart from the input of the decisions before them (inputs: the campfire's)."""
        if not self.map:
            return None, None
        ctx = getattr(_CTX, "value", None) or {}
        if fights is not None and ctx.get("fights") is not fights:
            return None, None
        order = fight_order(self.world)
        act, floor = int(gc.act), int(gc.floor_num)
        if room == "boss":
            if act >= 4:
                i = len(order)  # the Heart: the last output
            else:
                key = (SECOND if self.second else None) if act == 3 and floor > BOSS_FLOOR[3] else act
                if key not in order:
                    return None, None
                i = order.index(key)
            f = self.inputs(gc, gc)
        else:
            k = ctx.get("fights", {}).get(act, 0)
            if act >= 4 or not 1 <= k <= MAP_SLOTS:
                return None, None
            i = order.index(map_key(act, k))
            plan = ctx.get("plan")
            rooms = list(plan[1]) if plan and plan[0] == act else []
            if not rooms:  # no plan through this room: nothing the network saw for it
                return None, None
            tree = self.tree_from(gc, gc.cur_map_node_x, gc.cur_map_node_y, {}) if self.tree_in and gc.cur_map_node_y >= 0 else None
            f = self.path_input(gc, rooms, [ROOM_TOKEN["BOSS"]] * (1 + (act == 3 and self.second)), None, tree)
        with self.torch.no_grad():
            x = batch([f], self.device)
            h = self.net.body(*x[:4])
            heads = [self.net.head] + ([self.net.head2] if self.net.path else [])
            p = sum(float(self.torch.sigmoid(hd(h))[0, i]) for hd in heads) / len(heads)
        return i, p

    def weighs(self, gc, actions, kinds: tuple) -> bool:
        """Whether this decision is the network's. Other kinds of card select than an upgrade or a removal
        are not: the small game has none."""
        kind = decision_kind(gc, actions)
        if kind in ("neow", "event"):  # N5
            return kind in kinds and gc.act <= 3 and len(actions) > 1
        if kind in ("path", "rest"):
            if kind == "rest" and "late_rest" in kinds and self.map and "rest" in kinds and gc.act <= 4:
                return True  # N5 version 3: also act 3's campfires before the ruby key and act 4's
            return self.map and kind in kinds and gc.act <= 3 and (kind == "path" or gc.act < 3 or gc.red_key or self.keys)
        if kind == "rewards":  # a chest's relic or the sapphire key, for a network with keys that walks the map
            return self.keys and "path" in kinds and self.sapphire_offer(gc, actions)
        if kind == "card_select" and gc.screen_state_info.select_screen_type == _COPY:
            return self.mirror and ("shop" in kinds or "card_select" in kinds)  # Dolly's Mirror's copy, as its small game has it
        if kind not in kinds:
            return False
        return kind != "card_select" or gc.screen_state_info.select_screen_type in _EDITS

    def policy_pick(self, kind: str, gc, v, feats: list, eps: float, rng, temperature: float, groups: list | None = None,
                    owner=None) -> tuple:
        """(the option taken, whether eps drew it, PPO's record or None). Without a policy head: pick. With one (S8,
        PLAN.md 14.2, "PPO"): each option (with groups each group, worth its best option, as soft_pick) has the logit
        log(v) / tau plus the head's bias of its input (owner: the option of each input when an option has several, as an
        event's copies: their mean bias); learning games (temperature) draw from the softmax of the logits with soft_pick's
        random number, the others take the largest. With a zero head that is N3's draw at temperature tau and the
        evaluation's best value. The record, for ppo_note: the logits' two parts, the option drawn and the inputs."""
        if self.pol is None:
            j, uniform = pick(v, eps, rng, temperature, groups)
            return j, uniform, None
        v = np.asarray(v, dtype=float).reshape(-1)
        if eps and not temperature and rng is not None and rng.random() < eps:  # as pick: a uniform option
            return rng.randrange(len(v)), True, None
        if groups is None:
            idx = np.arange(len(v))
        else:
            idx = np.array([max((i for i, g in enumerate(groups) if g == label), key=lambda i: v[i])
                            for label in dict.fromkeys(groups)])
        owner = np.arange(len(feats)) if owner is None else np.asarray(owner)
        rows = [[f for f, o in zip(feats, owner) if o == i] for i in idx]
        with self.torch.no_grad():
            flat = [f for r in rows for f in r]
            h = self.net.policy_bias(self.net.body(*batch(flat, self.device)[:4])).float().cpu().numpy()
        at = np.cumsum([0] + [len(r) for r in rows])
        bias = np.array([float(h[at[k]:at[k + 1]].mean()) for k in range(len(rows))])
        base = np.log(np.maximum(v[idx], 1e-12)) / self.tau
        z = base + bias
        if len(idx) == 1:
            k = 0
        elif temperature and rng is not None:
            p = np.exp(z - z.max())
            k = min(int(np.searchsorted(np.cumsum(p), rng.random() * p.sum() * 0.999999)), len(idx) - 1)
        else:
            k = int(np.argmax(z))
        rec = None
        if len(idx) > 1:
            rec = {"kind": kind, "act": int(gc.act), "floor": int(gc.floor_num), "chosen": k,
                   "base": [round(float(x), 5) for x in base], "bias": [round(float(x), 6) for x in bias],
                   "_rows": rows}
        return int(idx[k]), False, rec

    def ppo_note(self, rec, j: int, picked: int) -> None:
        """S8: a game with PPO's record (GameConfig.deck_net_ppo) keeps that many of its decisions, drawn uniformly (a
        reservoir with its own random numbers, as note_options): policy_pick's record, its options' inputs as JSON. A
        decision whose option exploration changed afterwards (picked: the option policy_pick took, j: the one taken)
        stays out: PPO learns from the policy's own draws."""
        ctx = getattr(_CTX, "value", None)
        box = ctx.get("ppo") if ctx else None
        if box is None or rec is None or j != picked:
            return
        box["n"] += 1
        if len(box["items"]) < box["k"]:
            box["items"].append(None)
            slot = len(box["items"]) - 1
        else:
            slot = box["rng"].randrange(box["n"])
            if slot >= box["k"]:
                return
        rows = rec.pop("_rows")
        box["items"][slot] = {**rec, "i": box["n"] - 1, "options": [[option_json(f) for f in r] for r in rows]}

    def decide(self, gc, actions, eps: float = 0.0, rng=None, taken: list | None = None, no_skip: bool = False,
               horizon: int | None = None, fair_rest: float | None = None, relic_skip: bool = True, explore: float = 0.0,
               replan: bool = False, node_samples: bool = False, random_paths: float = 0.0,
               temperature: float = 0.0, horizon_kinds: tuple = ()) -> tuple:
        """(the action the network takes, or None for no card of a card reward; its value; the other actions
        of a card reward, for whoever then decides among them, else []). With eps a uniform option that often
        (rng: where from), and taken gets the input of the option taken (stsbot.train.real_builder learns from them).
        With no_skip a card reward's cards are all it chooses from, if any can be taken. With horizon an option is
        worth the chance of winning the fights up to that act's boss, not all those ahead. fair_rest: campfires as
        decide_rest's fair; without relic_skip it takes one of the boss relics offered. explore: that share of campfires,
        boss relic screens and shops explores by kind (explore_kind). With replan the path is picked anew at every node,
        though the network's world binds it to the act's plan (promise). node_samples and random_paths: see decide_path.
        temperature: N3's softmax draw instead of eps (pick); a game with a record keeps some decisions' options
        (note_options). horizon_kinds: the kinds the horizon is for, "path" among them (U2's test, PLAN.md 14.2,
        "Trzecia analiza"); without them it is for the deck's kinds alone, as before."""
        kind = decision_kind(gc, actions)
        if horizon is not None and horizon_kinds and kind not in horizon_kinds:
            horizon = None
        key = self.last_key(gc, actions, kind)
        if key is not None:  # its small game takes the key there by itself: no choice, so nothing to learn from either
            return key, 0.0, []
        if kind == "rewards":
            return self.decide_key(gc, actions, eps, rng, taken, temperature)
        if kind in ("neow", "event"):
            return self.decide_event(gc, actions, kind, eps, rng, temperature)
        if kind == "path":
            return self.decide_path(gc, actions, eps, rng, taken, replan, node_samples, random_paths, temperature,
                                    horizon if horizon_kinds else None)
        if kind == "rest":
            return self.decide_rest(gc, actions, eps, rng, taken, fair_rest, explore, temperature)
        reward = kind in ("cards", "shop")
        ours = (RAT.CARD, RAT.RELIC, RAT.CARD_REMOVE) if kind == "shop" else (RAT.CARD,)
        offered = [a for a in actions if a.rewards_action_type in ours] if reward else list(actions)
        if kind == "boss_relic" and not relic_skip:  # its small game has no skip, so it never learned what one is worth
            offered = [a for a in offered if a.rewards_action_type != RAT.SKIP] or offered
        rest = [a for a in actions if a not in offered]
        feats, kept = [], []
        for a in offered:
            if kind == "shop" and a.rewards_action_type == RAT.CARD_REMOVE:
                seen = set()
                for i, card in enumerate(gc.deck):
                    key = (int(card.id), card.upgrade_count)
                    if key not in seen and card.id not in _UNREMOVABLE:
                        seen.add(key)
                        c = sts.bot.resampled_copy(gc, HINT_SEED)
                        c.remove_card(i)
                        c.gold -= gc.screen_state_info.shop.remove_cost or 0  # remove_card alone does not pay
                        feats.append(self.inputs(gc, c))
                        kept.append(a)
                continue
            c = sts.bot.resampled_copy(gc, HINT_SEED)
            if a.isValidAction(c):
                a.execute(c)
                if kind == "shop" and not {r.id for r in c.relics} - {r.id for r in gc.relics} <= self.known:
                    continue  # a relic the network never met: its value is noise
                feats.append(self.inputs(gc, c))
                kept.append(a)
        if (reward and (kind == "shop" or not no_skip)) or not kept:
            feats.append(self.inputs(gc, gc))
            kept.append(None)
        v = self.values(feats, horizon)
        j, uniform, rec = self.policy_pick(kind, gc, v, feats, eps, rng, temperature)
        picked = j
        if explore and not uniform and kind in ("shop", "boss_relic"):
            j = explore_kind(v, [shop_kind(a) for a in kept] if kind == "shop" else list(range(len(kept))), explore, rng, j)
        self.ppo_note(rec, j, picked)
        note_options(kind, gc, feats, v, j)
        if taken is not None:
            taken.append(feats[j])
        return kept[j], float(v[j]), rest


    def decide_path(self, gc, actions, eps, rng, taken, replan: bool = False, node_samples: bool = False,
                    random_paths: float = 0.0, temperature: float = 0.0, horizon: int | None = None):
        """(the map action, its value, []): each candidate node valued by its best room sequence (Double Q, as in
        HeartEpisode.map_choose); in act 3 without the emerald key only nodes on the way to the burning elite. A world
        with promise walks the act's plan (value 0) unless replan: then every node is a choice, at the HP and deck of now.
        Learning games (PLAN.md 14.2, "`rp1` z nowym `tm`", 2026-11-10 19:44): with node_samples a step on the act's plan
        gives taken the plan's rest from here (for the plan a, b, c: abc at the act's start, then bc and c), unless the
        network decided something else on this node (that input is already the same deck, HP and rooms ahead); with
        random_paths that share of the acts' plans is drawn uniformly from all the act's room sequences."""
        ctx = getattr(_CTX, "value", None)
        quiet = taken is not None and ctx is not None and ctx.get("taken_at") == len(taken)
        out = self._decide_path(gc, actions, eps, rng, taken, replan, node_samples and quiet, random_paths, temperature, horizon)
        if taken is not None and ctx is not None:
            ctx["taken_at"] = len(taken)
        return out

    @staticmethod
    def tree_ahead(gc) -> tuple:
        """The elites, shops and campfires still ahead of the player on this act's map (tree_in)."""
        if gc.act > 3:
            return (0, 0, 0)
        return tree_counts(gc.map, map_ahead(gc.map, gc.cur_map_node_x, gc.cur_map_node_y, {}))

    @staticmethod
    def tree_from(gc, x: int, y: int, memo: dict) -> tuple:
        """The elites, shops and campfires a path from (x, y) can still reach, (x, y) among them (tree_in)."""
        return tree_counts(gc.map, map_reach(gc.map, x, y, memo))

    def decide_event(self, gc, actions, kind: str, eps: float, rng, temperature: float) -> tuple:
        """N5 (PLAN.md 14.2, "Trzecia analiza"): a Neow or event screen. Each option plays on EVENT_COPIES honest copies
        (seeds of their own, the same for every option) until the event is over (finish_event); the option is worth the
        mean value where its copies end. When a copy gets into a fight or cannot finish, the screen stays the engine's
        heuristic's: (None, 0.0, the actions). No input goes to taken: the copies' states differ from the game's when the
        outcome is random, and the game's next decision has the real one."""
        options = list(actions)
        feats, owner = [], []
        for j, a in enumerate(options):
            for i in range(EVENT_COPIES):
                c = sts.bot.resampled_copy(gc, HINT_SEED + 1 + i)
                if not a.isValidAction(c):
                    return None, 0.0, options
                a.execute(c)
                end = self.finish_event(c)
                if end is None:
                    return None, 0.0, options
                feats.append(self.inputs(gc, end))
                owner.append(j)
        v = self.values(feats)
        owner = np.asarray(owner)
        means = np.array([float(v[owner == j].mean()) for j in range(len(options))])
        j, _, rec = self.policy_pick(kind, gc, means, feats, eps, rng, temperature, owner=owner)
        self.ppo_note(rec, j, j)
        note_options(kind, gc, [feats[int(np.flatnonzero(owner == k)[0])] for k in range(len(options))], means, j)
        return options[j], float(means[j]), []

    def finish_event(self, c):
        """N5: play an honest copy on from an event option until the event is over (the map, a screen outside events, or
        the game's end): rule_action first, then this network's own card rewards, upgrades, removals and boss relics
        (greedy), then the engine's heuristic. None when it gets into a fight (the network has no output for an event's
        fight) or is not out after EVENT_STEPS screens. Option records (note_options) stay out of it."""
        from stsbot.strategy.options import rule_action
        ctx = getattr(_CTX, "value", None)
        rec = ctx.pop("record", None) if ctx is not None else None
        agent = sts.Agent()
        try:
            for _ in range(EVENT_STEPS):
                screen = c.screen_state
                if c.outcome != sts.GameOutcome.UNDECIDED or screen in (sts.ScreenState.MAP_SCREEN, sts.ScreenState.SHOP_ROOM,
                                                                         sts.ScreenState.REST_ROOM, sts.ScreenState.TREASURE_ROOM):
                    return c
                if screen == sts.ScreenState.BATTLE:
                    return None
                acts = sts.GameAction.getAllActionsInState(c)
                if not acts:
                    return None
                a = rule_action(c, acts)
                if a is None and decision_kind(c, acts) in _ROLLOUT_KINDS and self.weighs(c, acts, _ROLLOUT_KINDS):
                    a, _, rest = self.decide(c, acts)
                    if a is None:
                        skip = [x for x in rest if x.rewards_action_type == RAT.SKIP]
                        a = skip[0] if skip else (rest[0] if rest else None)
                if a is None:
                    a = agent.pick_gameaction(c)
                a.execute(c)
            return None
        finally:
            if rec is not None:
                ctx["record"] = rec

    def head_values(self, feats: list, horizon: int | None = None) -> np.ndarray:
        """A map world network's two heads for each row, from one pass of its trunk: [2, len(feats)], as values() with
        head 0 and head 1 given row by row (U3a: the path decision asked for each row twice); with horizon only the
        fights up to that act's boss, as values()."""
        with self.torch.no_grad():
            x = batch(feats, self.device)
            h = self.net.body(*x[:4])
            at = self.torch.arange(self.net.outputs, device=h.device)
            behind = at < x[2][:, PRE:PRE + 1]
            if horizon is not None:
                behind = behind | (at > self.last_output(horizon))
            p = [self.torch.sigmoid(f(h)).masked_fill(behind, 1.0).prod(1) for f in (self.net.head, self.net.head2)]
            return self.torch.stack(p).float().cpu().numpy()

    def near_values(self, gc, feats: list, ys: list, n_tail: int, judge_path: str) -> np.ndarray:
        """head_values with this act's map fights replaced (judge route version 2, real_builder --judge-route-mode near):
        on each path its fights' outputs, from the next one (scalars[PRE]) on, are the fight judge's P(win) at the HP
        carried along the path (judge_route.fight_chances), and the act's map slots past its fights are 1 (no fight);
        the bosses, the later acts and the Heart stay the network's, which value the rewards."""
        from stsbot.strategy import judge_route as JR
        t = JR.tables(JR.load(judge_path), gc)
        act = int(gc.act)
        start = sum(MAP_SLOTS + 1 + (a == 3 and self.second) for a in range(1, act))
        last = start + MAP_SLOTS - 1  # the act's last map slot
        with self.torch.no_grad():
            x = batch(feats, self.device)
            h = self.net.body(*x[:4])
            at = self.torch.arange(self.net.outputs, device=h.device)
            behind = at < x[2][:, PRE:PRE + 1]
            ps = [self.torch.sigmoid(f(h)).masked_fill(behind, 1.0).float().cpu().numpy() for f in (self.net.head, self.net.head2)]
        pre = x[2][:, PRE].cpu().numpy().astype(int)
        for r, f in enumerate(feats):
            rooms = f["path"][:len(f["path"]) - n_tail]
            q = JR.fight_chances(t, gc, rooms, ys[r])
            k0 = int(pre[r])
            if not start <= k0 <= last + 1:
                continue
            for p in ps:
                for j in range(k0, last + 1):
                    p[r, j] = q[j - k0] if j - k0 < len(q) else 1.0
        return np.stack([p.prod(1) for p in ps])

    def path_input(self, gc, rooms, tail, base: dict | None = None, tree: tuple | None = None) -> dict:
        """The network's input at this map screen for the room sequence rooms ahead (then the boss tokens of tail);
        base: inputs(gc, gc), when the caller has it already (U3b: the same for every path of a node); tree: with
        tree_in the elites, shops and campfires reachable from the path's first room (tree_from), else base's."""
        base = base if base is not None else self.inputs(gc, gc)
        left, total = map_left(rooms)
        s = base["scalars"].copy()
        s[3:9] = features([], [], min(gc.act, 3), left, total, 0)["scalars"][3:9]  # what is left: this path's
        f = {**base, "scalars": s, "path": list(rooms) + tail}
        if self.tree_in and tree is not None:
            tree_scalars(f, tree)
        return f

    def _decide_path(self, gc, actions, eps, rng, taken, replan, node_sample, random_paths, temperature=0.0, horizon=None):
        m, act = gc.map, gc.act
        tail = [ROOM_TOKEN["BOSS"]] * (1 + (act == 3 and self.second))
        nodes = []
        for a in actions:
            c = sts.bot.resampled_copy(gc, HINT_SEED)
            a.execute(c)
            if 0 <= c.cur_map_node_y < MAP_FLOORS and c.act == act:
                nodes.append((a, (c.cur_map_node_x, c.cur_map_node_y)))
        if not nodes:  # the boss, or the act's top: nothing for the network
            return actions[0], 0.0, []
        burning = self.burning(gc)
        ctx = getattr(_CTX, "value", None) or {}
        plan = ctx.get("plan")
        if self.promise and not replan and plan and plan[0] == act and len(plan[1]) > 1:  # the act's plan binds: walk on it
            ahead = tuple(plan[1][1:])
            memo = {}
            on = [(a, xy) for a, xy in nodes if ahead in map_paths(m, xy[0], xy[1], memo, None, burning)]
            if on:
                if node_sample:
                    tree = self.tree_from(gc, *on[0][1], {}) if self.tree_in else None
                    taken.append(self.path_input(gc, ahead, tail, None, tree))
                self.use_plan((act, ahead))
                return on[0][0], 0.0, []
        memo = {}
        seqs = [map_paths(m, x, y, memo, None, burning) for _, (x, y) in nodes]
        target = burning_elite(m, nodes[0][1][1]) if act == 3 and not gc.green_key else None
        if target:
            memo = {}
            on = [map_paths(m, x, y, memo, target, burning) for _, (x, y) in nodes]
            if any(on):
                nodes, seqs = [n for n, p in zip(nodes, on) if p], [p for p in on if p]
        self.use_plan(None)
        feats, owner = [], []
        base = self.inputs(gc, gc)
        reach: dict = {}
        for j, paths in enumerate(seqs):
            tree = self.tree_from(gc, *nodes[j][1], reach) if self.tree_in else None
            for p in paths:
                feats.append(self.path_input(gc, p, tail, base, tree))
                owner.append(j)
        if random_paths and rng is not None and rng.random() < random_paths:  # a uniform plan for the act
            k = rng.randrange(len(feats))
            self.use_plan((act, tuple(feats[k]["path"][:len(feats[k]["path"]) - len(tail)])))
            if taken is not None:
                taken.append(feats[k])
            return nodes[owner[k]][0], 0.0, []
        near = getattr(self, "near_judge", "")
        if near and horizon is None:  # judge route version 2: this act's fights on each path from the judge
            ys = [nodes[j][1][1] for j in owner]
            v = self.near_values(gc, feats, ys, len(tail), near)
        else:
            v = self.head_values(feats, horizon)
        owner = np.asarray(owner)
        best = [int(np.flatnonzero(owner == j)[np.argmax(v[0, owner == j])]) for j in range(len(nodes))]
        per_node = np.array([v[1, k] for k in best])
        j, _, rec = self.policy_pick("path", gc, per_node, [feats[k] for k in best], eps, rng, temperature)
        self.ppo_note(rec, j, j)
        note_options("path", gc, feats, v, j, per_node, owner=owner.tolist(), best=best)
        self.use_plan((act, tuple(feats[best[j]]["path"][:len(feats[best[j]]["path"]) - len(tail)])))
        if taken is not None:
            taken.append(feats[best[j]])
        return nodes[j][0], float(v[1, best[j]]), []

    def follow_path(self, gc, action) -> None:
        """Another policy took this map action: the plan becomes this network's best room sequence from the node it
        leads to (head 0, as decide_path's per-node choice), so its other decisions see the path the game walks."""
        if gc.screen_state != sts.ScreenState.MAP_SCREEN:
            return
        act = gc.act
        c = sts.bot.resampled_copy(gc, HINT_SEED)
        action.execute(c)
        if not (0 <= c.cur_map_node_y < MAP_FLOORS and c.act == act):
            return
        paths = map_paths(gc.map, c.cur_map_node_x, c.cur_map_node_y, {}, None, self.burning(gc))
        if not paths:
            return
        tail = [ROOM_TOKEN["BOSS"]] * (1 + (act == 3 and self.second))
        self.use_plan(None)
        base = self.inputs(gc, gc)
        tree = self.tree_from(gc, c.cur_map_node_x, c.cur_map_node_y, {}) if self.tree_in else None
        feats = [{**self.path_input(gc, p, tail, base, tree), "head": 0} for p in paths]
        best = paths[int(np.argmax(self.values(feats)))]
        self.use_plan((act, tuple(best)))

    @staticmethod
    def use_plan(plan) -> None:
        ctx = getattr(_CTX, "value", None)
        if ctx is not None:
            ctx["plan"] = plan

    def decide_rest(self, gc, actions, eps, rng, taken, fair: float | None = None, explore: float = 0.0,
                    temperature: float = 0.0):
        """(rest or smith, its value, []): rest is worth the deck at the HP after it, smith its best upgrade (the
        card itself is then the "card_select" decision); lift, toke and dig are never taken. With fair, see fair_rest."""
        from stsbot.strategy.builder import MAX_UP
        from stsbot.strategy.options import RECALL, REST, SMITH
        options, feats, what = [], [], []
        for a in actions:
            if a.idx1 == RECALL and self.keys:  # the ruby key: the deck as it is, with the key
                c = sts.bot.resampled_copy(gc, HINT_SEED)
                a.execute(c)
                options.append(a)
                feats.append(self.inputs(gc, c))
                what.append("recall")
            elif a.idx1 == REST:
                c = sts.bot.resampled_copy(gc, HINT_SEED)
                a.execute(c)
                if c.cur_hp > gc.cur_hp:
                    options.append(a)
                    feats.append(self.inputs(gc, c))
                    what.append("rest")
            elif a.idx1 == SMITH:
                seen = set()
                for i, card in enumerate(gc.deck):
                    key = (int(card.id), card.upgrade_count)
                    if key in seen or not card.upgradable:
                        continue
                    seen.add(key)
                    k = sts.bot.resampled_copy(gc, HINT_SEED)
                    k.remove_card(i)
                    k.obtain_card(sts.Card(card.id, min(card.upgrade_count + 1, MAX_UP)))
                    options.append(a)
                    feats.append(self.inputs(gc, k))
                    what.append("smith")
        if not options:
            return actions[0], 0.0, []
        raw = v = self.values(feats)
        if fair is not None and "rest" in what and "smith" in what:
            v = self.fair_rest(gc, feats, what, v, fair)
        j, uniform, rec = self.policy_pick("rest", gc, v, feats, eps, rng, temperature, what)
        picked = j
        if explore and not uniform:
            j = explore_kind(v, what, explore, rng, j)
        self.ppo_note(rec, j, picked)
        note_options("rest", gc, feats, raw, j, v if v is not raw else None, what=what)
        if taken is not None:
            taken.append(feats[j])
        return options[j], float(v[j]), []

    def fair_rest(self, gc, feats: list, what: list, v: np.ndarray, share: float) -> np.ndarray:
        """The campfire's values without the two biases of a network taught by its own games (PLAN.md 14.2, "Ognisko i
        relikty bossa rp1: analiza"). Rest changes only the chance of the fights up to this act's boss: winning it
        heals 75% of the HP missing, yet such a network learns that more HP lowers the later fights, since it rests only
        with its weakest decks. Smith is worth the mean upgrade plus share of the best one's lead over it: the best of
        a dozen noisy values is mostly noise (networks of two runs agree on which upgrade is better at about 0.4, so
        share 0.4). The best upgrade stands for smith (the other upgrades a hair below it, as they are the same
        action); its card is then the card_select decision."""
        now = self.inputs(gc, gc)
        base = max(float(self.values([now])[0]), 1e-12)
        r = what.index("rest")
        h = self.values([now, feats[r]], gc.act if gc.act <= 3 else None)  # act 4 (late_rest): the fights to the Heart
        out = np.array(v, dtype=float)
        out[r] = base * float(h[1]) / max(float(h[0]), 1e-12)
        ups = [i for i, w in enumerate(what) if w == "smith"]
        gains = np.log(np.maximum(out[ups], 1e-12) / base)
        mean = float(np.log(max(float(np.mean(out[ups])), 1e-12) / base))
        smith = base * float(np.exp(mean + share * (gains.max() - mean)))
        out[ups] = smith * (1 - 1e-9)
        out[ups[int(np.argmax(gains))]] = smith
        return out


    def last_key(self, gc, actions, kind: str):
        """The action of a key at its last chance in act 3, for a network with keys: recall at the campfire row before the
        boss without the ruby key, the sapphire key at the chest row without it. Its small game takes them there by itself
        (HeartEpisode.campfire and sapphire_chest with last), so the network never learnt that choice; without them a game
        ends after act 3. Else None."""
        if not self.keys or gc.act != 3:
            return None
        if kind == "rest" and not gc.red_key and gc.cur_map_node_y == MAP_FLOORS - 1:
            from stsbot.strategy.options import RECALL
            return next((a for a in actions if a.idx1 == RECALL), None)
        if kind == "rewards" and not gc.blue_key and gc.cur_map_node_y == CHEST_ROW and self.sapphire_offer(gc, actions):
            return next((a for a in actions if a.rewards_action_type == RAT.KEY), None)
        return None

    @staticmethod
    def sapphire_offer(gc, actions) -> bool:
        """A reward screen whose relic comes with the sapphire key instead (a chest's)."""
        r = gc.screen_state_info.rewards_container
        return bool(r.sapphire_key) and any(a.rewards_action_type == RAT.KEY for a in actions) and any(
            a.rewards_action_type == RAT.RELIC for a in actions)

    def decide_key(self, gc, actions, eps, rng, taken, temperature: float = 0.0):
        """(the relic or the sapphire key, its value, []): the deck after each, on honest copies."""
        options, feats = [], []
        for a in actions:
            if a.rewards_action_type in (RAT.RELIC, RAT.KEY):
                c = sts.bot.resampled_copy(gc, HINT_SEED)
                if not a.isValidAction(c):
                    continue
                a.execute(c)
                options.append(a)
                feats.append(self.inputs(gc, c))
        if not options:
            return actions[0], 0.0, []
        v = self.values(feats)
        j, _, rec = self.policy_pick("key", gc, v, feats, eps, rng, temperature)
        self.ppo_note(rec, j, j)
        note_options("key", gc, feats, v, j)
        if taken is not None:
            taken.append(feats[j])
        return options[j], float(v[j]), []


class DeckEnsemble(DeckPolicy):
    """Several networks deciding together: an option is worth the geometric mean of what they say, so that every
    network's relative gain counts the same however high its values are. Each network gets the input of its own
    world. eps and taken work as with one network; stsbot.train.real_builder has no use for this."""

    def __init__(self, paths: list, device: str = "cpu"):
        self.members = [DeckPolicy(p, device) for p in paths]
        self.path = ",".join(paths)
        self.known = frozenset.intersection(*(m.known for m in self.members))
        self.mirror = all(m.mirror for m in self.members)
        self.map = False  # path and rest stay with the other bot (a map world's plan is one network's)
        self.keys = self.potions = self.promise = False
        self.pol = None  # no policy head: the members' values decide

    def inputs(self, gc, c) -> list:
        return [m.inputs(gc, c) for m in self.members]

    def values(self, feats: list, horizon: int | None = None) -> np.ndarray:
        logs = [np.log(np.maximum(m.values([f[i] for f in feats], horizon), 1e-9)) for i, m in enumerate(self.members)]
        return np.exp(np.mean(logs, axis=0))


def forget_policies() -> None:
    """Drop the process's policies, when new weights keep coming (stsbot.train.real_builder)."""
    with _LOCK:
        _POLICIES.clear()


def policy(path: str, device: str = "cpu") -> DeckPolicy:
    """The process's policy for this checkpoint (loaded once); several, split by commas, decide together."""
    with _LOCK:
        key = (path, device)
        if key not in _POLICIES:
            _POLICIES[key] = DeckEnsemble(path.split(","), device) if "," in path else DeckPolicy(path, device)
        return _POLICIES[key]
