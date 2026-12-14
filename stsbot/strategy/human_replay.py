"""A person's out-of-combat decisions played again in our engine, from his run file (PLAN.md 14.2, part 11; the user's
question of 2026-11-27 19:30: "how much do we lose on the decisions and how much on the fights?").

The engine (sts_lightspeed) plays the game's own seeds: the same Neow options, maps, bosses, card rewards and shops as
the run file's game, as long as the game goes the same way. Our bots play every fight (GameConfig as in the B
benchmarks); every other decision is the person's, read from the run file: Neow, the path (path_taken, the full row
sequence of the act matched on the map), card rewards (card_choices), potion and relic rewards and the keys, campfires
(campfire_choices), shops (items_purchased, items_purged), boss relics, events (event_choices by a table of his
choice texts to the engine's options) and the cards each of these picks on a card select screen. Once our fights
leave him a different game (other HP, gold, potions), one of his decisions may not fit the screen: then decide()
returns None, the game's own policy decides that screen, and the miss is counted by kind (summary()).

Honesty: the person's decisions come from his file, not from the engine's state; our fight bots stay as they are.
The run files are other players' data: they and everything built from them stay in data/ (ignored by git).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import slaythespire as sts

SCREEN = sts.ScreenState
RAT = sts.RewardsActionType
SYM = {"MONSTER": "M", "ELITE": "E", "REST": "R", "SHOP": "$", "TREASURE": "T", "EVENT": "?"}
REST_KEYS = {"REST": "rest", "SMITH": "smith", "RECALL": "recall", "LIFT": "lift", "DIG": "dig", "PURGE": "toke"}

# (engine event, his player_choice) -> the engine's event options in order (stsbot/events.py names them)
EVENT_PLANS: dict[tuple[str, str], list[int]] = {
    ("OMINOUS_FORGE", "Forge"): [0], ("OMINOUS_FORGE", "Rummage"): [1], ("OMINOUS_FORGE", "Ignored"): [2],
    ("PLEADING_VAGRANT", "Obtained Relic"): [0], ("PLEADING_VAGRANT", "Stole Relic"): [1],
    ("PLEADING_VAGRANT", "Ignored"): [2],
    ("ANCIENT_WRITING", "Elegance"): [0], ("ANCIENT_WRITING", "Simplicity"): [1],
    ("OLD_BEGGAR", "Gave Gold"): [0], ("OLD_BEGGAR", "Ignored"): [1],
    ("BIG_FISH", "Banana"): [0], ("BIG_FISH", "Donut"): [1], ("BIG_FISH", "Box"): [2],
    ("COLOSSEUM", "Fight"): [0, 0], ("COLOSSEUM", "Fought Nobs"): [0, 1],
    ("CURSED_TOME", "Obtained Book"): [0, 2, 3, 4, 5], ("CURSED_TOME", "Ignored"): [1],
    ("CURSED_TOME", "Stopped"): [0, 2, 3, 4, 6],
    ("DESIGNER_IN_SPIRE", "Upgrade"): [0], ("DESIGNER_IN_SPIRE", "Upgraded Two"): [1],
    ("DESIGNER_IN_SPIRE", "Single Remove"): [2], ("DESIGNER_IN_SPIRE", "Transformed Cards"): [3],
    ("DESIGNER_IN_SPIRE", "Upgrade and Remove"): [4], ("DESIGNER_IN_SPIRE", "Punched"): [5],
    ("AUGMENTER", "Obtain J.A.X."): [0], ("AUGMENTER", "Became Test Subject"): [1], ("AUGMENTER", "Inject Mutagens"): [2],
    ("DUPLICATOR", "Copied"): [0], ("DUPLICATOR", "Ignored"): [1],
    ("FACE_TRADER", "Touch"): [0], ("FACE_TRADER", "Trade"): [1], ("FACE_TRADER", "Ignored"): [2],
    ("FALLING", "Removed Skill"): [0], ("FALLING", "Removed Power"): [1], ("FALLING", "Removed Attack"): [2],
    ("FALLING", "Removed Nothing"): [3],
    ("FORGOTTEN_ALTAR", "Gave Idol"): [0], ("FORGOTTEN_ALTAR", "Shed Blood"): [1], ("FORGOTTEN_ALTAR", "Smashed Altar"): [2],
    ("THE_DIVINE_FOUNTAIN", "Removed Curses"): [0], ("THE_DIVINE_FOUNTAIN", "Ignored"): [1],
    ("GHOSTS", "Became a Ghost"): [0], ("GHOSTS", "Ignored"): [1],
    ("GOLDEN_IDOL", "Take Wound"): [0, 2], ("GOLDEN_IDOL", "Take Damage"): [0, 3], ("GOLDEN_IDOL", "Lose Max HP"): [0, 4],
    ("GOLDEN_IDOL", "Ignored"): [1],
    ("GOLDEN_SHRINE", "Pray"): [0], ("GOLDEN_SHRINE", "Desecrate"): [1], ("GOLDEN_SHRINE", "Ignored"): [2],
    ("WING_STATUE", "Card Removal"): [0], ("WING_STATUE", "Gained Gold"): [1], ("WING_STATUE", "Ignored"): [2],
    ("THE_SSSSSERPENT", "AGREE"): [0], ("THE_SSSSSERPENT", "Ignored"): [1],
    ("LIVING_WALL", "Forget"): [0], ("LIVING_WALL", "Change"): [1], ("LIVING_WALL", "Grow"): [2],
    ("MASKED_BANDITS", "Paid Fearfully"): [0], ("MASKED_BANDITS", "Fought Bandits"): [1],
    ("MINDBLOOM", "Fight"): [0], ("MINDBLOOM", "Upgrade"): [1], ("MINDBLOOM", "Gold"): [2], ("MINDBLOOM", "Heal"): [3],
    ("HYPNOTIZING_COLORED_MUSHROOMS", "Fought Mushrooms"): [0],
    ("HYPNOTIZING_COLORED_MUSHROOMS", "Healed and dodged fight"): [1],
    ("MYSTERIOUS_SPHERE", "Fight"): [0], ("MYSTERIOUS_SPHERE", "Ignored"): [1],
    ("NLOTH", "Ignored"): [2],
    ("THE_NEST", "Stole From Cult"): [0], ("THE_NEST", "Joined the Cult"): [1],
    ("PURIFIER", "Purged"): [0], ("PURIFIER", "Ignored"): [1],
    ("SECRET_PORTAL", "Took Portal"): [0], ("SECRET_PORTAL", "Ignored"): [1],
    ("SENSORY_STONE", "Memory 1"): [0], ("SENSORY_STONE", "Memory 2"): [1], ("SENSORY_STONE", "Memory 3"): [2],
    ("SHINING_LIGHT", "Entered Light"): [0], ("SHINING_LIGHT", "Ignored"): [1],
    ("THE_CLERIC", "Healed"): [0], ("THE_CLERIC", "Card Removal"): [1], ("THE_CLERIC", "Leave"): [2],
    ("THE_JOUST", "Bet on Murderer"): [0], ("THE_JOUST", "Bet on Owner"): [1],
    ("THE_LIBRARY", "Read"): [0], ("THE_LIBRARY", "Heal"): [1],
    ("THE_MAUSOLEUM", "Opened"): [0], ("THE_MAUSOLEUM", "Ignored"): [1],
    ("THE_MOAI_HEAD", "Heal"): [0], ("THE_MOAI_HEAD", "Gave Idol"): [1], ("THE_MOAI_HEAD", "Ignored"): [2],
    ("THE_WOMAN_IN_BLUE", "Bought 1 Potion"): [0], ("THE_WOMAN_IN_BLUE", "Bought 2 Potions"): [1],
    ("THE_WOMAN_IN_BLUE", "Bought 3 Potions"): [2], ("THE_WOMAN_IN_BLUE", "Bought 0 Potions"): [3],
    ("TOMB_OF_LORD_RED_MASK", "Wore Mask"): [0], ("TOMB_OF_LORD_RED_MASK", "Paid"): [1],
    ("TOMB_OF_LORD_RED_MASK", "Ignored"): [2],
    ("TRANSMORGRIFIER", "Transformed"): [0], ("TRANSMORGRIFIER", "Ignored"): [1],
    ("UPGRADE_SHRINE", "Upgraded"): [0], ("UPGRADE_SHRINE", "Ignored"): [1],
    ("VAMPIRES", "Became a vampire (Vial)"): [0], ("VAMPIRES", "Became a vampire"): [1], ("VAMPIRES", "Ignored"): [2],
    ("WE_MEET_AGAIN", "Gave Potion"): [0], ("WE_MEET_AGAIN", "Paid Gold"): [1], ("WE_MEET_AGAIN", "Gave Card"): [2],
    ("WE_MEET_AGAIN", "Ignored"): [3],
    ("WINDING_HALLS", "Embrace Madness"): [0], ("WINDING_HALLS", "Writhe"): [1], ("WINDING_HALLS", "Max HP"): [2],
    ("WORLD_OF_GOOP", "Gather Gold"): [0], ("WORLD_OF_GOOP", "Left Gold"): [1],
    ("SCRAP_OOZE", "Fled"): [1],
}
SKULL = {"GOLD": 0, "CARD": 1, "COLORLESS": 1, "POTION": 2}
# the engine's events that take the same option until they end (his text says only how it ended)
REPEAT = {("SCRAP_OOZE", "Success"): 0, ("WHEEL_OF_CHANGE", None): 0, ("LAB", None): 0, ("BONFIRE_SPIRITS", None): 0}


def norm(name) -> str:
    return "".join(c for c in str(name).casefold() if c.isalnum())


def split_card(s: str) -> tuple[str, int]:
    base, plus, ups = str(s).rpartition("+")
    return (base, int(ups)) if plus and ups.isdigit() else (str(s), 0)


def card_is(card, name: str, strict: bool = True) -> bool:
    base, ups = split_card(name)
    return norm(sts.getCardStringId(card.id)) == norm(base) and (not strict or card.upgrade_count == ups)


def relic_is(relic, name: str) -> bool:
    return norm(sts.getRelicId(relic)) == norm(name)


def potion_is(potion, name: str) -> bool:
    got = norm(sts.getPotionStringId(potion))
    names = {norm(name), norm(name).replace("potion", "") + "potion"}
    if norm(name) == "steroidpotion":
        names.add("flexpotion")
    return got in names


def _by_floor(items, key="floor"):
    out = defaultdict(list)
    for x in items or ():
        out[int(x.get(key, -1))].append(x)
    return out


def act_rows(path_taken: list) -> list[list[str]]:
    """The map symbols of each act's rows (bosses left out): act 3's two bosses end one act."""
    acts, cur = [], []
    for s in path_taken or ():
        if s == "BOSS":
            if cur:
                acts.append(cur)
                cur = []
            continue
        cur.append(s)
    if cur:
        acts.append(cur)
    return acts


ACT_START = {2: 18, 3: 35, 4: 53}  # the first floor of each act (A20, act 3's two bosses)


class HumanReplay:
    def __init__(self, run: dict, start_act: int | None = None, after: str = "his", potions: str = "free"):
        """start_act: his state at that act's start (PLAN.md 14.2, part 11, the user's question of 2026-11-27 20:38):
        the acts before it follow his decisions, each of their fights is played at full HP and then his HP, max HP,
        gold and potions after that floor are set from his file (sync), so the act starts as his did, on his seed.
        after: who decides from start_act on, "his" (his file) or "ours" (decide() returns None).
        potions: "free" (our fight bot drinks as it likes) or "his" (the user's test of 2026-11-27 21:38: in a fight on
        a floor where his file has no potion used, potions_floor_usage, our bot holds none; they come back after it)."""
        self.run = run
        self.start_act = start_act
        self.after = after
        self.potion_mode = potions
        self.potion_floors = {int(f) for f in run.get("potions_floor_usage") or ()}
        self.hidden = []  # potions taken away for the fight in progress (potions "his")
        self.synced = 0  # fights before the start whose state was set from his file
        self.started = False  # the start's own sync done
        self.cards = _by_floor(run.get("card_choices"))
        self.potions = defaultdict(list)
        for x in run.get("potions_obtained") or ():
            self.potions[int(x["floor"])].append(x["key"])
        self.relics = defaultdict(list)
        for x in run.get("relics_obtained") or ():
            self.relics[int(x["floor"])].append(x["key"])
        self.camp = {int(x["floor"]): x for x in run.get("campfire_choices") or ()}
        self.buys = defaultdict(list)
        for item, f in zip(run.get("items_purchased") or (), run.get("item_purchase_floors") or ()):
            self.buys[int(f)].append(item)
        self.purges = defaultdict(list)
        for item, f in zip(run.get("items_purged") or (), run.get("items_purged_floors") or ()):
            self.purges[int(f)].append(item)
        self.boss_relics = list(run.get("boss_relics") or ())
        self.boss_i = 0
        self.events = {int(x["floor"]): x for x in run.get("event_choices") or ()}
        g = run.get("green_key_taken_log")
        self.green = int(g["floor"] if isinstance(g, dict) else g) if g not in (None, "") else None
        b = run.get("blue_key_relic_skipped_log")
        self.blue = int(b["floor"]) if isinstance(b, dict) and "floor" in b else None
        self.acts = act_rows(run.get("path_taken"))
        self.selects = defaultdict(lambda: defaultdict(list))  # floor -> kind -> card names, in order
        self._select_sources()
        self.plan = None  # (floor, event, remaining options)
        self.stats = Counter()
        self.first_miss = None
        self.neow_done = False
        self.debug = []  # with debug on: what each miss saw
        self.debug_on = False

    # ------------------------------------------------------------------ setup
    def _select_sources(self):
        r = self.run
        log = r.get("neow_bonus_log") or {}
        for k, names in (("upgrade", log.get("cardsUpgraded")), ("remove", log.get("cardsRemoved")),
                         ("transform", log.get("cardsTransformed"))):
            self.selects[0][k].extend(names or ())
        for f, c in self.camp.items():
            if c.get("key") == "SMITH" and c.get("data"):
                self.selects[f]["upgrade"].append(c["data"])
            if c.get("key") == "PURGE" and c.get("data"):
                self.selects[f]["remove"].append(c["data"])
        for f, names in self.purges.items():
            self.selects[f]["remove"].extend(names)
        for f, e in self.events.items():
            self.selects[f]["upgrade"].extend(e.get("cards_upgraded") or ())
            self.selects[f]["remove"].extend(e.get("cards_removed") or ())
            self.selects[f]["transform"].extend(e.get("cards_transformed") or ())
            self.selects[f]["obtain"].extend(e.get("cards_obtained") or ())

    # ------------------------------------------------------------------ bookkeeping
    def miss(self, gc, kind: str, why: str = ""):
        self.stats["miss_" + kind] += 1
        if self.debug_on:
            self.debug.append(f"floor {gc.floor_num} {kind}: {why}")
        if self.first_miss is None:
            self.first_miss = {"floor": int(gc.floor_num), "kind": kind}
        return None

    def summary(self) -> dict:
        return {"his": self.stats.get("human", 0), "misses": {k[5:]: v for k, v in self.stats.items() if k.startswith("miss_")},
                "first_miss": self.first_miss, **({"synced": self.synced, "start_deck": getattr(self, "start_deck", None)} if self.start_act else {}),
                **({k: self.stats.get(k, 0) for k in ("fights_without_potions", "fights_with_potions", "potions_hidden")}
                   if self.potion_mode == "his" else {})}

    def take(self, a):
        self.stats["human"] += 1
        return a

    # ------------------------------------------------------------------ decide
    # ------------------------------------------------------------------ his state before start_act
    def syncing(self, gc) -> bool:
        return self.start_act is not None and int(gc.act) < self.start_act

    def before_fight(self, gc):
        """A fight before start_act: at full HP, so that our fight bot does not end his game early. Later (potions
        "his"): on a floor where he drank no potion, our bot holds none in this fight."""
        if self.syncing(gc):
            gc.cur_hp = gc.max_hp
            return
        if self.potion_mode == "his" and int(gc.floor_num) not in self.potion_floors:
            empty = (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)
            slots = list(gc.potion_slots)
            self.hidden = [p for p in slots if p not in empty]
            for i in reversed(range(len(slots))):
                if slots[i] not in empty:
                    gc.discard_potion(i)
            self.stats["fights_without_potions"] += 1
            self.stats["potions_hidden"] += len(self.hidden)
        elif self.potion_mode == "his":
            self.stats["fights_with_potions"] += 1

    def after_fight(self, gc):
        """After a fight before start_act: his HP and max HP at the end of that floor, his gold entering it (the
        fight's gold reward is still to be taken) and his potions after it before its rewards (those he took there
        are still to be taken). Potions hidden for the fight come back."""
        if self.hidden:
            if gc.outcome == sts.GameOutcome.UNDECIDED:
                for p in self.hidden:
                    gc.obtain_potion(p)
            self.hidden = []
        if not self.syncing(gc) or gc.outcome != sts.GameOutcome.UNDECIDED:
            return
        f = int(gc.floor_num)
        got_here = [x["key"] for x in self.run.get("potions_obtained") or () if int(x.get("floor", -1)) == f]
        self._set(gc, f, gold_floor=f - 1, potions_floor=f + 1, minus=got_here)
        self.synced += 1

    def at_start(self, gc):
        """The first screen of start_act: his state entering its first floor, exactly."""
        if self.start_act is None or self.started or int(gc.act) < self.start_act:
            return
        self.started = True
        first = ACT_START[self.start_act]
        self._set(gc, first - 1, gold_floor=first - 1, potions_floor=first, minus=[])
        self.start_deck = sorted([c.id.name, int(c.upgrade_count)] for c in gc.deck)

    def _set(self, gc, f: int, gold_floor: int, potions_floor: int, minus: list):
        """HP and max HP at the end of floor f, gold at the end of gold_floor, potions entering potions_floor less
        `minus` (his potion keys)."""
        r = self.run
        hp, mx, gold = (r.get(k) or [] for k in ("current_hp_per_floor", "max_hp_per_floor", "gold_per_floor"))
        if 0 <= f - 1 < min(len(hp), len(mx)):
            gc.max_hp = int(mx[f - 1])
            gc.cur_hp = max(1, min(int(hp[f - 1]), int(mx[f - 1])))
        if 0 <= gold_floor - 1 < len(gold):
            gc.gold = int(gold[gold_floor - 1])
        held = his_potions(r, potions_floor)
        if held is None:
            self.stats["sync_no_potions"] += 1
            return
        from human_fights import potion_name
        held = list(held)
        for k in minus:
            n = potion_name(k)
            if n in held:
                held.remove(n)
        for i in reversed(range(int(gc.potion_capacity))):
            if gc.potion_slots[i] not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID):
                gc.discard_potion(i)
        for name in held[: int(gc.potion_capacity)]:
            gc.obtain_potion(getattr(sts.Potion, name))

    def decide(self, gc, actions):
        """His action on this screen, or None (the game's own policy decides; a miss when his record says something
        the screen does not offer)."""
        self.at_start(gc)
        if self.start_act is not None and self.after == "ours" and int(gc.act) >= self.start_act:
            return None
        screen = gc.screen_state
        try:
            if screen == SCREEN.EVENT_SCREEN:
                if gc.cur_event == sts.Event.NEOW:
                    return self._neow(gc, actions)
                return self._event(gc, actions)
            if screen == SCREEN.REWARDS:
                return self._rewards(gc, actions)
            if screen == SCREEN.MAP_SCREEN:
                return self._path(gc, actions)
            if screen == SCREEN.REST_ROOM:
                return self._rest(gc, actions)
            if screen == SCREEN.SHOP_ROOM:
                return self._shop(gc, actions)
            if screen == SCREEN.BOSS_RELIC_REWARDS:
                return self._boss_relic(gc, actions)
            if screen == SCREEN.CARD_SELECT:
                return self._select(gc, actions)
            if screen == SCREEN.TREASURE_ROOM:
                return self.take(next(a for a in actions if a.getDesc(gc).startswith("open")))
        except StopIteration:
            return self.miss(gc, enum(screen).lower())
        return None

    def _neow(self, gc, actions):
        rewards = gc.screen_state_info.neowRewards
        want_b, want_d = self.run.get("neow_bonus"), self.run.get("neow_cost")
        best = None
        for a in actions:
            if a.idx1 >= len(rewards):
                continue
            o = rewards[a.idx1]
            if enum(o.r) == want_b:
                if enum(o.d) == want_d or (want_d == "NONE" and enum(o.d) in ("NONE", "LOSE_STARTER_RELIC")):
                    return self.take(a)
                best = best or a
        if best is not None:
            return self.take(best)
        return self.miss(gc, "neow", f"his {want_b} {want_d}; offered " + ", ".join(
            f"{enum(rewards[a.idx1].r)} {enum(rewards[a.idx1].d)}" for a in actions if a.idx1 < len(rewards)))

    def _event(self, gc, actions):
        ev = enum(gc.cur_event)
        f = int(gc.floor_num)
        rec = self.events.get(f)
        if rec is None:
            return self.miss(gc, "event", f"{ev}: no event of his on this floor")
        choice = rec.get("player_choice") or ""
        opts = {a.idx1: a for a in actions}
        if self.plan is None or self.plan[0] != f or self.plan[1] != ev:
            plan = self._event_plan(gc, ev, choice, rec)
            if plan is None:
                if len(actions) == 1:
                    return self.take(actions[0])
                return self.miss(gc, "event", f"{ev} / his {rec.get('event_name')}: {choice!r} not in the table")
            self.plan = (f, ev, list(plan))
        rest = self.plan[2]
        if rest == ["repeat"]:
            key = (ev, choice) if (ev, choice) in REPEAT else (ev, None)
            i = REPEAT.get(key, 0)
            return self.take(opts[i]) if i in opts else (self.take(actions[0]) if len(actions) == 1 else self.miss(gc, "event"))
        if not rest:
            return self.take(actions[0]) if len(actions) == 1 else self.miss(gc, "event")
        i = rest.pop(0)
        if i in opts:
            return self.take(opts[i])
        return self.miss(gc, "event")

    def _event_plan(self, gc, ev: str, choice: str, rec: dict):
        if (ev, choice) in EVENT_PLANS:
            return EVENT_PLANS[(ev, choice)]
        if (ev, choice) in REPEAT or (ev, None) in REPEAT:
            return ["repeat"]
        if ev == "DEAD_ADVENTURER":
            m = re.search(r"(\d+)", choice)
            if m:
                return [0] * int(m.group(1)) + [1]
        if ev == "KNOWING_SKULL":
            return [SKULL[t] for t in choice.split() if t in SKULL] + [3]
        if ev == "NLOTH" and choice == "Traded Relic":
            lost = (rec.get("relics_lost") or [None])[0]
            info = gc.screen_state_info
            for i, idx in enumerate((info.relicIdx0, info.relicIdx1)):
                try:
                    if lost and relic_is(gc.relics[idx].id, lost):
                        return [i]
                except Exception:
                    break
            return None
        return None

    def _rewards(self, gc, actions):
        f = int(gc.floor_num)
        rc = gc.screen_state_info.rewards_container
        skip = None
        for a in actions:
            t = a.rewards_action_type
            if t == RAT.GOLD:
                return self.take(a)
            if t == RAT.SKIP:
                skip = a
        keys = [a for a in actions if a.rewards_action_type == RAT.KEY]
        relics = [a for a in actions if a.rewards_action_type == RAT.RELIC]
        if keys:
            want_key = (self.green == f) or (self.blue == f)
            if want_key:
                return self.take(keys[0])
        for a in relics:
            return self.take(a)  # he takes every relic but the one a sapphire key replaces (taken above)
        # potions: the engine drops them on his floors, but often another kind (its potion stream goes another way),
        # so he takes as many as his file says he took there, the one of his kind first
        pots = [a for a in actions if a.rewards_action_type == RAT.POTION]
        left = self.potions.get(f, [])
        if pots and left:
            for a in pots:
                hit = next((n for n in left if potion_is(rc.potions[a.idx1], n)), None)
                if hit is not None:
                    left.remove(hit)
                    return self.take(a)
            left.pop(0)
            self.stats["potion_other_kind"] += 1
            return self.take(pots[0])
        groups = defaultdict(list)
        for a in actions:
            if a.rewards_action_type == RAT.CARD:
                groups[a.idx1].append(a)
        entries = self.cards.get(f, [])
        for g, all_acts in sorted(groups.items()):
            n = len(rc.cards[g])
            acts = [a for a in all_acts if a.idx2 < n]
            bowl = next((a for a in all_acts if a.idx2 >= n), None)  # Singing Bowl's +2 max HP instead of a card
            offered = [rc.cards[g][a.idx2] for a in acts]
            entry = self._card_entry(entries, offered)
            if entry is not None and entry.get("picked") == "Singing Bowl" and bowl is not None:
                entry["_used"] = True
                return self.take(bowl)
            if entry is None:
                return self.miss(gc, "card_reward", "offered " + ", ".join(
                    f"{sts.getCardStringId(c.id)}+{c.upgrade_count}" for c in offered) + " | his " + "; ".join(
                    f"{e.get('picked')} / {e.get('not_picked')}{' used' if e.get('_used') else ''}" for e in entries))
            picked = entry.get("picked")
            if picked in (None, "SKIP", "Singing Bowl"):
                continue  # a group he left: it stays on the screen until the skip below (the entry stays unused)
            a = next((a for a, c in zip(acts, offered) if card_is(c, picked)), None) or \
                next((a for a, c in zip(acts, offered) if card_is(c, picked, strict=False)), None)
            entry["_used"] = True
            if a is None:
                return self.miss(gc, "card_reward")
            return self.take(a)
        if skip is not None:
            return self.take(skip)
        return None

    @staticmethod
    def _card_entry(entries, offered):
        best, score = None, -1
        for e in entries:
            if e.get("_used"):
                continue
            names = [e.get("picked")] + list(e.get("not_picked") or ())
            hits = sum(any(card_is(c, n, strict=False) for c in offered) for n in names if n not in (None, "SKIP", "Singing Bowl"))
            if hits > score:
                best, score = e, hits
        return best if best is not None and score >= max(1, len(offered) - 1) else None

    def _path(self, gc, actions):
        if len(actions) == 1:
            return self.take(actions[0])
        act = int(gc.act)
        rows = self.acts[act - 1] if 0 < act <= len(self.acts) else None
        y = int(gc.cur_map_node_y) + 1
        if not rows or y >= len(rows):
            return self.miss(gc, "path")
        m = gc.map
        from stsbot.strategy.act3_policy import room_name

        def sym(x, yy):
            return SYM.get(room_name(m, x, yy), "x")

        def fits(x, yy):
            if sym(x, yy) != rows[yy]:
                return False
            if yy == len(rows) - 1:
                return True
            return any(fits(int(nx), yy + 1) for nx in m.edges(x, yy))

        ok = [a for a in actions if fits(int(a.idx1), y)]
        if not ok:
            return self.miss(gc, "path")
        if len(ok) > 1:
            self.stats["path_ambiguous"] += 1
        return self.take(ok[0])

    def _rest(self, gc, actions):
        c = self.camp.get(int(gc.floor_num))
        if c is None:
            return self.miss(gc, "rest")
        want = REST_KEYS.get(c.get("key"))
        a = next((a for a in actions if a.getDesc(gc) == want), None)
        return self.take(a) if a is not None else self.miss(gc, "rest")

    def _shop(self, gc, actions):
        f = int(gc.floor_num)
        shop = gc.screen_state_info.shop
        want = self.buys.get(f, [])
        leave = None
        for a in actions:
            d = a.getDesc(gc)
            if d == "skip shop":
                leave = a
                continue
            item = None
            if d.startswith("buy card remove"):
                if self.purges.get(f) and not self.stats.get(f"_purged{f}"):
                    self.stats[f"_purged{f}"] = 1
                    return self.take(a)
                continue
            if d.startswith("buy card"):
                c = shop.cards[a.idx1]
                item = next((n for n in want if card_is(c, n, strict=False)), None)
            elif d.startswith("buy relic"):
                item = next((n for n in want if relic_is(shop.relics[a.idx1], n)), None)
            elif d.startswith("buy potion"):
                item = next((n for n in want if potion_is(shop.potions[a.idx1], n)), None)
            if item is not None:
                want.remove(item)
                return self.take(a)
        if want:
            self.stats["miss_shop_item"] += len(want)
            want.clear()
        return self.take(leave) if leave is not None else None

    def _boss_relic(self, gc, actions):
        if gc.floor_num == 0:  # Neow's boss relic swap: the one he ended the run with
            names = set(norm(x) for x in self.run.get("relics") or ())
            for a in actions:
                d = a.getDesc(gc)
                if d.startswith("boss relic reward"):
                    if norm(sts.getRelicId(gc.screen_state_info.boss_relics[a.idx1])) in names:
                        return self.take(a)
            return self.miss(gc, "neow")
        if self.boss_i >= len(self.boss_relics):
            return self.miss(gc, "boss_relic")
        e = self.boss_relics[self.boss_i]
        self.boss_i += 1
        picked = e.get("picked")
        for a in actions:
            d = a.getDesc(gc)
            if picked in (None, "SKIP") and d.startswith("skip"):
                return self.take(a)
            if d.startswith("boss relic reward") and picked and relic_is(gc.screen_state_info.boss_relics[a.idx1], picked):
                return self.take(a)
        return self.miss(gc, "boss_relic")

    def _select(self, gc, actions):
        f = int(gc.floor_num)
        kind = enum(gc.screen_state_info.select_screen_type)
        k = ("upgrade" if "UPGRADE" in kind and "TRANSFORM" not in kind else "transform" if "TRANSFORM" in kind
             else "remove" if kind in ("REMOVE", "BONFIRE_SPIRITS") else "obtain" if kind in ("DUPLICATE", "OBTAIN") else None)
        if k is None:
            return None
        names = self.selects[f][k]
        cards = gc.screen_state_info.to_select_cards
        for strict in (True, False):
            for n in list(names):
                for a in actions:
                    if a.idx1 < len(cards) and card_is(cards[a.idx1], n, strict):
                        names.remove(n)
                        return self.take(a)
        return self.miss(gc, "select", f"{kind}: his {dict((kk, list(v)) for kk, v in self.selects[f].items())}")


def enum(v) -> str:
    return str(v).split(".")[-1]


def ironclad_a20(run: dict) -> bool:
    return (run.get("character_chosen") == "IRONCLAD" and run.get("ascension_level") == 20 and not run.get("is_daily")
            and not run.get("chose_seed") and not run.get("is_trial") and not run.get("is_endless"))


def why_not(run: dict) -> str | None:
    """None when our engine plays this run's game (an Ironclad A20 run, not abandoned, whose Neow options in the
    engine are the ones his file lists: all four when the file has the skipped ones, else his choice among them),
    else the reason. In about half of the newest game version's runs the engine offers other Neow options (another
    random stream; not found why), and those games go another way from the first floor."""
    if not ironclad_a20(run):
        return "not Ironclad A20"
    if not run.get("victory") and not run.get("killed_by"):
        return "abandoned"
    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(run["seed_played"]), 20)
    offered = sorted(enum(o.r) for o in gc.screen_state_info.neowRewards)
    skipped = list(run.get("neow_bonuses_skipped_log") or ())
    if skipped:
        return None if offered == sorted([run.get("neow_bonus")] + skipped) else "other Neow options"
    return None if run.get("neow_bonus") in offered else "other Neow options"


def his_result(run: dict) -> dict:
    """His own game: the Heart killed, act 4 reached, the floor."""
    floor = int(run.get("floor_reached") or 0)
    return {"heart": bool(run.get("victory")) and floor >= 56, "act4": floor >= 53, "floor": floor,
            "killed_by": run.get("killed_by")}


def his_potions(run: dict, floor: int) -> list | None:
    """His potions entering `floor` as engine Potion names (scripts/human_fights.py potions_at), or None."""
    import sys
    from pathlib import Path
    scripts = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    from human_fights import potions_at
    held, _why = potions_at(run, floor)
    return held


def start_ok(run: dict, start_act: int) -> bool:
    """His game reached start_act and his potions there can be rebuilt from his file."""
    first = ACT_START[start_act]
    return int(run.get("floor_reached") or 0) >= first and his_potions(run, first) is not None
