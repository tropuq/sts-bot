"""Turns one game into rows of the tables in schema.py.

The driver calls, in order:
  observe(gc)                  before every step; opens/closes rooms and screen visits
  decision(...) + decision_done(gc)   around each out-of-combat action
  battle_begin / battle_step / battle_end   around each fight
  finish(gc, error)            once, at the end

tables: the tables to fill (default: all). Without "decisions" or "offers" it skips building their rows
(the option descriptions and the screens' offers), which a training game would drop anyway; the
other tables come out the same.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone

import slaythespire as sts

from stsbot.game import (EMPTY_POTION, INVALID_POTION, card_id, card_key, delta, enum_name,
                         monster_id, potion_id, relic_id, snapshot)
from stsbot.schema import TABLES

SCREEN = sts.ScreenState


def _instance_key(ci) -> str:
    base = sts.getCardStringId(ci.id)
    n = ci.upgrade_count
    return f"{base}+{n}" if n else base


def _status_dict(obj, enum) -> dict:
    """The nonzero statuses of a player or monster as {NAME: amount} (the replay view shows them as in the game)."""
    out = {}
    for name, st in enum.__members__.items():
        if name == "INVALID":
            continue
        try:
            v = obj.getStatus(st)
        except Exception:
            continue
        if v:
            out[name] = v
    return out


def _clean_desc(text: str) -> str:
    return " ".join(text.replace("{", "").replace("}", "").split())


class RunRecorder:
    def __init__(self, run_id: str, info: dict, detail: bool = False, tables=None):
        self.run_id = run_id
        self.info = info
        self.detail = detail
        self.keep = set(TABLES if tables is None else tables)
        self.rows = {t: [] for t in TABLES}
        self.room = None              # the open rooms row
        self.room_exit = None         # snapshot taken just before the map move that left the room
        self.visit = None             # the open screen visit (for offers)
        self.pending = None           # decision row waiting for its result
        self.battle = None
        self.decision_idx = 0
        self.n_battles = 0
        self.key_floors = {}
        self.death_encounter = None
        self.started_at = datetime.now(timezone.utc)
        self.t0 = time.perf_counter()

    # ---------------------------------------------------------------- rooms and visits
    def observe(self, gc):
        if self.room is None or gc.floor_num != self.room["floor"]:
            self._close_room(gc)
            self._open_room(gc)
        key = (gc.floor_num, int(gc.screen_state))
        # Buying a card removal opens a card-select screen inside the shop; the shop visit
        # stays open through it, or the removal would land outside the visit.
        if (self.visit is not None and self.visit["key"] == (gc.floor_num, int(SCREEN.SHOP_ROOM))
                and gc.screen_state == SCREEN.CARD_SELECT):
            return
        if self.visit is None or self.visit["key"] != key:
            self._close_visit(gc)
            self._open_visit(gc, key)

    def _open_room(self, gc):
        s = snapshot(gc)
        self.room = {
            "run_id": self.run_id, "floor": gc.floor_num, "act": gc.act,
            "room": enum_name(gc.cur_room), "x": gc.cur_map_node_x, "y": gc.cur_map_node_y,
            "hp_before": s.hp, "max_hp_before": s.max_hp, "gold_before": s.gold,
            "encounter": None, "died": False,
            # For a "?" room this is what it turned into: an event name, or MONSTER/SHOP/TREASURE.
            "event": enum_name(gc.cur_event) if gc.cur_room == sts.Room.EVENT else None,
        }

    def _close_room(self, gc, died: bool = False):
        if self.room is None:
            return
        s = self.room_exit if (self.room_exit is not None and not died) else snapshot(gc)
        self.room.update(hp_after=s.hp, max_hp_after=s.max_hp, gold_after=s.gold, died=died)
        self.rows["rooms"].append(self.room)
        self.room = None
        self.room_exit = None

    def _offer(self, gc, context, kind, item, upgrades=0, price=None, grp=0):
        return {"context": context, "kind": kind, "item": item, "upgrades": upgrades,
                "price": price, "grp": grp}

    def _open_visit(self, gc, key):
        screen = gc.screen_state
        info = gc.screen_state_info
        offers = []
        if "offers" not in self.keep:
            self.visit = {"key": key, "offers": offers}
            return
        if screen == SCREEN.REWARDS:
            r = info.rewards_container
            for gi, group in enumerate(r.cards):
                for c in group:
                    offers.append(self._offer(gc, "card_reward", "card", card_id(c), c.upgrade_count, None, gi))
            for rel in r.relics:
                offers.append(self._offer(gc, "reward", "relic", relic_id(rel)))
            for p in r.potions:
                if p not in (EMPTY_POTION, INVALID_POTION):
                    offers.append(self._offer(gc, "reward", "potion", potion_id(p)))
            if r.emerald_key:
                offers.append(self._offer(gc, "reward", "key", "emerald"))
            if r.sapphire_key:
                offers.append(self._offer(gc, "reward", "key", "sapphire"))
        elif screen == SCREEN.SHOP_ROOM:
            shop = info.shop
            prices = list(shop.prices)
            for i, c in enumerate(shop.cards):
                if c.id != sts.CardId.INVALID:
                    offers.append(self._offer(gc, "shop", "card", card_id(c), c.upgrade_count, prices[i]))
            for i, rel in enumerate(shop.relics):
                if rel != sts.RelicId.INVALID:
                    offers.append(self._offer(gc, "shop", "relic", relic_id(rel), 0, prices[7 + i]))
            for i, p in enumerate(shop.potions):
                if p not in (EMPTY_POTION, INVALID_POTION):
                    offers.append(self._offer(gc, "shop", "potion", potion_id(p), 0, prices[10 + i]))
            if shop.remove_cost is not None:
                offers.append(self._offer(gc, "shop", "remove", "remove", 0, shop.remove_cost))
        elif screen == SCREEN.BOSS_RELIC_REWARDS:
            for rel in info.boss_relics:
                offers.append(self._offer(gc, "boss_relic", "relic", relic_id(rel)))
        self.visit = {"key": key, "room": enum_name(gc.cur_room), "floor": gc.floor_num,
                      "act": gc.act, "snap": snapshot(gc), "offers": offers}

    def _close_visit(self, gc):
        v, self.visit = self.visit, None
        if v is None or not v["offers"]:
            return
        d = delta(v["snap"], snapshot(gc))
        cards = Counter(d.cards_added)
        relics = Counter(d.relics_added)
        potions = Counter(d.potions_added)
        taken_groups = set()
        for o in v["offers"]:
            taken = False
            if o["kind"] == "card":
                k = o["item"] + (f"+{o['upgrades']}" if o["upgrades"] else "")
                one_per_group = o["context"] == "card_reward"
                if cards[k] > 0 and not (one_per_group and o["grp"] in taken_groups):
                    cards[k] -= 1
                    taken = True
                    if one_per_group:
                        taken_groups.add(o["grp"])
            elif o["kind"] == "relic":
                if relics[o["item"]] > 0:
                    relics[o["item"]] -= 1
                    taken = True
            elif o["kind"] == "potion":
                if potions[o["item"]] > 0:
                    potions[o["item"]] -= 1
                    taken = True
            elif o["kind"] == "key":
                taken = o["item"] in d.keys_added
            elif o["kind"] == "remove":
                taken = bool(d.cards_removed) and d.gold < 0
            self.rows["offers"].append({
                "run_id": self.run_id, "floor": v["floor"], "act": v["act"], "room": v["room"],
                **o, "taken": taken,
            })

    # ---------------------------------------------------------------- decisions
    @staticmethod
    def _map_room(gc, x: int) -> str:
        y = gc.cur_map_node_y + 1
        if y >= 15:  # the boss node is outside the 7x15 grid (the engine answers INVALID there)
            return "BOSS"
        try:
            return enum_name(gc.map.get_room_type(x, y))
        except Exception:
            return "UNKNOWN"

    def decision(self, gc, actions, action, meta: dict):
        s = snapshot(gc)
        screen = gc.screen_state
        if screen == SCREEN.MAP_SCREEN:
            self.room_exit = s
        event = enum_name(gc.cur_event) if screen == SCREEN.EVENT_SCREEN else None
        if event and self.room is not None and self.room["event"] is None:
            self.room["event"] = event
        if "decisions" not in self.keep:  # the snapshot still gives the keys' floors (decision_done)
            self.pending = (None, s)
            return
        bits = [a.bits for a in actions]
        if screen == SCREEN.MAP_SCREEN:
            # Map moves are stored as 'x:ROOM' so path statistics need no map lookups later.
            def describe(a):
                return f"{a.idx1}:{self._map_room(gc, a.idx1)}"
        elif screen == SCREEN.EVENT_SCREEN and gc.cur_event == sts.Event.NEOW:
            # The engine calls Neow's rewards 'event option N'; store what they are.
            neow = gc.screen_state_info.neowRewards

            def describe(a):
                o = neow[a.idx1]
                return f"neow {enum_name(o.r)} {enum_name(o.d)}"
        else:
            def describe(a):
                return a.getDesc(gc)
        row = {
            "run_id": self.run_id, "idx": self.decision_idx, "floor": gc.floor_num, "act": gc.act,
            "room": enum_name(gc.cur_room), "screen": enum_name(screen), "event": event,
            "select": enum_name(gc.screen_state_info.select_screen_type) if screen == SCREEN.CARD_SELECT else None,
            "n_options": len(actions), "options": [describe(a) for a in actions],
            "chosen": describe(action), "chosen_idx": bits.index(action.bits) if action.bits in bits else -1,
            "policy": meta.get("policy"), "value": meta.get("value"), "prob": meta.get("prob"),
            "hp": s.hp, "max_hp": s.max_hp, "gold": s.gold, "deck_size": s.deck_size,
        }
        self.pending = (row, s)

    def decision_done(self, gc):
        row, s = self.pending
        self.pending = None
        d = delta(s, snapshot(gc))
        for k in d.keys_added:
            self.key_floors.setdefault(k, gc.floor_num)
        if row is not None:
            row.update(
                cards_added=d.cards_added, cards_removed=d.cards_removed, cards_upgraded=d.cards_upgraded,
                relics_added=d.relics_added, relics_removed=d.relics_removed,
                potions_added=d.potions_added, potions_removed=d.potions_removed, keys_added=d.keys_added,
                gold_delta=d.gold, hp_delta=d.hp, max_hp_delta=d.max_hp,
            )
            self.rows["decisions"].append(row)
        self.decision_idx += 1

    # ---------------------------------------------------------------- battles
    def battle_begin(self, gc, bc):
        s = snapshot(gc)
        encounter = enum_name(gc.encounter)
        self.battle = {
            "run_id": self.run_id, "floor": gc.floor_num, "act": gc.act, "room": enum_name(gc.cur_room),
            # Empty slots (e.g. the Collector's or Gremlin Leader's later summons) are INVALID.
            "encounter": encounter, "monsters": [monster_id(bc.monsters[i]) for i in range(len(bc.monsters))
                                                 if bc.monsters[i].id != sts.MonsterId.INVALID],
            "hp_before": s.hp, "max_hp_before": s.max_hp, "gold_before": s.gold,
            "potions_before": sorted(s.potions.elements()), "deck_size": s.deck_size,
            "_t": time.perf_counter(), "_step": 0,
        }
        if self.room is not None:
            self.room["encounter"] = encounter

    def battle_step(self, bc, action):
        """Detail mode only: one row per in-battle action, with the state before it."""
        b = self.battle
        p = bc.player
        monsters = []
        extra_mons = []
        for i in range(len(bc.monsters)):
            m = bc.monsters[i]
            if not m.isAlive():
                continue
            dmg, hits = m.get_move_base_damage(bc)
            monsters.append({
                "id": monster_id(m), "hp": m.curHp, "max_hp": m.maxHp, "block": m.block,
                "move": enum_name(sts.MonsterMoveId(m.moveHistory[0])), "dmg": dmg, "hits": hits,
                "strength": m.strength,
            })
            extra_mons.append({"slot": i, "status": _status_dict(m, sts.MonsterStatus)})
        self.rows["steps"].append({
            "run_id": self.run_id, "floor": b["floor"], "encounter": b["encounter"], "step": b["_step"],
            "turn": bc.turn, "action_type": enum_name(action.get_action_type()),
            "action": _clean_desc(action.print_desc(bc)),
            "hp": p.curHp, "block": p.block, "energy": p.energy,
            "hand": [_instance_key(ci) for ci in bc.cards.hand], "monsters": monsters,
            # What the game screen also shows, as JSON (new recordings only; the replay copes without it).
            "extra": json.dumps({
                "max_hp": p.maxHp, "src": action.get_source_idx(), "target": action.get_target_idx(),
                "pstatus": _status_dict(p, sts.PlayerStatus),
                "hand_cost": [ci.costForTurn for ci in bc.cards.hand],
                "potions": [("" if x in (EMPTY_POTION, INVALID_POTION) else potion_id(x)) for x in bc.potion_slots],
                "piles": [len(bc.cards.drawPile), len(bc.cards.discardPile), len(bc.cards.exhaustPile)],
                # what is in each pile, as {card: count} (the draw pile is shown sorted, as in the game)
                "pile_cards": [dict(Counter(_instance_key(ci) for ci in pile))
                               for pile in (bc.cards.drawPile, bc.cards.discardPile, bc.cards.exhaustPile)],
                "monsters": extra_mons}, separators=(",", ":")),
        })
        b["_step"] += 1

    def battle_end(self, gc, *, hp_end, turns, won, n_actions, cards_played, potions_used):
        b = self.battle
        self.battle = None
        s = snapshot(gc)
        b.update(hp_end=hp_end, hp_after=s.hp, max_hp_after=s.max_hp, gold_after=s.gold,
                 potions_used=potions_used, turns=turns, won=won, n_actions=n_actions,
                 cards_played=cards_played, duration_s=time.perf_counter() - b.pop("_t"))
        b.pop("_step")
        self.rows["battles"].append(b)
        self.n_battles += 1
        if not won:
            self.death_encounter = b["encounter"]

    # ---------------------------------------------------------------- end of game
    def finish(self, gc, error: str | None = None):
        if self.pending is not None:   # the failing decision never finished
            self.pending = None
        self._close_visit(gc)
        died = gc.outcome == sts.GameOutcome.PLAYER_LOSS
        death_room = enum_name(gc.cur_room) if died else None
        self._close_room(gc, died=died)
        if error:
            outcome = "error"
        elif gc.outcome == sts.GameOutcome.PLAYER_VICTORY:
            outcome = "heart" if gc.act >= 4 else "act3"
        elif died:
            outcome = "loss"
        else:
            outcome = "error"
        s = snapshot(gc)
        self.rows["runs"].append({
            "run_id": self.run_id, **self.info, "character": "IRONCLAD",
            "outcome": outcome, "victory": gc.outcome == sts.GameOutcome.PLAYER_VICTORY,
            "floor": gc.floor_num, "act": gc.act,
            "death_room": death_room,
            "death_encounter": self.death_encounter if died else None,
            "hp": s.hp, "max_hp": s.max_hp, "gold": s.gold,
            "deck": sorted(s.deck.elements()), "relics": sorted(s.relics.elements()),
            "potions": sorted(s.potions.elements()),
            "ruby_floor": self.key_floors.get("ruby"), "emerald_floor": self.key_floors.get("emerald"),
            "sapphire_floor": self.key_floors.get("sapphire"),
            "n_battles": self.n_battles, "n_decisions": self.decision_idx,
            "duration_s": time.perf_counter() - self.t0, "started_at": self.started_at,
            "error": error,
        })
