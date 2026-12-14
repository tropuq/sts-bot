"""Rows for the dashboard's Parquet tables, written by the training processes."""
from __future__ import annotations

import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import slaythespire as sts

from stsbot.fileio import replace_file
from stsbot.game import card_key, enum_name, monster_id, potion_list, relic_id
from stsbot.schema import SCHEMAS
from stsbot.train.common import dump_json, now_utc


class ParquetSink:
    """Buffers rows of one table and writes them as numbered files (atomic renames)."""

    def __init__(self, batch_dir: Path, table: str, tag: str, every_rows: int = 200, every_s: float = 120.0):
        self.dir = batch_dir / table
        self.table = table
        self.tag = tag
        self.every_rows = every_rows
        self.every_s = every_s
        self.rows: list[dict] = []
        self.seq = self._last_seq()
        self.last = time.time()

    def _last_seq(self) -> int:
        """Number of this tag's newest file already there. A restarted worker carries on after it;
        starting again from 1 would replace its first files."""
        seqs = [p.stem.rpartition("-")[2] for p in self.dir.glob(f"{self.tag}-*.parquet")]
        return max((int(s) for s in seqs if s.isdigit()), default=0)

    def add(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.every_rows or time.time() - self.last >= self.every_s:
            self.flush()

    def flush(self) -> None:
        self.last = time.time()
        if not self.rows:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seq += 1
        name = f"{self.tag}-{self.seq:05d}.parquet"
        tmp = self.dir / f".{name}.tmp"
        pq.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMAS[self.table]), tmp, compression="zstd")
        replace_file(tmp, self.dir / name)
        self.rows = []


def start_info(gc, bc) -> dict:
    """What the fight starts with, read before it is played."""
    return {
        "monsters": [monster_id(bc.monsters[i]) for i in range(len(bc.monsters))
                     if bc.monsters[i].id != sts.MonsterId.INVALID],
        "deck": sorted(card_key(c) for c in gc.deck),
        "relics": [relic_id(r.id) for r in gc.relics],
        "potions": potion_list(bc.potion_slots),
        "room": enum_name(gc.cur_room),
        "floor": gc.floor_num,
        "act": gc.act,
    }


def camp_row(fight_id: str, sc, info: dict, rec, labels: dict) -> dict:
    """labels: batch, source, train_run, checkpoint, train_step, train_hours, policy, testset,
    temperature, beta, alpha."""
    return {
        "fight_id": fight_id, **labels,
        "scenario": sc.id or "random", "seed": sc.seed, "ascension": sc.ascension,
        "act": info["act"], "kind": sc.kind, "floor": info["floor"], "room": info["room"],
        "encounter": sc.encounter, "monsters": info["monsters"], "deck_size": len(info["deck"]),
        "deck": info["deck"], "relics": info["relics"], "potions_before": info["potions"],
        "potions_used": rec.potions_used, "hp_before": rec.hp_start, "max_hp": rec.max_hp,
        "hp_end": rec.hp_end, "won": rec.won, "turns": rec.turns, "n_actions": rec.n_actions,
        "value_start": rec.value_start, "p_win_start": rec.p_win_start, "plans": rec.plans,
        "mean_nodes": rec.nodes / rec.plans if rec.plans else None, "max_nodes": rec.max_nodes,
        "cut_by_budget": rec.cut_by_budget, "deep_decisions": rec.deep_decisions,
        "deep_turns": rec.deep_turns, "search_targets": rec.search_targets,
        "samples": 0 if rec.samples is None else int(len(rec.samples["dead"])), "states": rec.states,
        "duration_s": rec.duration_s, "finished_at": now_utc(),
    }


def write_batch_meta(batch_dir: Path, meta: dict) -> None:
    """meta.json for the dashboard's batch list (same keys as stsbot.collect)."""
    dump_json(batch_dir / "meta.json", meta)
