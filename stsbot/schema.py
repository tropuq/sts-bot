"""Parquet schemas of the collected data. One directory per table inside each batch.

data/runs/<batch>/meta.json
data/runs/<batch>/<table>/<worker>-<chunk>.parquet

Explicit schemas keep every file identical, so DuckDB can read a whole glob at once.
Changing a schema: only add nullable columns; readers use union_by_name.
"""
import pyarrow as pa

STR = pa.string()
I32 = pa.int32()
I64 = pa.int64()
F64 = pa.float64()
LIST_STR = pa.list_(pa.string())

_MONSTER = pa.struct([
    ("id", STR), ("hp", I32), ("max_hp", I32), ("block", I32),
    ("move", STR), ("dmg", I32), ("hits", I32), ("strength", I32),
])

SCHEMAS = {
    # One row per game.
    "runs": pa.schema([
        ("run_id", STR), ("batch", STR), ("agent", STR), ("agent_version", STR),
        ("source", STR), ("seed_set", STR), ("seed", pa.int64()), ("ascension", I32),
        ("character", STR),
        ("outcome", STR),            # heart | act3 | loss | error
        ("victory", pa.bool_()),     # the game's own flag: Act 3 boss or Heart killed
        ("floor", I32), ("act", I32),
        ("death_room", STR), ("death_encounter", STR),
        ("hp", I32), ("max_hp", I32), ("gold", I32),
        ("deck", LIST_STR), ("relics", LIST_STR), ("potions", LIST_STR),
        ("ruby_floor", I32), ("emerald_floor", I32), ("sapphire_floor", I32),
        ("n_battles", I32), ("n_decisions", I32),
        ("duration_s", F64), ("started_at", pa.timestamp("ms", tz="UTC")),
        ("sims", I32), ("error", STR),
        # Training labels (PLAN.md 7.2), empty for games outside a training run.
        ("train_run", STR), ("checkpoint", STR), ("train_step", I64), ("train_hours", F64),
        ("alpha", F64),
    ]),
    # One row per floor visited.
    "rooms": pa.schema([
        ("run_id", STR), ("floor", I32), ("act", I32), ("room", STR), ("x", I32), ("y", I32),
        ("hp_before", I32), ("hp_after", I32), ("max_hp_before", I32), ("max_hp_after", I32),
        ("gold_before", I32), ("gold_after", I32),
        ("encounter", STR), ("event", STR), ("died", pa.bool_()),
    ]),
    # One row per fight.
    "battles": pa.schema([
        ("run_id", STR), ("floor", I32), ("act", I32), ("room", STR), ("encounter", STR),
        ("monsters", LIST_STR),
        ("hp_before", I32), ("hp_end", I32), ("hp_after", I32),
        ("max_hp_before", I32), ("max_hp_after", I32), ("gold_before", I32), ("gold_after", I32),
        ("potions_before", LIST_STR), ("potions_used", LIST_STR),
        ("turns", I32), ("won", pa.bool_()), ("n_actions", I32), ("cards_played", I32),
        ("deck_size", I32), ("duration_s", F64),
    ]),
    # One row per out-of-combat decision, with what it changed.
    "decisions": pa.schema([
        ("run_id", STR), ("idx", I32), ("floor", I32), ("act", I32), ("room", STR),
        ("screen", STR), ("event", STR), ("select", STR),
        ("n_options", I32), ("options", LIST_STR), ("chosen", STR), ("chosen_idx", I32),
        ("policy", STR), ("value", F64), ("prob", F64),
        ("hp", I32), ("max_hp", I32), ("gold", I32), ("deck_size", I32),
        ("cards_added", LIST_STR), ("cards_removed", LIST_STR), ("cards_upgraded", LIST_STR),
        ("relics_added", LIST_STR), ("relics_removed", LIST_STR),
        ("potions_added", LIST_STR), ("potions_removed", LIST_STR), ("keys_added", LIST_STR),
        ("gold_delta", I32), ("hp_delta", I32), ("max_hp_delta", I32),
    ]),
    # One row per item offered (card reward, shop, boss relic, reward relic/potion).
    "offers": pa.schema([
        ("run_id", STR), ("floor", I32), ("act", I32), ("room", STR),
        ("context", STR),            # card_reward | shop | boss_relic | reward
        ("kind", STR),               # card | relic | potion | remove | key
        ("item", STR), ("upgrades", I32), ("price", I32), ("grp", I32), ("taken", pa.bool_()),
    ]),
    # One row per fight of the battle camp (PLAN.md 6.4): training fights and the fixed test sets.
    # The training labels make every column chartable over time: checkpoint, step, hours since the
    # run started, and the exploration settings in force.
    "camp": pa.schema([
        ("fight_id", STR), ("batch", STR), ("source", STR),      # train | eval | baseline
        ("train_run", STR), ("checkpoint", STR), ("train_step", I64), ("train_hours", F64),
        ("policy", STR),                                         # net | heuristic | mcts | deep
        ("scenario", STR), ("testset", STR), ("seed", I64), ("ascension", I32), ("alpha", F64),
        ("act", I32), ("kind", STR), ("floor", I32), ("room", STR), ("encounter", STR),
        ("monsters", LIST_STR), ("deck_size", I32), ("deck", LIST_STR), ("relics", LIST_STR),
        ("potions_before", LIST_STR), ("potions_used", LIST_STR),
        ("hp_before", I32), ("max_hp", I32), ("hp_end", I32), ("won", pa.bool_()), ("turns", I32),
        ("n_actions", I32), ("value_start", F64), ("p_win_start", F64),
        ("plans", I32), ("mean_nodes", F64), ("max_nodes", I32), ("cut_by_budget", I32),
        ("temperature", F64), ("beta", F64), ("samples", I32),
        ("states", I32),                                         # recorded, of which samples were kept
        ("deep_decisions", I32),                                 # decisions that got the deeper search
        ("deep_turns", I32),                                     # turns with such a decision
        ("search_targets", I32),                                 # samples with targets from it (two speeds)
        # Compute spent on this fight (its planning and its share of the network calls), not wall
        # time: workers play many fights at once.
        ("duration_s", F64), ("finished_at", pa.timestamp("ms", tz="UTC")),
    ]),
    # In-battle actions, only for runs recorded in detail (for the run browser).
    "steps": pa.schema([
        ("run_id", STR), ("floor", I32), ("encounter", STR), ("step", I32), ("turn", I32),
        ("action_type", STR), ("action", STR),
        ("hp", I32), ("block", I32), ("energy", I32), ("hand", LIST_STR),
        ("monsters", pa.list_(_MONSTER)),
        ("extra", STR),   # JSON: player statuses, hand costs, potions, pile sizes, monster slots and statuses
    ]),
}

TABLES = tuple(SCHEMAS)
