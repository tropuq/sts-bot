"""The survival funnel of full games: how many runs reached and beat each boss.

Shared by the dashboard's Overview and the evaluation reports (stsbot.train.rounds), so both count
the same way. The query reads the `runs` and `battles` tables (stsbot.schema) of a DuckDB connection.
"""
from __future__ import annotations

from pathlib import Path

# Boss fights per run: Act 3 has two bosses in a row at A20 (floors 50 and 51), so count its
# floors. Act 4's elite, Spire Shield and Spear, stands before the Heart.
FUNNEL_SQL = """
    WITH b AS (SELECT run_id, act, floor, encounter='SHIELD_AND_SPEAR' shield, bool_or(won) won FROM battles
               WHERE room='BOSS' OR encounter='SHIELD_AND_SPEAR' GROUP BY run_id, act, floor, encounter),
    r AS (SELECT run_id,
                 bool_or(act=1) boss1, bool_or(act=1 AND won) boss1_won,
                 bool_or(act=2) boss2, bool_or(act=2 AND won) boss2_won,
                 count(*) FILTER (WHERE act=3) boss3, count(*) FILTER (WHERE act=3 AND won) boss3_won,
                 bool_or(shield) shield, bool_or(shield AND won) shield_won,
                 bool_or(act=4 AND NOT shield) heart, bool_or(act=4 AND NOT shield AND won) heart_won
          FROM b GROUP BY run_id)
    SELECT (SELECT count(*) FROM runs) start,
           count(*) FILTER (WHERE boss1) boss1, count(*) FILTER (WHERE boss1_won) boss1_won,
           count(*) FILTER (WHERE boss2) boss2, count(*) FILTER (WHERE boss2_won) boss2_won,
           count(*) FILTER (WHERE boss3 >= 1) boss3a, count(*) FILTER (WHERE boss3 >= 2) boss3b,
           count(*) FILTER (WHERE boss3_won >= 2) boss3b_won,
           count(*) FILTER (WHERE shield) shield, count(*) FILTER (WHERE shield_won) shield_won,
           count(*) FILTER (WHERE heart) heart, count(*) FILTER (WHERE heart_won) heart_won
    FROM r"""

# (name, reached, beaten): the funnel's columns by boss. Beating the first Act 3 boss means reaching
# the second, and beating Shield and Spear means reaching the Heart.
BOSSES = [("Act 1 boss", "boss1", "boss1_won"), ("Act 2 boss", "boss2", "boss2_won"),
          ("Act 3 boss 1", "boss3a", "boss3b"), ("Act 3 boss 2", "boss3b", "boss3b_won"),
          ("Shield&Spear", "shield", "shield_won"), ("Heart", "heart", "heart_won")]


def survival_funnel(con) -> dict:
    """{start, boss1, boss1_won, ...}: run counts from a connection with `runs` and `battles`."""
    res = con.execute(FUNNEL_SQL)
    cols = [d[0] for d in res.description]
    return dict(zip(cols, res.fetchone()))


def batch_funnel(batch_dir: Path) -> dict | None:
    """The funnel of one batch directory (data/runs/<batch>/), or None when it has no games yet."""
    import duckdb
    files = {t: sorted((batch_dir / t).glob("*.parquet")) for t in ("runs", "battles")}
    if not files["runs"] or not files["battles"]:
        return None
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 1")
        for t, fs in files.items():
            lst = ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in fs)
            con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet([{lst}], union_by_name=true)")
        return survival_funnel(con)
    finally:
        con.close()
