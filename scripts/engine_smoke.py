"""Smoke test: play a few full A20 Ironclad games with the engine's built-in agent.

    .venv\\Scripts\\python.exe scripts\\engine_smoke.py [games] [sims]
"""
import sys
import time

import slaythespire as sts


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    sims = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    print("engine module:", sts.__file__)
    for seed in range(1, games + 1):
        gc = sts.GameContext(sts.CharacterClass.IRONCLAD, seed, 20)
        agent = sts.Agent()
        agent.simulation_count_base = sims
        agent.verbosity_level = 0
        t = time.perf_counter()
        agent.playout(gc)
        dt = time.perf_counter() - t
        print(f"seed {seed}: outcome {gc.outcome} floor {gc.floor_num} act {gc.act} "
              f"hp {gc.cur_hp}/{gc.max_hp} keys r{int(gc.red_key)} g{int(gc.green_key)} b{int(gc.blue_key)} "
              f"in {dt:.1f}s")


if __name__ == "__main__":
    main()
