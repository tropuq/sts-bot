# sts-bot

**A bot for Slay the Spire 1 that plays full Ironclad runs on Ascension 20 and kills the Heart in 43% of
them** (53% with a slower decision-time search). Fights are played by Monte Carlo tree search; every
other decision (map, cards, shop, events, campfires) by value networks learned backwards from the Heart.

Like any fair bot, it only uses what a player sees: it never reads the game's random number generator
or the draw order, and every simulated future gets fresh random seeds.

The final bot kills the Heart in **43.4%** of 4000 full A20 runs from Neow (95% interval 41.8–44.9%),
and in **53%** of 300 runs when a slow decision-time search is added. For comparison, Daniel Ziegler's
published bot, re-run in the same simulator, reached 18.5%. A newer external public bot, Apotheosis, is
much stronger (about 93% in its own engine); [JOURNEY.md](JOURNEY.md) says what we learned from it.

## What is here

| Path | Content |
| :--- | :--- |
| [FINAL_BOT.md](FINAL_BOT.md) | The final bot: combat search, strategic value networks, optional search with a fight judge, fairness rules, results and how they were measured. |
| [JOURNEY.md](JOURNEY.md) | How we got there: what was tried, what worked, what did not and why, and the main lessons. |
| [models/](models/) | Descriptions of the trained networks of the final bot. The weights are in the GitHub Release `models-v1` (see below). |
| [engine/](engine/) | The C++ game simulator with Python bindings: a fork of `sts_lightspeed` (see [engine/NOTICE.md](engine/NOTICE.md) for where it comes from and what we changed). |
| [stsbot/](stsbot/) | The bot in Python: combat bot settings, strategic policies, network definitions, training code. |
| [scripts/](scripts/) | Command-line scripts that play games, build training data and train the networks. The driver of the multi-act learning loop, which ran these scripts on a small fleet of machines, is not included. |
| [LEAK_AUDIT.md](LEAK_AUDIT.md) | The check of this repository for private data and game assets before publishing. |

The code comments often cite the project's internal notes (`PLAN.md`, `research/...`, `docs/...`). Those
notes are not part of this release; the comments themselves say what was measured and decided.

The supported entry point runs our final bot inside the simulator. The upstream live-game bridge in
`engine/silverbot/bridge/` uses the upstream reference agent, not our final bot. That agent's weights
are not included in this repository or in the models archive, and our bot does not need them.

## Getting started

Requirements: Python 3.12+, a C++20 compiler (clang or GCC on Linux; clang-cl with Visual Studio Build
Tools on Windows), and the packages in `requirements.txt`.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# Build the simulator and its Python module (Linux)
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
ninja -C engine/build
export PYTHONPATH="$PWD:$PWD/engine:$PWD/engine/build/python"
python scripts/engine_smoke.py 3 200      # three A20 games with the simulator's built-in agent
```

On Windows, `scripts/setup-env.ps1` creates the environment and `scripts/build-engine.ps1` builds the
engine.

The networks: download `sts-bot-models-v1.zip` from the Release `models-v1` of this repository, unzip
it at the repository's root (it creates `models/<name>/*.pt`), then run
`python scripts/install_models.py`, which copies them where the scripts look for them (`data/`).
How to play full games with the final bot is in [FINAL_BOT.md](FINAL_BOT.md#running-it).

Local data, environments, credentials, game assets and upstream run outputs are excluded by
`.gitignore`. Keep any such files out of the published repository and release archives.

## Hardware used

Everything ran on ordinary consumer hardware plus some rented cloud machines, over about eight weeks
(October to December 2026).

- **GPU for training the networks:** one AMD Radeon RX 9070 XT (16 GB), with PyTorch on ROCm. Almost
  all networks were trained on it. A laptop-class NVIDIA GeForce GTX 1660 Ti (6 GB) ran some smaller
  jobs.
- **CPU for playing games** (training data, twins, paired gates, evaluations): this is where almost all
  the compute went, because every fight is a 10 000-simulation search.
  - Home machines: one desktop and three laptops with about 50 CPU threads together (AMD Ryzen 5 7500F,
    Intel Core i7-11850H, i7-9750H, i5-1135G7).
  - Rented cloud VMs (Google Cloud, AWS, Azure) for parts of the project, the largest with 56 threads.
  - At the peak, about 120–150 CPU threads played games at the same time; for long stretches only
    the home machines did.
- **Time per game:** about 2–3 minutes of one CPU thread for a full game with the final bot, about an
  hour with the decision-time search.

## Data from human players

Some training games of the strategic networks started from deck states taken from human runs: a large
collection of public run files and the run archive of one top player. Only the starting states were
taken; all moves, decisions and results in those games come from our own bot. The run files themselves,
and the data sets built from them, are not included. The scripts that read such files
(`scripts/human_*.py`, `scripts/dump77.py`, `stsbot/human_decks.py`) are included as code only.

## Legal

- Code, documents and network weights: [MIT licence](LICENSE). The simulator in `engine/` is MIT as well,
  under the copyright of its original authors plus ours (see [engine/LICENSE.md](engine/LICENSE.md)).
- This is a fan research project. It is **not affiliated with or endorsed by Mega Crit**. "Slay the Spire"
  and the names of its cards, relics and enemies are Mega Crit's. This repository contains **no game
  files, art, sounds or game text**; the simulator re-implements the game's rules, and the documents use
  item names only to describe the bot's play.

## Acknowledgements

- gamerpuppy for `sts_lightspeed`, the fast simulator everything runs on.
- Daniel Ziegler for his fork of it, his combat search and his published bot, which was our reference.
- Mega Crit for Slay the Spire.
