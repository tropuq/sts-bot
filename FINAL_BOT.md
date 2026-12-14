# The final bot

A fair bot for **Slay the Spire 1, Ironclad, Ascension 20**, that plays full runs from Neow to the Heart.
This page describes the strongest version at the end of the project (December 2026): what it is made
of, how it decides, and how strong it is.

## Headline results

All results are full A20 Ironclad runs from Neow, on fresh seeds, played inside the simulator. A "Heart
kill" means the run reached act 4 (all three keys) and won the fight with the Corrupt Heart.

| Bot | Games | Heart kills | 95% interval |
| :--- | ---: | ---: | :--- |
| **Final bot (networks only)** | 4000 | **43.4%** (1735) | 41.8% – 44.9% |
| Previous bot (before the last loop iteration) | 4000 (same seeds) | 38.4% (1536) | 36.9% – 39.9% |
| Final bot **+ decision-time search** | 300 | **53.0%** (159) | 47.4% – 58.6% |
| Same seeds, networks only | 300 | 48.7% (146) | 43.0% – 54.3% |
| Reference: Ziegler's published bot at full strength (10 000 MCTS simulations per move) | 200 | 18.5% | about 13% – 24% |

How far the final bot (networks only) gets on the 4000 games:

| Reaches act 2 | Reaches act 3 | Reaches act 4 | Kills the Heart |
| ---: | ---: | ---: | ---: |
| 88.0% | 65.1% | 53.4% | 43.4% |

Paired comparisons (both bots play the same seeds; "±" is one standard error of the paired difference):

- **Last loop iteration, full stack:** +5.0 ± 0.9 percentage points (pp) of Heart kills on 4000 paired
  seeds. Gains appear in every act: +3.1 pp more runs reach act 2, +4.1 pp reach act 3, +4.2 pp reach
  act 4. This compares whole bots: new networks for every act and the newer combat version `tz2`, so it
  does not split the gain by cause.
- **New act 1 network alone** (acceptance gate, other acts unchanged): 43.95% vs 40.80%, +3.15 ± 1.27 pp
  on 2000 paired seeds.
- **Decision-time search on top of the networks:** +4.3 ± 3.1 pp on 300 paired seeds with the final
  networks, +11.7 ± 3.3 pp on another 300 seeds with the previous act 1 network; +7.8 ± 2.3 pp over both
  samples. A variant of the search with an older way of scoring the playouts reached 55.0% on the same
  300 seeds (difference to the 53.0% version: +2.0 ± 2.4 pp, within noise).

Notes on reading these numbers:

- The 4000-game evaluation is the main measure of the bot's strength. Samples of 300 games have a 95%
  interval of about ±5.5 pp; for example, the same network-only bot scored 41.7% on one set of 300 seeds
  and 48.7% on another. Compare numbers only within a paired test.
- Search costs a lot of time: about 3800 s per game instead of about 160 s on the same hardware. So the
  network-only bot is what was used for large evaluations and for generating training data.
- The reference number for Ziegler's bot comes from our own re-run of his released network and search
  in the same simulator, on 200 seeds. It matches the number he reported (18.6% ± 2.4%).
- Our bot is not the strongest Slay the Spire bot in existence. The external public bot Apotheosis
  reports about 93% for A20 Ironclad without search, and we reproduced 93.0% (1056 of 1136 games) in its
  own engine. See the last part of JOURNEY.md.

## What the bot is made of

```mermaid
flowchart TD
    S["Game state as the player sees it"] --> P["Strategic layer (outside fights)<br/>map, card rewards, shop, events, campfires, Neow, boss relics<br/>value networks V_1..V_4, W_2, W_3, B_2<br/>(+ optional search with a fight judge)"]
    P -- "fights" --> C["Combat layer: MCTS tz2 in the simulator<br/>10 000 simulations per decision, x3 at bosses<br/>potion prices from the value networks"]
```

### 1. The simulator

The bot plays inside a fast C++ simulator of Slay the Spire: a fork of `sts_lightspeed` (by
gamerpuppy) in Daniel Ziegler's version ("Silver Automaton"), MIT licence, with Python bindings. We
fixed several rule bugs (some events, Neow's max HP bonus), made "copies" of a run safe (a copy never
touches the real game's random state), added a few bindings, and built it with profile-guided
optimisation. The simulator is in [engine/](engine/), with its origin and our changes listed in
[engine/NOTICE.md](engine/NOTICE.md).

### 2. The combat bot: `tz2`

Every fight in the game (hallways, events, elites, bosses, the Heart) is played by one search bot,
called `tm`, in its final version `tz2`:

- **Monte Carlo tree search** from Ziegler's simulator, **10 000 simulations** per decision, tripled
  in boss fights.
- **Sequential Halving at the root** with a polynomial exploration bonus below it: the budget goes to
  the moves that can still turn out best. The search stops early once the leading move is better than
  every other remaining move by 5 standard errors (checked from 20% of the budget onward in `tz2`;
  this cut about 7–10% of the simulations at no measured cost).
- **Rollouts tuned per deck.** At the start of a fight a small evolutionary search tunes the rollout
  policy's card priorities for this deck; each rollout gets its own fresh random seed.
- **End-of-fight scoring with real costs.** A win is worth more with more HP left; a held potion is worth
  HP; escaping with Smoke Bomb pays a penalty for the lost rewards (and for the lost key at the burning
  elite).
- **Potion prices from the strategic networks.** How many HP a kept potion is worth is not a constant.
  In act 3 and at the act 4 elite it comes from the value networks: each held potion gets a factor on
  the logit scale of P(Heart), turned into a price between 11 and 22 HP (setting `potlogit34f`).
  Elsewhere a potion is worth a flat 11 HP. At the Heart, a potion held at the end of a lost rollout is
  worth nothing, and rollouts drink potions at good moments.
- Small rules that were measured to help: Awakened One's two phases count as one HP pool in a lost
  rollout; the Incense Burner counter's progress gets a value in the end-of-fight scoring; rollouts
  against Time Eater spend energy before its Time Warp cuts the turn.

The combat bot uses no neural network inside the tree: no policy or value network. In tests, adding the
combat network's "vote", a learned leaf value or a learned policy prior did not beat the tuned
search (see JOURNEY.md).

### 3. The strategic layer: value networks

All decisions outside fights are made by learned value networks; there are no hand-written rules for
them (a deliberate rule of the project). For each decision the bot:

1. lists the options (each path node, each card or skip, each shop purchase or removal, each event
   option, rest or upgrade, each Neow bonus, each boss relic),
2. plays each option on a **fair copy** of the run: the copy's random state is re-drawn, so the bot
   never sees future draws, card rewards or event outcomes,
3. values the resulting state with the value network of the place it leads to (the map node entered, the
   boss fight start, the next act's start),
4. picks the option with the highest predicted chance of killing the Heart. Options with an inner choice
   (e.g. which card to upgrade) can use a "double estimator" (half the ensemble picks, the other half
   values) to avoid always over-rating them.

The networks (details in [models/README.md](models/README.md)):

| Network | Used for | Predicts |
| :--- | :--- | :--- |
| V_1 (`v1m1a`) | every act 1 decision | P(Heart) from any place in act 1 |
| W_2 (`w2n`) | end of act 1 (boss rewards) | P(Heart) at act 2's start, map and boss unknown |
| V_2 (`v2nb`) | every act 2 decision | P(Heart) from any place in act 2 |
| B_2 (`b2p`) | act 2's last campfire | P(Heart) at act 2's boss fight |
| W_3 (`w3n`) | end of act 2 | P(Heart) at act 3's start |
| V_3 (`v3mad`) | every act 3 decision, the last campfire included | P(Heart) from any place in act 3 |
| V_4 (`v4m1a`) | act 4 (shop, elite, Heart), potion prices | P(Heart) at act 4's points |

Each is a small transformer over the deck's cards, the relics and a token of numbers (HP, gold, keys,
floor, potions, map ahead), an ensemble of four.

#### How the networks were trained: learning backwards from the end

The project learned the value of a state as "the chance that *this bot* goes on to kill the Heart from
here", one act at a time, starting from the end:

1. **Act 4 first.** Games start at act 4 (and at its elite and the Heart) and are finished by the bot.
   V_4 learns P(Heart).
2. **Then act 3,** using V_4 to value act 3's end, then act 2 with W_3, and finally act 1 with W_2.
3. **Starting states** came from games of earlier bot versions, from a generator of varied decks, and
   from deck states taken from human runs: a large collection of public run files and the run archive
   of one top player. Only the starting state is taken; every move, decision and result in those games
   is our own bot's. So the networks learned from games that began where human players had been, and
   then went on as the bot played them.
4. **Twins.** At sampled decisions the game is split: the same state with another option, each finished
   with fresh seeds. Twins give the network direct contrast between options, which plain game outcomes
   rarely do.
5. **The multi-act loop.** Training runs in a loop over acts 4 → 3 → 2 → 1: collect games with the
   current best networks, train a candidate (warm-started from the current network), and **accept it
   only if it wins a paired gate** (the same seeds played by the candidate and by the current bot,
   typically 1000–2000 pairs in up to two stages, with a significance threshold). A rejected
   candidate leaves the bot unchanged.

### 4. Optional: decision-time search with a fight judge

The strongest version adds a search at close decisions, like a chess engine thinking longer at key
moves:

- Only decisions where the top two options are close (or the four ensemble members disagree) are
  searched, at most the top 3 options.
- Each option is played to the start of the next act many times (8 to 32 fresh seeds per option, the
  same seeds for every option to reduce noise; at most about 2000 playouts per game). In these playouts
  **fights are not played out**: a fight judge network (`fo2a`, trained on about 590 000 fights of the
  final combat bot) gives the chance to win and the HP left, and the playout carries the survival chance
  forward as an expected value. Later decisions in a playout are made by the normal value networks. The
  playout's result is survival × the value network of the next act's start.
- The network's choice is changed only when another option wins in pairs by more than 2 standard
  errors. Most searched decisions keep the network's choice (about 12% are changed).

This is a one-step policy improvement ("rollout algorithm"): if the playout values are accurate, the
search cannot be worse than the bot it rolls out. In practice it gains +4 to +12 pp, at roughly 25–30×
the time per game. The search's results are not yet distilled back into the networks.

## Fairness

The bot is "fair": it only uses what a human sees on screen.

- **It never reads the random number generator state, the draw pile order, or any hidden future**
  (next card rewards, event results, enemy moves beyond their shown intent).
- Every copy of the run used for search or for valuing an option is **re-seeded**: draws, card rewards
  and fight outcomes in a copy are new random samples, not the real future.
- The combat search samples draws with fresh seeds in every simulation.
- The fight judge and value networks take only visible state as input.
- The game is the full A20 game, Ironclad, including Ascender's Bane and all three keys for act 4.

## How it plays (observed)

From the loss analysis of the 4000 final games (2265 losses):

- About 46% of losses happen with the deck or fight strength failing at over 50% HP (the deck was not
  strong enough), 43% are fights lost after entering them at low HP, and 11% are campfire and key
  decisions (e.g. upgrading instead of resting at low HP before a boss).
- The new networks lose less often to act 1 bosses, act 3 elites and the Heart at high HP, choose safer
  paths in act 2 and rest more often before bosses when low.
- A large group of losses is the Heart fight itself, entered at high HP (274 of 2265 losses).

## What it is built with

- C++ simulator (fork of `sts_lightspeed`), with Python bindings (pybind11), built with clang and PGO.
- Python 3.12 and PyTorch for the networks (training on one consumer GPU, play on CPU).
- A small fleet of ordinary machines played the training and evaluation games (a full game takes about
  2–3 minutes per worker without the decision-time search).

## Running it

After building the engine and installing the networks (see [README.md](README.md#getting-started)),
this plays full games from Neow with the final bot (here seeds 1–100 on 4 cores):

```bash
V4="v4m1a1,v4m1a2,v4m1a3,v4m1a4"
python -u scripts/act1_play.py play --name final-bot --cores 4 --start neow --seeds 1-100 \
  --bot tm --tm-name tz2 --price-weights potlogit34f,ib \
  --value-policy "v4=$V4;est=double" --act4-judge data/judge/j4d/judge.pt \
  --act3-policy "v3=v3mad1,v3mad2,v3mad3,v3mad4;w4=$V4;camp=v3;est=double;transform=split" \
  --act2-policy "b2=b2p1,b2p2,b2p3,b2p4;v2=v2nb1,v2nb2,v2nb3,v2nb4;w3=w3n1,w3n2,w3n3,w3n4;est=double;transform=split;skull=exit" \
  --act1-policy "v1=v1m1a1,v1m1a2,v1m1a3,v1m1a4;w2=w2n1,w2n2,w2n3,w2n4;est=single;transform=split"
```

The games and a summary land in `data/act1/final-bot/`. A game takes about 2–3 minutes of one core.
`python scripts/act1_play.py play --help` lists the options of the decision-time search (`--search`,
with the fight judge `data/judge/fo2a/judge.pt`).

