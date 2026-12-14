# The journey: what we tried, what worked, what did not

This is the story of the project from October to December 2026: building a fair bot for Slay the
Spire 1 (Ironclad, Ascension 20) that kills the Heart. The final bot is described in
[FINAL_BOT.md](FINAL_BOT.md).

How to read the numbers:

- **pp** = percentage points (of fights won, or of games that kill the Heart).
- **±** is one standard error of a **paired** difference: both variants play the same fights or games
  on the same seeds. Single results are close to coin flips, while most real effects are 0.5–3 pp, so
  almost every decision in the project was made by a paired test with a gate set in advance.
- Internal names (`tm`, `tz2`, `v2nb`, …) are kept so that the two documents match.

## Ground rules

- **Fairness.** The bot never reads the random number generator or the real draw order. Every
  simulated future (search, rollouts, copies of a run) gets fresh seeds derived from the visible state.
- **Learn, don't hand-code.** From mid-November, every decision outside fights (shop, campfire, events,
  card rewards, route) had to be made by learned value networks, never by hand rules. Hand rules cap
  how good the bot can get, and a value learned on top of them describes a bad policy.
- **No rescaling after training.** A network must learn the right level itself; its outputs are never
  calibrated after the fact to pass a test.
- **The reference bot is only a yardstick.** Ziegler's published bot was used for evaluation, never as
  training data.

## Timeline at a glance

| When (2026) | Phase | Outcome |
| :--- | :--- | :--- |
| until Oct 24 | Simulator, data collection, dashboard | Reproduced Ziegler's bot: 18.5% Hearts at full strength |
| Oct 24 – Nov 2 | Learned combat network in "camps"; joint training with a strategic network | Plateau; 0–3 Hearts per 200 games |
| Oct 28 – Nov 3 | Our own turn-level MCTS, AlphaZero for combat, a "deck builder" model | No gain; search beats the network |
| Nov 1 – Nov 10 | Fixing and tuning Ziegler's MCTS: reseeded rollouts, tuned rollouts, Sequential Halving | The combat bot `tm` is born |
| Nov 9 – Nov 14 | Analyses of the strategy gap; PPO for strategy | PPO: small floor gain, no Hearts; the gap is a deck plan |
| Nov 14 – Nov 28 | **Learning backwards from the end**: act 4, then act 3, then act 2 | Hearts on a 400-game benchmark: 68 → 152 |
| Nov 26 – Dec 4 | All fights by `tm`; potion prices; clean evaluation sets | Potion prices from networks in late acts; evaluation bug found |
| Dec 4 – Dec 8 | Act 1 networks | 26% → 36% Hearts over four iterations |
| Dec 7 – Dec 14 | **Multi-act learning loop** (4 → 3 → 2 → 1) with paired gates | +5.0 pp; final bot at 43.4% |
| Dec 12 – Dec 14 | Decision-time search with a fight judge | +7.8 pp more, at about 25–30× the time |
| Dec 13 – Dec 14 | Study of an external public bot (Apotheosis) | It is far stronger; the main difference is scale |

---

## Part 1: The combat bot

### The simulator and the reference

The bot plays inside a fast C++ simulator: a fork of `sts_lightspeed` (by gamerpuppy) in Daniel
Ziegler's version. Ziegler's fork already had game-logic fixes, a fair combat search and good Python
bindings. We added a battle-state encoder, a turn planner, fair "resampled copies" of a run, and later
fixed several rule bugs.

Ziegler's own bot uses MCTS in fights and a transformer trained with PPO outside fights. He reports
18.6% ± 2.4% Heart kills at A20 in the simulator. At the same full strength (10 000 simulations per
decision, one tree per fight) we got 18.5% on 200 seeds. His log also gave us the first lesson:
**peeking is the biggest trap.** When his search accidentally saw the deck order, a result fell from
69% to 35% once the order was hidden.

### First plan: a learned combat network (did not work)

The original design was a one-turn planner: list every way to play out the current turn, score each
end-of-turn state with a value network, play the best line. The value was in "HP units": 53 × P(win) +
expected HP after the fight + 11 × expected potions kept.

- **Camps (`camp1`–`camp4`, Oct 24–26).** The network trained on fights with random decks and, for the act 4
  fights, decks taken from human runs (random decks almost never beat the Heart). `camp1` memorised fights. Later camps reached a plateau of about 57–61% on a fixed
  set of 640 test fights, below Ziegler's MCTS at 500 simulations (61.7%). The score stayed at that
  level for weeks.
- **Joint runs (`joint1`–`joint8`, Oct 26 – Nov 2).** Combat and strategic networks trained together
  on full games. The average floor rose from 33 to about 40, but the bot killed the Heart in 0–3 of 200
  games (Ziegler's bot: 22 of 200). The combat network did not improve.
- **Our own turn-level MCTS and a "network vote" in Ziegler's MCTS:** no better than the deeper planner.

### AlphaZero for combat (did not work)

- A policy head trained on Ziegler's search picked his move 45% of the time; two runs of Ziegler's own
  search agree only 71%. Played alone it lost 20 pp to the planner.
- An AlphaZero loop on the GPU (MCTS with a network leaf, 8 iterations): no gain (−0.5 ± 2.3 pp). Other
  targets (root values, Q differences): no gain.
- **Why, measured:** the choice of move explains only 0.2–0.4% of the variance of a fight's value. The
  two best moves usually differ by 1–2 pp of win chance, while one fight is close to a coin flip. MCTS
  hardly cares about leaf quality: random rollouts 60.3%, a simple heuristic agent 61.9%, the network
  alone 59.8%.

### What did work: fixing and shaping the search

All lasting combat gains came from the search and from what it believes about the end of a fight.

1. **One imagined future per decision (a bug).** In Ziegler's MCTS, moves without randomness left the
   random state unchanged, so every rollout of a decision saw the same draws and enemy moves. Giving each
   rollout its own seed: **+3.5 ± 2.7 pp** on 630 boss fights, +6.3 HP.
2. **Rollouts tuned for the deck.** Before each fight a small cross-entropy search tunes the card
   priorities of the rollout agent on fairly sampled scenarios. This created the bot **`tm`** (Ziegler's
   search with tuned rollouts, no network). In full games: **+12.2 ± 4.2 pp** Hearts over the planner
   (400 seeds: 86 Hearts vs 37).
3. **Sequential Halving at the root.** More budget did not help (65.1%, 65.9%, 65.4% at 3k, 10k, 30k
   simulations). The root move is a "simple regret" problem, so we used Sequential Halving there and a
   polynomial exploration bonus below. **`shpw10`: +3.7 ± 1.7 pp** on 1260 boss fights, +4.5 HP. It
   became `tm` on Nov 8.
4. **Fixing what the search believes about the end of a fight:**
   - Smoke Bomb escapes counted as wins; now they pay for the lost rewards (and the lost key).
   - Awakened One's two phases count as one HP pool in a lost rollout: **+8.4 ± 1.7 pp** on 1492 fights
     with that boss.
   - At the Heart, potions kept after the fight are worth nothing, and rollouts drink potions:
     +2.7 ± 1.2 pp on 3120 Heart fights.
   - The heal after the first act 3 boss was counted although the second boss follows at once (fixed).
   - Time Eater rollouts that spend energy before its Time Warp cuts the turn: +0.9 ± 0.8 pp Hearts and
     1.2 HP less lost at that boss.
5. **`tm` plays every fight.** Hallway fights at low HP played by `tm` instead of a cheap MCTS: deaths
   26.7% → 23.2%. From Nov 29 every fight, including the training data, is played by `tm`.
6. **Speed without changing play.** Profile-guided optimisation of the whole engine made `tm` about
   1.46× faster with identical games; later micro-optimisations and a faster rollout implementation cut
   time per simulation further. The last version, `tz2`, stops the root halving early once a move is
   clearly ahead (checked from 20% of the budget): 7–10% fewer simulations, no measurable loss (bosses
   +0.11 ± 0.11 pp, elites −0.10 ± 0.10, Heart +0.36 ± 0.27).

### Many combat ideas that did not beat `tm`

Each was a paired test against `tm`, mostly on 1260 boss fights:

| Idea | Result | Why it failed (short) |
| :--- | :--- | :--- |
| 3×–4× more simulations | −1.0 ± 2.1 pp (30k vs 10k) | budget saturates near 10k |
| Network as leaf value | +1.3 ± 1.7 pp at 5.3× the time | not worth the time |
| Policy head as prior (trained on ~59k `tm` fights) | −1.3 ± 1.5 and −2.9 ± 1.6 pp | move signal too weak to learn |
| PIMC (search in 10 or 30 fixed "determinised" worlds) | −6.0 ± 3.9 and −4.1 ± 3.7 pp | knowing the future misleads the choice |
| Cheaper search (5k sims, earlier stop, common random numbers, tree reuse) | −0.7 to −2.4 pp | each cut a bit of strength |
| Tree tweaks (chance-node selection, first-play urgency, MAST rollouts) | −0.4 to −1.3 pp | no gain |
| Heart: higher HP weight, 3× budget | −2.6 to −5.2 pp | no gain |
| Batching many fights in lockstep on SIMD/GPU | 1.2× slower | rollouts diverge after a few moves |

An "oracle" study showed why combat is hard to improve further: a bot that knows the enemy's moves
dies only a little less often (9.6% vs 11.4%); most losses are races lost over the whole fight, not one
bad turn.

### Potions: a game-wide economy

The search valued every potion (except Fairy) at a flat 11 HP. The data showed the result: `tm` drank
its strongest potions in hallways (Distilled Chaos in 53% of fights where held) and carried weak ones to
the bosses.

- Pricing the end of a rollout with the strategic networks (`CRt`, 8 variants on more than 5000 pairs):
  no gain (best full test −1.00 ± 0.92 pp).
- Drinking potions inside rollouts at bosses: −0.9 to −2.7 pp. A higher flat price: −1.4 to −2.1 pp.
  Across all variants, more drinking at the second act 3 boss went with fewer Hearts.
- **What worked (`potlogit34f`, Dec 3):** per-potion prices of 11–22 HP from the value networks, only in
  act 3 and at the act 4 elite. In full games: act 4 reached +1.7 ± 0.8 pp. The same prices in act 2
  hurt (Hearts −2.3 pp): early on, HP and upgrades matter more than saving potions.
- **Incense Burner counter bonus:** +7.3 ± 1.4 pp on 1199 games where the deck had the relic. Other
  relic counters did not help.

### Combat lessons

1. Search beat learning for combat; the learned network plateaued in the first days.
2. Fairness and evaluation bugs were worth more than any tuning.
3. The budget saturates near 10 000 simulations; root decision quality matters, not raw simulations.
4. Rollout quality barely matters, but rollout *bias* (a wrong belief about potions, phases, healing)
   matters a lot.
5. Paired tests with gates set in advance kept the project honest; many promising ideas were noise.

---

## Part 2: The strategic layer (outside fights)

### Joint training and why it stalled (Oct 24 – Nov 2)

One strategic network and one combat network learned together from whole-game results. They reached
about 40 floors on average and 0–3 Hearts per 200 games. The game result over 40+ floors is mostly luck,
and only about 5% of training games even reached the Heart, so the Heart signal was tiny.

### Search with a fight model, first try (early November)

Rollouts at card choices to the end of the act, with fights predicted by a model:

- v1 (8 rollouts, a sampled death or win per fight): clearly worse (act 3 reached in 18 games instead
  of 41). The choice was almost random.
- v2 (16 rollouts, fights as expected values, switch only at more than 2 standard errors): no harm, no
  clear Heart gain.

This lesson came back in December: search needs fights as expected values, shared seeds and a
cautious switch rule.

### Where is the gap? (Nov 9–14)

- A fight judge network predicts fights far better than the strategic network (R² at bosses 0.62 vs
  0.31), but giving the judge's output to the strategic network as an input did not help: the limit was
  the number of distinct games, not fight noise.
- Letting Ziegler's network make all our decisions outside fights gave +27.6 ± 6.7 expected Hearts per
  400 games, but single decision types added up to only about +5, and his route alone was worse than
  ours. **The gap was a coherent deck plan across acts 1–2**, not any single decision.
- Hand-written rules gave the largest gain at that time (Hearts 18 → 31 per 400). They were later
  removed by the "learn, don't hand-code" rule.

### PPO (Nov 12–14): dropped

- A real-game PPO arm gained +1.35 ± 0.51 floors and no Hearts.
- The per-step change was tiny (KL about 10⁻⁵–10⁻⁴; clipping never fired), so in practice it was
  "REINFORCE with a critic and a tiny step". The reward noise (almost all from reaching the Heart)
  dominated.
- Turning the policy head off kept most of the gain: it sat in the value network.
- 57% of options were more than 3 logits below the best and were almost never sampled: PPO could only
  tune near-ties, not discover cards the value network disliked.

### Learning backwards from the end

On Nov 14 the project switched to a dynamic-programming idea: learn the value of the end of the game
first, then step back one act at a time.

**First attempt (Nov 15): failed.** Short episodes cut at act boundaries, small data. The state
explained only 6% of the outcome variance at act 2's start. A value that sees raw deck strength could not
see the small differences between choices; an act 3 student trained from scratch stayed far below a
simple greedy rule.

**Second attempt (from Nov 15): act 4 first, generate data without limit.**

- Act 4 start states came from a broad generator of varied decks, from our own games and from deck
  states taken from human runs: a large collection of public run files and one top player's run archive
  (only the starting state; every move and result is from our own bot).
- **Twins:** the same state with one change (a card, an upgrade, a relic, HP, potions, gold), played on
  shared seeds. They show the network what a single difference is worth.
- The act 4 value network reached about 91% explained variance on held-out act 4 states. Single
  networks started to memorise after a few hundred steps, so every value network became an **ensemble
  of four**.
- Then act 3 (V_3, and B_3 for the last campfire; later V_3 took that choice over too), then act 2 (V_2, B_2, W_3). On a fixed benchmark of
  400 full games, Hearts rose from **68** (old bot) to **152**. Steps on the way: new act 3–4 values
  +6.0 ± 2.0 pp; the first V_2 *hurt* (−5.8 ± 2.5 pp) because it had seen only starts taken from human runs, and
  adding our own starts fixed it; `tm` in every hallway fight of acts 2–3: +4.2 ± 1.9 pp.
- **Winner's curse.** When an option's worth is the best of several noisy values (e.g. which card to
  upgrade), it comes out too high. The card the policy picked was predicted +4.3 pp over a random card,
  and was really −0.6 ± 1.0. Fix: a **double estimator** (half the ensemble picks, the other half values).
- **Short-horizon "chain" networks** (death risk and HP over the next four map nodes) were added as
  inputs to V_1 and V_2.

### An evaluation bug and the clean evaluation (Nov 29 – Dec 4)

Evaluation moved to full games from act 2 states rebuilt from human runs (1200 starts). On Dec 2 we
found that the rebuilt states kept the act 2 boss relic: 43% of starts had two or more boss relics.
Paired comparisons stayed valid, but absolute levels were inflated by about 14 pp (true level of the
bot at the time: 37.1% from act 2). The affected networks were retrained, and from then on every
evaluation used two held-out sets side by side (900 starts from public human runs, 300 from the top
player's runs) plus a table of loss reasons.

### Act 1 (Dec 4–8)

Act 1 got its own loop, first with a campfire network, then with V_1 for every act 1 decision.
Over four iterations the Heart rate on 1300 test games (from Neow, from human mid-act states and from
generated states) went from **26.1% to 36.0%**; iteration 3 alone was **+4.46 ± 1.47 pp**.

A chain network for act 1 raised act 1 survival by 8 pp but added no Hearts: **survival is not Hearts.**
A chain network for act 3 had a 20% better offline loss but cost 2 pp in games.

### The multi-act loop (Dec 7–14)

The loop runs act 4 → 3 → 2 → 1. For each act:

1. **Collect** games with the current best bot from several kinds of starting states, with twins.
2. **Train** a candidate ensemble, warm-started from the current one, on all past data with older
   iterations down-weighted (factor 0.7 per iteration).
3. **Gate:** paired full games, candidate vs current, only that act's network differs, on fresh seeds.
   Stage 1 (about 1000 pairs) accepts at z ≥ 1.5 and rejects at z ≤ −1.0; otherwise stage 2 (about 2000
   pairs in total) accepts at z ≥ 0.5.
4. **Retry** once with targeted data after a rejection; two rejections mean a plateau.

Results of iteration 1:

| Act | Outcome |
| :--- | :--- |
| Act 4 | `v4m1a` (one ensemble with three heads: shop, elite, Heart) accepted, +0.60 ± 0.31 pp |
| Act 3 | two candidates rejected (−0.7, −0.9 pp): plateau. A small learned term for relic counters (Girya, Lizard Tail and similar, which were not priced) won +2.3 ± 1.0 pp on games with such relics and was added to the current network (`v3mad`) |
| Act 2 | two candidates rejected (−1.6, −4.1 pp): plateau. Route choices were not the problem |
| Act 1 | `v1m1a` accepted: **43.95% vs 40.80%, +3.15 ± 1.27 pp** on 2000 pairs |
| Act starts | an audit found the loop had used an untrained head as the act-start value; fresh `w2n` and `w3n` replaced it |

A background evaluation on 4000 shared seeds from Neow: the bot after iteration 1 (with the `tz2`
combat bot) killed the Heart in **43.4%** of games vs **38.4%** before: **+5.0 ± 0.9 pp**. Iteration 2
then rejected a new act 4 network (−0.98 ± 0.90 pp), and the loop was stopped at the end of the project.

### Decision-time search with a fight judge (Dec 12–14)

The November lesson, done properly:

- A fight judge (`fo2a`) retrained on about 590 000 fights of the current combat bot. On held-out fights
  its win chance is within 0.7 pp and its HP share within 1.5 pp for every act and kind of fight.
- At close decisions only, up to 3 options are each played to the start of the next act on 8–32 shared
  fresh seeds. Fights in these playouts are expected values from the judge, other decisions come from the
  normal networks, and the playout is valued by the next act's start network. The bot changes the
  network's choice only on an advantage of more than 2 standard errors.
- Results: +11.7 ± 3.3 pp on 300 seeds with the older act 1 network, +4.3 ± 3.1 pp on 300 new seeds with
  the final networks; **+7.8 ± 2.3 pp pooled**. The bot reached **53.0%** Hearts on those 300 games.
  Cost: about 25–30× the time per game.
- About 12% of searched decisions were changed, most often card rewards, route and card selection.
- Not yet done: learning from the search's choices (expert iteration).

A one-playout-per-option search at Neow with real fights was worse (−1.75 pp): with real fights two
options on the same seed are only weakly correlated (0.23), so one playout is pure noise.

### A look at a much stronger external bot (Dec 13–14)

At the end we studied **Apotheosis**, a public bot that reports about 93% Hearts for A20 Ironclad
without search. In its own engine we reproduced 93.0% (1056 of 1136 games) and found no reading of
hidden information. Its strategy combined with our combat bot beat our full bot on a tiny sample
(13 of 18 vs 4 of 18 games). The main difference we found is **scale**: its fights are played by a fast
network without search, so it could train on tens of millions of games, roughly 1000× more than we
could with a 10 000-simulation combat search. Many of its ingredients (PPO, games with one changed
decision, value labels) are ones we also tried at a small scale.

### Rejected strategic ideas

| Idea | Why it was dropped |
| :--- | :--- |
| Joint training from whole-game results | Heart signal too rare and too noisy |
| PPO for strategy | Tiny effective steps, reward noise, cannot explore options far below the best |
| Learning the route from game results | A frozen route beat the learned route |
| A separate network per decision screen | Each relearns deck strength from less data; no common currency for trading HP, cards and gold |
| Hand rules in learned decisions | Project rule: they cap the bot and corrupt the value |
| Rescaling network outputs after training | Project rule: the network must learn the right level |
| A pairwise ranking loss on all options | Tried three times; pairs were memorised |
| Chain network inside V_3; chain network for act 1 Hearts | Better offline loss, no Heart gain |
| Auxiliary heads, soft targets, EMA, lower learning rate, training V_3 from scratch | No offline gain |

---

## Main lessons

1. **Search beat learning in combat; learning beat rules in strategy.** The combat bot is pure search;
   the strategic layer is pure learned values, plus search on top when time allows.
2. **Measure in pairs on shared seeds, with gates set in advance.** Game results are 0/1 at about 40%;
   decision effects are 0.5–3 pp. Without pairs almost nothing would have been measurable.
3. **Signal, not capacity, was the limit.** Bigger networks memorised faster. Gains came from more
   distinct games, our own states and twins.
4. **Learning backwards from the end works.** It turned a stalled project into steady gains: 68 → 152
   Hearts per 400 benchmark games, and later +5 pp from one loop iteration.
5. **Value networks see deck strength but miss small differences between choices.** Better log loss did
   not always mean better choices; only paired full-game gates decided.
6. **Survival is not Hearts.** Several changes made the bot survive an act more often and kill the Heart
   less often.
7. **Check the data, not only the model.** An evaluation-set bug inflated absolute numbers by about
   14 pp for two weeks; fairness and belief bugs in the search were worth more than tuning.
8. **Scale matters most in the end.** The strongest public bot uses ideas similar to ours, with about
   1000× more games. A fast combat policy that makes such scale possible is the natural next step.
