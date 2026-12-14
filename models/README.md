# Trained networks

These are the networks used by the final bot (see [FINAL_BOT.md](../FINAL_BOT.md)). The weight files are
not in git: download `sts-bot-models-v1.zip` from the GitHub Release `models-v1` of this repository and
unzip it at the repository's root, then run `python scripts/install_models.py` (it copies them to the
`data/` layout the scripts read). This folder keeps the description and `manifest.json`.

All are small
PyTorch models (0.4–1.7 M parameters each). Files are plain `torch.save` dictionaries and load with
`torch.load(path, weights_only=True)`. Training-data names and file paths were removed from the
metadata; only the architecture settings and the weights (`state`) are kept.
`manifest.json` lists every file with its parameter count, size and SHA-256.

Most value networks come as an **ensemble of 4** (files `<name>1.pt` … `<name>4.pt`). The bot uses the
mean of the four predictions.

## Shared architecture

Every network here uses the same kind of trunk: a small transformer over a set of tokens.

- **Tokens.** One token per card in the deck (card id × upgrade level), one token per relic (some relics
  have extra tokens for their counter value), and one "scalar" token. The scalar token carries numbers
  such as act, floor, HP, max HP, gold, keys, potions held (a count per potion id) and the boss when it
  is known. Token ids follow the `CardId`, `RelicId`, `Potion` and `MonsterEncounter` enum order of the
  game simulator used by the project (the MIT-licensed `sts_lightspeed` fork by Daniel Ziegler, see
  FINAL_BOT.md).
- **Trunk.** Width `d = 96`, 3 pre-norm transformer layers with 4 attention heads, MLP width 2·d,
  padding masked. The output is read at the scalar token.
- **Heads.** Small MLPs on the trunk output, giving logits.

Nothing in the input is hidden information: the networks see only what a human player sees on screen
(deck, relics, potions, HP, gold, keys, the map ahead). They never see the random number generator or
the draw order.

## The networks

| Folder | Role in the bot | Output | Params (each) |
| :--- | :--- | :--- | ---: |
| `v1m1a/` (×4) | **V_1**, act 1 value | P(kill the Heart) from any place in act 1 | 1.18 M |
| `w2n/` (×4) | **W_2**, act 2 start value | P(Heart) at the start of act 2, before the boss and map are known | 0.56 M |
| `v2nb/` (×4) | **V_2**, act 2 value | P(Heart) from any place in act 2 | 1.70 M |
| `w3n/` (×4) | **W_3**, act 3 start value | P(Heart) at the start of act 3 | 0.56 M |
| `v3mad/` (×4) | **V_3**, act 3 value (also decides act 3's last campfire) | P(Heart) from any place in act 3 | 0.56 M |
| `v4m1a/` (×4) | **V_4**, act 4 value | P(Heart) at the act 4 points (shop, before the elite, before the Heart) | 0.38 M |
| `b2p/` (×4) | **B_2**, last campfire of act 2 | P(Heart) at act 2's boss fight start | 0.37 M |
| `j4d/` | act 4 fight judge | P(win) and HP kept for an act 4 fight | 0.38 M |
| `j1g/` | default fight judge of the play scripts | P(win) and HP kept for a fight | 0.38 M |
| `fo2a/` | fight outcome model ("fight judge") for search | P(win), HP kept (distribution), which potions get used, max HP gained | 0.41 M |

### Value networks V_k and W_k (`v1m1a`, `w2n`, `v2nb`, `w3n`, `v3mad`)

- **Input:** the state as the player sees it, plus extra features on the scalar token: the place in the
  act (map row 0–14, boss 1, boss 2, act start), keys held, how many rooms of each kind are still
  reachable on the map, whether the burning elite is ahead, whether the map is known yet, and the type of
  the room being entered. `v1m1a` and `v3mad` also get min/max statistics of path features over the
  paths still open ("paths = stats").
- **Output:** 18 heads, one per place (rows 0–14, boss 1, boss 2, act start). Each head gives the logit
  of P(the bot goes on to kill the Heart) when the rest of the game is played by the same bot.
- **Extra inputs inside some files:**
  - `v1m1a` contains a frozen short-horizon network (K_1, "chains of 4 map nodes": death risk and
    expected HP over the next four nodes), whose output is added as an input.
  - `v2nb` contains two frozen short-horizon networks: K_2 (death within a few floors) and K_2c (the
    same chain network as above, for act 2).
  - `v3mad` has a learned term for the counters of five relics with counters (`cterm_relics`).
- **How it was trained:** learning backwards from the end of the game. Act 4 first, then act 3, act 2
  and act 1. For each act the bot plays many games from that act's starting states: states from the
  bot's own games, from a generator of varied decks, and deck states taken from human runs (public run
  files and one top player's archive; only the starting state is taken, the bot plays the rest). At sampled
  decisions it plays "twins": the same state with a different option, each finished with fresh random
  seeds. The label is whether the Heart was killed. Each new network starts from the previous one
  (warm start) and enters the bot only if it wins a paired-game gate against the current network.

### Act 4 value (`v4m1a`)

Same token trunk, one model with three heads for the act 4 points (the shop, before the elite, before
the Heart). Used for act 4's decisions and for the potion prices of the combat bot.

### Campfire network B_2 (`b2p`)

Value of the state at act 2's boss fight start. The bot uses it at act 2's last campfire (rest or
upgrade, and which card to upgrade): it picks the option whose resulting state has the higher value. In
act 3 the same choice is made by V_3.

### Fight judges (`j4d`, `j1g`, `fo2a`)

- **Input:** the fight's start as the player sees it: deck, relics, potions, HP, max HP, act, room
  (hallway, elite, boss), floor, the encounter (for bosses), whether it is the burning elite.
- **`j4d` output:** logits of P(win) and of the share of max HP kept, plus a distribution of HP kept
  after a win (10 bins). Used for quick act 4 estimates.
- **`j1g`:** the same kind of judge for all acts, trained on fights of an earlier search bot. The play
  scripts load it by default (`--judge`). In the final bot every fight is played by the combat search
  `tz2`, so `j1g` decides no fight; it is included so that the scripts run exactly as in the evaluation.
- **`fo2a` output:** P(win), the HP kept after a win (20 bins), the chance each held potion is used, and
  max HP gained in the fight (11 classes). It replaces real fights inside the decision-time search
  (playouts to the start of the next act), which makes each playout about 5× cheaper.
  It was trained on about 590 000 fights of acts 1–3 played by the final combat bot; on held-out
  fights its win chance is within 0.7 pp and its HP share within 1.5 pp for every act and fight kind.

## Using them

The model code is in `stsbot/`: `stsbot/strategy/v3net.py` (V_k and W_k), `stsbot/strategy/act_judge.py`
(V_4, B_2), `stsbot/strategy/judge.py` (fight judges), `stsbot/strategy/k2cnet.py` (chain networks). The
policies load them by name from a spec string, for example `v1=v1m1a1,v1m1a2,v1m1a3,v1m1a4` (see
FINAL_BOT.md, "Running it").
