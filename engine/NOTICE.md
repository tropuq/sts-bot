# Where this code comes from

`engine/` is a vendored copy of **Silver Automaton**, Daniel Ziegler's fork of the
Slay the Spire simulator `sts_lightspeed` by gamerpuppy.

- Source: https://github.com/daniel-ziegler/sts_lightspeed
- Commit: `84ab3ead9d88c01c4be09a6773fb9a947f57d5ff` (2026-08-07)
- Original project: https://github.com/gamerpuppy/sts_lightspeed
- License: MIT, see `LICENSE.md` (kept unchanged).
- The upstream README is kept as `UPSTREAM_README.md`.

`third_party/nlohmann/json.hpp` is nlohmann/json v3.11.3 (MIT, `LICENSE.MIT`). The fork pinned
v3.10.1, which does not compile against the MSVC standard library; the API is the same.

## What we changed

- `CMakeLists.txt` is our own: it builds with clang-cl on Windows and takes pybind11 from pip.
- Windows port (MSVC standard library and ABI):
  - `include/data_structure/fixed_list.h`: return `arr.data()`, not `arr.begin()`, as a pointer.
  - `src/combat/CardManager.cpp`: the debug backtrace (`execinfo.h`) is Linux/macOS only.
  - `src/sim/search/SimpleAgent.cpp`: include `<chrono>` explicitly.
  - `include/game/Deck.h`, `include/game/GameContext.h`: forward-declare `SaveFile` as a
    `struct`, like its definition (MSVC mangles `class` and `struct` differently).
- `bindings/slaythespire.cpp` also exposes the potion slots (`potion_slots`, `potion_count`) and
  potion names (`getPotionName`, `getPotionStringId`), which the run recorder needs.
- Game-rule fixes in `src/game/GameContext.cpp` (`chooseEventOption` unless noted):
  - Designer In-Spire: options 3 (transform 2 random cards) and 4 (full service) had no
    `break`, so they also ran the options after them (more gold lost, a card-remove screen,
    the Punch HP loss). Option 1 (upgrade 2 random cards) was free; the game charges the
    Adjustments price (40 gold, 50 from A15) for both of its forms.
  - Mysterious Sphere: leaving gave 50 gold (99 below A15); in the game it gives nothing
    (the game's `MysteriousSphere` class never calls `gainGold`).
  - The Woman in Blue: the potions were free; they cost 20, 30 and 40 gold (the game's
    `WomanInBlue` class calls `loseGold`).
  - Neow's +10% / +20% max HP raised only the maximum; the game's `increaseMaxHp` also heals
    by the same amount (`chooseNeowOption`).
- Copies of a run (`src/game/GameContext.cpp`): the reward lambdas of the event fights (Colosseum,
  Dead Adventurer, Mind Bloom, Hypnotizing Colored Mushrooms), Designer In-Spire's full service and
  the boss chest captured `this` and used it for the card reward, the potion rewards, the random
  upgrade or the next act. Run on a copy, they changed the original game (its rng) and read its
  state. They now use their `GameContext &gc` argument; in a game that is never copied the two are
  the same object, so the game plays as before.
- Ascension as one flag per modifier (PLAN.md 6.3): `include/game/Ascension.h` (ours) holds the
  flags, bit k-1 for level k's modifier. `GameContext` and `BattleContext` keep them in
  `ascensionFlags` beside the level, and every rule that read the level (`ascension >= 17`) reads
  its flag instead (`asc(17)`); `Map::fromSeed`, `getUpgradedCardChance` and `Monster::initHp` take
  the one flag or the flags they need. Level N is flags 1..N, so every level plays exactly as
  before (`scripts/ascension_check.py`); the level stays what the bot is told.
- The enemy-strength knob alpha (PLAN.md 6.3): `GameContext::enemyStrength` (0..1, default 1),
  which a `BattleContext` takes when the fight starts. `include/combat/StrengthLevel.h` (ours) is
  an ascension level that only makes enemies stronger (A2-A4 damage, A7-A9 HP), on when its flag is
  (`BattleContext::strengthLevel`); every number those
  levels raise in `src/combat/MonsterSpecific.cpp`, `MonsterMoveDamage.cpp`, `Monster.cpp` and
  `MonsterGroup.cpp` goes through it, so alpha puts it between the base value (0) and the
  ascension's (1), each whole step at its own alpha. At alpha = 1 the engine plays exactly as before
  (`scripts/enemy_strength_check.py`).
- Later changes (more rule fixes, rollout and search settings of the combat bot, speed work, PGO and
  ThinLTO build options) are described in the code comments where they are made.

## What we added

Our own code, not from the fork (MIT licence, like the rest of this repository; see `../LICENSE`):

- `include/bot/`, `src/bot/`: the battle encoder (network input for a battle state, only what the
  player can see) and the turn planner (every line of play to the end of the turn, values from a
  network). They use the fork's honest randomness detection and its search hash.
- `include/bot/Resample.h`, `src/bot/Resample.cpp`: honest copies of a run for the strategic
  planners (`slaythespire.bot.resampled_copy`): a deep copy with its own map whose hidden state
  (seed, rng streams, relic pool order, coming fights, the hidden second act-3 boss, a closed
  chest, Dead Adventurer's rewards) is drawn anew.
- `bindings/bot.cpp`: the `slaythespire.bot` module for all of it. `bindings/slaythespire.cpp` calls
  its `registerBot` (one line) and `CMakeLists.txt` compiles it.

## What we left out

The fork's training scripts, experiment logs, result CSVs, run outputs and the git submodules
(CommunicationMod, spirecomm, pybind11, json) are not copied. `silverbot/` (the fork's Python
agent) is kept, because its network and battle search serve as a reference agent.
