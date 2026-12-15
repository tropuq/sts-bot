# Leak audit

Checked on 2026-12-14, before the first push, over the whole repository: every text file (documents,
Python code, the C++ simulator, build scripts), every model file of the release archive (including the
pickled metadata inside each PyTorch file), every blob in the git history, all commit messages and the
author fields.

## What was searched for

| Category | How |
| :--- | :--- |
| Personal data: e-mail addresses, logins and user names, company names | case-insensitive `grep -rIn` over files and over every commit (`git grep` on each revision), `strings` over binary files |
| Local paths (home folders, Windows user folders) and private IP addresses | same |
| Names of the project's machines and cloud VMs, cloud providers' account or subscription data | same, with the full list of the project's host names |
| API keys, passwords, tokens (generic patterns and known key prefixes) | same |
| Internal session and account labels of the project's working notes | same |
| Game assets (art, sounds, game text) owned by Mega Crit | file listing and search: the repository has no images, sounds or game files. Two tools that extracted art from a local copy of the game were left out. The simulator holds the game's rules in code and the names of items, as the public upstream project does |
| Data of other players: run files, player names | the run files are not included; the one player's name was removed from code and comments; the documents describe the human data only in general terms |
| Metadata inside the networks | every `data.pkl` in the `.pt` files decoded with `pickletools`; all string constants listed and reviewed |

## Findings and fixes

1. **Training metadata in checkpoints.** The original checkpoints held the names of the training data
   sets, the names of earlier checkpoints and in one case a Windows file path. The networks were
   re-saved with only the architecture settings, internal network names (needed by the loaders) and
   the weights. They load with `torch.load(..., weights_only=True)`, so they contain no pickled code.
   Remaining strings: architecture keys, layer names, internal network names, five relic identifiers
   used by one network's input, one encounter identifier and a creation time.
2. **Code comments.** Comments named test machines, internal account and session labels, and a player.
   These were replaced by neutral words ("a test machine", "a top player"). References to the
   project's internal notes (`PLAN.md`, `research/...`) remain; they name sections, not people or
   machines.
3. **Code left out:** fleet and queue management (machines, scheduling, remote execution), the
   dashboard, and the art extraction tools. None of them is needed to play or train the bot.
4. **Git history.** A fresh history, all commits by the repository owner, with the e-mail address the
   owner chose for this repository. Third-party e-mail addresses appear only in the licence headers of
   a vendored library (`engine/third_party/nlohmann/json.hpp`).
5. **Follow-up review.** An independent check found a local user-folder path in the upstream bridge
   documentation. It was replaced with a neutral description, including in the unpublished git
   history. The release's own `.gitignore` now excludes `data/`, local environments, `.env` files
   (apart from an example), game assets and upstream run outputs. These rules prevent accidental
   commits of generated host names, local paths and optional Telegram credentials; no such credentials
   were found in the release. The upstream reference agent's weights are not part of the models archive.

## Result

After the follow-up fixes, the scans found no credential patterns, private network addresses or local
user-folder paths in the published files or reachable git history. The author's chosen public
identity and the upstream attribution remain. Model metadata checks found no private paths or
credentials. This records the checks performed on this release; it is not a guarantee against every
possible secret format. Future releases need their own scan, including any attached archives.

## Independent review (2026-12-15)

A second check, done from scratch without relying on the sections above. Scope: every blob reachable
from `main` (all 8 commits), the files at `main`, commit messages and author/committer fields, the
remote's branches and tags, the GitHub repository description and topics, and the Release `models-v1`
(its description and the archive `sts-bot-models-v1.zip`, downloaded from GitHub).

- **Secrets.** Patterns for private keys, GitHub, Telegram, OpenAI/Anthropic, Google and AWS tokens,
  Azure connection strings, UUIDs (subscription or tenant ids), `password`/`token`/`secret`
  assignments, plus a Shannon-entropy scan of long tokens. The project's real credential values
  available on the build machine were also searched for literally. No matches; the Telegram helper
  reads its token from the environment or from an ignored local file.
- **Private data.** No work e-mail address, logins, home or user-folder paths, IP addresses (no IPv4
  address at all appears in the history), host names of the project's machines, cloud project or
  subscription ids, billing amounts, or internal account and session labels. The author's chosen
  public name and e-mail appear only in `LICENSE` and the commit fields, as intended.
- **Other players.** No run files, no player names or account ids, no hard-coded decks of specific
  people; only the general statement that some training games started from states of human runs.
- **Game assets.** No images, sounds or other binary files in the history; the only game text is item
  names and short engine prompts, as in the public upstream.
- **GitHub.** The remote has only `main` and the tag `models-v1`; its first push was this history, with
  no force-push, so no earlier commits are reachable there.
- **Models archive.** The downloaded archive is byte-identical to the local build (SHA-256
  `d43184299461aaccf0d44e6ef5cefe6473eb81d37dee40f83ec4dc7e279bd3c1`). Every `.pt` was opened as a zip
  and its pickle disassembled: only layer names, training settings, relic names, checkpoint names and
  two save timestamps; no paths, host names or user names. A byte scan of all files found no printable
  private strings.

One fix was made: a code comment in `scripts/act1_play.py` cited an internal working-notes file whose
name carried a session label; the reference was removed. It held no secret, so the history was not
rewritten.

**Verdict:** clean. Nothing private was found in the repository, its history or the release archive.
