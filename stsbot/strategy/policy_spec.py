"""The network files a policy spec names, without loading anything (no torch): for a check before a job or a pool starts
(scripts/pool.py start), so that a typo in a name or a network not copied to a machine shows up there and not in every
worker of the fleet (Gemini 4 Neon's audit of 2026-12-01, 4.1). The loaders (act2_policy.load_nets,
act3_policy.load_nets, value_policy.load_nets) read the same specs; their tables of kinds are here too.

    files("--act3-policy", "b3=b3w1,b3w2;w4=w4hh1;v3=v3za1;est=double;camp=v3")
      -> ["data/act3/models/b3w1/net.pt", "data/act3/models/b3w2/net.pt", "data/act4/models/w4hh1/net.pt", ...]
"""
from __future__ import annotations

from stsbot.strategy import estimate as E

A3 = "data/act3/models"
A4 = "data/act4/models"
KINDS = {"--act1-policy": {"w2": A3, "b1": A3, "v1": A3},
         "--act2-policy": {"w3": A3, "b2": A3, "v2": A3},
         "--branch-judge": {"w3": A3, "b2": A3, "v2": A3},  # act2_play.py --branch-mode disagree: an act 2 policy
         "--act3-policy": {"b3": A3, "w4": A4, "v3": A3},
         "--value-policy": {"shop": A4, "elite": A4, "heart": A4, "v4": A4}}
PATHS = ("--act4-judge",)  # arguments that name one file


def files(arg: str, spec: str) -> list[str]:
    """The files (relative to the repo, with /) the spec of this argument names. Raises ValueError on an unknown kind,
    an unknown policy option value or an empty name list."""
    if arg in PATHS:
        return [spec.replace("\\", "/")] if spec else []
    where = KINDS[arg]
    spec, _ = E.split_spec(spec, act2=arg in ("--act2-policy", "--branch-judge"))
    out = []
    for part in [x for x in spec.split(";") if x.strip()]:
        key, sep, names = part.partition("=")
        key = key.strip()
        if not sep or key not in where:
            raise ValueError(f"{arg}: unknown network kind {key!r} (one of {tuple(where)})")
        got = [n.strip() for n in names.split(",") if n.strip()]
        if not got:
            raise ValueError(f"{arg}: no networks for {key}")
        out += [f"{where[key]}/{n}/net.pt" for n in got]
    return out


# These commands read --states as a directory name relative to the act's data directory.
STATE_DIRS = {"act1_rest.py": "act1", "act1_play.py": "act1", "act2_play.py": "act2", "act3_play.py": "act3",
              "act3_rest.py": "act3"}


def args_files(argv: list[str], script: str = "") -> list[str]:
    """Required network and named start files. Other commands can give --states a different meaning."""
    from pathlib import PurePosixPath, PureWindowsPath
    state_dir = STATE_DIRS.get(PureWindowsPath(script).name)
    out = []
    for i, token in enumerate(argv):
        arg, eq, value = token.partition("=")
        if not eq:
            value = argv[i + 1] if i + 1 < len(argv) else ""
        if arg in KINDS or arg in PATHS:
            out.extend(files(arg, value))
        elif state_dir and arg == "--states" and value:
            path = PurePosixPath(value.replace("\\", "/"))
            if path.suffix == ".jsonl":
                out.append(str(path))
            else:
                if not (path.is_absolute() or PureWindowsPath(value).is_absolute()):
                    path = PurePosixPath("data", state_dir) / path
                out.append(str(path / "states.jsonl"))
    return list(dict.fromkeys(out))
