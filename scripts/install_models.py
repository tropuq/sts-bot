"""Put the released networks where the code looks for them.

Download sts-bot-models-v1.zip from the repository's GitHub Releases page and unzip it at the repository's root,
so that models/<name>/<file>.pt exist. Then:

    python scripts/install_models.py [--data data]

copies each file to the layout the scripts read: data/act3/models/<name><k>/net.pt for the value networks of acts
1-3 and the campfire networks, data/act4/models/<name><k>/net.pt for act 4's, data/judge/<name>/judge.pt for the
fight judges. data/ is the scripts' working folder (training data, games, reports); it is not part of the release.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACT3 = ("v1m1a", "w2n", "v2nb", "w3n", "v3mad", "b2p")  # read from data/act3/models (as the code names them)
ACT4 = ("v4m1a",)
JUDGES = ("j4d", "fo2a", "j1g")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"), help="the scripts' data folder")
    a = ap.parse_args()
    src, data = ROOT / "models", Path(a.data)
    n = 0
    for name in ACT3 + ACT4:
        sub = "act4" if name in ACT4 else "act3"
        for k in range(1, 5):
            f = src / name / f"{name}{k}.pt"
            if not f.exists():
                raise SystemExit(f"missing {f}: unzip the release's models archive at the repository's root first")
            out = data / sub / "models" / f"{name}{k}" / "net.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            n += 1
    for name in JUDGES:
        f = src / name / f"{name}.pt"
        if not f.exists():
            raise SystemExit(f"missing {f}: unzip the release's models archive at the repository's root first")
        out = data / "judge" / name / "judge.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out)
        n += 1
    print(f"installed {n} files under {data}")


if __name__ == "__main__":
    main()
