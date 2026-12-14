"""Train the learned deck builder (stsbot.strategy.builder; PLAN.md 14.2, "Budowniczy uczony").

    python -m stsbot.train.deck_builder --battle runs\\joint6\\checkpoints\\ckpt-00005338.pt --name db1 --device cuda

Rounds: `concurrent` episodes from the Ironclad's starting deck (A20, a new seed each) played in lockstep
by the current value network with eps-greedy exploration, their afterstates and returns into a replay
buffer, then gradient steps on it (each sample used about `reuse` times). Every `eval_every` episodes
the same `eval_episodes` seeds are played greedily, and once at the start at random, for the score
(the expected number of bosses beaten in a row, the Heart worth `heart`, minus the HP lost on the way)
and its parts. Progress lines carry the time; files go to data/builder/<name>/ (config.json, log.jsonl,
builder.pt).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battle", required=True, help="the battle network checkpoint (the judge)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", type=int, default=200_000)
    ap.add_argument("--concurrent", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--reuse", type=float, default=2.0)
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a builder setting (BUILDER_DEFAULTS)")
    args = ap.parse_args(argv)

    import slaythespire as sts
    import torch
    from stsbot.strategy.builder import BUILDER_DEFAULTS, Episode, batch, make_net, run_episodes
    from stsbot.strategy.runner import BattleEvaluator
    from stsbot.train.game_common import load_battle

    cfg = dict(BUILDER_DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = float(v)
    out = Path("data") / "builder" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "builder": cfg}, indent=1), encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    judge = BattleEvaluator(load_battle(args.battle, args.device), args.device)
    net = make_net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    def value_fn(feats):
        net.eval()
        with torch.no_grad():
            return net(*batch(feats, device)).float().cpu().numpy()

    def start(seed):
        return sts.GameContext(sts.CharacterClass.IRONCLAD, seed, 20)

    def play(seeds, mode, eps=0.0):
        gens = [Episode(start(s), s, cfg, mode, eps).play() for s in seeds]
        return run_episodes(gens, value_fn, judge.outcomes)

    def summary(res):
        st = [r[1] for r in res]
        b = np.array([s["bosses"] for s in st])
        return {"score": float(np.mean([s["score"] for s in st])),
                "bosses": [round(float(x), 3) for x in b.mean(0)],
                "heart": float(np.mean([s["heart"] for s in st])),
                "way": float(np.mean([np.mean(s["way"]) for s in st])),
                "skips": float(np.mean([s["skips"] / max(1, s["decisions"]) for s in st])),
                "deck": float(np.mean([s["deck_size"] for s in st])),
                "powers": float(np.mean([s["powers"] for s in st]))}

    def show(tag, s):
        return (f"{tag} score {s['score']:.3f} (bosses {s['bosses']}, Heart {s['heart']:.3f}, HP lost on the way "
                f"{s['way']:.3f}; skips {s['skips']:.2f}, deck {s['deck']:.1f}, powers {s['powers']:.1f})")

    def log(rec):
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    eval_seeds = list(range(10**6, 10**6 + args.eval_episodes))
    t0 = time.time()
    base = summary(play(eval_seeds, "random"))
    print(time.strftime("%H:%M"), show("random policy:", base), f"{time.time() - t0:.0f} s", flush=True)
    log({"kind": "random", **base})
    buf_x, buf_y = [], []
    rng = random.Random(args.seed)
    done, next_eval, seed, losses = 0, 0, args.seed * 10**7, []
    t1 = time.time()
    while done < args.episodes:
        if done >= next_eval:
            s = summary(play(eval_seeds, "greedy"))
            el = time.time() - t1
            eta = (args.episodes - done) / max(1e-9, done / el) if done else 0
            print(time.strftime("%H:%M"), f"[{done}/{args.episodes}]", show("greedy:", s),
                  f"loss {np.mean(losses[-200:]) if losses else float('nan'):.4f},",
                  f"{done / max(1e-9, el):.1f} episodes/s, end in {eta / 3600:.1f} h", flush=True)
            log({"kind": "greedy", "episodes": done, "loss": float(np.mean(losses[-200:])) if losses else None, **s})
            torch.save({"state": net.state_dict(), "cfg": net.cfg, "builder": cfg, "episodes": done}, out / "builder.pt")
            next_eval += args.eval_every
        seeds = list(range(seed, seed + args.concurrent))
        seed += args.concurrent
        res = play(seeds, "learn", args.eps)
        done += len(res)
        n_new = 0
        for samples, _ in res:
            for f, g in samples:
                buf_x.append(f)
                buf_y.append(g)
                n_new += 1
        if len(buf_x) > args.buffer:
            del buf_x[:len(buf_x) - args.buffer]
            del buf_y[:len(buf_y) - args.buffer]
        net.train()
        for _ in range(max(1, int(n_new * args.reuse / args.batch))):
            idx = [rng.randrange(len(buf_x)) for _ in range(args.batch)]
            pred = net(*batch([buf_x[i] for i in idx], device))
            y = torch.tensor([buf_y[i] for i in idx], dtype=torch.float32, device=device)
            loss = torch.nn.functional.mse_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    s = summary(play(eval_seeds, "greedy"))
    print(time.strftime("%H:%M"), f"[{done}/{args.episodes}] final", show("greedy:", s), flush=True)
    log({"kind": "greedy", "episodes": done, "final": True, **s})
    torch.save({"state": net.state_dict(), "cfg": net.cfg, "builder": cfg, "episodes": done}, out / "builder.pt")


if __name__ == "__main__":
    main()
