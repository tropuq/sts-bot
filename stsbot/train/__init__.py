"""Training (PLAN.md 6). The first stage is the battle camp: the battle network learns on random
fights while the turn planner plays them (6.4, days 1-2).

A training run is a set of processes started by stsbot.train.camp:
  trainer    one process on the GPU: replay buffer, optimizer, checkpoints, learning curves
  selfplay   N worker processes: play fights with the newest checkpoint, write sample shards
  evaluate   one process: plays the fixed test set with every checkpoint (greedy, no exploration)

Everything a run leaves behind, laid out so the dashboard can chart any of it over time later:
  runs/<name>/config.json          settings, code version, start time
  runs/<name>/status.json          trainer heartbeat (step, samples, last checkpoint)
  runs/<name>/launcher.json        launcher heartbeat: every process (alive, restarts), the end time
  runs/<name>/checkpoints/         ckpt-<step>.pt and latest.json (the newest one)
  runs/<name>/checkpoints.jsonl    one line per checkpoint: step, samples, hours, beta
  runs/<name>/evals.jsonl          one line per evaluated checkpoint: test-set results by act and room
  runs/<name>/samples/             shards from the workers; the trainer deletes them once loaded
  runs/<name>/workers/<id>.json    worker heartbeats
  logs/train/<name>.jsonl          learning curves, one line a minute
  data/runs/<name>-train/camp/     every training fight (Parquet, schema.py), with checkpoint and hours
  data/runs/<name>-eval-<step>/    the test-set fights of one checkpoint
"""
