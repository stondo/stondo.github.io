# Muse Glimmer 1.5 30B on one RTX 5090 with Basalt, 2026-12-21

Data for the post
[Muse Glimmer 1.5 on One RTX 5090 with Basalt](https://stondo.github.io/posts/muse-glimmer-1.5-basalt-rtx5090-replaces-qwen4/).

- `measurements.json`: every number in the post.
- `agentbench/bench.py`: the runner. Set `BASALT_URL` (default `http://127.0.0.1:8000/v1`) or
  `FLARE_URL`, then run `python3 bench.py LANE RUNS [PARALLEL] [TASK ...]`.
- `agentbench/tasks-hard/t9-commonmark/`: the CommonMark task. `repo/` is what the model gets.
  `hidden/score.py` scores all 652 examples of the spec with a 2 s limit per example and an 8 GiB
  memory cap. Run it with `python3 -I -S hidden/score.py WORKSPACE`.
  For this task, run the bench with `TASKS_DIR=tasks-hard TASK_TIMEOUT=2700`.
- `agentbench/results/`: one record per run for Qwen4 and Glimmer, on the eight tasks and on
  CommonMark. rc 143 marks a run that an outside SIGTERM killed. Those runs are left out of the post.

The eight smaller tasks and their hidden tests are in
[dsv41-1214-flare-20261219/agentbench](../dsv41-1214-flare-20261219/agentbench).

The figures come from `scripts/glimmer_figures.py` in this repository.
