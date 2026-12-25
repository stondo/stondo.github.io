# DeepSeek-V4.1-Flash-1214 PAIR8K 2.60bpw on two RTX PRO 6000 Max-Q, 2026-12-25

Data for the post
[DeepSeek-V4.1-Flash-1214 PAIR8K on Two RTX PRO 6000](https://stondo.github.io/posts/deepseek-v4.1-flash-1214-pair8k-two-rtx-pro-6000/).

- `measurements.json`: every number in the post.
- `suite/`: the raw output of the speed suite for the 2.35-bit package (`v4.txt`) and for PAIR8K
  without and with DCP (`p8.txt`, `p8dcp.txt`). All three ran on the same day at 325 W. The scripts
  are the ones in [dsv41-1214-flare-20261219](../dsv41-1214-flare-20261219).
- `agentbench/`: the runner (`bench.py`) and one record per run. The eight tasks are in the
  2026-12-19 folder, the CommonMark task in
  [glimmer-basalt-20261221](../glimmer-basalt-20261221/agentbench/tasks-hard).
- `Containerfile`: the Flare 0.7.11 image. Get `flare-linux-amd64.tgz` from the
  [v0.7.11 release](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.11)
  (sha256 `42e323ca5b16674594d5176591e958c3f06c912770968f8cae5d0484741f4a03`), unpack it next to the
  file, and run `podman build -t flare:0.7.11 .`.

Launch, with the package in `/path/to/package` mounted at `/models`:

    flare run /models/model.safetensors --publisher-keys /models/publisher.json \
      --dangerously-accept-publisher local-inference-lab --dangerously-approve-key KEY \
      --deployment gb202-tp2 --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
      --scheduler-policy balanced --kv-cache-limit memory --bypass-performance-check \
      --embedding-table-storage disk --embedding-table-cache-size 32G --prefix-cache-memory 12G

The figures come from `scripts/dsv41_pair8k_figures.py` in this repository.
