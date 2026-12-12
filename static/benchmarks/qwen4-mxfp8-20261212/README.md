# Qwen4-35B-A3B: MXFP8, NVFP4 and RadixArk NVFP4 on one RTX 5090 (2026-12-12)

- `measurements.json`: every number in the post.
- `quality/*.json`: the `quality` block of `basalt-bench -o json` for each pack, Basalt 0.7.3,
  reference `jesdga/basalt-quality-v2` (qwen4-35b-a3b, assistant rows) at e14d1967.

Command for each pack:

    basalt-bench --model PACK.basalt --quality ref_qwen4_35b_assistant.safetensors \
      --quality-max-context 36864 -o json -- --kv int8 --vram-reserve-mib 3072

The figures: `scripts/qwen4_mxfp8_figures.py`.
