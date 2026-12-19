---
title: "ERNIE 5.5 Flash on Two RTX PRO 6000 with Flare: GLM-5.3-Flash Out, 1.8x the Throughput at Eight Requests"
date: 2026-12-19T11:00:00+0100
draft: false
description: "On December 11 ERNIE 5.5 Flash Preview replaced GLM-5.3-Flash as the main model on my two RTX PRO 6000 Max-Q cards. It runs on NVIDIA Flare from an engine build with an open pull request. PCIe relaxed ordering broke tensor parallel on my board, so the driver runs with no options. Same speed script as for GLM: equal with one request, 1.8 times the throughput with eight."
summary: "ERNIE 5.5 Flash Preview is a 280B MoE with 14B active parameters, and it scores 31 on the Artificial Analysis index against 28 for GLM-5.3-Flash. No published Flare image could load its package, so I built one from three pull requests. Flare's PCIe checks failed, and the setting they asked for first made every tensor-parallel request fail. With the checks bypassed it matches GLM with one request and gives 1.8 times the throughput with eight: 701 against 399 tok/s. Code decodes at 370 to 382 tok/s with thinking off, prose at 176 to 185."
tags:
  - llm-inference
  - ernie
  - ernie-5.5
  - flare
  - mxfp4
  - tensor-parallel
  - pcie
  - reasoning-effort
  - rtx-pro-6000
  - blackwell
  - self-hosting
  - benchmark
images:
  - "/ernie55-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - ERNIE 5.5 Flash
  - ERNIE-5.5-Flash-Preview
  - NVIDIA Flare
  - hyperflare-inference
  - GLM-5.3-Flash
  - RTX PRO 6000 Max-Q
  - PCIe relaxed ordering
  - MXFP4
  - DSpark
---

On December 11 I made ERNIE 5.5 Flash Preview the main model on my two RTX
PRO 6000 Max-Q cards. It took the place of GLM-5.3-Flash, which had held the
job since
[November 28](/posts/glm-5.3-flash-low-vs-high-effort-two-rtx-pro-6000/).

The reason was the score. Baidu's model is a 280B MoE with 14B active
parameters, text only, with a context of one million tokens. It scores 31 on
the Artificial Analysis Intelligence Index (v5.0.2). GLM-5.3-Flash scores 28.

That number comes from vendor APIs, not from my cards. So my question was
narrow. Can these two cards serve ERNIE at the quality Baidu ships, and is it
at least as fast as GLM for my coding agents?

![ERNIE 5.5 Flash on two RTX PRO 6000 Max-Q: the same speed test as GLM-5.3-Flash, and decode by number of requests](/ernie55-benchmarks.png)

## The weights

Baidu trained the routed experts for MXFP4, with quantization-aware training
(W4A8). The rest of the model ships in blockwise FP8. Baidu also publishes
FP8 and BF16 repositories, at about 290 and 560 GB. Neither fits in 192 GB of
VRAM, and neither is the format Baidu trained the experts for.

I use the package
[local-inference-lab/ERNIE-5.5-Flash-Preview-FLARE](https://huggingface.co/local-inference-lab/ERNIE-5.5-Flash-Preview-FLARE),
revision `gb202`. It keeps the 4-bit experts and stores their scales with
lossless compression. The dense layers are FP8 or MXFP8, and the DSpark
drafter head is NVFP4. The download is 101 files and 156 GiB.

Baidu last changed the weights on November 23. The package has one revision,
from November 25. So the weights on my cards are the newest that exist, in
the format they were trained for.

## No published image could load it

The package runs on NVIDIA Flare
([hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
Release 0.7.3 and the nightly image both stopped with this error:

```
Error: invalid prepared contract: unsupported ReasoningParserKind
```

ERNIE writes its thinking and its tool calls in XML. The parsers for that
format are in pull request #500, which was open on December 11 and is still
open today. The package was prepared on a build with #500, #498 and #499.

So I built that combination: commit `2fe05e1` with the three pull requests
merged on top. The only merge conflict was in a generated protobuf file that
the runtime image does not include. Releases 0.7.4 to 0.7.7 have come out
since, and none of their release notes mention ERNIE. I stay on my build until #500
lands in a release.

Flare also checks who signed a package. It verified four signatures. I pinned
the publisher's key by its SHA-256, after I compared the key on the main
revision with the copy in `gb202`.

## Flare's PCIe checks, and the one that broke everything

On the next start Flare refused to run tensor parallel:

```
Error: PCIe TP>1 performance checks failed (7 issues):
  - NVIDIA EnablePCIERelaxedOrderingMode: EnablePCIERelaxedOrderingMode is 0; expected 1
  - NVIDIA EnableResizableBar: EnableResizableBar is 0; expected 1
  - RegistryDwords ForceP2P: ForceP2P is unset in RegistryDwords; expected 0x11
  - RegistryDwords RMForceP2PType: RMForceP2PType is unset in RegistryDwords; expected 1
  - RegistryDwords RMPcieP2PType: RMPcieP2PType is unset in RegistryDwords; expected 2
  - RegistryDwords GrdmaPciTopoCheckOverride: GrdmaPciTopoCheckOverride is unset in RegistryDwords; expected 1
  - IOMMU mode: IOMMU is translating DMA (0000:01:00.0=DMA-FQ, 0000:03:00.0=DMA-FQ); expected pt (identity) or off
```

I booted with `iommu=pt` and tried the driver options. With relaxed ordering
on, the model loaded, and then every request died:

```
rank 1: tensor-parallel request epochs, consumption, or status differ at graph 78, fence 2, lane 0
```

Another run ended with "completion counters, generation or token do not
match the live request".

The cause was relaxed ordering. With `NVreg_EnablePCIERelaxedOrderingMode=1`
the two ranks report different request states, on my AM5 board, with
driver 620.85.02. Resizable BAR and the four P2P registry keys work when
relaxed ordering stays off. They gave no gain I could measure, though. So the
driver now runs with no options at all, and Flare starts with
`--bypass-performance-check`.

If you have a desktop board and Flare tells you to turn on relaxed ordering,
test one request before you trust it.

## Speed

First, the same script I used for GLM on November 28: 256 output tokens,
thinking on, temperature 0.7, two requests per level. I ran it twice.

| Requests at once | GLM-5.3-Flash (Nov 28) | ERNIE 5.5 Flash, run 1 | ERNIE 5.5 Flash, run 2 |
|---|---:|---:|---:|
| 1 | 175 tok/s | 179 tok/s | 201 tok/s |
| 2 | 277 tok/s | 303 tok/s | 306 tok/s |
| 4 | 392 tok/s | 471 tok/s | 473 tok/s |
| 8 | 399 tok/s | 701 tok/s | 725 tok/s |

With one request the two models are about equal. With eight, ERNIE gives 1.8
times the throughput. Part of that is the setup: the GLM build ran four
requests at a time and queued the rest. Flare runs up to 16.

Then longer answers with thinking off, 700 tokens each, one run:

| Requests at once | Code, total | Code, per request | Prose, total | Prose, per request |
|---|---:|---:|---:|---:|
| 1 | 339 tok/s | 339 | 165 tok/s | 165 |
| 4 | 599 tok/s | 150 | 415 tok/s | 104 |
| 8 | 914 tok/s | 114 | 564 tok/s | 71 |
| 16 | 1,180 tok/s | 74 | 743 tok/s | 46 |

Code is about twice as fast as prose. The drafter guesses up to seven tokens
ahead, and code is probably easier to guess.

A smoke test gave the same picture. Code decoded at 370 and 382 tok/s in two
runs, prose at 176 and 185. A prompt of 43,640 tokens returned its first token
after 4.0 s, about 10,900 tok/s of prefill. The answer to the question at the
end of that prompt was right both times. Four short questions with exact
answers, thinking on, passed 4 of 4 in both runs. A forced tool call returned
`multiply` with `{"a":27,"b":43}`.

The package README reports numbers for two RTX PRO 6000 with relaxed ordering
on. It gives about 15,000 tok/s of cold prefill and 346 tok/s on average for
one coding request. With 16 requests it gives about 1,340 tok/s. My single-request code numbers are at
that level. My prefill is about 27% lower and my 16-request total is about 12%
lower. My cards run at 325 W, and both drew 320 to 323 W during the tests. I
did not test which difference causes the gap.

## The effort nobody sends

ERNIE thinks by default, at reasoning effort `high`. Temperature 1.0 and
top_p 0.95 come from Baidu's generation config. A request without an effort
gets `high` too. I checked that with prefix cache hits: a request with no
effort reused the cache of a `high` request, not of a `low` one.

Then I looked at what my clients send. In omp the default role pointed at
ERNIE with `:low`. But omp sent no effort at all for this model, so the
setting did nothing, and ERNIE ran at `high` the whole time. Now the model
entry in omp lists `low`, `medium` and `high`, omp sends them as
`reasoning_effort`, and the default role asks for `high`. OpenCode sends no
effort, so it gets `high`. That is the setting I want for my main agent.

It is the same trap as with GLM in November, the other way round. There the
default was the most expensive effort. Here the default is the right one, and
my own setting was the part that did nothing.

## Two smaller changes

I raised `--prefix-cache-memory` from 32G to 64G, the value in the package
README. The cache lives in host RAM. Flare now reports a host prefix cache of
65.6 GiB, and the GPU cache stays at about 2.49 million tokens. The API
answers about 40 s after a restart.

I also asked if Qwen4-35B-A3B on these cards could compete. It scores 25 on
the same index. BF16 on these cards would only remove the small error I
[measured for MXFP8](/posts/qwen4-35b-a3b-mxfp8-quality-rtx5090/), and that
does not close a 6-point gap. Qwen4 stays on my RTX 5090, where it handles
images. ERNIE is text only.

## What runs on the machine now

- ERNIE 5.5 Flash Preview, package `gb202`, starts at boot
- Flare built from `2fe05e1` with #500, #498 and #499
- tensor parallel 2, up to 16 requests, DSpark with up to 7 draft tokens
- `--prefix-cache-memory 64G`, `--kv-cache-limit memory`
- `--bypass-performance-check`, with no NVIDIA driver options
- thinking on, effort `high` unless a client asks for less

GLM-5.3-Flash stays installed, and I can start it by hand. The two cannot run
at the same time.

## Limits

The quality claim rests on the format and the index. The format is the one
Baidu trained for, and the index comes from vendor APIs. I did not run a
quality suite against a reference on my cards. Four smoke questions and one
tool call show that the build works. They do not show that it is as good as
Baidu's API.

ERNIE is a preview. The engine build has three pull requests that NVIDIA has
not merged, so a new Flare release can change the speed or the output.

The GLM numbers are from November 28, on another engine. The script and the
cards are the same, and the GLM lane ran four requests at a time. Each speed
test ran once or twice, on short prompts. The one long prompt was 43,640
tokens, and I did not measure a full agent session.

The measurements and the three test scripts are in
[static/benchmarks/ernie55-flare-20261219](https://github.com/stondo/stondo.github.io/tree/main/static/benchmarks/ernie55-flare-20261219).
