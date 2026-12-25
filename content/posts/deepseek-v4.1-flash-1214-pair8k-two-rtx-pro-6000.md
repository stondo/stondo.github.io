---
title: "DeepSeek-V4.1-Flash-1214 PAIR8K on Two RTX PRO 6000: Same Speed for One Request, Up to 33% More for Sixteen"
date: 2026-12-25T13:45:00+0100
draft: false
description: "local-inference-lab published a 2.60-bit PAIR8K package of DeepSeek-V4.1-Flash-1214 for Flare, with a 27% lower KL divergence than the 2.35-bit package I run. It needs Flare 0.7.7, so I built a 0.7.11 image from NVIDIA's release binary. At 325 W per card it matches the old package for one request and gives 17 to 39% more throughput with 8 to 16 requests. Prefill did not change. On my coding tasks both packages sit at the ceiling."
summary: "The PAIR8K 2.60-bit package of DeepSeek-V4.1-Flash-1214 loads 92.6 GiB per card on two RTX PRO 6000 Max-Q, fully in VRAM, with 2.1M tokens of KV cache. Against the 2.35-bit package on the same day at 325 W: one request with thinking on gave 227 against 223 tok/s, eight requests 792 against 625, and sixteen 700-token code answers 1,646 against 1,236 tok/s in total. Prefill stayed at about 23,000 tok/s. The publisher's 31,800 tok/s is at 600 W. On eight coding tasks it solved 23 of 24 runs, the old package 24 of 24. On CommonMark it passed 652 of 652 in four clean runs."
tags:
  - llm-inference
  - deepseek
  - deepseek-v4.1-flash
  - flare
  - pair8k
  - quantization
  - agent-benchmark
  - rtx-pro-6000
  - blackwell
  - self-hosting
  - benchmark
images:
  - "/dsv41-pair8k-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - DeepSeek-V4.1-Flash-1214
  - PAIR8K
  - BVT v3.3
  - TrellisMX
  - NVIDIA Flare
  - RTX PRO 6000 Max-Q
  - DCP
  - OpenCode
---

Six days ago a 2.35-bit TrellisMX package of DeepSeek-V4.1-Flash-1214
[replaced ERNIE 5.5](/posts/deepseek-v4.1-flash-1214-two-rtx-pro-6000-flare/)
as the main model on my two RTX PRO 6000 Max-Q cards. This morning
local-inference-lab published a new package for the same cards:
[BVT v3.3 PAIR8K, 2.60 bits per weight](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-BVT33-PAIR8K-2.60bpw-FLARE).

The model card claims three things against the TrellisMX packages:

- a lower KL divergence on the publisher's OOD15 set: 0.0284 with plain
  tensor parallel 2, against 0.0387 for my 2.35-bit package
- prefill at about 31,800 tok/s on a 128K prompt
- about 45% more throughput with sixteen requests at once

The publisher measured at 600 W per card. My Max-Q cards run at 325 W. So I
ran the package on my cards, with the same scripts and the same coding tasks
as the 2.35-bit package, on the same day.

![PAIR8K against the 2.35-bit package on two RTX PRO 6000 Max-Q at 325 W: the 256-token speed test and 700-token code answers, one to sixteen requests at once](/dsv41-pair8k-benchmarks.png)

## The package

The branch for two 96 GB SM120 cards holds two deployments that share most of
their files. The whole branch is 372.65 GiB, and it downloaded in 10 minutes.

| Deployment | Loaded per card | KV cache | Publisher KL (OOD15) | Top-1 |
|---|---:|---:|---:|---:|
| `gb202-tp2` | 92.6 GiB | 2.10M tokens | 0.0284 | 92.81% |
| `gb202-tp2-dcp2` | 92.6 GiB | 4.24M tokens | 0.0258 | 93.12% |

Both keep all experts in VRAM, as the 2.35-bit package does. DCP splits the
KV cache across the two cards, so it holds twice the tokens. The Engram tables
stay on disk, as before. The package uses the same publisher key as the
2.35-bit package.

## An engine I had to build

The package needs Flare 0.7.7 or later. My service runs local-inference-lab's
`flare:0.7.5-lil-dcp` image. Their published tags stop at that version, and
their `release` tag still points to 0.7.5. The model card's own Docker example
uses that tag.

NVIDIA publishes Flare releases on GitHub. v0.7.11 came out on December 24 as
a tarball with one static `flare` binary. I checked its SHA-256 against the
digest that GitHub lists for the asset. Then I copied the binary over
local-inference-lab's 0.7.5 image:

```dockerfile
FROM ghcr.io/local-inference-lab/flare:0.7.5
USER root
COPY --chmod=0755 flare/flare /usr/local/bin/flare
COPY flare/LICENSE flare/NOTICE flare/THIRD_PARTY_NOTICES.md /usr/share/doc/flare/
USER flare
```

`flare --version` printed 0.7.11. One difference matters for the comparison.
My service uses adaptive MTP verification with four `--mtp-adaptive-*` flags.
Those flags exist only in the 0.7.5-lil-dcp build, and 0.7.11 does not have
them. So PAIR8K ran with the model card's `--mtp-draft-tokens 7` and nothing
more. My numbers compare the package and the engine together.

## Speed

All three lanes ran on the same day at 325 W per card. First, 256 output
tokens with thinking on, the lower of two runs:

| Requests at once | 2.35 bpw | PAIR8K | PAIR8K, DCP |
|---|---:|---:|---:|
| 1 | 223 tok/s | 227 tok/s | 226 tok/s |
| 2 | 319 tok/s | 301 tok/s | 304 tok/s |
| 4 | 447 tok/s | 531 tok/s | 720 tok/s |
| 8 | 625 tok/s | 792 tok/s | 646 tok/s |

The two runs of each level differed a lot with PAIR8K. At four requests
PAIR8K gave 531 and 734 tok/s, and at eight 792 and 966.

Then 700-token answers with thinking off, total tok/s, one run:

| Requests at once | 2.35 code | PAIR8K code | 2.35 prose | PAIR8K prose |
|---|---:|---:|---:|---:|
| 1 | 324 | 341 | 202 | 195 |
| 4 | 663 | 785 | 429 | 424 |
| 8 | 951 | 1,319 | 621 | 729 |
| 16 | 1,236 | 1,646 | 854 | 1,043 |

For one request the two packages are the same. In the smoke test the
2.35-bit package decoded code a little faster (379 to 389 against 364 to 376
tok/s). With eight or sixteen requests PAIR8K gives 17 to 39% more.

Prefill did not change. On a 43,625-token prompt the 2.35-bit package did
22,600 tok/s and PAIR8K 22,700 to 23,800. The publisher's 31,800 tok/s needs
more power than my cards have. A 115,042-token prompt asked for the last
line number of a long list, and all three lanes answered correctly in 5 s.

DCP was a few percent slower than plain tensor parallel 2 in most cells. Its
only gain is KV space, and 2.1M tokens is already twice the 1M context.

## Coding tasks

OpenCode got an update since my December 19 runs. So I ran the eight tasks
again on the 2.35-bit package as a control, on the same day as PAIR8K. Each
task ran three times, headless, effort `high`, three runs at a time.

| Package | Hidden tests | Runs solved | Wall time, all runs | Median run |
|---|---:|---:|---:|---:|
| 2.35 bpw, control | 450/450 | 24/24 | 898 s | 36 s |
| PAIR8K | 444/450 | 23/24 | 926 s | 22 s |

PAIR8K failed one run of the log rotation task, 3 of 9 tests. Its other two
runs of that task passed 9 of 9. ERNIE once failed the same task the same
way. One failed run out of 24 is not a difference I can measure.

On the
[CommonMark task](/posts/muse-glimmer-1.5-basalt-rtx5090-replaces-qwen4/),
a parser and HTML renderer from the spec scored on 652 examples, PAIR8K
passed 652 of 652 in all four clean runs. They took 450, 485, 625 and 740 s,
two runs at a time. The 2.35-bit package took 576 to 792 s on December 19,
also 652 every time.

An outside SIGTERM killed two more PAIR8K runs at about 583 s. The server
log has no error. The same kind of kill hit Qwen4, ERNIE and Glimmer runs
before. I left the two runs out and ran two more.

## Is it worth it

On my tests the quality is the same. Both packages sit at the ceiling of my
tasks. The quality gain is the publisher's KL divergence, 27% lower. I did
not measure that on my cards.

The speed gain is real, but only with several requests at once. One chat or
one agent sees no difference. Eight or sixteen requests at the same time get
17 to 39% more tokens per second.

The cost is an engine image that I built myself, without the adaptive
verification flags, and 373 GiB more on disk.

For now the 2.35-bit package still starts at boot. PAIR8K is on disk, and a
script switches between the two in about a minute.

## Limits

The speed tests ran once or twice per cell, and two runs differed by up to
40% at four and eight requests. Three runs per coding task and four on
CommonMark are little. The December 19 CommonMark runs used an older OpenCode.

The engine change and the package change come together in my numbers. I
cannot tell how much of the gain comes from the package and how much from
Flare 0.7.11.

The package comes from a third party, not from DeepSeek or NVIDIA. My image
puts NVIDIA's binary on a third-party base image. All runs are from one
machine on one day.

The measurements, the raw suite output, the Containerfile and the per-run
records are in
[static/benchmarks/dsv41-1214-pair8k-20261225](https://github.com/stondo/stondo.github.io/tree/main/static/benchmarks/dsv41-1214-pair8k-20261225).
