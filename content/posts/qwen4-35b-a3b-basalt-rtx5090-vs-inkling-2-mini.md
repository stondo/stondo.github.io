---
title: "Qwen4-35B-A3B on One RTX 5090 with Basalt: 50% Faster Than Inkling 2 Mini, and 600 W Buys Almost Nothing"
date: 2026-12-04T12:47:23+0100
draft: false
description: "Qwen4-35B-A3B on one RTX 5090: which quantization to run, why Basalt and not SGLang, a source build of an unmerged pull request, the same tests as Inkling 2 Mini, MTP against DFlash 2, and 450 W against 600 W."
summary: "Qwen4-35B-A3B came out with an NVFP4 checkpoint and a DFlash 2 drafter. SGLang's recipe for one RTX 5090 stops at a 32K context, so I built Basalt from an open pull request and ran the model with a 262K context. On the same tests as Inkling 2 Mini it decoded about 50% faster, scored the same or one to three points higher, and used half the tokens on GSM8K. The MTP drafter beat DFlash 2 with thinking off. A 600 W power limit gave no decode gain over 450 W. Qwen4 is my default now."
tags:
  - llm-inference
  - qwen
  - qwen4
  - inkling-2-mini
  - basalt
  - nvfp4
  - speculative-decoding
  - rtx-5090
  - blackwell
  - power-limit
  - self-hosting
  - benchmark
images:
  - "/qwen4-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - Qwen4-35B-A3B
  - Inkling 2 Mini
  - Basalt
  - RTX 5090
  - NVFP4
  - DFlash 2
  - MTP
  - SGLang
  - power limit
  - GSM8K
---

*Update, 2026-12-12: on a larger quality suite the RadixArk pack chosen here scored worst of three packs, and I now run the MXFP8 pack with a 1M context. The measurements are in [a new post](/posts/qwen4-35b-a3b-mxfp8-quality-rtx5090/).*

Qwen4-35B-A3B is a mixture-of-experts model with 35 billion parameters and 3
billion of them active per token. It has 40 layers: 30 use gated delta-net and
10 use sparse attention. It has 256 routed experts, an MTP layer, vision, a
native context of one million tokens, and an Apache 2.0 license.

Two things made me try it on my RTX 5090. RadixArk published an
[NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with
calibrated expert scales. They also published a
[DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for
it.

Until today my local service ran Caveling 2 Mini. In my [last
post](/posts/inkling-2-mini-vs-flash-next-basalt-rtx5090/) I tested Inkling 2
Mini on the same card, so I ran Qwen4 through the same tests and compared the
two.

## Which weights

My engine is Basalt. It converts a model into one `.basalt` pack. For Qwen4 it
can start from three sources. The pull request that adds Qwen4 measured two of
them against the BF16 model in transformers, over 28 conversations:

| Source | KL divergence, mean | Top-1 agreement | Perplexity ratio |
|---|---:|---:|---:|
| RadixArk NVFP4, calibrated expert scales | **0.0196** | **95.69%** | 1.0009 |
| Qwen BF16, experts rounded by the converter | 0.0230 | 95.19% | 1.0015 |

The third source is the FP8 release, converted again to NVFP4. That rounds the
weights twice, and nobody measured it. So I used the RadixArk checkpoint.

In the pack the routed experts are NVFP4. The dense projections are Q6_K and
Q8_0. The n-gram embedding table, the output head and the token embedding are
Q8_0. The file is 42.3 GiB, but most of it is the n-gram table. The model
loads 19.7 GiB, and 19.2 GiB of that go on the card.

## Why not SGLang

SGLang has a [cookbook
page](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) for
this model, with DFlash 2. For one RTX 5090 it uses NVFP4 with
`--max-total-tokens 32768`, and 16,384 with MTP on. The experts and the KV
cache share 32 GB.

My coding agents need more than that. Basalt holds 262,144 tokens of fp16
cache on the same card, and it can go to the full million. It also runs the
DFlash 2 drafter. So I kept Basalt.

## An engine from an open pull request

No Basalt release loads Qwen4 yet. The latest release is 0.6.2. The support is
in pull request #1263, which is not merged. I built commit `5612f23a` from that
pull request. The build runs in the CUDA 13.0.2 container that Basalt's release
workflow uses, and it compiles only the Qwen4 model code. My script installs
the result with the same layout as a release archive. The 0.6.2 release stays
installed, so a rollback is one symlink.

The 44 GiB of weights came down with aria2 over IPv4, 16 connections and my
Hugging Face token: 524 MiB/s. A single unauthenticated connection gave
40 MiB/s. The conversion took 78 seconds, and adding the DFlash 2 drafter took
2 more.

## Qwen4 against Inkling 2 Mini

Both models ran on the same card at a 450 W power limit, one at a time. Each
had one slot, a 262,144-token fp16 cache and the same tests on the same day.
Qwen4 ran on the source build with its MTP drafter. Inkling 2 Mini ran on the
0.6.2 release with its DSpark drafter.

| Test | Qwen4-35B-A3B | Inkling 2 Mini |
|---|---:|---:|
| Generation, short prompt, 5 runs of 768 tokens | **431 tok/s** | 285 tok/s |
| Generation, conversation / prose / JSON fixtures | **477 / 415** / 617 tok/s | 317 / 291 / **638** tok/s |
| 104K-token prompt: first token | **7.0 s** | 7.8 s |
| Generation after that prompt | **381 tok/s** | 217 tok/s |
| One fact in the middle of about 250K tokens | found, 17 s | found, 34 s |
| GSM8K, first 200, thinking on, greedy | **198/200** | 195/200 |
| GSM8K, tokens per problem | **279** | 545 |
| 30-question quiz, thinking off | **30/30** | 29/30 |
| 24 word problems, thinking on | 24/24, 13 s | 24/24, 14 s |
| Forced tool call, 3-step tool loop, 4-turn chat | all pass | all pass |
| Image questions, 64x64 test image | 3/4 | **4/4** |
| Image questions, 512x512 version | 4/4 | 4/4 |
| Load time; VRAM after load | 11.5 s; 23.7 GB | 3 s; 21.2 GB |

![Generation speed and GSM8K tokens per problem for the two models](/qwen4-benchmarks.png)

Qwen4 generates about 50% faster on a short prompt. After a 104K-token prompt
it is 75% faster. Inkling 2 Mini is faster only on the JSON fixture, by 3%.

On GSM8K the score difference is small. Both models got 194 problems right.
Qwen4 alone got 4, Inkling 2 Mini alone got 1, and both missed 1. Three
problems out of 200 is noise. The clear difference is the cost: Qwen4 used half
the tokens and half the time, 128 s against 249 s.

The word problems give a different picture. There the two used the same
number of tokens, 6,288 against 6,277. So "half the tokens" is a GSM8K result,
not a general rule.

Two results need a note:

- The image miss. The test sends a 64x64 picture with four colored quarters.
  When I asked Qwen4 only to describe it, Qwen4 called it solid green. That
  question is the only one that does not mention quarters. Basalt scales a
  tiny image up to its minimum of 64 tokens. At 512x512 all four answers were
  right.
- The long-context check. My script asks for about 250,000 tokens of filler.
  Qwen4's tokenizer made 262,757 tokens of it, which is more than the window,
  and Basalt refused the request with HTTP 400. Basalt does not truncate a
  prompt. With less filler the prompt was 251,809 tokens, and Qwen4 found the
  fact.

## MTP or DFlash 2

The pack carries two drafters. The MTP layer comes with the model. DFlash 2 is
RadixArk's separate drafter, and SGLang's cookbook recommends it. I ran both,
with everything else the same.

| Qwen4 | MTP | DFlash 2 |
|---|---:|---:|
| Conversation / prose / JSON fixtures, thinking off | **477 / 415 / 617** | 396 / 306 / 450 tok/s |
| Short prompt, 768 tokens | **431** | 322 tok/s |
| After a 104K-token prompt | **381** | 327 tok/s |
| 24 word problems, thinking on | 13 s | **12 s** |
| GSM8K first 60, thinking on | 31 s | **29 s** |

The answers were the same: 24/24 and 59/60 with both. DFlash 2 was 5 to 8%
faster with thinking on. It was 15 to 35% slower with thinking off. My agents
send both kinds of requests, and the losses are larger than the gains, so MTP
stays.

## 450 W or 600 W

My card runs at 450 W. The RTX 5090 allows 600 W. I tested both on the live
service, with the same tests, in one session: first 600 W, then 450 W.

| Qwen4, live service | 450 W | 600 W |
|---|---:|---:|
| Short prompt, 5 runs of 768 tokens | 433 tok/s | 425 tok/s |
| Conversation / prose / JSON fixtures | 474 / 414 / 614 | 474 / 410 / 597 tok/s |
| 104K-token prompt: first token | 6.2 s (16.8K tok/s) | 5.8 s (18.0K tok/s) |
| Generation after that prompt | 352 tok/s | 352 tok/s |
| 24 word problems, thinking on | 24/24, 13 s | 24/24, 13 s |
| GSM8K first 60, thinking on | 59/60, 31 s | 59/60, 31 s |
| Board power, maximum | 457 W | 568 W |
| Board power, 95th percentile while busy | 448 W | 544 W |
| Temperature, maximum | 65 °C | 68 °C |

Generation did not get faster. With 3 billion active parameters, each token
needs little compute. I read this as memory bandwidth setting the speed, and
the power limit does not raise that. At 600 W the fixture numbers were even a
little lower, inside the run-to-run spread.

The prompt read is the part that uses the compute, and it was 7% faster. That
is one run at each limit. My other runs at 450 W read the same prompt in 6.2 s
and 7.0 s, so the gain is about the size of the spread.

The extra power showed in the log: about 110 W more at the peak. My notes for
this machine already warn about short power spikes and the overcurrent
protection of the PSU. So I set the card back to 450 W.

## What runs on the machine now

Qwen4-35B-A3B is the default model of my local service now. Its settings:

```json
{
  "model": "Qwen4-35B-A3B-RadixArk-NVFP4.basalt",
  "alias": "qwen4-35b-a3b",
  "max-running": 1,
  "max-context": 262144,
  "kv": "fp16",
  "vision": "dynamic",
  "temperature": 1.0, "top-p": 0.95, "top-k": 20, "min-p": 0
}
```

The sampling is Qwen's recommendation for thinking mode. Qwen4 takes its slots
from a KV pool, so the key is `max-running`, not `parallel`. A full 262,144-token
conversation uses about 6 GiB of cache.

Basalt maps the usual reasoning efforts to the ones Qwen4 knows. `minimal` and
`none` turn thinking off. `medium` becomes `high`, and `max` becomes `xhigh`.

I changed every client that used the old model: OpenCode and its subagents,
omp, pi, the qwen CLI, my shell assistant and my routing tool. Each of them
answered through the new model. The Caveling 2 Mini and Inkling 2 Mini packs
stay installed, with the 0.6.2 release, for a rollback.

## Limits

- The engine is an unmerged pull request. A report on it shows wrong answers
  when one model is split across two cards without peer access. I use one
  card, where the answers were right, but the code can still change.
- These are small local tests: 200 GSM8K problems, a 30-question quiz, 24 word
  problems, a few tool and chat checks, one long-context fact. Each ran once.
  GSM8K is a public set, and a model can know its problems.
- I did not run a long agent session on Qwen4 before the switch. The first
  OpenCode runs on it worked, at about 540 tok/s with 64 to 66% of the drafts
  accepted.
- The 450 W row of the comparison and the 450 W row of the power test come
  from two different server starts. They differ by 0.8 s on the long prompt
  and by 29 tok/s after it, at the same power limit.

The [measurements, raw results, power logs and test
scripts](/benchmarks/qwen4-basalt-20261204/README.md) are in the bundle. If a
Basalt release with Qwen4 changes the numbers, there is something concrete to
rerun.
