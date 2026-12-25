# LinkedIn posts

## DeepSeek-V4.1-Flash-1214 PAIR8K on two RTX PRO 6000: same speed for one request, up to 33% more for sixteen (2026-12-25, image: static/dsv41-pair8k-card.png)

Published: 2026-12-25, about 13:53 CET, with the card image. The post tool confirmed the post but returned no URN. A read-back of the activity page found the post once, with its image: https://www.linkedin.com/feed/update/urn:li:activity:7542211082971574273/

This morning local-inference-lab published a new package of DeepSeek-V4.1-Flash-1214 for two RTX PRO 6000: PAIR8K, 2.60 bits per weight. The model card claims a 27% lower KL divergence than the 2.35-bit package I run, about 31,800 tok/s prefill, and 45% more throughput with sixteen requests.

The publisher measured at 600 W per card. My Max-Q cards run at 325 W, so I tested it on my cards on the same day as the old package.

First I needed an engine. The package needs Flare 0.7.7, and the published images stop at 0.7.5. I put NVIDIA's v0.7.11 release binary on top of the old image, after a check of its SHA-256.

Same cards, same scripts, 325 W:

• one request, thinking on: 227 against 223 tok/s
• eight requests: 792 against 625 tok/s
• sixteen 700-token code answers: 1,646 against 1,236 tok/s in total
• prefill on 43,625 tokens: about 23,000 tok/s for both

So the 31,800 prefill needs more power than my cards have. The gain shows only with several requests at once.

On eight coding tasks with hidden tests, PAIR8K solved 23 of 24 runs and the old package 24 of 24. On a CommonMark renderer from the spec, PAIR8K passed 652 of 652 in four clean runs. Both packages sit at the ceiling of my tasks, so the quality gain is the publisher's number, not mine.

The old package still starts at boot. PAIR8K is on disk, one minute away.

These are local tests on one machine, one to four runs each.

The Containerfile, the tables and the raw output:
https://stondo.github.io/posts/deepseek-v4.1-flash-1214-pair8k-two-rtx-pro-6000/

---

## Muse Glimmer 1.5 on one RTX 5090 with Basalt: a 30B dense model replaces Qwen4, and two of my fixes are in the release (2026-12-25, image: static/glimmer-card.png)

Published: 2026-12-25, about 13:50 CET, with the card image. The post tool confirmed the post but returned no URN. A read-back of the activity page found the post once, with its image: https://www.linkedin.com/feed/update/urn:li:activity:7542210725998399488/

On December 21 I replaced Qwen4-35B-A3B on my RTX 5090 with Meta's Muse Glimmer 1.5 30B. It is a dense model, and it scores 31 on the Artificial Analysis index against 24 for Qwen4.

The whole model fits on the card. Meta's NVFP4 weights take 17.9 GiB, and an int8 KV cache for 1M tokens takes 7.1 GiB. Nothing runs from RAM.

Two bugs in Basalt stood in the way:

• The reply parser found Glimmer's framing markers by their text. When the model wrote a marker inside its reasoning, the message ended there.
• A start with vision charged the image encoder's VRAM twice. A context that the dry run approved could then fail.

I sent a fix for each. The maintainer merged both, and Basalt 0.11.0 ships them.

Then eight coding tasks in OpenCode, three runs each, scored with hidden tests, one request at a time:

• Qwen4: 24 of 24 runs solved in 1,820 s, median 23,005 tokens per run
• Glimmer: 21 of 24 in 1,204 s, median 7,238 tokens

Glimmer's three misses are the same test: it did not export a renamed function's old name from the package.

A harder task asks for a CommonMark renderer written from the spec and scores it on 652 examples. Glimmer passed 652, 651, 652 and 652, in 8 to 12 minutes per run. Qwen4 reasoned more than ten times longer and ran out of the 45-minute limit twice.

These are local tests on one card, three or four runs each.

The two fixes, the tables and the CommonMark task with its hidden scorer:
https://stondo.github.io/posts/muse-glimmer-1.5-basalt-rtx5090-replaces-qwen4/

---

## DeepSeek-V4.1-Flash-1214 on two RTX PRO 6000 with Flare: third try, and it replaces ERNIE 5.5 (2026-12-19, image: static/dsv41-1214-card.png)

Published: 2026-12-19, about 13:05 CET, with the card image. The post tool confirmed the post but returned no URN. A read-back of the activity page found the post once, with its image (permalink pending).

This morning I wrote about ERNIE 5.5 Flash as the main model on my two RTX PRO 6000 Max-Q cards. By lunch DeepSeek-V4.1-Flash-1214 replaced it.

It was my third try with this model on these cards. In September and November it decoded at 94 to 133 tok/s, and another model stayed in charge. Two things changed. DeepSeek released the 1214 checkpoint, which scores 41 on the Artificial Analysis index at max effort, against 31 for ERNIE. And local-inference-lab published a 2.35-bit TrellisMX package for NVIDIA Flare.

The first start failed with "Cannot allocate memory". Flare reads the Engram tables from disk with io_uring, which needs locked memory, and my systemd user manager allowed 8 MiB. One drop-in with LimitMEMLOCK=infinity fixed it.

Same cards, same RAM, same scripts as ERNIE:

• one request, thinking on: 243 to 248 tok/s (ERNIE 179 to 201)
• prefill on 43,625 tokens: 24,100 tok/s (ERNIE 10,900)
• a 115,042-token prompt answered correctly in 5 s

Then eight coding tasks in OpenCode, three runs each, scored with hidden tests:

• DeepSeek 2.35-bit: 24 of 24 runs solved in 934 s
• DeepSeek 2.65-bit: 23 of 24 in 1,108 s
• ERNIE: 22 of 24 in 1,409 s

The tasks were too easy to rank quality. All three models are near the ceiling. The result I trust is time: DeepSeek did the same work in two thirds of ERNIE's time. The bigger 2.65-bit package was 10 to 40% slower, and I saw no gain from it.

These are local tests on one machine, one to three runs each.

The memlock fix, the tables, and all eight tasks with their hidden tests:
https://stondo.github.io/posts/deepseek-v4.1-flash-1214-two-rtx-pro-6000-flare/

---

## ERNIE 5.5 Flash on two RTX PRO 6000 with Flare: GLM-5.3-Flash out, 1.8x the throughput at eight requests (2026-12-19, image: static/ernie55-card.png)

Published: 2026-12-19, about 11:35 CET, with the card image. The post tool reached LinkedIn but the client script failed while reading the reply. A read-back of the activity page found the post once, with its image, and no URN (permalink pending).

On December 11 I replaced GLM-5.3-Flash on my two RTX PRO 6000 Max-Q cards with Baidu's ERNIE 5.5 Flash Preview. It is a 280B MoE with 14B active parameters. It scores 31 on the Artificial Analysis index, against 28 for GLM-5.3-Flash.

Getting it to run took two detours.

• No published NVIDIA Flare image could load the package. The parsers for ERNIE's XML thinking and tool calls sit in a pull request that is still open. I built the engine from that pull request and two others.
• Flare's PCIe checks asked for relaxed ordering. On my AM5 board that made every tensor-parallel request fail. The driver now runs with no options, and Flare skips its checks.

Then I ran the same speed script as for GLM, on the same cards:

• 1 request: 179 against 175 tok/s.
• 4 requests: 471 against 392 tok/s.
• 8 requests: 701 against 399 tok/s.

With thinking off, code decodes at 370 to 382 tok/s and prose at 176 to 185. Sixteen code requests give 1,180 tok/s in total. A 43,640-token prompt returns its first token after 4 s.

One small lesson: one of my clients had ERNIE set to low effort. That client sent no effort at all, so the model ran at its default, high, the whole time.

The quality claim rests on Baidu's training format and the vendor index. I did not measure quality on my cards. These are local speed tests, one or two runs each.

The build, the PCIe errors, the tables and the scripts:
https://stondo.github.io/posts/ernie-5.5-flash-two-rtx-pro-6000-flare/

---

## Qwen4-35B-A3B on one RTX 5090: 8-bit experts halve the error against BF16, and my old pack was the worst of three (2026-12-12, image: static/qwen4-mxfp8-card.png)

Published: 2026-12-12, about 11:05 CET, with the card image. The post tool confirmed the post but returned no permalink. A read-back of the activity page found the post with its image: https://www.linkedin.com/feed/update/urn:li:activity:7537457492923129856/

Eight days ago I picked a Qwen4 checkpoint for my RTX 5090 because a small test put it closest to the BF16 model. Today I measured it again on a larger test, and it came last.

Basalt now ships Qwen4 in a release, with two ready packs and a public BF16 reference. I ran its quality suite on my card: 417 conversations and 205,459 scored positions.

• MXFP8 experts: KL divergence 0.039, top-1 agreement 95.4%.
• NVFP4 experts: 0.071 and 93.7%.
• RadixArk NVFP4, my pack until today: 0.077 and 93.3%.

The 8-bit pack has about half the error. It does not fit on a 32 GB card, so about a quarter of its experts run from RAM. That costs 20 to 35% of decode speed, and it still generates 300 to 660 tokens a second.

Two lessons for me:

• My first choice rested on 28 conversations with overlapping error bars. The bigger test reversed it.
• GSM8K and my quizzes scored the two packs the same. A small task set did not show a difference that the KL divergence measured clearly.

I also raised the context to one million tokens with an int8 cache. The model found a hidden code at 1,040,387 tokens. A needle test is easy, so I treat that as room for large inputs, not as proof of long reasoning.

These are local measurements on one card.

The tables, the method and the raw data:
https://stondo.github.io/posts/qwen4-35b-a3b-mxfp8-quality-rtx5090/

---

## Qwen4-35B-A3B on one RTX 5090 with Basalt: 50% faster than Inkling 2 Mini, and 600 W buys almost nothing (2026-12-04, image: static/qwen4-card.png)

Published: 2026-12-04, about 12:54 CET, with the card image. The post tool confirmed the post but returned no permalink, and the activity page showed no URN for the new card yet (permalink pending).

I moved my local coding model to Qwen4-35B-A3B today. It runs on one RTX 5090.

SGLang's recipe for this card stops at a 32K context, because the experts and the cache share 32 GB. My agents need more. So I built Basalt from an open pull request and ran RadixArk's NVFP4 checkpoint with a 262K fp16 cache.

I compared it with Inkling 2 Mini on the same tests, on the same day:

• Generation: 431 against 285 tok/s on a short prompt, and 381 against 217 after a 104K-token prompt.
• GSM8K, first 200: 198 against 195, which is inside the noise. Qwen4 used 279 tokens per problem, Inkling 2 Mini 545.
• Tools, the agent loop and recall near 250K tokens: both pass.
• One miss: Qwen4 called a 64x64 test image solid green. At 512x512 it answered right.

The model has two drafters. MTP was 15 to 35% faster than DFlash 2 with thinking off. DFlash 2 was 5 to 8% faster with thinking on. I kept MTP.

Then I raised the power limit from 450 W to 600 W, on the same service:

• Generation: 433 against 425 tok/s, so no gain.
• Reading a 104K-token prompt: 6.2 s against 5.8 s.
• Peak board power: 457 W against 568 W.

With 3B active parameters each token needs little compute, so the extra power had almost nothing to do. I set the card back to 450 W.

These are small local tests, one run each, on an engine build that is not merged yet.

The choice of weights, the build, the tables and the raw data:
https://stondo.github.io/posts/qwen4-35b-a3b-basalt-rtx5090-vs-inkling-2-mini/

---

## GLM-5.3-Flash at 175 tok/s on two RTX PRO 6000: the default effort is `max`, and `high` leans past `low` (2026-11-28, image: static/glm53-effort-card.png)

Published: 2026-11-28, about 20:40 CET. The post tool confirmed the post but returned no permalink. LinkedIn shows the link as https://lnkd.in/eJcqfnKr

My coding agents were about to send almost every request to GLM-5.3-Flash at its most expensive reasoning effort.

The stock chat template knows `low`, `high` and `max`. Any other name means `max`. So does no name at all. Coding clients send `medium` or `xhigh`, or nothing.

I mounted a template override that maps those to `high`. Then I ran `low` against `high` nine times.

• Core cases: 136 of 144 against 137 of 144.
• HumanEval subset: 269 of 288 against 274 of 288.
• Cost: 3,367 tokens and 18 s against 9,350 tokens and 53 s per pass.

On short coding the two are equal. So I added hard sets: AIME 2025 and 2026, GPQA-Diamond, and five function-calling subsets.

• AIME 2025: 14 of 30 against 17.
• AIME 2026: 19 of 30 against 21.
• GPQA-Diamond: 141 of 197 against 149.
• Function calls: 83.9 % against 84.2 % of 1,240.

Counted problem by problem, `high` solved 31 that `low` missed. `low` solved 18 that `high` missed. That is about 5 points toward `high`, with p = 0.085. A consistent lean, short of significance.

`max` is not worth it. A merge-intervals task ran out of a 4,096-token budget four times out of four. `low` did it in 522 tokens.

The build itself: 175 tok/s for one request on two RTX PRO 6000 cards, against 39 for the August build. It is now my main local model, ahead of Qwen3.8-Flash-Next.

These are small local tests. The hard sets ran once per effort. Read the lean as a direction.

The template override, speed tables, and the limits of the comparison:
https://stondo.github.io/posts/glm-5.3-flash-low-vs-high-effort-two-rtx-pro-6000/

---

## DeepSeek-V4.1-Flash at 3-bit on two RTX PRO 6000: the tables on NVMe were never the problem (2026-11-28, image: static/v41-3bpw-card.png)

Published: 2026-11-28, about 20:39 CET. The post tool confirmed the post but returned no permalink. LinkedIn shows the link as https://lnkd.in/eXaAXsev

I spent a day proving myself wrong about DeepSeek-V4.1-Flash.

The 3-bit two-card build wants about 260 GiB of host RAM. Mine has far less, and 128 GB more costs 2,200 CHF. So I ran it with its 111 GB of memory tables on NVMe.

It worked. The model answered correctly at 73.6 GiB of process memory. But it decoded at 39 tok/s.

I blamed the CUDA graphs, because a CPU read cannot run inside a captured graph. So I built a graph-safe read: a host thread fills a pinned buffer while the GPU waits on a flag inside the graph. It passed every test. The pack ran with its full decode graphs.

Decode stayed at 73 to 101 tok/s.

The reader takes 1 ms of an 11 ms step. So I turned the reads off completely, with the model answering from empty rows.

Same speed. The tables on disk cost nothing in decode.

Then I read how the pack's author measures. Code prompts, thinking off. On that kind of prompt I got 106 to 133 tok/s, against 157 to 210 published. Most of my gap was the prompt.

I removed the model. GLM-5.3-Flash does 175 tok/s on the same cards. The RAM upgrade would have raised prefill only, so I did not buy it.

Two habits I keep: read how the published numbers were measured, and turn off the part you suspect before you build a fix for it.

Small local tests, one day, bands rather than exact figures:
https://stondo.github.io/posts/deepseek-v41-flash-3bpw-engram-on-nvme-removed/

---

# LinkedIn posts for the three newest blog articles

## Inkling 2 Mini vs Flash-Next on one RTX 5090 (2026-11-25, image: static/inkling2-flashnext-card.png)

Published: https://www.linkedin.com/feed/update/urn:li:activity:7531431174485889024/

My daily local model holds about 74 GB of RAM. Inkling 2 Mini, the 26.4B MoE from Thinking Machines Lab, holds about 1 GB.

So I ran it against my Flash-Next deployment on the same RTX 5090, with the same tests. Inkling ran three times on Basalt with the settings its publisher recommends.

• Generation on a short prompt: 325 tok/s against 239.
• Prompt read, same text: 16,929 tok/s against 7,560.
• RAM free during a 256K check: 70 GiB against 16.
• Core cases with thinking on: 15 to 16 of 16 against 16 of 16.
• HumanEval subset: 30 to 31 of 32 against 31 of 32.
• GSM8K, first 200 problems: 194 against 195.

At temperature 0 it stalls. On hard cases it reasons for 52,000 to 75,000 characters and never writes the code. I ran it with its publisher's settings instead: temperature 1.0, top_p 1.0, top_k 0, min_p 0.

It cannot switch thinking off. Where Flash-Next answers at once, it spends six to seven times the tokens.

Inkling's answers are samples, so I ran the tests three times. Two of the runs differed by three cases. The figures above are ranges. The tests are small and local. I did not measure a full agent session on Inkling 2 Mini.

Flash-Next stays my default. Inkling 2 Mini is now my second model, for when I need the RAM or a fast prompt read.

Settings, token cost, the five problems it misses, and a runnable test bundle:
https://stondo.github.io/posts/inkling-2-mini-vs-flash-next-basalt-rtx5090/

---

## Flash-Next on one RTX 5090 — IQ4_XS v3.1 at native 256K (2026-11-06; image: static/qwen38-strata-5090-card.png)

Published: https://www.linkedin.com/feed/update/urn:li:activity:7524253981922148353/

I rebuilt my workstation from Fedora 44 to Omarchy, then questioned which model deserved to come back onto the NVMe.

One RTX 5090. 96 GB RAM. A native 256K context for coding agents. NVFP4 was my first pick.

Then I discovered that my Unsloth files came from September while the quality charts I was reading described November's Dynamic v3.1. Same familiar quant name, different candidate. And one more trap: the new Q4_K_XL upload was just a reshard of the same weights; IQ4_XS-v31 actually changed tensor formats.

I updated Strata and remeasured both candidates on engine 0.1.57, at 450 W:

• Short-prompt decode: IQ4 v3.1 176 tok/s, NVFP4 145.
• Minimum available system RAM: 14.6 GiB versus 6.7.
• Core coding/tool checks: both 16/16 directly and 16/16 with thinking.
• A frozen 32-problem HumanEval subset: both 31/32, same failure.
• Six selected cases rerun with xhigh and preserved thinking: 6/6 versus 5/6. NVFP4 generated an UnboundLocalError in the accounting task.

Both also recalled three markers from a genuine 256,553-token prompt, taking about 41 seconds to start answering.

These are small local tests. The 176 tok/s figure is short-prompt speed, and three recovered markers do not certify long-context coding. But the combination gave me a useful decision: keep IQ4_XS v3.1 at native 256K, with nearly 8 GiB more RAM headroom around the desktop. 512K remains a separate experiment.

The unused weights went to the NAS. My agent initially wanted full read-back hashes over the network for every public model download. I cut that back to transfer checks and file sizes. Configurations and agent memory deserve more care than replaceable weights.

Exact versions, launch flags, measurements, runnable tests, and the limits of the comparison:
https://stondo.github.io/posts/qwen38-flash-next-strata-rtx5090-quant-comparison/

---
# Paste each block separately. Both hook line and body are inside each block.

---

## Follow-up: fleet-doctor — "query the endpoints" became a command (NEWEST — post this next; the Post 0 audit post is its prequel)

My chaos drill passed. It was lying.

Two days ago I wrote that my coding agent's routing config was quietly lying to me, and that the cure was to query the endpoints instead of reading the config. That line became a tool — and the tool then caught me.

fleet-doctor: one CLI over the same three-box fleet. probe checks endpoint health, model-roster drift, and credential resolution for every fallback and promotion target — the exact bug classes from the audit, now regression tests: a planted ghost promotion target exits 2, a planted stale model id exits 1, red until caught. bench produces TTFT-vs-context curves per tier and a cost-per-role table where the local rows literally read "free" and the cloud meters tick in the same table. chaos runs induced-failure drills — dry-run by default, two flags to go live, a documented recovery for every failure. And a timer runs the check every 30 minutes into the existing Grafana, with CI-friendly exit codes: 0 clean, 1 degraded, 2 broken.

Then the lesson I did not plan for. The first live stop-service drill "passed": systemctl returned 0 and the health probe stayed green throughout. False. I had stopped a same-named system-scope decoy unit; the live container belonged to a user-scope unit and never blinked. The drill became honest only when it verified what the endpoint serves instead of what the command returned. The re-run: real teardown, real connection reset, real recovery — MTTR 236 seconds measured — while the agent riding that very endpoint failed over to the 5090 mid-drill and kept working.

A green check is a claim, not a fact. Verify the endpoint. Then pull the lever and verify again.

The post it continues (now with a P.S., and one correction to my own claims — the deep box quietly turned out to be multimodal):
https://stondo.github.io/posts/omp-local-first-routing-homelab-fleet/

---

## Post 0: omp local-first routing (NEWEST — post this first, with static/omp-routing-card.png as the image)

My coding agent's config was quietly lying to me in three places. All three were invisible until I stopped reading the config and started querying the endpoints.

Setup: omp (a Pi-fork coding agent) routed over three local boxes — 2x RTX PRO 6000 brain at 512K context, an RTX 5090 workhorse running my NVFP4 27B for subagent fan-out, an RTX 4080 senses node — plus exactly two cloud API keys: z.ai GLM 5.3 and DeepSeek.

Finding 1: a context-promotion fallback pointing at Claude Opus... on a machine with no Anthropic credential. Dead on arrival, failing silently forever.

Finding 2: the agent's internal judge — the thing that classifies every prompt and detects broken streams — was supposed to use a decision-model API I have no key for. So it silently degraded to prompting my 27B to generate yes/no answers. Every single turn. On the GPU that runs my subagents.

The fix is my favorite kind: Ollaya serving an 8B decision model on the senses node, speaking the exact judgment protocol the agent already expects. Calibrated probabilities in one forward pass, 0.93 seconds on CPU. My 5090 has never been this idle.

Finding 3: the "V4.1" model I configured does not exist as an id. deepseek-flash IS V4.1-Flash. And deepseek-v4-pro has been server-routing to it for weeks — so my slow lane now auto-tracks the DeepSeek flagship, by accident.

The principle that survived the audit: local models carry the token volume, cloud keys carry the decisions. A 400K-token prefill costs me electricity, not API credits.

One more thing now live in the same agent: the Context Language Models approach — the model curates its own context file while it works. Working memory inside the session, cairnkeep (the durable memory layer I open-sourced in August) across sessions. The session forgets on purpose. The stack remembers.

Full config, receipts, and the local<->cloud fallback lattice:
https://stondo.github.io/posts/omp-local-first-routing-homelab-fleet/

---

## Post 1: Zoysh (post this first, freshest)

I ported an LLM-enabled shell to zsh so I never have to leave my terminal.

yo "find all python files modified today"

That command now exists in my prompt. Not in a chat window. Not behind a confirmation dialog. At my prompt, editable, waiting for my Enter.

The idea comes from Yosh by Fil Pizlo: Bash with an integrated LLM, built on his own memory-safe C runtime. Glorious engineering, but I live in zsh. So I ported the interaction model as a plain plugin: streaming answers, Ctrl-C that actually cancels, multi-step plans you approve step by step, scrollback context, and one rule that never bends: it never executes anything you did not press Enter on.

It defaults to your own local model endpoint. Mine talks to the GPU under my desk.

zsh plugin, GPL-3.0, works with zinit/antidote/oh-my-zsh:
https://github.com/stondo/zoysh

Full story and the prefill footgun I found in my own first release:
https://stondo.github.io/posts/zoysh-yosh-zsh-port/

---

## Post 2: OBLITERATUS NVFP4 quantization

No NVFP4 build of the uncensored Qwen3.8-27B existed. So I made one, and it took three days mostly because I kept being wrong in interesting ways.

Day 1: discovered that ModelOpt's quantize() ships FAKE quantization. The real packing is a second call nobody told me about. My "success" was a 51 GB file of bf16 pretending.

Day 2: vLLM died on a bare AssertionError, 27 restarts. Three reasonable fixes, all wrong. The monitoring lesson still stings: systemd reports crash loops as "activating".

Day 3: I stopped guessing and instrumented the loader. One run, one log file, the real answer: you cannot exclude the fused linear-attention projections from quantization on 32 GB. They must ship packed.

Result: 21.5 GB, 40 tok/s single stream, 317 tok/s with 8 concurrent subagents on one RTX 5090. Weights are public:

https://huggingface.co/Joestar79/Qwen3.8-27B-OBLITERATED-NVFP4

The full saga, with every trap documented:
https://stondo.github.io/posts/obliteratus-qwen38-27b-nvfp4-rtx5090/

---

## Post 3: AIOS three-node stack

My LLM stack costs me electricity. Three machines, distinct jobs, one router:

- 2x RTX PRO 6000: the brain. DeepSeek V4 Flash at 1M context does the architecture decisions and the hard debugging
- RTX 5090: the workhorse. A 27B handles every subagent, every review, every screenshot. 8 concurrent agents, full speed each
- RTX 4080: the senses. Embeddings, speech to text, text to speech, a Telegram voice bot, and Prometheus/Grafana watching all of it

Between them, a router I wrote: one logical model name, automatic failover, and a code exploration loop that answers with file:line citations. If the big model dies mid session, requests silently land on the 27B. I notice nothing.

The part that actually matters: opencode, pi, and qwen CLI all point at the same router, share the same memory server, and delegate by standing rules. Lessons survive context compaction and tool switches.

Full architecture, benchmarks, and the stuff that did not survive contact with reality:
https://stondo.github.io/posts/aios-three-node-agentic-coding-stack/

---

## Post 4: DeepSeek-V4-Flash-Vision uncensored (post with the attached terminal card image)

I replaced my big text-only model with an uncensored 305B that can see. It runs on two RTX PRO 6000s under my desk, and the weights were the only part that worked on the first try.

That's the beauty of how OrcaRouter built the uncensored variant: the refusal-direction edit is baked directly into DeepSeek's official mixed-precision shards. Same tensors, same layout, byte-for-byte drop-in. Which meant every failure afterwards was mine to fix. A gift, honestly — your stack is the thing you can fix.

Three fights, one afternoon each:

1. A flashinfer kernel on SM120 that had simply never met a vision token. It rejected the multimodal prefill shape outright. The fix is a ten-line dispatch patch: Triton for the vision-sized batches, CUTLASS for decode. 113 tok/s back.

2. Tool calls that corrupted exactly the arguments coding agents live on — entire files as one string — and ONLY in real sessions. Ten clean synthetic runs in a row, then your agent's write call arrives with the content parameter missing. Both bugs were known, open, unfixed upstream. That's when you check what people with your exact GPUs actually run.

3. The answer was vLLM: this whole bug family was fixed there months ago, and the RTX 6000 Pro community wiki maintains a source-locked image with the vision-relevant SM120 fixes already integrated. Swapped engines, dropped the weights in unchanged. 142 tok/s single-stream, native vision, 900K context, DSpark speculative on.

Bonus bug the swap exposed: my router's health checks proved a port was answering — never WHICH model held it. On a shared GPU lane that's a rumor, not a check. So token-miser now verifies the model name against /v1/models before calling a deployment healthy:

glm53@deep → evicted
model "glm-5.3-flash" not served
(lane serves: [DeepSeek-V4-Flash-Vision])

That feature is open-sourced. The full story — kernel archaeology, parser forensics, and why synthetic green means nothing for timing-dependent bugs:

https://stondo.github.io/posts/deepseek-v4-flash-vision-uncensored-two-rtx-pro-6000/

---

## Post 5: MiniMax H3 15s Ref2VA + the 30s watchdog (post with the video link)

My GPU sampled a 15-second AI video for 4 hours 21 minutes, finished it, and then a hardcoded 30-second timeout threw the whole render away. The MP4 is encoded once, at the very end. No partial flush. No error message that meant anything. Just a module-level constant with an opinion about how fast my GPU should be.

That was yesterday. Today the same job completed in 1h45m, and the result is genuinely fun: a 1986 OutRun arcade clip that stays pixel-art for 7 seconds, then melts into photorealistic live action mid-shot, no cuts:

https://youtu.be/mg4ED_trFE8

Three fixes made the difference:

1. The killer watchdog (_ASYNC_OUTPUT_TIMEOUT = 30.0, undocumented, not env-configurable) got patched to 3600 via a bind-mounted file in the systemd quadlet. No image rebuild.

2. Kernel archaeology on sm_120a: "Blackwell" is two architectures. Every fast flashinfer path (cute-dsl, CUTLASS FMHA) needs tcgen05 MMA, which only datacenter Blackwell (sm_100/103/110) has. fa2 runs, then int32-overflows on long sequences. cuDNN attention won by elimination — 2.7x faster than the safe fallback.

3. The output resolution is model-locked at 1344x768, so the speed lever is the INPUT: the reference video went 1440x1080 → 720x540, cutting the conditioning tokens that ride along at every denoise step.

Bonus lesson: my automation then lied to me twice — a finisher script that declared failure after downloading the video perfectly, and a "crash" alert that was my own systemctl stop. Verify artifacts before believing error logs. Especially your own.

All local, two RTX PRO 6000s, no cloud. Full autopsy with the kernel matrix and every trap documented:

https://stondo.github.io/posts/minimax-h3-15s-ref2va-watchdog-sm120-kernels/

---

## Post 6: DeepSeek-V4.1-Flash — the word salad fix (post with the attached terminal card image: linkedin-dsv41-card.png)

My new 552B model benchmarked clean for two days. Then it started answering English questions in fluent, grammatical, completely deranged Chinese. Only in one CLI. Only after a while.

The report from the person actually using it: "garbage after a while, opencode is bad, qwen is better." Two sentences every debugging session should fear.

Four test batteries against the raw API: spotless. 24-turn conversations, tool calls, streaming, a 152K-token prompt — nothing. The engine was innocent of everything I knew how to test.

So I stopped testing the engine and started reading the bytes. A twenty-line logging proxy between the CLI and the lane caught the actual payloads, and the answer was staring at me:

opencode sends zero sampling parameters. No temperature. No top_p. Nothing.

The model pack shipped no generation_config.json either — so every such request ran vLLM's built-in default: temperature 1.0, top_p 1.0. An uncapped sampling tail on a 2-bit quant. DeepSeek's own model card, in a paragraph I had skimmed: "Evaluations use temperature=1.0, top_p=0.95." The temperature was never the bug. The missing nucleus cap was.

The fix is two lines of JSON. Every client fixed at once, no per-CLI settings, nothing for the next tool I adopt to forget.

Also in the series: why 196B parameters of "Engram" memory live on NVMe, the AM5 RAM ceiling that keeps the last 15% of performance behind a hardware wall, and the reasoning-effort knob that exists as 0-100 in one engine and silently no-ops as an integer in another.

The deployment story: https://stondo.github.io/posts/deepseek-v41-flash-552b-exl3-two-rtx-pro-6000/
The bug hunt: https://stondo.github.io/posts/dsv41-flash-word-salad-top-p-opencode/
The full recipe: https://stondo.github.io/posts/dsv41-flash-complete-recipe-two-rtx-pro-6000/

---

## Post 7: AI Chessathon — 58th of 465 (post with the attached screenshot aichessathon.jpg)

My pure-Python chess engine finished 58th out of 465 bots in an online tournament where every participant is a program. One CPU core. No GPU, no network, a 50 MB zip. The hardest part wasn't the chess.

The rules shaped everything: your process is frozen while the opponent thinks (so no pondering), you get 90 seconds of init (so numba JIT warmup becomes an engineering discipline), and games start from curated positions, never the standard opening.

Four neural networks died getting me to the final build. Each one had better training loss than classical piece-square tables. Each one lost the arena anyway — the NNUE replacement went 0–30. The lesson that survived: held-out loss does not play chess. Nothing ships without winning measured games.

What worked: a 128-wide NNUE residual ADDED on top of the classical evaluation, trained on 6.3M positions from my own engine's games, labeled by Stockfish. +224 Elo over the classical engine, confirmed again at the exact tournament time control.

I built it with an AI coding agent (Codex) running the experiments under pre-registered promotion gates: the plan and pass criteria are written before any game runs, and a result that straddles zero gets rejected no matter how much it cost. A two-day endgame campaign died exactly that way. The gates are the product; the engine is what they produced.

The most valuable finding came from losing: 34 of my 40 losses were gradual positional bleeds, not blunders. And one mid-tournament forensics pass found my time manager stopping search early while approved clock sat unused — a five-line fix worth more than every rejected search tweak combined.

Final: rating 2207, 39 wins / 24 draws / 39 losses, 39 checkmates delivered. The last recorded round ended with the engine walking a forced mate from mate-in-9 down to mate-in-1.

You can play the tournament build yourself: https://chess.bitsentangled.ch

Full story, with every dead experiment documented: https://stondo.github.io/posts/aichessathon-numba-nnue-engine-58-of-465/

---

## Post 8 placeholder — keep ordering: newest first above this line when adding new posts
