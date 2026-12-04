"""Render the Qwen4 vs Inkling 2 Mini comparison and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/qwen4_figures.py [OUTPUT_DIR]
Data: static/benchmarks/qwen4-basalt-20261204/measurements.json
Without OUTPUT_DIR the two PNG files go to static/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'static/benchmarks/qwen4-basalt-20261204/measurements.json').read_text())
Q = DATA['models']['qwen4-35b-a3b']
I = DATA['models']['inkling-2-mini']
P = DATA['power_limit_qwen4_live_service']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': FG, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 3, figsize=(15, 5.1), facecolor=BG)
for ax, values, title, xlabel, limit, fmt, step in [
    (axes[0], [I['decode_short_prompt_tps'], Q['decode_short_prompt_tps']],
     'Generation, short prompt', 'tokens / second', 500, '{:.0f}', 100),
    (axes[1], [I['long_prompt']['decode_tps'], Q['long_prompt']['decode_tps']],
     'Generation after a 104K-token prompt', 'tokens / second', 500, '{:.0f}', 100),
    (axes[2], [I['gsm8k_first_200']['mean_completion_tokens'], Q['gsm8k_first_200']['mean_completion_tokens']],
     'GSM8K, tokens per problem', 'mean completion tokens', 700, '{:.0f}', 100),
]:
    ax.set_facecolor(BG)
    ax.barh([1, 0], values, height=.42, color=[CYAN, GREEN])
    ax.set_yticks([1, 0], ['Inkling 2 Mini', 'Qwen4-35B-A3B'])
    ax.set_xlim(0, limit); ax.set_ylim(-.65, 1.65)
    ax.set_xticks(range(0, limit + 1, step), ['{:,}'.format(v) for v in range(0, limit + 1, step)])
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=13, color=FG, pad=18)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=12)
    for y, value in zip([1, 0], values):
        ax.text(value + limit * .025, y, fmt.format(value), va='center', fontsize=13, color=FG)
fig.suptitle('Qwen4-35B-A3B against Inkling 2 Mini on one RTX 5090', x=.055, ha='left', fontsize=21, fontweight='bold')
fig.text(.055, .845, 'Basalt · one slot · 262,144-token fp16 cache · RTX 5090 held to 450 W · same day, same tests', color=MUTED, fontsize=11)
fig.text(.055, .05,
         'Generation: 5 runs of 768 tokens on a short prompt; one run of up to 900 tokens after the long prompt.\n'
         f"GSM8K: first 200 problems, greedy, thinking on. Qwen4 {Q['gsm8k_first_200']['passed']}/200, "
         f"Inkling 2 Mini {I['gsm8k_first_200']['passed']}/200. Fewer tokens is better.\n"
         'Qwen4 runs on a source build of an unmerged Basalt pull request.', color=MUTED, fontsize=10)
fig.subplots_adjust(left=.12, right=.975, top=.70, bottom=.27, wspace=.45)
fig.savefig(OUT / 'qwen4-benchmarks.png', dpi=170, facecolor=BG)
plt.close(fig)

font_path = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans Mono'))
font = lambda size: ImageFont.truetype(font_path, size)
im = Image.new('RGB', (1200, 1500), BG); d = ImageDraw.Draw(im)
d.rounded_rectangle((60, 90, 1140, 1330), radius=18, fill=BG, outline='#343c45', width=2)
d.rounded_rectangle((60, 90, 1140, 154), radius=18, fill='#171d24')
d.rectangle((60, 123, 1140, 154), fill='#171d24')
for x, c in [(96, '#ff5f56'), (136, '#ffbd2e'), (176, '#27c93f')]:
    d.ellipse((x - 10, 112, x + 10, 132), fill=c)


def text(x, y, value, size=26, color=FG):
    f = font(size)
    assert d.textbbox((x, y), value, font=f)[2] <= 1120, value
    d.text((x, y), value, font=f, fill=color)


text(220, 105, '5090 / basalt PR #1263 / 450 W', 24, MUTED)
text(96, 193, '# Qwen4-35B-A3B (35B MoE, 3B active) vs Inkling 2 Mini', 23, MUTED)
text(96, 250, 'Qwen4 decodes 50% faster and uses half', 34)
text(96, 292, 'the tokens per GSM8K problem', 34)
text(96, 370, '# NVFP4 experts, MTP drafter, 262K fp16 cache', 26, GREEN)
text(96, 406, '# one RTX 5090, one request at a time', 26, GREEN)
text(560, 478, 'Inkling 2 Mini', 28, CYAN); text(870, 478, 'Qwen4', 28, CYAN)
rows = [
    (540, 'decode, short prompt', f"{I['decode_short_prompt_tps']:.0f} t/s", f"{Q['decode_short_prompt_tps']:.0f} t/s"),
    (600, 'decode after 104K prompt', f"{I['long_prompt']['decode_tps']:.0f} t/s", f"{Q['long_prompt']['decode_tps']:.0f} t/s"),
    (660, 'GSM8K, first 200', f"{I['gsm8k_first_200']['passed']}/200", f"{Q['gsm8k_first_200']['passed']}/200"),
    (720, 'GSM8K, tokens per problem', f"{I['gsm8k_first_200']['mean_completion_tokens']}", f"{Q['gsm8k_first_200']['mean_completion_tokens']}"),
    (780, 'needle near 250K tokens', f"pass, {I['needle']['seconds']} s", f"pass, {Q['needle']['seconds']} s"),
    (840, 'tools, agent loop, chat', 'all pass', 'all pass'),
]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, left, 26, CYAN); text(870, y, right, 25, GREEN)
d.line((96, 900, 1104, 900), fill='#343c45', width=2)
text(96, 936, '# 450 W vs 600 W, same service, same day', 26, CYAN)
text(96, 992, f"decode: {P['450']['short_tps']:.0f} vs {P['600']['short_tps']:.0f} t/s, no gain", 27)
text(96, 1048, f"104K prompt read: {P['450']['long_ttft_s']} s vs {P['600']['long_ttft_s']} s", 27)
text(96, 1104, f"peak board power: {P['450']['board_power_w']['max']} vs {P['600']['board_power_w']['max']} W", 27)
text(96, 1170, '# small local suite, one run per test.', 21, MUTED)
text(96, 1206, '# The engine is an unmerged pull request.', 21, MUTED)
text(96, 1242, '# Keep: Qwen4 as default, at 450 W.', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'one GPU · same harness for both models · not a leaderboard', 22, MUTED)
im.save(OUT / 'qwen4-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
