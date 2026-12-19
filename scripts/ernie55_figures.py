"""Render the ERNIE 5.5 Flash speed chart and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/ernie55_figures.py [OUTPUT_DIR]
Data: static/benchmarks/ernie55-flare-20261219/measurements.json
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
DATA = json.loads((ROOT / 'static/benchmarks/ernie55-flare-20261219/measurements.json').read_text())
S = DATA['speed_test_256_tokens']
C = DATA['concurrency_700_tokens_thinking_off']
SM = DATA['smoke']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN, AMBER = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b', '#e3b341'

levels = ['1', '2', '4', '8']
ernie = [max(S['ernie55']['run1'][k], S['ernie55']['run2'][k]) for k in levels]
ernie_lo = [min(S['ernie55']['run1'][k], S['ernie55']['run2'][k]) for k in levels]
glm = [S['glm53_flash_2026_11_28'][k] for k in levels]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), facecolor=BG)

ax = axes[0]
ax.set_facecolor(BG)
x = range(len(levels))
w = .36
ax.bar([i - w / 2 for i in x], glm, w, color=AMBER, label='GLM-5.3-Flash, SGLang (Nov 28)')
ax.bar([i + w / 2 for i in x], ernie_lo, w, color=GREEN, label='ERNIE 5.5 Flash, Flare (lower of 2 runs)')
for i, (g, e) in enumerate(zip(glm, ernie_lo)):
    ax.text(i - w / 2, g + 12, f'{g:.0f}', ha='center', fontsize=11, color=FG)
    ax.text(i + w / 2, e + 12, f'{e:.0f}', ha='center', fontsize=11, color=FG)
ax.set_xticks(list(x), [f'{k} at once' for k in levels])
ax.set_ylim(0, 820)
ax.set_ylabel('aggregate tokens / second')
ax.set_title('Same speed test, same cards: 256 tokens, thinking on', fontsize=13, color=FG, pad=14)
ax.legend(frameon=False, fontsize=10, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
ax.set_facecolor(BG)
lv = ['1', '4', '8', '16']
ax.plot(lv, [C['code'][k]['total'] for k in lv], marker='o', color=CYAN, label='code, total')
ax.plot(lv, [C['prose'][k]['total'] for k in lv], marker='o', color=GREEN, label='prose, total')
ax.plot(lv, [C['code'][k]['per_stream'] for k in lv], marker='o', ls='--', color=CYAN, alpha=.6, label='code, per stream')
ax.plot(lv, [C['prose'][k]['per_stream'] for k in lv], marker='o', ls='--', color=GREEN, alpha=.6, label='prose, per stream')
for k in lv:
    ax.text(k, C['code'][k]['total'] + 35, f"{C['code'][k]['total']}", ha='center', fontsize=10, color=FG)
ax.set_ylim(0, 1300)
ax.set_xlabel('requests at once')
ax.set_ylabel('tokens / second')
ax.set_title('ERNIE 5.5 Flash: 700-token answers, thinking off', fontsize=13, color=FG, pad=14)
ax.legend(frameon=False, fontsize=10, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)

fig.suptitle('ERNIE 5.5 Flash on two RTX PRO 6000 Max-Q with Flare', x=.055, ha='left', fontsize=21, fontweight='bold')
fig.text(.055, .855, 'Flare built from open PR #500 · MXFP4 experts as Baidu trained them · 325 W per card · tensor parallel 2',
         color=MUTED, fontsize=11)
fig.text(.055, .04,
         f"Prefill: {SM['prefill']['prompt_tokens']:,}-token prompt, first token after {SM['prefill']['ttft_s'][1]} s "
         f"({SM['prefill']['tps'][1]:,} tok/s). The GLM bars come from my November 28 post, same script, same cards.",
         color=MUTED, fontsize=10)
fig.subplots_adjust(left=.07, right=.975, top=.74, bottom=.2, wspace=.25)
fig.savefig(OUT / 'ernie55-benchmarks.png', dpi=170, facecolor=BG)
plt.close(fig)

font_path = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans Mono'))
font = lambda size: ImageFont.truetype(font_path, size)
im = Image.new('RGB', (1200, 1500), BG); d = ImageDraw.Draw(im)
d.rounded_rectangle((60, 90, 1140, 1330), radius=18, fill=BG, outline='#343c45', width=2)
d.rounded_rectangle((60, 90, 1140, 154), radius=18, fill='#171d24')
d.rectangle((60, 123, 1140, 154), fill='#171d24')
for x0, c in [(96, '#ff5f56'), (136, '#ffbd2e'), (176, '#27c93f')]:
    d.ellipse((x0 - 10, 112, x0 + 10, 132), fill=c)


def text(x0, y, value, size=26, color=FG):
    f = font(size)
    assert d.textbbox((x0, y), value, font=f)[2] <= 1120, value
    d.text((x0, y), value, font=f, fill=color)


text(220, 105, '2x rtx pro 6000 max-q / flare / 325 W', 24, MUTED)
text(96, 193, '# ERNIE 5.5 Flash Preview (280B MoE, 14B active)', 23, MUTED)
text(96, 250, 'GLM-5.3-Flash out, ERNIE in:', 34)
text(96, 292, '1.8x the throughput at 8 requests', 34)
text(96, 370, '# same speed script, same cards, 256 tokens', 24, GREEN)
text(560, 430, 'GLM', 28, AMBER); text(850, 430, 'ERNIE', 28, GREEN)
rows = [(490, '1 request', glm[0], ernie_lo[0]), (550, '4 requests', glm[2], ernie_lo[2]), (610, '8 requests', glm[3], ernie_lo[3])]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, f'{left:.0f} t/s', 26, AMBER); text(850, y, f'{right:.0f} t/s', 26, GREEN)
d.line((96, 670, 1104, 670), fill='#343c45', width=2)
text(96, 706, '# thinking off, one request', 24, CYAN)
text(96, 756, f"code {SM['decode_thinking_off']['code_tps'][0]}-{SM['decode_thinking_off']['code_tps'][1]} t/s, "
     f"prose {SM['decode_thinking_off']['prose_tps'][0]}-{SM['decode_thinking_off']['prose_tps'][1]} t/s", 27)
text(96, 806, f"16 code requests: {C['code']['16']['total']:,} t/s total", 27)
text(96, 856, f"prefill {SM['prefill']['tps'][1]:,} t/s on {SM['prefill']['prompt_tokens']:,} tokens", 27)
d.line((96, 916, 1104, 916), fill='#343c45', width=2)
text(96, 952, '# what it took', 26, AMBER)
text(96, 1002, 'an engine build from an open pull request', 25)
text(96, 1046, 'PCIe relaxed ordering ON broke tensor parallel', 25)
text(96, 1090, 'Flare checks bypassed, driver options left off', 25)
text(96, 1160, '# text only. Images stay on the RTX 5090.', 21, MUTED)
text(96, 1196, '# Index 31 vs 28 for GLM-5.3-Flash (vendor APIs).', 21, MUTED)
text(96, 1232, '# Effort high is the default, and clients rarely say.', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'two GPUs · one or two runs per test · not a leaderboard', 22, MUTED)
im.save(OUT / 'ernie55-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
