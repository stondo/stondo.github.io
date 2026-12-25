"""Render the DeepSeek-V4.1-Flash-1214 PAIR8K chart and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/dsv41_pair8k_figures.py [OUTPUT_DIR]
Data: static/benchmarks/dsv41-1214-pair8k-20261225/measurements.json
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
DATA = json.loads((ROOT / 'static/benchmarks/dsv41-1214-pair8k-20261225/measurements.json').read_text())
S = DATA['speed_test_256_tokens']
C = DATA['concurrency_700_tokens_thinking_off']
SM = DATA['smoke']
AB = DATA['agent_bench']
T9 = DATA['commonmark_t9']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN, AMBER = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b', '#e3b341'
LANES = [('v4', 'TrellisMX 2.35 bpw (in service)', AMBER), ('p8', 'PAIR8K 2.60 bpw', GREEN), ('p8dcp', 'PAIR8K 2.60 bpw, DCP=2', CYAN)]
levels = ['1', '2', '4', '8']
low = {k: [min(S[k]['run1'][l], S[k]['run2'][l]) for l in levels] for k, _, _ in LANES}
clevels = ['1', '4', '8', '16']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=BG)

for ax, title, vals, labels, top in [
        (axes[0], 'Same speed test: 256 tokens, thinking on (lower of 2 runs)', low, levels, 1100),
        (axes[1], '700-token code answers, thinking off (total tok/s)', {k: [C[k]['code'][l] for l in clevels] for k, _, _ in LANES}, clevels, 1900)]:
    ax.set_facecolor(BG)
    w = .27
    for j, (k, label, color) in enumerate(LANES):
        xs = [i + (j - 1) * w for i in range(len(labels))]
        ax.bar(xs, vals[k], w, color=color, label=label)
        for x, v in zip(xs, vals[k]):
            ax.text(x, v + top * .015, f'{v:.0f}', ha='center', fontsize=9, color=FG)
    ax.set_xticks(range(len(labels)), [f'{l} at once' for l in labels])
    ax.set_ylim(0, top)
    ax.set_ylabel('aggregate tokens / second')
    ax.set_title(title, fontsize=13, color=FG, pad=14)
    ax.legend(frameon=False, fontsize=10, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)

fig.suptitle('DeepSeek-V4.1-Flash-1214: PAIR8K against the 2.35-bit package', x=.045, ha='left', fontsize=21, fontweight='bold')
fig.text(.045, .855, 'Two RTX PRO 6000 Max-Q · 325 W per card · tensor parallel 2 · all three lanes on the same day',
         color=MUTED, fontsize=11)
fig.text(.045, .04,
         f"Prefill on a 43,625-token prompt: 2.35 bpw {SM['v4']['prefill_tps'][0]:,} tok/s, PAIR8K {SM['p8']['prefill_tps'][0]:,} to "
         f"{SM['p8']['prefill_tps'][1]:,}. One request, thinking on: about the same for all three.",
         color=MUTED, fontsize=10)
fig.subplots_adjust(left=.06, right=.975, top=.74, bottom=.2, wspace=.22)
fig.savefig(OUT / 'dsv41-pair8k-benchmarks.png', dpi=170, facecolor=BG)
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


v4, p8 = AB['v4_control'], AB['p8']
t9 = [r for r in T9['p8'] if r['clean']]
text(220, 105, '2x rtx pro 6000 max-q / flare 0.7.11 / 325 W', 24, MUTED)
text(96, 193, '# DeepSeek-V4.1-Flash-1214, PAIR8K, 2.60 bits', 23, MUTED)
text(96, 250, 'Same speed for one request.', 34)
text(96, 292, 'More with many at once.', 34)
text(560, 370, '2.35 bpw', 28, AMBER); text(850, 370, 'PAIR8K', 28, GREEN)
rows = [(430, '1 request', f"{low['v4'][0]:.0f} t/s", f"{low['p8'][0]:.0f} t/s"),
        (490, '8 requests', f"{low['v4'][3]:.0f} t/s", f"{low['p8'][3]:.0f} t/s"),
        (550, '16 code', f"{C['v4']['code']['16']:,} t/s", f"{C['p8']['code']['16']:,} t/s"),
        (610, 'publisher KL', '0.0387', '0.0284')]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, left, 26, AMBER); text(850, y, right, 26, GREEN)
d.line((96, 670, 1104, 670), fill='#343c45', width=2)
text(96, 706, '# coding tasks, hidden tests', 24, CYAN)
text(96, 756, f"8 tasks x 3: {p8['runs_fully_solved']}/24 solved (2.35 bpw {v4['runs_fully_solved']}/24)", 27)
text(96, 806, 'CommonMark: 652 of 652 in 4 clean runs', 27)
text(96, 856, f"{min(r['wall_s'] for r in t9)} to {max(r['wall_s'] for r in t9)} s per run (2.35 bpw: 576 to 792)", 25)
d.line((96, 916, 1104, 916), fill='#343c45', width=2)
text(96, 952, '# what it took', 26, AMBER)
text(96, 1002, 'Flare >= 0.7.7: no ready image, built 0.7.11', 25)
text(96, 1046, '373 GiB download, 10 minutes', 25)
text(96, 1090, 'publisher 31.8K prefill is at 600 W, not 325', 25)
text(96, 1160, '# both packages near the ceiling of my tasks', 21, MUTED)
text(96, 1196, '# the quality gain is the publisher KL', 21, MUTED)
text(96, 1232, '# my numbers show the throughput gain', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'two GPUs · 1 to 4 runs per test · not a leaderboard', 22, MUTED)
im.save(OUT / 'dsv41-pair8k-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
