"""Render the DeepSeek-V4.1-Flash-1214 chart and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/dsv41_1214_figures.py [OUTPUT_DIR]
Data: static/benchmarks/dsv41-1214-flare-20261219/measurements.json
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
DATA = json.loads((ROOT / 'static/benchmarks/dsv41-1214-flare-20261219/measurements.json').read_text())
S = DATA['speed_test_256_tokens']
SM = DATA['smoke']
AB = DATA['agent_bench']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN, AMBER = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b', '#e3b341'
LANES = [('ernie55', 'ERNIE 5.5 Flash', AMBER), ('v4', 'DeepSeek 1214, 2.35 bpw (v4)', GREEN), ('v7', 'DeepSeek 1214, 2.65 bpw (v7)', CYAN)]
levels = ['1', '2', '4', '8']
low = {k: [min(S[k]['run1'][l], S[k]['run2'][l]) for l in levels] for k, _, _ in LANES}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=BG, gridspec_kw={'width_ratios': [1.35, 1]})

ax = axes[0]
ax.set_facecolor(BG)
w = .27
for j, (k, label, color) in enumerate(LANES):
    xs = [i + (j - 1) * w for i in range(len(levels))]
    ax.bar(xs, low[k], w, color=color, label=label)
    for x, v in zip(xs, low[k]):
        ax.text(x, v + 12, f'{v:.0f}', ha='center', fontsize=10, color=FG)
ax.set_xticks(range(len(levels)), [f'{l} at once' for l in levels])
ax.set_ylim(0, 800)
ax.set_ylabel('aggregate tokens / second')
ax.set_title('Same speed test: 256 tokens, thinking on (lower of 2 runs)', fontsize=13, color=FG, pad=14)
ax.legend(frameon=False, fontsize=10, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
ax.set_facecolor(BG)
ys = list(range(len(LANES)))[::-1]
for y, (k, label, color) in zip(ys, LANES):
    a = AB[k]
    ax.barh(y, a['wall_s_all_runs'], color=color, height=.55)
    ax.text(a['wall_s_all_runs'] + 25, y, f"{a['wall_s_all_runs']:,} s   {a['runs_fully_solved']}/{a['runs']} solved",
            va='center', fontsize=11, color=FG)
ax.set_yticks(ys, [label for _, label, _ in LANES])
ax.set_xlim(0, 2100)
ax.set_xlabel('wall time for all 24 runs (s), lower is better')
ax.set_title('8 coding tasks x 3 runs in OpenCode, hidden tests', fontsize=13, color=FG, pad=14)
ax.spines[['top', 'right']].set_visible(False)

fig.suptitle('DeepSeek-V4.1-Flash-1214 on two RTX PRO 6000 Max-Q with Flare', x=.045, ha='left', fontsize=21, fontweight='bold')
fig.text(.045, .855, 'TrellisMX FLARE packages · 325 W per card · tensor parallel 2 · ERNIE 5.5 Flash on the same cards for reference',
         color=MUTED, fontsize=11)
fig.text(.045, .04,
         f"Prefill on a 43,625-token prompt: ERNIE {SM['ernie55']['prefill_tps'][1]:,} tok/s, v4 {SM['v4']['prefill_tps'][1]:,}, "
         f"v7 {SM['v7']['prefill_tps'][1]:,}. Agent runs went 3 at a time, so wall time includes sharing the cards.",
         color=MUTED, fontsize=10)
fig.subplots_adjust(left=.06, right=.975, top=.74, bottom=.2, wspace=.42)
fig.savefig(OUT / 'dsv41-1214-benchmarks.png', dpi=170, facecolor=BG)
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


v4, e = AB['v4'], AB['ernie55']
text(220, 105, '2x rtx pro 6000 max-q / flare / 325 W', 24, MUTED)
text(96, 193, '# DeepSeek-V4.1-Flash-1214, 2.35 bits per weight', 23, MUTED)
text(96, 250, 'Third attempt on these cards.', 34)
text(96, 292, 'This one replaces ERNIE 5.5.', 34)
text(96, 370, '# 8 coding tasks x 3 runs, hidden tests', 24, GREEN)
text(560, 430, 'ERNIE', 28, AMBER); text(850, 430, 'DeepSeek', 28, GREEN)
rows = [(490, 'runs solved', f"{e['runs_fully_solved']}/24", f"{v4['runs_fully_solved']}/24"),
        (550, 'wall time', f"{e['wall_s_all_runs']:,} s", f"{v4['wall_s_all_runs']:,} s"),
        (610, 'prefill', f"{SM['ernie55']['prefill_tps'][1] / 1000:.1f}K t/s", f"{SM['v4']['prefill_tps'][1] / 1000:.1f}K t/s")]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, left, 26, AMBER); text(850, y, right, 26, GREEN)
d.line((96, 670, 1104, 670), fill='#343c45', width=2)
text(96, 706, '# one request', 24, CYAN)
text(96, 756, f"thinking on: {low['v4'][0]:.0f} t/s (ERNIE {low['ernie55'][0]:.0f})", 27)
text(96, 806, f"thinking off: code {SM['v4']['code_tps'][0]}-{SM['v4']['code_tps'][1]} t/s", 27)
text(96, 856, '115K-token prompt answered in 5 s', 27)
d.line((96, 916, 1104, 916), fill='#343c45', width=2)
text(96, 952, '# what it took', 26, AMBER)
text(96, 1002, 'memlock: 8 MiB limit -> ENOMEM at startup', 25)
text(96, 1046, 'the bigger 2.65 bpw pack: slower, no gain seen', 25)
text(96, 1090, 'same AM5 box, no RAM upgrade', 25)
text(96, 1160, '# all three near the ceiling of these tasks', 21, MUTED)
text(96, 1196, '# quality claim: index 41 vs 31 (vendor APIs)', 21, MUTED)
text(96, 1232, '# my numbers show speed, not a quality gap', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'two GPUs · 1 to 3 runs per test · not a leaderboard', 22, MUTED)
im.save(OUT / 'dsv41-1214-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
