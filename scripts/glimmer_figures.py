"""Render the Muse Glimmer 1.5 chart and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/glimmer_figures.py [OUTPUT_DIR]
Data: static/benchmarks/glimmer-basalt-20261221/measurements.json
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
DATA = json.loads((ROOT / 'static/benchmarks/glimmer-basalt-20261221/measurements.json').read_text())
AB = DATA['agent_bench']
T9 = DATA['commonmark_t9']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN, AMBER = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b', '#e3b341'
LANES = [('qwen4', 'Qwen4-35B-A3B\n(MXFP8)', AMBER), ('glimmer', 'Muse Glimmer 1.5\n30B (NVFP4)', GREEN)]
clean = {k: [r for r in T9[k] if r['clean']] for k, _, _ in LANES}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=BG)

ax = axes[0]
ax.set_facecolor(BG)
ys = [1, 0]
for y, (k, label, color) in zip(ys, LANES):
    a = AB[k]
    ax.barh(y, a['wall_s_all_runs'], color=color, height=.55)
    ax.text(a['wall_s_all_runs'] + 25, y,
            f"{a['wall_s_all_runs']:,} s   {a['runs_fully_solved']}/{a['runs']} solved\n"
            f"median run {a['output_plus_reasoning_tokens_median_run']:,} tokens",
            va='center', fontsize=11, color=FG)
ax.set_yticks(ys, [label for _, label, _ in LANES])
ax.set_xlim(0, 3000)
ax.set_xlabel('wall time for all 24 runs (s), lower is better')
ax.set_title('8 coding tasks x 3 runs in OpenCode, hidden tests', fontsize=13, color=FG, pad=14)
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
ax.set_facecolor(BG)
w = .38
for j, (k, label, color) in enumerate(LANES):
    runs = clean[k]
    xs = [i + (j - .5) * w for i in range(len(runs))]
    ax.bar(xs, [r['wall_s'] for r in runs], w, color=color, label=label.replace('\n', ' '))
    for x, r in zip(xs, runs):
        ax.text(x, r['wall_s'] + 40, f"{r['passed']}", ha='center', fontsize=10, color=FG)
ax.axhline(2700, color=MUTED, lw=1, ls='--')
ax.text(3.6, 2740, '45 min limit', ha='right', fontsize=9, color=MUTED)
ax.set_xticks(range(4), ['clean run 1', 'clean run 2', 'clean run 3', 'clean run 4'])
ax.set_ylim(0, 3450)
ax.set_ylabel('seconds per run (label: examples passed of 652)')
ax.set_title('CommonMark renderer from the spec, scored on 652 examples', fontsize=13, color=FG, pad=14)
ax.legend(frameon=False, fontsize=10, loc='upper left', ncol=2)
ax.spines[['top', 'right']].set_visible(False)

fig.suptitle('Muse Glimmer 1.5 30B replaces Qwen4-35B-A3B on one RTX 5090', x=.045, ha='left', fontsize=21, fontweight='bold')
fig.text(.045, .855, 'Basalt · int8 KV cache · 1M context · one request at a time · reasoning effort high',
         color=MUTED, fontsize=11)
fig.text(.045, .04,
         'Qwen4 had three clean CommonMark runs, Glimmer four. Runs killed by an outside SIGTERM are left out. '
         'Qwen4 ran out of time in two of three clean runs.',
         color=MUTED, fontsize=10)
fig.subplots_adjust(left=.11, right=.975, top=.74, bottom=.2, wspace=.32)
fig.savefig(OUT / 'glimmer-benchmarks.png', dpi=170, facecolor=BG)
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


q, g = AB['qwen4'], AB['glimmer']
qt = [r for r in clean['qwen4']]
gt = [r for r in clean['glimmer']]
text(220, 105, '1x rtx 5090 / basalt 0.11.0 / int8 kv', 24, MUTED)
text(96, 193, '# Muse Glimmer 1.5 30B, dense, Meta NVFP4', 23, MUTED)
text(96, 250, 'A 30B dense model replaces', 34)
text(96, 292, 'Qwen4-35B-A3B on my card.', 34)
text(96, 370, '# 8 coding tasks x 3 runs, hidden tests', 24, GREEN)
text(560, 430, 'Qwen4', 28, AMBER); text(850, 430, 'Glimmer', 28, GREEN)
rows = [(490, 'runs solved', f"{q['runs_fully_solved']}/24", f"{g['runs_fully_solved']}/24"),
        (550, 'wall time', f"{q['wall_s_all_runs']:,} s", f"{g['wall_s_all_runs']:,} s"),
        (610, 'tokens/run', f"{q['output_plus_reasoning_tokens_median_run'] / 1000:.1f}K", f"{g['output_plus_reasoning_tokens_median_run'] / 1000:.1f}K")]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, left, 26, AMBER); text(850, y, right, 26, GREEN)
d.line((96, 670, 1104, 670), fill='#343c45', width=2)
text(96, 706, '# CommonMark from the spec, 652 examples', 24, CYAN)
text(96, 756, 'Glimmer: ' + ', '.join(str(r['passed']) for r in gt), 27)
text(96, 806, f"in {min(r['wall_s'] for r in gt)} to {max(r['wall_s'] for r in gt)} s per run", 27)
text(96, 856, 'Qwen4: ' + ', '.join(str(r['passed']) for r in qt) + ' (2x out of time)', 27)
d.line((96, 916, 1104, 916), fill='#343c45', width=2)
text(96, 952, '# what it took', 26, AMBER)
text(96, 1002, 'two parser and VRAM fixes, upstream', 25)
text(96, 1046, 'now in the Basalt 0.11.0 release', 25)
text(96, 1090, '18 GiB pack + 7.1 GiB KV for 1M tokens', 25)
text(96, 1160, '# one miss: the same hidden test, 3 runs', 21, MUTED)
text(96, 1196, '# index 31 vs 24 (vendor APIs)', 21, MUTED)
text(96, 1232, '# my numbers: one card, one request at a time', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'one GPU · 3 to 4 runs per test · not a leaderboard', 22, MUTED)
im.save(OUT / 'glimmer-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
