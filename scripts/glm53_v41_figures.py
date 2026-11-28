"""Render the effort figure of the GLM-5.3-Flash post and the two terminal-style LinkedIn cards.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/glm53_v41_figures.py [OUTPUT_DIR]
Without OUTPUT_DIR the three PNG files go to static/ beside the earlier figures.

The numbers are the ones printed in the two posts of 2026-11-28. They come from
the run summaries of that day: nine seeds at `low` and `high` on the 16 core
cases and the 32-problem HumanEval subset, one run per effort on the hard sets,
and the speed test with 256 output tokens. The V4.1-Flash run files were
deleted with the model, so its card has no data file behind it.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b'
AMBER = '#f5c451'

# GLM-5.3-Flash, nine seeds, publisher settings
LOW = {'core': (136, 144), 'humaneval': (269, 288), 'tokens': 3367, 'seconds': 18}
HIGH = {'core': (137, 144), 'humaneval': (274, 288), 'tokens': 9350, 'seconds': 53}
MAX3 = {'core': (40, 48), 'tokens': 77129, 'seconds': 437}      # three seeds, 8 run-outs
# hard sets, one run per effort
HARD = [('AIME 2025', 30, 14, 17), ('AIME 2026', 30, 19, 21), ('GPQA-Diamond', 197, 141, 149)]
# decode by requests at once, tok/s
SPEED = [('1', 175, 162), ('2', 277, 285), ('4', 392, 499), ('8', 399, 798)]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': FG, 'ytick.color': MUTED, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 3, figsize=(15, 5.1), facecolor=BG)
fig.suptitle('GLM-5.3-Flash on two RTX PRO 6000: low against high, nine runs',
             color=FG, fontsize=17, x=.05, ha='left', y=.975)

ax = axes[0]
labels = ['low', 'high', 'max\n(3 seeds)']
vals = [LOW['tokens'], HIGH['tokens'], MAX3['tokens']]
bars = ax.bar(labels, vals, color=[CYAN, GREEN, '#8b959f'], width=.62)
for b, v, s in zip(bars, vals, [LOW['seconds'], HIGH['seconds'], MAX3['seconds']]):
    ax.text(b.get_x() + b.get_width() / 2, v + 2200, f'{v:,}\n{s} s', ha='center', color=FG, fontsize=11)
ax.set_title('Tokens per core pass', color=FG, fontsize=13, loc='left')
ax.set_ylim(0, 95000)
ax.set_yticks([0, 25000, 50000, 75000])

ax = axes[1]
x = np.arange(len(HARD)); w = .36
lo = [a / n * 100 for _, n, a, _ in HARD]; hi = [b / n * 100 for _, n, _, b in HARD]
ax.bar(x - w / 2, lo, w, color=CYAN, label='low')
ax.bar(x + w / 2, hi, w, color=GREEN, label='high')
for i, (_, n, a, b) in enumerate(HARD):
    ax.text(i - w / 2, lo[i] + 1.6, f'{a}/{n}', ha='center', color=CYAN, fontsize=11)
    ax.text(i + w / 2, hi[i] + 1.6, f'{b}/{n}', ha='center', color=GREEN, fontsize=11)
ax.set_xticks(x, [h[0] for h in HARD])
ax.set_title('Hard sets, one run each, percent solved', color=FG, fontsize=13, loc='left')
ax.set_ylim(0, 92); ax.legend(frameon=False, labelcolor=FG)

ax = axes[2]
x = np.arange(len(SPEED)); w = .36
g = [s[1] for s in SPEED]; q = [s[2] for s in SPEED]
ax.bar(x - w / 2, g, w, color=GREEN, label='GLM-5.3-Flash')
ax.bar(x + w / 2, q, w, color='#8b959f', label='Flash-Next NVFP4')
for i in range(len(SPEED)):
    ax.text(i - w / 2, g[i] + 14, str(g[i]), ha='center', color=GREEN, fontsize=11)
    ax.text(i + w / 2, q[i] + 14, str(q[i]), ha='center', color=FG, fontsize=11)
ax.set_xticks(x, [f'{s[0]} request' + ('' if s[0] == '1' else 's') for s in SPEED])
ax.set_title('Decode by requests at once, tok/s', color=FG, fontsize=13, loc='left')
ax.set_ylim(0, 900); ax.legend(frameon=False, labelcolor=FG)

for ax in axes:
    ax.set_facecolor(BG)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
fig.text(.05, .065, 'Core cases and HumanEval: 136 of 144 against 137 of 144, and 269 of 288 against 274 of 288. Equal within noise.', color=MUTED, fontsize=10)
fig.text(.05, .028, 'Over the three reasoning sets, high solved 31 problems low missed and low solved 18 high missed (p = 0.085). A lean, short of significance.', color=MUTED, fontsize=10)
fig.subplots_adjust(left=.06, right=.985, top=.78, bottom=.19, wspace=.28)
fig.savefig(OUT / 'glm53-effort-benchmarks.png', dpi=170, facecolor=BG)
plt.close(fig)

font_path = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans Mono'))
font = lambda size: ImageFont.truetype(font_path, size)


def card(fname, title_line, headline, sub, note_lines, columns, rows, closing, foot, foot_line):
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

    text(220, 105, title_line, 24, MUTED)
    text(96, 193, '# ' + note_lines[0], 23, MUTED)
    text(96, 250, headline, 34)
    text(96, 292, sub, 34)
    text(96, 370, '# ' + note_lines[1], 26, GREEN)
    text(96, 406, '# ' + note_lines[2], 26, GREEN)
    for x, name in columns:
        text(x, 478, name, 28, CYAN)
    for y, label, *cells in rows:
        text(96, y, label, 25)
        for (x, _), value, color in zip(columns, cells, (CYAN, GREEN)):
            if value:
                text(x, y, value, 26, color)
    d.line((96, 900, 1104, 900), fill='#343c45', width=2)
    for (x, y), (line, color) in zip([(96, 936), (96, 992), (96, 1066), (96, 1102)], closing):
        text(x, y, line, 27, color)
    for i, line in enumerate(foot):
        text(96, 1170 + i * 36, '# ' + line, 21, MUTED)
    d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
    text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
    text(60, 1453, foot_line, 22, MUTED)
    im.save(OUT / fname, optimize=True)


card('glm53-effort-card.png', '2x RTX PRO 6000 / GLM-5.3-Flash, nine seeds',
     'The template default is max.', 'High leans past low on hard problems.',
     ['GLM-5.3-Flash: reasoning effort, low against high',
      'core cases and HumanEval: 9 runs, publisher settings', 'hard sets: 1 run each'],
     [(600, 'low'), (860, 'high')],
     [(540, 'core cases, of 144', '136', '137'),
      (600, 'HumanEval subset, of 288', '269', '274'),
      (660, 'AIME 2025, of 30', '14', '17'),
      (720, 'AIME 2026, of 30', '19', '21'),
      (780, 'GPQA-Diamond, of 197', '141', '149'),
      (840, 'tokens per core pass', '3,367', '9,350')],
     [('Over 3 reasoning sets: 31 problems only high', FG),
      ('solved, 18 only low (p = 0.085).', FG),
      ('High costs 2.8x the tokens of low.', AMBER),
      ('Max ran out of budget on 8 of 48.', AMED := '#8b959f')],
     ['Short coding: equal within noise.',
      'A lean of about 5 points, short of significance.',
      'Keep: high for the main agent, low for easy work, max by name.'],
     'two RTX PRO 6000, small local suite, nine seeds for low and high')

card('v41-3bpw-card.png', '2x RTX PRO 6000 / DeepSeek-V4.1-Flash, 3-bit pack',
     'The tables on NVMe were', 'never the problem.',
     ['3-bit pack with its 111 GB memory tables on NVMe',
      'decode, 1 stream, 21K prompt: bands over few runs', 'code prompt, thinking off: 1 run each'],
     [(600, 'here'), (860, 'published')],
     [(540, 'decode, real reads', '73-101 t/s', '114-220 t/s'),
      (600, 'decode, reader reads nothing', '67-88 t/s', ''),
      (660, 'decode, code prompt, no thinking', '106-133 t/s', '157-210 t/s'),
      (720, 'prefill, 41K tokens', '4,650 t/s', '9,000-9,800 t/s'),
      (780, 'process memory', '73.6 GiB', 'about 230 GiB'),
      (840, 'HumanEval subset, of 32', '30, 30, 26', '')],
     [('A graph-safe read changed nothing:', FG),
      ('the reader is 1 ms of an 11 ms step.', FG),
      ('Most of the gap was the prompt:', AMBER),
      ('the author measures with thinking off.', AMBER)],
     ['GLM-5.3-Flash does 175 t/s on the same cards.',
      'A 128 GB RAM upgrade would raise prefill only.',
      'Removed at the end of the day. Not bought.'],
     'two RTX PRO 6000, one day, bands over a few runs')
print('Saved the effort chart and two LinkedIn terminal cards to', OUT)
