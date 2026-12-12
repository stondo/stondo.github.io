"""Render the Qwen4 MXFP8 vs NVFP4 quality chart and a terminal-style LinkedIn card.

Run with: uv run --no-project --python 3.13 --with matplotlib --with pillow \
  python scripts/qwen4_mxfp8_figures.py [OUTPUT_DIR]
Data: static/benchmarks/qwen4-mxfp8-20261212/measurements.json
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
DATA = json.loads((ROOT / 'static/benchmarks/qwen4-mxfp8-20261212/measurements.json').read_text())
Q = DATA['quality_suite']['packs']
L = DATA['lane_tests_512k_int8']
M1 = DATA['mxfp8_1m_ceiling']
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'static'
BG, FG, MUTED, CYAN, GREEN, AMBER = '#0c1117', '#e1e7ed', '#8b959f', '#5ed8ef', '#35c34b', '#e3b341'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': FG, 'axes.edgecolor': '#343c45'})
fig, axes = plt.subplots(1, 3, figsize=(15, 5.1), facecolor=BG)
names3 = ['RadixArk NVFP4', 'NVFP4', 'MXFP8']
for ax, labels, values, colors, title, xlabel, limit, fmt, ticks in [
    (axes[0], names3, [Q['radix']['kld_mean'], Q['nvfp4']['kld_mean'], Q['mxfp8']['kld_mean']], [AMBER, CYAN, GREEN],
     'KL divergence from BF16 (lower is better)', 'mean KLD, 205,459 rows', .09, '{:.4f}', [0, .02, .04, .06, .08]),
    (axes[1], names3, [Q['radix']['top1_pct'], Q['nvfp4']['top1_pct'], Q['mxfp8']['top1_pct']], [AMBER, CYAN, GREEN],
     'Same top token as BF16', 'top-1 agreement, %', 100, '{:.2f}%', [0, 25, 50, 75, 100]),
    (axes[2], ['NVFP4', 'MXFP8'], [L['nvfp4']['conv_tps'], L['mxfp8']['conv_tps']], [CYAN, GREEN],
     'Generation, conversation fixture', 'tokens / second', 650, '{:.0f}', [0, 200, 400, 600]),
]:
    ys = list(range(len(values)))[::-1]
    ax.set_facecolor(BG)
    ax.barh(ys, values, height=.42, color=colors)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, limit); ax.set_ylim(-.65, len(values) - .35)
    ax.set_xticks(ticks, [('{:g}' if limit < 1 else '{:,}').format(v) for v in ticks])
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=13, color=FG, pad=18)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=12)
    for y, value in zip(ys, values):
        ax.text(value + limit * .025, y, fmt.format(value), va='center', fontsize=12, color=FG)
fig.suptitle('Qwen4-35B-A3B on one RTX 5090: 8-bit experts halve the error', x=.055, ha='left', fontsize=21, fontweight='bold')
fig.text(.055, .845, 'Basalt 0.7.3 · int8 KV cache · RTX 5090 held to 450 W · quality suite v2 against the BF16 model', color=MUTED, fontsize=11)
fig.text(.055, .05,
         'Quality: 417 conversations, 205,459 assistant rows, teacher-forced, BF16 reference from vLLM, error bars by conversation bootstrap.\n'
         f"KLD {Q['mxfp8']['kld_mean']} ± {Q['mxfp8']['kld_se']} (MXFP8), {Q['nvfp4']['kld_mean']} ± {Q['nvfp4']['kld_se']} (NVFP4), "
         f"{Q['radix']['kld_mean']} ± {Q['radix']['kld_se']} (RadixArk NVFP4).\n"
         'Speed: 3 runs per fixture, temperature 0.6, DFlash 2 drafter, one request at a time.', color=MUTED, fontsize=10)
fig.subplots_adjust(left=.12, right=.975, top=.70, bottom=.27, wspace=.55)
fig.savefig(OUT / 'qwen4-mxfp8-benchmarks.png', dpi=170, facecolor=BG)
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


text(220, 105, '5090 / basalt 0.7.3 / 450 W', 24, MUTED)
text(96, 193, '# Qwen4-35B-A3B (35B MoE, 3B active), three packs', 23, MUTED)
text(96, 250, '8-bit experts halve the error', 34)
text(96, 292, 'against BF16, at 20-35% less speed', 34)
text(96, 370, '# quality suite v2: 417 conversations, 205K rows', 24, GREEN)
text(96, 406, '# int8 KV cache, one request at a time', 24, GREEN)
text(560, 478, 'NVFP4', 28, CYAN); text(850, 478, 'MXFP8', 28, CYAN)
rows = [
    (540, 'KLD from BF16', f"{Q['nvfp4']['kld_mean']:.4f}", f"{Q['mxfp8']['kld_mean']:.4f}"),
    (600, 'top-1 agreement', f"{Q['nvfp4']['top1_pct']:.2f}%", f"{Q['mxfp8']['top1_pct']:.2f}%"),
    (660, 'decode, conversation', f"{L['nvfp4']['conv_tps']:.0f} t/s", f"{L['mxfp8']['conv_tps']:.0f} t/s"),
    (720, 'decode after 104K prompt', f"{L['nvfp4']['long_decode_tps']:.0f} t/s", f"{L['mxfp8']['long_decode_tps']:.0f} t/s"),
    (780, 'GSM8K, first 200', f"{L['nvfp4']['gsm8k_first_200']}/200", f"{L['mxfp8']['gsm8k_first_200']}/200"),
    (840, 'needles at 515K tokens', '3/3', '3/3'),
]
for y, label, left, right in rows:
    text(96, y, label, 25); text(560, y, left, 26, CYAN); text(850, y, right, 25, GREEN)
d.line((96, 900, 1104, 900), fill='#343c45', width=2)
text(96, 936, '# the pack I ran until today', 26, AMBER)
text(96, 992, f"RadixArk NVFP4: KLD {Q['radix']['kld_mean']:.4f}, top-1 {Q['radix']['top1_pct']:.2f}%", 27)
text(96, 1048, '# 1M-token ceiling, MXFP8', 26, CYAN)
text(96, 1104, f"needle at {M1['needle_tokens']:,} tokens: pass, {M1['prompt_read_s']} s", 27)
text(96, 1170, '# 74% of the MXFP8 experts fit on the card,', 21, MUTED)
text(96, 1206, '# the rest run from page-locked RAM.', 21, MUTED)
text(96, 1242, '# Keep: MXFP8, 1M context, int8 KV.', 21, MUTED)
d.line((60, 1375, 1140, 1375), fill='#343c45', width=2)
text(60, 1410, 'stondo.github.io  /  Bits-Entangled', 26)
text(60, 1453, 'one GPU · same reference for every pack · not a leaderboard', 22, MUTED)
im.save(OUT / 'qwen4-mxfp8-card.png', optimize=True)
print('Saved the chart and LinkedIn terminal card to', OUT)
