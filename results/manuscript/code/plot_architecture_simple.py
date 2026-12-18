"""Simplified model-architecture figure (manuscript Fig. 2, revision 2026-12-18).

Replaces the dense eight-panel TikZ figure (figures/model_architectures/) with two readable panels:
  A  the small CNN (main model) and the regression head shared by every network, drawn as one pipeline;
  B  the five ImageNet backbones that were swapped in for the small CNN, as a compact comparison
     (structure, features entering the head, parameter count as a bar), with the small CNN as reference.
Layer-by-layer details of the standard ImageNet networks are left to their original papers; the
non-fine-tuned baselines are described in the text (Section 2.6.4).

Drawn at final print size (180 mm wide), so the font sizes below are the printed sizes (7.5-10 pt).
Usage: python plot_architecture_simple.py <crop160.png> <output_stem>
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import matplotlib.image as mpimg

CROP, STEM = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

W, H = 180, 134                                   # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

INK, GREY, LIGHT = '#222222', '#666666', '#f3f2ef'
CONV, POOL, HEAD, OUTC = '#8fb3cf', '#3d6a8c', '#f2dfae', '#d9a441'
PT = 1.0                                          # fonts in points


def box(x, y, w, h, fc, ec='none', r=1.2, lw=.8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, c=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=1.1, color=c, zorder=3))


def t(x, y, s, size=8, **kw):
    kw.setdefault('ha', 'center'); kw.setdefault('va', 'center'); kw.setdefault('color', INK)
    ax.text(x, y, s, fontsize=size * PT, **kw)


# ------------------------------------------------------------------ panel A
yA0, yA1 = 68, 130
box(2, yA0, 176, yA1 - yA0 - 7, LIGHT, r=2, z=0)
t(2, yA1 - 2.5, 'A', 11, ha='left', weight='bold')
t(8, yA1 - 2.5, 'Small CNN (main model) and the regression head shared by all networks', 9.5, ha='left', weight='bold')

cy = 98                                           # centre line of the pipeline
img = mpimg.imread(CROP)
ax.imshow(img, extent=(5, 23, cy - 9, cy + 9), zorder=2)
ax.add_patch(Rectangle((5, cy - 9), 18, 18, fill=False, ec='#999', lw=.6, zorder=3))
t(14, cy - 13, 'Input\n160 × 160 × 3', 8)
arrow(24, cy, 28, cy)

# five conv blocks: height shrinks with spatial size, width grows with channels
blocks = [(32, 80), (64, 40), (128, 20), (128, 10), (256, 5)]
hts = [24, 20, 16, 13, 10.5]
wds = [5.5, 6.2, 7.0, 7.0, 8.0]
pitch = 12.8; x0 = 28
for i, ((c, s_), h, w) in enumerate(zip(blocks, hts, wds)):
    xc = x0 + i * pitch + pitch / 2; x = xc - w / 2
    box(x, cy - h / 2, w * .75, h, CONV, r=.5)
    ax.add_patch(Rectangle((x + w * .75, cy - h / 2), w * .25, h, fc=POOL, ec='none', zorder=2))
    t(xc, cy - 15, f'{c}', 8)
    t(xc, cy - 19, f'{s_} × {s_}', 8, color=GREY)
    if i < 4: arrow(x + w + .4, cy, x0 + (i + 1) * pitch + pitch / 2 - wds[i + 1] / 2 - .4, cy)
xb_end = x0 + 4 * pitch + pitch / 2 + wds[-1] / 2
xb0 = x0 + pitch / 2 - wds[0] / 2
ax.plot([xb0, xb0, xb_end, xb_end], [cy + 13.5, cy + 15, cy + 15, cy + 13.5], color=GREY, lw=.8)
t((xb0 + xb_end) / 2, cy + 18, 'Five convolutional blocks', 8, weight='bold')

# head: three thin boxes, 11 mm apart
hx = xb_end + 6.5
arrow(xb_end + .4, cy, hx - 2.4, cy)
for j, (nm, sub) in enumerate([('GAP', '256'), ('Dropout', 'p = 0.3'), ('Linear', '→ 5')]):
    xc = hx + j * 13.5
    box(xc - 2.5, cy - 10, 5, 20, HEAD, ec='#b9a77a' if j == 1 else 'none', r=.5)
    t(xc, cy + 13, nm, 8, weight='bold'); t(xc, cy - 15, sub, 8)
    if j < 2: arrow(xc + 2.9, cy, xc + 10.6, cy)
xh_end = hx + 27 + 2.5

# outputs
ox = xh_end + 6
outs = ['SSC (°Brix)', 'Fresh weight (g)', 'Polar height (mm)', 'Side A diameter (mm)', 'Side B diameter (mm)']
for j, o in enumerate(outs):
    yy = cy + 10 - j * 5
    ax.plot([xh_end + .3, ox], [cy, yy], color='#c9b98f', lw=.6, zorder=1)
    ax.add_patch(plt.Circle((ox + 1.1, yy), 1.1, color=OUTC, zorder=3))
    t(ox + 3.4, yy, o, 8, ha='left', weight='bold' if j == 0 else 'normal')
t(ox + 3.4, cy - 16.5, 'Equatorial width = mean(A, B)', 7.5, ha='left', color=GREY)

# legend under panel A
ly = yA0 + 4
box(8, ly - 1.5, 3, 3, CONV, r=.3); t(12.5, ly, '2 × (3 × 3 conv + batch norm + ReLU)', 8, ha='left')
ax.add_patch(Rectangle((70, ly - 1.5), 3, 3, fc=POOL, ec='none')); t(74.5, ly, '2 × 2 max-pool', 8, ha='left')
box(99, ly - 1.5, 3, 3, HEAD, r=.3); t(103.5, ly, 'Shared head', 8, ha='left')
t(176, ly, 'Below blocks: filters; feature-map size', 7.5, ha='right', color=GREY)

# ------------------------------------------------------------------ panel B
yB1 = 62
t(2, yB1 - 1, 'B', 11, ha='left', weight='bold')
t(8, yB1 - 1, 'Pretrained backbones compared with the small CNN (same input, head and training)', 9.5, ha='left', weight='bold')

rows = [  # name, structure, features d, params M, init
    ('Small CNN', '5 blocks, 10 conv layers', 256, 1.47, 'Random', True),
    ('AlexNet', '5 conv layers', 256, 2.47, 'ImageNet-1k', False),
    ('EfficientNet-B0', '16 MBConv blocks', 1280, 4.01, 'ImageNet-1k', False),
    ('GoogLeNet', '9 Inception modules', 1024, 5.61, 'ImageNet-1k', False),
    ('ResNet-18', '8 residual blocks, 17 conv layers', 512, 11.18, 'ImageNet-1k', False),
    ('VGG16-BN', '13 conv layers', 512, 14.73, 'ImageNet-1k', False),
]
cols = {'name': 4, 'init': 33, 'struct': 58, 'd': 112, 'bar': 124}
hy = yB1 - 8
for k, s in [('name', 'Network'), ('init', 'Initialisation'), ('struct', 'Backbone'), ('d', 'Features (d)')]:
    t(cols[k] if k != 'd' else cols[k], hy, s, 8, ha='left' if k != 'd' else 'right', color=GREY, weight='bold')
t(cols['bar'], hy, 'Parameters (millions)', 8, ha='left', color=GREY, weight='bold')
ax.plot([2, 178], [hy - 2.4, hy - 2.4], color='#bbb', lw=.6)
rh = 6.6; maxp = 15; barw = 44
for i, (nm, st, d, p, ini, ref) in enumerate(rows):
    yy = hy - 6.2 - i * rh
    if ref: box(2, yy - rh / 2 + .4, 176, rh - .8, LIGHT, r=1, z=0)
    t(cols['name'], yy, nm, 8.5, ha='left', weight='bold')
    t(cols['init'], yy, ini, 8, ha='left')
    t(cols['struct'], yy, st, 8, ha='left')
    t(cols['d'], yy, f'{d:,}', 8, ha='right')
    ax.add_patch(Rectangle((cols['bar'], yy - 1.6), barw * p / maxp, 3.2, fc=POOL if ref else CONV, ec='none', zorder=2))
    t(cols['bar'] + barw * p / maxp + 1.2, yy, f'{p:.2f}', 8, ha='left')

ny = hy - 6.2 - len(rows) * rh + 2.2
t(4, ny, 'Small CNN: 60 epochs, learning rate 1 × 10⁻³. Pretrained networks: classifier replaced by the shared head, fine-tuned end to end\n'
         'for 30 epochs with learning rates 1 × 10⁻³ (head) and 1 × 10⁻⁴ (backbone). Parameter counts include the head.', 7.5, ha='left', va='top', color=GREY, linespacing=1.4)

for e in ('pdf', 'svg', 'png'):
    fig.savefig(f'{STEM}.{e}', dpi=600 if e == 'png' else None)
print('saved', STEM)
