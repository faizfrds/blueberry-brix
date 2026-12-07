"""Workflow / architecture figure for the fine-tuned VGG16-BN blueberry model.
All numbers are from manuscript/kfold_80_20_329/section_2_4_*.md, section_2_5_*.md and the VGG16-BN fold args.json (329-berry dataset)."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from PIL import Image, ImageEnhance, ImageFilter

CROP = sys.argv[1]; OUT = sys.argv[2]
plt.rcParams.update({"font.family": "Inter", "font.size": 6.2, "pdf.fonttype": 42, "svg.fonttype": "path",
                     "axes.linewidth": 0})
INK = "#222222"; MUTE = "#5a5a5a"; LINE = "#9a9a9a"; PANEL = "#f4f4f2"
ACC = "#3d6a8a"; ACC_L = "#c9d9e5"; ACC_M = "#8fb0c8"; POOL = "#4a4a4a"; HEAD = "#d9a441"; HEAD_L = "#f3e3bf"

W, H = 180, 150  # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

def T(x, y, s, **k):
    k.setdefault("color", INK); k.setdefault("ha", "left"); k.setdefault("va", "top")
    return ax.text(x, y, s, **k)

def panel(x, y, w, h, title, letter=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec="none", zorder=0))
    T(x + 2.2, y + h - 2.0, title, fontsize=6.8, fontweight="bold")

def arrow(x0, y0, x1, y1, color=LINE, lw=0.9, ms=6, z=5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))

def img(im, x, y, s, z=3, border=True):
    ax.imshow(np.asarray(im), extent=(x, x + s, y, y + s), zorder=z, interpolation="lanczos")
    if border: ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=LINE, lw=0.4, zorder=z + 1))

def section(letter, label, y):
    T(1.5, y, letter, fontsize=9, fontweight="bold")
    T(6.5, y - 0.6, label, fontsize=7.2, fontweight="bold", color=MUTE)

crop = Image.open(CROP).convert("RGB")

# ============================== (a) data pipeline ==============================
section("a", "Image acquisition and preprocessing", H - 1.5)
yA, hA = 101, 41
# a1 acquisition ---------------------------------------------------------------
panel(4, yA, 54, hA, "1  Image capture")
fx, fy, fw, fh = 9, yA + 15, 44, 19
ax.add_patch(Rectangle((fx, fy), fw, fh, fc="#fbfbfa", ec=LINE, lw=0.6, zorder=2))
ax.add_patch(FancyBboxPatch((fx + 2.5, fy + 2.5), 9, 14, boxstyle="round,pad=0,rounding_size=0.8", fc="#ececec", ec="#b5b5b5", lw=0.5, zorder=3))
T(fx + 7, fy + 9.5, "#41", fontsize=5.2, ha="center", va="center", color=MUTE, zorder=4, style="italic")
ax.add_patch(Circle((fx + 21, fy + 8.5), 3.4, fc="#2f3a52", ec="none", zorder=3))
cx0, cy0, cw, ch = fx + 29.5, fy + 2.2, 12, 14.6
ax.add_patch(Rectangle((cx0, cy0), cw, ch, fc="#2b2b2b", ec="none", zorder=3))
pal = ["#735244", "#c29682", "#627a9d", "#576c43", "#8580b1", "#67bdaa", "#d67e2c", "#505ba6", "#c15a63", "#5e3c6c",
       "#9dbc40", "#e0a32e", "#383d96", "#469449", "#af363c", "#e7c71f", "#bb5695", "#0885a1", "#f3f3f2", "#c8c8c8",
       "#a0a0a0", "#7a7a7a", "#555555", "#343434"]
for i, c in enumerate(pal):
    r, q = divmod(i, 4)
    ax.add_patch(Rectangle((cx0 + 0.8 + q * 2.65, cy0 + ch - 0.8 - (r + 1) * 2.25), 2.2, 1.85, fc=c, ec="none", zorder=4))
T(fx + 7, fy - 1.0, "bag", fontsize=5, ha="center", color=MUTE)
T(fx + 21, fy - 1.0, "fruit", fontsize=5, ha="center", color=MUTE)
T(cx0 + cw / 2, fy - 1.0, "colour card", fontsize=5, ha="center", color=MUTE)
T(6.2, yA + 10.4, "iPhone 13, 3024 × 4032 px\n329 fruit × ~6 views (fruit rotated)\n= 1,974 photographs", fontsize=5.6, color=MUTE, linespacing=1.35)

# a2 crop -----------------------------------------------------------------------
panel(62, yA, 56, hA, "2  Card-scaled crop")
fx, fy, fw, fh = 65.5, yA + 12, 27, 22
ax.add_patch(Rectangle((fx, fy), fw, fh, fc="#fbfbfa", ec=LINE, lw=0.6, zorder=2))
ax.add_patch(Circle((fx + 9, fy + 10), 3.0, fc="#2f3a52", ec="none", zorder=3))
ax.add_patch(Rectangle((fx + 16, fy + 3), 8, 15, fc="#2b2b2b", ec="none", zorder=3))
ax.plot([fx + 25.2, fx + 25.2], [fy + 3, fy + 18], color=ACC, lw=0.7, zorder=4)
for yy in (fy + 3, fy + 18): ax.plot([fx + 24.6, fx + 25.8], [yy, yy], color=ACC, lw=0.7, zorder=4)
T(fx + 26.2, fy + 10.5, "h", fontsize=6, color=ACC, va="center", style="italic")
s = 0.7865 * 15
ax.add_patch(Rectangle((fx + 9 - s / 2, fy + 10 - s / 2), s, s, fill=False, ec=ACC, lw=0.7, ls=(0, (2, 1.2)), zorder=4))
T(fx + 9, fy + 10 + s / 2 + 0.6, "0.7865 h", fontsize=5.2, color=ACC, ha="center", va="bottom")
arrow(fx + fw + 1.5, fy + 11, 99.5, fy + 11)
img(crop.resize((160, 160), Image.LANCZOS), 100, fy + 4, 14)
T(107, fy + 3.0, "256 → 160 px", fontsize=5.2, color=MUTE, ha="center")
T(64.2, yA + 10.2, "Card and fruit found by thresholding.\nCrop side tied to card height: same\npixel scale (mm/px) in every image.",
  fontsize=5.6, color=MUTE, linespacing=1.35)

# a3 augmentation ---------------------------------------------------------------
panel(122, yA, 54, hA, "3  Augmentation (training only)")
c = crop.resize((160, 160), Image.LANCZOS)
augs = [c.rotate(63, fillcolor=(200, 200, 200)).transform(c.size, Image.AFFINE, (1, 0, 12, 0, 1, -8), fillcolor=(200, 200, 200)),
        ImageEnhance.Brightness(c.transpose(Image.FLIP_LEFT_RIGHT).rotate(-120, fillcolor=(200, 200, 200))).enhance(1.13),
        ImageEnhance.Contrast(c.transpose(Image.FLIP_TOP_BOTTOM).rotate(155, fillcolor=(200, 200, 200))).enhance(0.9).filter(ImageFilter.GaussianBlur(0.9))]
for i, im in enumerate(augs): img(im, 126 + i * 16, yA + 19, 13.5)
T(124.2, yA + 16.0, "Rotation 0–360°   Translation ≤ 12 %\nHorizontal / vertical flips\nColour jitter (B 0.15, C 0.10, S 0.05, H 0.01)\nGaussian blur (p = 0.2)   No scaling",
  fontsize=5.6, color=MUTE, linespacing=1.35)
arrow(58.4, yA + hA / 2, 61.6, yA + hA / 2); arrow(118.4, yA + hA / 2, 121.6, yA + hA / 2)

# ============================== (b) network ==============================
section("b", "Fine-tuned VGG16-BN regression network", 96.5)
yB0, hB = 47, 43
panel(4, yB0, 172, hB, "")
base = yB0 + 16  # baseline (bottom of front faces)
img(crop.resize((160, 160), Image.LANCZOS), 8, base, 15)
T(15.5, base - 1.3, "Input\n160 × 160 × 3\nImageNet-normalised", fontsize=5.4, ha="center", color=MUTE, linespacing=1.25)

def hsp(sz): return 3.5 + 15.5 * (sz / 160) ** 0.6
def tch(ch): return {64: 1.3, 128: 1.75, 256: 2.25, 512: 2.75}[ch]

def slab(x, w, h, fc, ec="white", z=3):
    d = 0.26 * h; dx, dy = d * 0.55, d * 0.42
    ax.add_patch(Polygon([(x, base + h), (x + dx, base + h + dy), (x + w + dx, base + h + dy), (x + w, base + h)], fc=fc, ec=ec, lw=0.3, zorder=z, alpha=1))
    ax.add_patch(Polygon([(x + w, base), (x + w + dx, base + dy), (x + w + dx, base + h + dy), (x + w, base + h)], fc=fc, ec=ec, lw=0.3, zorder=z))
    ax.add_patch(Rectangle((x, base), w, h, fc=fc, ec=ec, lw=0.3, zorder=z))
    return dx, dy

blocks = [(2, 64, 160), (2, 128, 80), (3, 256, 40), (3, 512, 20), (3, 512, 10)]
x = 29; z = 3; centres = []
for bi, (n, ch, sz) in enumerate(blocks):
    h = hsp(sz); t = tch(ch); x0 = x
    for j in range(n):
        slab(x, t, h, ACC_M if j % 2 == 0 else ACC, z=z); x += t + 0.15; z += 1
    hp = hsp(sz / 2); slab(x, 0.9, hp, POOL, z=z); x += 0.9; z += 1
    centres.append((x0, x))
    T((x0 + x) / 2, base - 1.3, f"Block {bi + 1}\n{n}× conv {ch}\n{sz} → {sz // 2}", fontsize=5.0, ha="center", color=MUTE, linespacing=1.25)
    x += 7.6
xb_end = x - 7.6
T((centres[0][0] + xb_end) / 2, yB0 + hB - 2.2, "VGG16-BN backbone · 13 conv layers · ImageNet-1k initialisation · fine-tuned end to end (lr 1 × 10⁻⁴)",
  fontsize=5.6, ha="center", color=ACC, fontweight="semibold")
ax.plot([centres[0][0], centres[0][0], xb_end + 2, xb_end + 2], [yB0 + hB - 5.6, yB0 + hB - 4.8, yB0 + hB - 4.8, yB0 + hB - 5.6], color=ACC, lw=0.5)
arrow(23.5, base + 7.5, 28.6, base + 7.5)
T(xb_end + 3.5, base + 7.8, "5 × 5 × 512", fontsize=5.0, color=MUTE, va="bottom", ha="left", rotation=0)

# head
hx = xb_end + 14
arrow(xb_end + 2.6, base + 5, hx - 0.6, base + 5)
def vec(x, n, h, fc, label, sub):
    for i in range(n):
        ax.add_patch(Rectangle((x, base + i * h / n), 2.6, h / n, fc=fc, ec="white", lw=0.35, zorder=4))
    T(x + 1.3, base - 1.3, label + "\n" + sub, fontsize=5.2, ha="center", color=MUTE, linespacing=1.25)
vec(hx, 10, 18, HEAD_L, "GAP", "512")
ax.add_patch(Rectangle((hx, base + 18 + 0.8), 2.6, 1.4, fc="none", ec="none"))
x2 = hx + 10
arrow(hx + 3.2, base + 9, x2 - 0.6, base + 9)
for i in range(10):
    ax.add_patch(Rectangle((x2, base + i * 1.8), 2.6, 1.8, fc=HEAD_L if i % 3 else "#ffffff", ec="white", lw=0.35, zorder=4,
                           hatch=None))
    if i % 3 == 0:
        ax.add_patch(Rectangle((x2, base + i * 1.8), 2.6, 1.8, fc="none", ec=LINE, lw=0.3, ls=(0, (1, 0.8)), zorder=5))
T(x2 + 1.3, base - 1.3, "Dropout\np = 0.3", fontsize=5.2, ha="center", color=MUTE, linespacing=1.25)
x3 = x2 + 15
# fully connected lines
outs = ["SSC (°Brix)", "Fresh weight (g)", "Height (mm)", "Side A (mm)", "Side B (mm)"]
oy = [base + 18 - i * 4.2 - 1.0 for i in range(5)]
for i in range(10):
    for y in oy:
        ax.plot([x2 + 2.6, x3], [base + i * 1.8 + 0.9, y + 1.0], color=HEAD, lw=0.15, alpha=0.55, zorder=3)
for i, (o, y) in enumerate(zip(outs, oy)):
    ax.add_patch(Circle((x3 + 1.0, y + 1.0), 1.0, fc=HEAD, ec="none", zorder=5))
    T(x3 + 3.0, y + 1.0, o, fontsize=5.6, va="center", fontweight="semibold" if i == 0 else "normal")
T(x3 + 1.0, base - 1.3, "Linear\n512 → 5", fontsize=5.2, ha="center", color=MUTE, linespacing=1.25)
bx = x3 + 24.5
ax.plot([bx, bx + 0.8, bx + 0.8, bx], [oy[3] + 2.0, oy[3] + 2.0, oy[4] + 0.0, oy[4] + 0.0], color=MUTE, lw=0.5)
T(bx + 1.6, (oy[3] + oy[4]) / 2 + 1.0, "Width =\nmean(A, B)", fontsize=5.2, va="center", color=MUTE, linespacing=1.2)
T((hx + bx) / 2, yB0 + hB - 2.2, "Regression head (lr 1 × 10⁻³)", fontsize=5.6, ha="center", color="#a6761d", fontweight="semibold")
ax.plot([hx, hx, bx + 1, bx + 1], [yB0 + hB - 5.6, yB0 + hB - 4.8, yB0 + hB - 4.8, yB0 + hB - 5.6], color="#a6761d", lw=0.5)
# legend
ly = yB0 + 1.5; lx = 8
for k, (fc, lab) in enumerate([(ACC_M, "conv 3 × 3 + BatchNorm + ReLU"), (POOL, "max-pool 2 × 2"), (HEAD_L, "global average pooling (GAP)"),
                              (HEAD, "output (standardised target)")]):
    ax.add_patch(Rectangle((lx, ly), 2.2, 2.2, fc=fc, ec="none", zorder=4) if k != 3 else Circle((lx + 1.1, ly + 1.1), 1.1, fc=fc, ec="none", zorder=4))
    T(lx + 3.2, ly + 1.1, lab, fontsize=5.2, va="center", color=MUTE)
    lx += [36, 22, 37, 34][k]
T(174, ly + 1.1, "≈ 14.7 M parameters", fontsize=5.2, va="center", ha="right", color=MUTE)

# ============================== (c) training & evaluation ==============================
section("c", "Training and evaluation", 42.5)
yC, hC = 3, 34
# c1 partition
panel(4, yC, 50, hC, "Fruit-level split")
T(6.2, yC + hC - 5.6, "stratified by harvest batch × SSC", fontsize=5.0, color=MUTE)
px, py = 7, yC + 20.5
ax.add_patch(Rectangle((px, py), 35.2, 4, fc=ACC_L, ec="white", lw=0.6))
ax.add_patch(Rectangle((px + 35.2, py), 8.8, 4, fc="#bdbdbd", ec="white", lw=0.6))
T(px + 17.6, py + 2, "Development 263 (80 %)", fontsize=5.2, ha="center", va="center")
T(px + 39.6, py + 2, "Test 66", fontsize=5.2, ha="center", va="center")
gy = py - 2.0
for r in range(5):
    for q in range(5):
        fc = "#e6a23c" if q == r else ACC_M
        ax.add_patch(Rectangle((px + q * 7.04, gy - (r + 1) * 2.6), 7.04, 2.6, fc=fc, ec="white", lw=0.5))
    T(px + 36.4, gy - (r + 0.5) * 2.6, f"fold {r + 1}", fontsize=4.8, va="center", color=MUTE)
ax.add_patch(Rectangle((px + 44.5 - 8.8 + 0.0, gy - 13), 0.001, 0.001, fc="none", ec="none"))
T(px, yC + 3.2, "", fontsize=4)
lx = px; ly = yC + 1.6
ax.add_patch(Rectangle((lx, ly), 2, 1.6, fc=ACC_M, ec="none")); T(lx + 2.6, ly + 0.8, "train (210–211)", fontsize=4.8, va="center", color=MUTE)
ax.add_patch(Rectangle((lx + 19, ly), 2, 1.6, fc="#e6a23c", ec="none")); T(lx + 21.6, ly + 0.8, "held-out fold (52–53)", fontsize=4.8, va="center", color=MUTE)

def card(x, w, title, lines):
    panel(x, yC, w, hC, title)
    T(x + 2.2, yC + hC - 6.2, lines, fontsize=5.5, color=MUTE, linespacing=1.45)

card(58, 42, "Optimisation (per fold)", "Loss: masked Smooth L1 (β = 1) on\nz-scored targets; SSC weighted 2×\nAdamW, weight decay 1 × 10⁻⁴\nBatch 32 · 30 epochs · one-cycle LR\nEvaluate every 2 epochs; keep\nbest checkpoint on held-out fold")
card(104, 38, "Inference", "4 views per photo (original,\nh-flip, v-flip, transpose)\n→ mean over ~6 photos\n= one prediction per fruit\nTest: mean of the 5 fold\nmodels (ensemble)")
card(146, 30, "Metrics (per fruit)", "R²\nMAE\nRMSE\n95 % bootstrap CI\n(2,000 resamples)\nCV n = 263, test n = 66")
for x0, x1 in [(54.4, 57.6), (100.4, 103.6), (142.4, 145.6)]: arrow(x0, yC + hC / 2, x1, yC + hC / 2)

for ext in ("svg", "pdf"): fig.savefig(f"{OUT}.{ext}")
fig.savefig(f"{OUT}.png", dpi=600)
