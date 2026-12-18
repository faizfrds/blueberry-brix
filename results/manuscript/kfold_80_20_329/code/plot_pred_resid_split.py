"""Predicted-vs-measured and residual plots as two separate 2 x 2 figures (manuscript revision, 2026-12-18).

Replaces the combined eight-panel figure (fig329_pred_resid_*_test_cv) with:
  fig_pred_vs_measured_<model>   A SSC, B fresh weight, C polar height, D equatorial width
  fig_residuals_<model>          same panel order

Both figures show the 66 held-out test fruit (mean of the five fold models) and the 263 out-of-fold
5-fold CV predictions, the same data and styling as the combined figure.
Main text uses the small CNN; the VGG16-BN versions are for the supplement.

Usage: python plot_pred_resid_split.py [output_dir]     (default: ../figures/revision_2026_12)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PKG = Path(__file__).resolve().parents[1]
PRED = PKG / 'predictions'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'figures' / 'revision_2026_12'
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444', 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})

TR4 = [('brix', 'SSC', '°Brix'), ('weight', 'Fresh weight', 'g'), ('height', 'Polar height', 'mm'), ('width', 'Equatorial width', 'mm')]
COL = {'test': '#257de0', 'cv': '#f47230'}; MK = {'test': 'o', 'cv': 's'}
LAB = {'test': 'Test (n = 66)', 'cv': '5-fold CV (n = 263)'}
SETS = ['cv', 'test']              # draw order: test on top


def stats(p, t):
    e = p - t
    return 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), np.abs(e).mean()


def limits(D, k):
    v = np.concatenate([np.r_[D[s][k].dropna(), D[s][k + '_true'].dropna()] for s in SETS])
    lo, hi = v.min(), v.max(); pad = (hi - lo) * .06
    return lo - pad, hi + pad


def legend(fig):
    h = [Line2D([], [], ls='', marker=MK[s], ms=7, mfc=COL[s], mec='white', label=LAB[s]) for s in ['test', 'cv']]
    fig.legend(handles=h, loc='outside upper right', ncol=2, frameon=False, fontsize=9.5)


def fig_pred(D, title, stem):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4), layout='constrained')
    for i, (k, nm, u) in enumerate(TR4):
        ax = axs.flat[i]; lo, hi = limits(D, k)
        ax.plot([lo, hi], [lo, hi], ls='--', c='#888', lw=1, zorder=1)
        txt = {}
        for z, s in enumerate(SETS):
            d = D[s].dropna(subset=[k + '_true']); t, p = d[k + '_true'].values, d[k].values
            ax.scatter(t, p, s=20, marker=MK[s], c=COL[s], edgecolors='white', linewidths=.6, zorder=3 + z)
            r2, mae = stats(p, t); txt[s] = f'{"Test" if s == "test" else "CV"}: R² = {r2:.2f}, MAE = {mae:.2f} {u}'
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'Measured {nm.lower() if i else nm} ({u})'); ax.set_ylabel(f'Predicted ({u})')
        ax.set_title(f'{"ABCD"[i]}   {nm}', loc='left', fontsize=11, fontweight='bold')
        ax.text(.04, .96, txt['test'] + '\n' + txt['cv'], transform=ax.transAxes, va='top', fontsize=8.5, zorder=10,
                bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
    legend(fig)
    if title: fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color='#333')
    for e in ('png', 'pdf', 'svg'): fig.savefig(OUT / f'{stem}.{e}', dpi=300)
    plt.close(fig)


def fig_resid(D, title, stem):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), layout='constrained')
    rows = []
    for i, (k, nm, u) in enumerate(TR4):
        ax = axs.flat[i]; lo, hi = limits(D, k)
        xs, rs = [], []
        for z, s in enumerate(SETS):
            d = D[s].dropna(subset=[k + '_true', k]); t, p = d[k + '_true'].values, d[k].values
            ax.scatter(t, p - t, s=20, marker=MK[s], c=COL[s], edgecolors='white', linewidths=.6, zorder=3 + z)
            xs.append(t); rs.append(p - t)
        xs, rs = np.concatenate(xs), np.concatenate(rs)
        b, sd = rs.mean(), rs.std(ddof=1); sl, ic = np.polyfit(xs, rs, 1)
        ax.axhline(0, c='#888', lw=1, ls='--')
        for y in (b - 1.96 * sd, b + 1.96 * sd): ax.axhline(y, c='#aaa', lw=.9, ls=':')
        ax.plot([lo, hi], [ic + sl * lo, ic + sl * hi], c='#333', lw=1.1)
        span = rs.max() - rs.min(); ax.set_ylim(rs.min() - .06 * span, rs.max() + .32 * span); ax.set_xlim(lo, hi)
        ax.set_xlabel(f'Measured {nm.lower() if i else nm} ({u})'); ax.set_ylabel(f'Residual ({u})')
        ax.set_title(f'{"ABCD"[i]}   {nm}', loc='left', fontsize=11, fontweight='bold')
        ax.text(.04, .96, f'Bias = {b:+.2f} {u}, 95% LoA = ±{1.96 * sd:.2f} {u}\nResidual slope = {sl:+.2f}'.replace('-', '−'), transform=ax.transAxes,
                va='top', fontsize=8.5, zorder=10, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
        rows.append(dict(trait=k, n=len(xs), bias=round(b, 3), loa=round(1.96 * sd, 3), slope=round(sl, 3)))
    legend(fig)
    if title: fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color='#333')
    for e in ('png', 'pdf', 'svg'): fig.savefig(OUT / f'{stem}.{e}', dpi=300)
    plt.close(fig)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    for key, name, title in [('smallcnn', 'smallcnn', ''), ('vgg', 'vgg16bn', 'VGG16-BN (ImageNet, fine-tuned)')]:
        D = {s: pd.read_csv(PRED / f'{key}_{s}.csv') for s in SETS}
        fig_pred(D, title, f'fig_pred_vs_measured_{name}')
        print(name); print(fig_resid(D, title, f'fig_residuals_{name}').to_string(index=False))
