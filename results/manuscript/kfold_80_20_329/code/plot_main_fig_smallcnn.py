"""Main manuscript figure for the tuned small CNN on 329 berries
(and, with --model vgg, the same figure for VGG16-BN on the same folds).

Predicted vs measured (1:1 line) and residuals vs measured for SSC, fresh
weight, height and width. Same style as manuscript/code/plots.py (the VGG16-BN
version) and plotsKF.py.

Writes two versions:
  fig_all_traits_pred_resid_smallcnn329.{png,pdf}         66 test berries only
  fig_all_traits_pred_resid_smallcnn329_test_cv.{png,pdf}  test + 5-fold CV
                                                           (test drawn on top)
In each, the residual bias, 95% limits and slope use the berries shown.

For --model vgg the files are named ..._vgg16bn329 and ..._vgg16bn329_test_cv.

Usage: python plot_main_fig_smallcnn.py <predictions_dir> <output_dir> [--model smallcnn|vgg]
  predictions_dir holds <model>_test.csv (5-fold mean on 66 test berries)
  and <model>_cv.csv (263 out-of-fold development berries).
"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555', 'axes.labelcolor': '#222', 'xtick.color': '#444',
                     'ytick.color': '#444', 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
C = {'test': '#257de0', 'cv': '#f47230'}
MK = {'test': 'o', 'cv': 's'}
LBL = {'test': 'Test', 'cv': '5-fold CV'}
TR = [('brix', 'Soluble solids', '°Brix'), ('weight', 'Fresh weight', 'g'),
      ('height', 'Height (top–bottom)', 'mm'), ('width', 'Equatorial width', 'mm')]


def stats(p, t):
    e = p - t
    return 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), np.abs(e).mean(), np.sqrt((e ** 2).mean())


def panel(ax1, ax2, D, sets, k, name, u):
    # sets: draw order (last on top); text lists test first
    allv = np.concatenate([np.r_[D[s][k].dropna(), D[s][k + '_true'].dropna()] for s in sets])
    lo, hi = allv.min(), allv.max(); pad = (hi - lo) * .06; lo -= pad; hi += pad
    ax1.plot([lo, hi], [lo, hi], ls='--', c='#888', lw=1, zorder=1)
    txt, handles = {}, {}
    for z, s in enumerate(sets):
        d = D[s].dropna(subset=[k + '_true']); t, p = d[k + '_true'].values, d[k].values
        handles[s] = ax1.scatter(t, p, s=26, marker=MK[s], c=C[s], edgecolors='white', linewidths=.8,
                                 label=f'{LBL[s]} (n={len(t)})', zorder=3 + z)
        ax2.scatter(t, p - t, s=26, marker=MK[s], c=C[s], edgecolors='white', linewidths=.8, zorder=3 + z)
        r2, mae, rmse = stats(p, t); txt[s] = f'{LBL[s]}: R²={r2:.2f}, MAE={mae:.2f}, RMSE={rmse:.2f}'
    order = [s for s in ['test', 'cv'] if s in sets]
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi); ax1.set_aspect('equal')
    ax1.set_xlabel(f'Measured ({u})'); ax1.set_ylabel(f'Predicted ({u})')
    ax1.set_title(name, loc='left', fontsize=10, fontweight='bold')
    ax1.text(.03, .97, '\n'.join(txt[s] for s in order), transform=ax1.transAxes, va='top', fontsize=7.5,
             color='#222', zorder=10, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
    ax1.legend([handles[s] for s in order], [handles[s].get_label() for s in order],
               loc='lower right', fontsize=7.5, frameon=False)
    # residuals over the berries shown
    xs = np.concatenate([D[s][k + '_true'].values for s in sets])
    rs = np.concatenate([(D[s][k] - D[s][k + '_true']).values for s in sets])
    ok = ~np.isnan(xs) & ~np.isnan(rs); xs, rs = xs[ok], rs[ok]
    sd = rs.std(ddof=1); b = rs.mean()
    ax2.axhline(0, c='#888', lw=1, ls='--')
    ax2.axhline(b + 1.96 * sd, c='#bbb', lw=.8, ls=':'); ax2.axhline(b - 1.96 * sd, c='#bbb', lw=.8, ls=':')
    sl, ic = np.polyfit(xs, rs, 1); xx = np.array([lo, hi]); ax2.plot(xx, ic + sl * xx, c='#444', lw=1)
    # headroom so the stats box doesn't sit on points
    ylo, yhi = rs.min(), rs.max(); span = yhi - ylo
    ax2.set_ylim(ylo - .06 * span, yhi + .28 * span)
    ax2.set_xlim(lo, hi); ax2.set_xlabel(f'Measured ({u})'); ax2.set_ylabel(f'Residual, predicted − measured ({u})')
    ax2.set_title('Residuals', loc='left', fontsize=10)
    ax2.text(.03, .97, f'bias={b:+.2f} {u}; 95% limits ±{1.96 * sd:.2f}\nresidual slope={sl:+.2f}',
             transform=ax2.transAxes, va='top', fontsize=7.5, zorder=10,
             bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
    return dict(trait=k, n=len(xs), bias=b, loa=1.96 * sd, slope=sl)


STEM = {'smallcnn': 'fig_all_traits_pred_resid_smallcnn329', 'vgg': 'fig_all_traits_pred_resid_vgg16bn329'}


def main(pred_dir, out_dir, model='smallcnn'):
    os.makedirs(out_dir, exist_ok=True)
    D = {'test': pd.read_csv(os.path.join(pred_dir, f'{model}_test.csv')),
         'cv': pd.read_csv(os.path.join(pred_dir, f'{model}_cv.csv'))}
    for stem, sets in [(STEM[model], ['test']), (STEM[model] + '_test_cv', ['cv', 'test'])]:
        f, ax = plt.subplots(4, 2, figsize=(7.2, 13.5), constrained_layout=True)
        for i, (k, name, u) in enumerate(TR):
            r = panel(ax[i, 0], ax[i, 1], D, sets, k, f'{"ABCD"[i]}  {name}', u)
            print(stem, r)
        for ext in ['png', 'pdf']:
            f.savefig(os.path.join(out_dir, f'{stem}.{ext}'), dpi=300)
        plt.close(f)


if __name__ == '__main__':
    a = sys.argv[1:]
    model = a[a.index('--model') + 1] if '--model' in a else 'smallcnn'
    main(a[0], a[1], model)
