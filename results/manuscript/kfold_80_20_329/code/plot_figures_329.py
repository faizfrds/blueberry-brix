"""329-berry manuscript figure set, 2 x 2 layout (A SSC, B fresh weight / C height, D width).

Same code as notebooks/figures_and_inference.ipynb section 1.9 (the notebook is the primary copy; keep the two in sync).
  1. fig329_model_comparison_mae          MAE of every model, test (n = 66) vs 5-fold CV (n = 263), 95 % bootstrap CIs
  2. fig329_pred_resid_{smallcnn,vgg16bn}_{test_cv,test}   measured vs predicted + residuals
  3. fig329_learning_curve_smallcnn       small-CNN learning curve (25/50/75/100 % of each training fold), log2 fit, paired step tests

Usage: python plot_figures_329.py [output_dir]      (default: ../figures/fig329 inside this package)
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

PKG = Path(__file__).resolve().parents[1]           # kfold_80_20_329/
PRED, ARCH = PKG / 'predictions', PKG / 'arch_sweep_lc'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
display = print
Markdown = str

def save(fig, name, dpi=300, exts=('png', 'pdf')):
    for e in exts: fig.savefig(OUT / f'{name}.{e}', dpi=dpi)

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444', 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})

def stats(p, t):
    e = p - t
    return 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), np.abs(e).mean(), np.sqrt((e ** 2).mean())

P = {k: {'test': pd.read_csv(PRED / f'{k}_test.csv'), 'cv': pd.read_csv(PRED / f'{k}_cv.csv')} for k in ['smallcnn', 'vgg']}


# ---- shared settings
# Shared settings for the 329-berry figure set
TR4 = [('brix', 'SSC', '°Brix'), ('weight', 'Fresh weight', 'g'), ('height', 'Height', 'mm'), ('width', 'Width', 'mm')]
C9 = {'test': '#257de0', 'cv': '#f47230'}; M9 = {'test': 'o', 'cv': 's'}
L9 = {'test': 'Test (n = 66)', 'cv': '5-fold CV (n = 263)'}
(OUT / 'fig329').mkdir(exist_ok=True)

def grid2x2(figsize, inner=1, wspace=0.06, iwspace=0.05):
    """2 × 2 grid of trait blocks (A B / C D). Each block has `inner` axes side by side."""
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    outer = fig.add_gridspec(2, 2, wspace=wspace, hspace=0.06)
    blocks = [[fig.add_subplot(outer[i // 2, i % 2].subgridspec(1, inner, wspace=iwspace)[0, j]) for j in range(inner)] for i in range(4)]
    return fig, blocks

# ---- figure 1
# Figure 1: MAE of every model, test and 5-fold CV, 4 traits in a 2 × 2 grid
FM = pd.read_csv(PKG / 'tables' / 'final_metrics.csv').replace({'split': {'val': 'cv'}})
AMx = pd.read_csv(ARCH / 'arch_metrics.csv').rename(columns={'set': 'split'})
SHORT = {'Small CNN (scratch, tuned)': 'Small CNN (from scratch)', 'VGG16-BN (fine-tuned)': 'VGG16-BN',
         'ResNet-18 (ImageNet, fine-tuned)': 'ResNet-18', 'GoogLeNet (ImageNet, fine-tuned)': 'GoogLeNet',
         'EfficientNet-B0 (ImageNet, fine-tuned)': 'EfficientNet-B0', 'AlexNet (ImageNet, fine-tuned)': 'AlexNet',
         'Frozen VGG16-BN + ridge': 'Frozen VGG16-BN + ridge', 'Features + ridge': 'Colour/size features + ridge',
         'Features + random forest': 'Colour/size features + RF'}
# the small CNN and VGG16-BN come from final_metrics.csv; the other networks from the architecture sweep (same folds, same test berries)
ALL = pd.concat([FM[FM.model.isin(SHORT)], AMx[AMx.model.isin(SHORT) & ~AMx.model.str.startswith(('Small', 'VGG'))]])
ALL['label'] = ALL.model.map(SHORT)
ORDER = list(SHORT.values()); ypos = {m: len(ORDER) - 1 - i for i, m in enumerate(ORDER)}
BASE = FM[FM.model == 'Training mean'].set_index(['split', 'trait']).MAE

fig, blocks = grid2x2((7.2, 6.4))
for i, (k, nm, u) in enumerate(TR4):
    ax = blocks[i][0]
    ax.axhspan(ypos[ORDER[0]] - .45, ypos[ORDER[0]] + .45, color='#f1f1f1', zorder=0)     # small CNN row
    ax.axhline(ypos['VGG16-BN'] - 4.5, color='#ccc', lw=.6, zorder=0)                    # networks | feature models
    for s, dy in [('test', -0.16), ('cv', 0.16)]:
        d = ALL[(ALL.split == s) & (ALL.trait == k)].set_index('label').loc[ORDER]
        y = np.array([ypos[m] for m in d.index]) + dy
        ax.errorbar(d.MAE, y, xerr=[d.MAE - d.MAE_lo, d.MAE_hi - d.MAE], fmt=M9[s], ms=4.5, c=C9[s], mec='white', mew=.5,
                    elinewidth=1.1, capsize=0, label=L9[s], zorder=3)
    ref = ALL[(ALL.split == 'cv') & (ALL.trait == k) & (ALL.label == ORDER[0])].MAE.iloc[0]
    ax.axvline(ref, color=C9['cv'], lw=.7, ls=':', zorder=1)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER[::-1] if i % 2 == 0 else [], fontsize=8)
    ax.set_ylim(-.6, len(ORDER) - .4); ax.set_xlim(left=0)
    ax.set_xlabel(f'MAE ({u})\n' + f'(training-mean baseline: test {BASE["test", k]:.2f}, CV {BASE["cv", k]:.2f})', fontsize=8.5); ax.set_title(f'{"ABCD"[i]}   {nm}', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='x', color='#e8e8e8', lw=.6); ax.set_axisbelow(True)
h, l = blocks[0][0].get_legend_handles_labels()
fig.legend(h, l, loc='outside upper right', ncol=2, frameon=False, fontsize=8)
save(fig, 'fig329/fig329_model_comparison_mae'); plt.close(fig)

# Numbers behind the figure
tab = ALL.pivot_table(index='label', columns=['trait', 'split'], values='MAE').loc[ORDER, [(k, s) for k, *_ in TR4 for s in ['test', 'cv']]]
display(tab.round(3))

# ---- figure 2
# Figure 2: measured vs predicted + residuals, small CNN and VGG16-BN, 4 trait blocks in a 2 × 2 grid
def panel_pr(ax1, ax2, D, sets, k, name, u):
    allv = np.concatenate([np.r_[D[s][k].dropna(), D[s][k + '_true'].dropna()] for s in sets])
    lo, hi = allv.min(), allv.max(); pad = (hi - lo) * .06; lo -= pad; hi += pad
    ax1.plot([lo, hi], [lo, hi], ls='--', c='#888', lw=1, zorder=1)
    txt, hd = {}, {}
    for z, s in enumerate(sets):                       # draw order: last on top
        d = D[s].dropna(subset=[k + '_true']); t, p = d[k + '_true'].values, d[k].values
        hd[s] = ax1.scatter(t, p, s=18, marker=M9[s], c=C9[s], edgecolors='white', linewidths=.6, zorder=3 + z)
        ax2.scatter(t, p - t, s=18, marker=M9[s], c=C9[s], edgecolors='white', linewidths=.6, zorder=3 + z)
        r2, mae, rmse = stats(p, t); txt[s] = f'{"Test" if s == "test" else "CV"}: R² {r2:.2f}, MAE {mae:.2f}'
    order = [s for s in ['test', 'cv'] if s in sets]
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi); ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlabel(f'Measured ({u})'); ax1.set_ylabel(f'Predicted ({u})')
    ax1.set_title(name, loc='left', fontsize=10, fontweight='bold')
    ax1.text(.04, .96, '\n'.join(txt[s] for s in order), transform=ax1.transAxes, va='top', fontsize=7, zorder=10,
             bbox=dict(fc='white', ec='none', alpha=.85, pad=1.2))
    xs = np.concatenate([D[s][k + '_true'].values for s in sets]); rs = np.concatenate([(D[s][k] - D[s][k + '_true']).values for s in sets])
    ok = ~np.isnan(xs) & ~np.isnan(rs); xs, rs = xs[ok], rs[ok]
    sd = rs.std(ddof=1); b = rs.mean(); sl, ic = np.polyfit(xs, rs, 1)
    ax2.axhline(0, c='#888', lw=1, ls='--'); ax2.axhline(b + 1.96 * sd, c='#bbb', lw=.8, ls=':'); ax2.axhline(b - 1.96 * sd, c='#bbb', lw=.8, ls=':')
    xx = np.array([lo, hi]); ax2.plot(xx, ic + sl * xx, c='#444', lw=1)
    ylo, yhi = rs.min(), rs.max(); span = yhi - ylo; ax2.set_ylim(ylo - .06 * span, yhi + .30 * span)
    ax2.set_xlim(lo, hi); ax2.set_xlabel(f'Measured ({u})'); ax2.set_ylabel(f'Residual ({u})')
    ax2.set_title('Residuals', loc='left', fontsize=9, color='#444')
    ax2.text(.04, .96, f'bias {b:+.2f}, 95% LoA ±{1.96 * sd:.2f}\nslope {sl:+.2f}', transform=ax2.transAxes, va='top', fontsize=7, zorder=10,
             bbox=dict(fc='white', ec='none', alpha=.85, pad=1.2))
    return hd, dict(trait=k, n=len(xs), bias=round(b, 3), loa=round(1.96 * sd, 3), slope=round(sl, 3))

def pred_resid_2x2(D, sets, name, title):
    fig, blocks = grid2x2((11.5, 6.6), inner=2, wspace=0.12, iwspace=0.12)
    rows = []
    for i, (k, nm, u) in enumerate(TR4):
        hd, r = panel_pr(*blocks[i], D, sets, k, f'{"ABCD"[i]}   {nm}', u); rows.append(r)
    order = [s for s in ['test', 'cv'] if s in sets]
    fig.legend([hd[s] for s in order], [L9[s] for s in order], loc='outside upper right', ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10, color='#333')
    save(fig, f'fig329/{name}'); plt.close(fig)
    return pd.DataFrame(rows)

for key, label, fname in [('smallcnn', 'Small CNN (trained from scratch)', 'smallcnn'), ('vgg', 'VGG16-BN (ImageNet, fine-tuned)', 'vgg16bn')]:
    display(Markdown(f'**{label}**'))
    display(pred_resid_2x2(P[key], ['cv', 'test'], f'fig329_pred_resid_{fname}_test_cv', label))
    pred_resid_2x2(P[key], ['test'], f'fig329_pred_resid_{fname}_test', label)

# ---- figure 3
# Figure 3: small-CNN learning curve, 4 traits, with a log2 fit and paired step tests
RUNS = ARCH / 'runs'; FR = [0.25, 0.5, 0.75, 1.0]
LCB = pd.read_csv(ARCH / 'learning_curve_brix.csv')
NTR = LCB[LCB.set == 'cv'].set_index('frac').n_train                      # mean training berries per fold model

def lc_load(f):
    # out-of-fold CV predictions (263) and 5-model mean test predictions (66) for one training fraction
    dirs = [PKG / 'models' / f'scnn_fold{k + 1}' if f == 1.0 else RUNS / f'lc_scnn_{f}_f{k}' for k in range(5)]
    cv = pd.concat([pd.read_csv(d / 'pred_val.csv') for d in dirs]).set_index('berry').sort_index()
    T = [pd.read_csv(d / 'pred_test.csv').set_index('berry').sort_index() for d in dirs]
    te = T[0].copy(); cols = [c for c in te.columns if not c.endswith('_true')]; te[cols] = sum(t[cols] for t in T) / 5
    return {'cv': cv, 'test': te}
LCD = {f: lc_load(f) for f in FR}

rng9 = np.random.default_rng(0); B9 = 20000          # many resamples: the SSC 75→100 % CI ends right at 0
rows, steps = [], []
for k, *_ in TR4:
    for s in ['cv', 'test']:
        x0 = LCD[1.0][s].dropna(subset=[k + '_true']); idx = x0.index; t = x0[k + '_true'].values; n = len(t)
        bs = rng9.integers(0, n, (B9, n))
        E = {f: np.abs(LCD[f][s].loc[idx, k].values - t) for f in FR}
        for f in FR:
            mb = E[f][bs].mean(1)
            rows.append(dict(trait=k, set=s, frac=f, n_train=NTR[f], n=n, MAE=E[f].mean(), MAE_lo=np.percentile(mb, 2.5), MAE_hi=np.percentile(mb, 97.5)))
        for f0, f1 in zip(FR[:-1], FR[1:]):
            d = E[f1] - E[f0]; db = d[bs].mean(1)
            steps.append(dict(trait=k, set=s, step=f'{int(f0 * 100)}→{int(f1 * 100)}%', dMAE=d.mean(), lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5)))
LC4 = pd.DataFrame(rows); ST4 = pd.DataFrame(steps)
# check: SSC point estimates match the saved learning-curve table
chk = LC4[LC4.trait == 'brix'].merge(LCB, on=['set', 'frac'], suffixes=('', '_saved'))
assert np.allclose(chk.MAE, chk.MAE_saved), 'SSC learning curve does not match learning_curve_brix.csv'

fig, blocks = grid2x2((7.2, 6.2))
xx = np.linspace(45, 420, 100); FITS = {}
for i, (k, nm, u) in enumerate(TR4):
    ax = blocks[i][0]
    for s, dx in [('cv', 0.985), ('test', 1.015)]:
        d = LC4[(LC4.trait == k) & (LC4.set == s)].sort_values('frac')
        ax.errorbar(d.n_train * dx, d.MAE, yerr=[d.MAE - d.MAE_lo, d.MAE_hi - d.MAE], fmt=M9[s] + '-', c=C9[s], ms=4.5, mec='white', mew=.5,
                    lw=1.1, elinewidth=1, capsize=2, label=L9[s], zorder=3)
    d = LC4[(LC4.trait == k) & (LC4.set == 'cv')].sort_values('frac')
    sl, a0 = np.polyfit(np.log2(d.n_train), d.MAE, 1); FITS[k] = (sl, a0, a0 + sl * np.log2(420))
    ax.plot(xx, a0 + sl * np.log2(xx), ':', c=C9['cv'], lw=1, zorder=2, label='log₂ fit to CV')
    st = ST4[(ST4.trait == k) & (ST4.set == 'cv')]
    fm9 = lambda v: f'{v:+.3f}'.replace('-', '−')
    lines = [f'{r.step}: {fm9(r.dMAE)} ({fm9(r.lo)} to {fm9(r.hi)}){"*" if r.hi < 0 or r.lo > 0 else ""}' for r in st.itertuples()]
    ax.text(.97, .97, 'CV ΔMAE per step (95% CI)\n' + '\n'.join(lines) + f'\nlog₂ fit: {fm9(sl)} per doubling', transform=ax.transAxes, ha='right', va='top',
            fontsize=6.8, color='#333', bbox=dict(fc='white', ec='none', alpha=.85, pad=1.2))
    ax.set_xscale('log', base=2); ax.set_xticks([53, 106, 158, 210, 420]); ax.set_xticklabels(['53', '106', '158', '210', '420'])
    ax.minorticks_off(); ax.set_xlim(42, 470)
    ax.axvspan(240, 470, color='#f5f5f5', zorder=0); ax.text(320, ax.get_ylim()[0], 'extrapolated', ha='center', va='bottom', fontsize=6.5, color='#888')
    ax.set_xlabel('Training berries per fold model (log scale)'); ax.set_ylabel(f'MAE ({u})')
    ax.set_title(f'{"ABCD"[i]}   {nm}', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='y', color='#ececec', lw=.6); ax.set_axisbelow(True)
h, l = blocks[0][0].get_legend_handles_labels(); h, l = h[1:] + h[:1], l[1:] + l[:1]     # CV, test, then the fit
fig.legend(h, l, loc='outside upper right', ncol=3, frameon=False, fontsize=8)
save(fig, 'fig329/fig329_learning_curve_smallcnn'); plt.close(fig)

LC4.to_csv(OUT / 'fig329' / 'learning_curve_smallcnn_4traits.csv', index=False); ST4.to_csv(OUT / 'fig329' / 'learning_curve_smallcnn_steps_4traits.csv', index=False)
display(LC4.pivot_table(index=['trait', 'set'], columns='frac', values='MAE').round(3))
display(ST4[ST4.set == 'cv'].round(3))
print({k: f'{v[0]:+.3f} per doubling, predicted CV MAE at 420 berries {v[2]:.3f}' for k, v in FITS.items()})
