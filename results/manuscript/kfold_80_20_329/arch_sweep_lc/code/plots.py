import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = sys.argv[1]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
C = pd.read_csv(f'{O}/arch_paired_vs_smallcnn.csv'); C = C[C.trait == 'brix']
M = pd.read_csv(f'{O}/arch_metrics.csv'); M = M[M.trait == 'brix']
S = json.load(open(f'{O}/summary.json'))['params']
short = lambda m: m.split(' (')[0]
models = [m for m in M.model.unique()]
# Fig A: paired dMAE forest plot (network - small CNN), CV and test
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
others = [m for m in models if not m.startswith('Small')]
others = sorted(others, key=lambda m: S.get(m) or 0)
y = np.arange(len(others))
for a, s, t in zip(ax, ['cv', 'test'], ['5-fold CV (n = 263)', 'Test (n = 66)']):
    d = C[C.set == s].set_index('model').loc[others]
    a.axvspan(-0.05, 0.05, color='0.92', zorder=0)
    a.axvline(0, color='0.4', lw=0.8)
    a.errorbar(d.dMAE, y, xerr=[d.dMAE - d.dMAE_lo, d.dMAE_hi - d.dMAE], fmt='o', color='#2a6fdb', ms=4, capsize=2, lw=1.2)
    a.set_title(t); a.set_xlabel('ΔMAE vs small CNN (°Brix)\n← network better    small CNN better →')
    a.set_xlim(-0.15, 0.15)
ax[0].set_yticks(y); ax[0].set_yticklabels([f'{short(m)} ({S[m]/1e6:.1f}M)' for m in others])
fig.tight_layout(); fig.savefig(f'{O}/fig_arch_paired_dmae.png', dpi=200); fig.savefig(f'{O}/fig_arch_paired_dmae.pdf')
# Fig B: CV and test MAE vs parameter count
fig, ax = plt.subplots(figsize=(4.2, 3))
for s, mk, col in [('cv', 'o', '#2a6fdb'), ('test', 's', '#e07b28')]:
    d = M[M.set == s].set_index('model').loc[models]
    x = [S[m] / 1e6 * (1.06 if s == 'test' else 0.94) for m in models]
    ax.errorbar(x, d.MAE, yerr=[d.MAE - d.MAE_lo, d.MAE_hi - d.MAE], fmt=mk, color=col, ms=4, capsize=2, lw=0.8, label='5-fold CV' if s == 'cv' else 'Test')
    if s == 'cv':
        for xi, m, v in zip(x, models, d.MAE): ax.annotate(short(m), (xi, v), textcoords='offset points', xytext=(4, -10), fontsize=7)
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20])); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.set_xlim(1, 22); ax.set_xlabel('Parameters (millions, log scale)'); ax.set_ylabel('SSC MAE (°Brix)'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{O}/fig_arch_mae_vs_params.png', dpi=200); fig.savefig(f'{O}/fig_arch_mae_vs_params.pdf')
# Fig C: learning curve
L = pd.read_csv(f'{O}/learning_curve_brix.csv')
fig, ax = plt.subplots(figsize=(4.2, 3))
for s, mk, col, lab in [('cv', 'o', '#2a6fdb', '5-fold CV (n = 263)'), ('test', 's', '#e07b28', 'Test (n = 66)')]:
    d = L[L.set == s].sort_values('n_train')
    ax.errorbar(d.n_train, d.MAE, yerr=[d.MAE - d.MAE_lo, d.MAE_hi - d.MAE], fmt=mk + '-', color=col, ms=4, capsize=2, lw=1, label=lab)
d = L[L.set == 'cv'].sort_values('n_train'); b, a0 = np.polyfit(np.log2(d.n_train), d.MAE, 1)
xx = np.linspace(50, 420, 50); ax.plot(xx, a0 + b * np.log2(xx), ':', color='#2a6fdb', lw=0.9, label=f'log fit, CV ({b:+.3f} °Brix per doubling)')
vg = M[(M.set == 'cv') & M.model.str.startswith('VGG')]
if len(vg): ax.axhline(vg.MAE.iloc[0], color='0.5', lw=0.8, ls='--'); ax.text(415, vg.MAE.iloc[0] - 0.006, 'VGG16-BN, CV, all data', ha='right', va='top', fontsize=7, color='0.4')
json.dump(dict(slope_per_doubling=b, intercept=a0, pred_420=a0 + b * np.log2(420)), open(f'{O}/learning_curve_logfit.json', 'w'), indent=1)
ax.set_xlabel('Training berries per fold model'); ax.set_ylabel('SSC MAE (°Brix)'); ax.legend(frameon=False, fontsize=7, loc='upper right')
fig.tight_layout(); fig.savefig(f'{O}/fig_learning_curve_brix.png', dpi=200); fig.savefig(f'{O}/fig_learning_curve_brix.pdf')
print('plots ok')
