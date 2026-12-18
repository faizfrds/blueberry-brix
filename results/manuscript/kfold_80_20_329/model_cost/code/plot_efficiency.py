"""Accuracy vs computational cost (manuscript Fig. 9 / revision 2026-12-18).

Two panels, log x-axes:  (A) model size on disk (MB) vs test SSC MAE,  (B) per-berry prediction time (s) vs test SSC MAE.

Main figure: the five-fold ensemble, i.e. exactly what produced the reported test MAE (mean of the 5 fold models).
Supplementary figure: one fold model (test MAE averaged over the 5 single fold models, cost of one model).

Inputs (paths relative to the kfold_80_20_329 package):
  model_cost/model_cost.csv            single-model size and feature-baseline timings (bench_models.py)
  model_cost/ensemble_timing.csv       per-berry time, single model vs 5-fold ensemble, CNNs (bench_ensemble.py)
  arch_sweep_lc/arch_metrics.csv, tables/final_metrics.csv     ensemble test MAE
  predictions/per_fold_metrics.csv, arch_sweep_lc/runs/*_f*/pred_test.csv    single-model test MAE
Writes efficiency_summary.csv (all numbers behind both figures) and the figures.

Usage: python plot_efficiency.py [output_dir]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PKG = Path(__file__).resolve().parents[2]
MC = PKG / 'model_cost'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'figures' / 'revision_2026_12'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444', 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})

# ---------------------------------------------------------------- numbers
cost = pd.read_csv(MC / 'model_cost.csv').set_index('model')
ens = pd.read_csv(MC / 'ensemble_timing.csv').set_index('model')
arch = pd.read_csv(PKG / 'arch_sweep_lc' / 'arch_metrics.csv')
fm = pd.read_csv(PKG / 'tables' / 'final_metrics.csv')
pf = pd.read_csv(PKG / 'predictions' / 'per_fold_metrics.csv')

def ens_mae(src, name):
    d = src[(src.iloc[:, 0] == 'test') & (src.trait == 'brix') & (src.model == name)]
    return float(d.MAE.iloc[0])

def single_mae_pf(key):
    d = pf[(pf.model == key) & (pf.set == 'test_single') & (pf.trait == 'brix')].MAE
    return d.mean(), d.std(ddof=1)

def single_mae_runs(prefix):
    m = []
    for k in range(5):
        d = pd.read_csv(PKG / 'arch_sweep_lc' / 'runs' / f'{prefix}_f{k}' / 'pred_test.csv').dropna(subset=['brix_true'])
        m.append((d.brix - d.brix_true).abs().mean())
    return np.mean(m), np.std(m, ddof=1)

RIDGE_PRED_S = cost.loc['Colour/size features + ridge', 'cpu4_forward_ms'] / 1e3      # predict only, 5 traits
RF_PRED_S = cost.loc['Colour/size features + random forest', 'cpu4_forward_ms'] / 1e3

rows = []
# name, group, cost row, ensemble-timing row, ensemble MAE source, single MAE
nets = [('Small CNN', 'scratch', 'Small CNN (from scratch)', 'Small CNN', (fm, 'Small CNN (scratch, tuned)'), single_mae_pf('smallcnn')),
        ('AlexNet', 'pretrained', 'AlexNet (fine-tuned)', 'AlexNet', (arch, 'AlexNet (ImageNet, fine-tuned)'), single_mae_runs('alexnet')),
        ('EfficientNet-B0', 'pretrained', 'EfficientNet-B0 (fine-tuned)', 'EfficientNet-B0', (arch, 'EfficientNet-B0 (ImageNet, fine-tuned)'), single_mae_runs('efficientnet_b0')),
        ('GoogLeNet', 'pretrained', 'GoogLeNet (fine-tuned)', 'GoogLeNet', (arch, 'GoogLeNet (ImageNet, fine-tuned)'), single_mae_runs('googlenet')),
        ('ResNet-18', 'pretrained', 'ResNet-18 (fine-tuned)', 'ResNet-18', (arch, 'ResNet-18 (ImageNet, fine-tuned)'), single_mae_runs('resnet18')),
        ('VGG16-BN', 'pretrained', 'VGG16-BN (fine-tuned)', 'VGG16-BN', (fm, 'VGG16-BN (fine-tuned)'), single_mae_pf('vgg'))]
for nm, grp, crow, erow, (src, sname), (smae, ssd) in nets:
    size1 = cost.loc[crow, 'size_MB']
    rows.append(dict(model=nm, group=grp, params_M=cost.loc[crow, 'params_M'],
                     single_size_MB=size1, ensemble_size_MB=round(5 * size1, 1),
                     single_time_s_4thr=ens.loc[erow, 'single_cpu4_s'], ensemble_time_s_4thr=ens.loc[erow, 'ensemble5_cpu4_s'],
                     single_time_s_1thr=ens.loc[erow, 'single_cpu1_s'], ensemble_time_s_1thr=ens.loc[erow, 'ensemble5_cpu1_s'],
                     test_ssc_mae_ensemble=round(ens_mae(src, sname), 3), test_ssc_mae_single_mean=round(smae, 3), test_ssc_mae_single_sd=round(ssd, 3),
                     note=''))
# frozen VGG16-BN + ridge: one shared frozen backbone, 5 fold ridges -> ensemble ~ one backbone pass
vgg = ens.loc['VGG16-BN']; fz = cost.loc['Frozen VGG16-BN features + ridge']
ridge_mb = fz.size_MB - cost.loc['VGG16-BN (fine-tuned)', 'size_MB']
s, sd = single_mae_pf('frozenvgg')
rows.append(dict(model='Frozen VGG16-BN + ridge', group='baseline', params_M=fz.params_M, single_size_MB=fz.size_MB,
                 ensemble_size_MB=round(fz.size_MB + 4 * max(ridge_mb, 0.01), 1),
                 single_time_s_4thr=vgg.single_cpu4_s, ensemble_time_s_4thr=vgg.single_cpu4_s,
                 single_time_s_1thr=vgg.single_cpu1_s, ensemble_time_s_1thr=vgg.single_cpu1_s,
                 test_ssc_mae_ensemble=round(ens_mae(fm, 'Frozen VGG16-BN + ridge'), 3), test_ssc_mae_single_mean=round(s, 3), test_ssc_mae_single_sd=round(sd, 3),
                 note='backbone frozen and shared by the 5 fold ridges; time = one VGG16-BN pass (ridge < 1 ms)'))
for key, nm, crow, pred_s in [('rf', 'Colour features + RF', 'Colour/size features + random forest', RF_PRED_S),
                              ('ridge', 'Colour features + ridge', 'Colour/size features + ridge', RIDGE_PRED_S)]:
    c = cost.loc[crow]; s, sd = single_mae_pf(key); t1 = c.cpu4_per_berry_ms / 1e3
    rows.append(dict(model=nm, group='baseline', params_M=c.params_M, single_size_MB=c.size_MB, ensemble_size_MB=round(5 * c.size_MB, 2),
                     single_time_s_4thr=round(t1, 3), ensemble_time_s_4thr=round(t1 + 4 * pred_s, 3),
                     single_time_s_1thr=round(t1, 3), ensemble_time_s_1thr=round(t1 + 4 * pred_s, 3),
                     test_ssc_mae_ensemble=round(ens_mae(fm, 'Features + random forest' if key == 'rf' else 'Features + ridge'), 3),
                     test_ssc_mae_single_mean=round(s, 3), test_ssc_mae_single_sd=round(sd, 3),
                     note='feature extraction (single-threaded, ~1 s per fruit) done once; + 4 extra predicts for the ensemble'))
S = pd.DataFrame(rows)
S.to_csv(MC / 'efficiency_summary.csv', index=False)
print(S.to_string(index=False))
TRAIN_MEAN = ens_mae(fm, 'Training mean')

# ---------------------------------------------------------------- figure
STY = {'scratch': dict(c='#d9622b', m='o', s=70), 'pretrained': dict(c='#2f6fae', m='o', s=42), 'baseline': dict(c='#8a8a8a', m='D', s=34)}
# label positions in data coordinates (x, y, ha) per figure kind and panel, with thin leader lines
LBL = {('ensemble', 0): {'Small CNN': (17, .832, 'right'), 'AlexNet': (40, .865, 'right'), 'EfficientNet-B0': (110, .868, 'left'),
                         'GoogLeNet': (700, .842, 'left'), 'ResNet-18': (700, .812, 'left'), 'VGG16-BN': (700, .827, 'left'),
                         'Frozen VGG16-BN + ridge': (35, .908, 'right'), 'Colour features + RF': (200, .908, 'left'),
                         'Colour features + ridge': (.09, .99, 'left')},
       ('ensemble', 1): {'Small CNN': (3.2, .853, 'left'), 'AlexNet': (.25, .866, 'center'), 'EfficientNet-B0': (1.0, .874, 'center'),
                         'GoogLeNet': (2.6, .815, 'left'), 'ResNet-18': (.62, .812, 'right'), 'VGG16-BN': (8.5, .842, 'center'),
                         'Frozen VGG16-BN + ridge': (1.3, .912, 'right'), 'Colour features + RF': (2.3, .912, 'left'),
                         'Colour features + ridge': (1.35, .99, 'left')},
       ('single', 0): {'Small CNN': (2.2, .885, 'right'), 'AlexNet': (3.0, .846, 'right'), 'EfficientNet-B0': (40, .874, 'left'),
                       'GoogLeNet': (160, .857, 'left'), 'ResNet-18': (160, .828, 'left'), 'VGG16-BN': (160, .843, 'left'),
                       'Frozen VGG16-BN + ridge': (150, .928, 'left'), 'Colour features + RF': (9, .928, 'right'),
                       'Colour features + ridge': (.025, .99, 'left')},
       ('single', 1): {'Small CNN': (.9, .886, 'left'), 'AlexNet': (.05, .869, 'center'), 'EfficientNet-B0': (.22, .882, 'center'),
                       'GoogLeNet': (.55, .834, 'left'), 'ResNet-18': (.1, .82, 'right'), 'VGG16-BN': (3.2, .862, 'left'),
                       'Frozen VGG16-BN + ridge': (3.0, .928, 'left'), 'Colour features + RF': (.6, .928, 'right'),
                       'Colour features + ridge': (1.4, .99, 'left')}}
STY = {'scratch': dict(c='#d9622b', s=80), 'pretrained': dict(c='#2f6fae', s=46), 'baseline': dict(c='#8a8a8a', s=40)}
MARK = {'Frozen VGG16-BN + ridge': 's', 'Colour features + RF': 'v', 'Colour features + ridge': 'D'}


def draw(kind, stem, ylab, title=None):
    mae = S[f'test_ssc_mae_{"ensemble" if kind == "ensemble" else "single_mean"}']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), layout='constrained', sharey=True)
    for p, (ax, (col, xl), L) in enumerate(zip(axs, [(f'{kind}_size_MB', 'Model size on disk (MB)'),
                                                     (f'{kind}_time_s_4thr', 'Prediction time per fruit (s)')], 'AB')):
        x = S[col]
        if kind == 'single':
            ax.errorbar(x, mae, yerr=S.test_ssc_mae_single_sd, fmt='none', ecolor='#bbb', elinewidth=.8, zorder=2)
        for i, r in S.iterrows():
            st = STY[r.group]
            ax.scatter(x[i], mae[i], s=st['s'], marker=MARK.get(r.model, 'o'), c=st['c'], edgecolors='white', linewidths=.7, zorder=3)
            lx, ly, ha = LBL[(kind, p)][r.model]
            ax.annotate(r.model, (x[i], mae[i]), xytext=(lx, ly), textcoords='data', fontsize=8, ha=ha, va='center',
                        color='#222' if r.group != 'baseline' else '#555', weight='bold' if r.group == 'scratch' else 'normal',
                        arrowprops=dict(arrowstyle='-', color='#aaa', lw=.6, shrinkA=1, shrinkB=4))
        ax.set_xscale('log'); ax.set_xlabel(xl)
        ax.set_title(L, loc='left', fontsize=11, fontweight='bold')
        ax.grid(color='#ececec', lw=.6, which='major'); ax.set_axisbelow(True)
    axs[0].set_ylabel(ylab)
    axs[0].set_xlim(.025, 4000) if kind == 'ensemble' else axs[0].set_xlim(.005, 2000)
    axs[1].set_xlim(.12, 25) if kind == 'ensemble' else axs[1].set_xlim(.03, 15)
    axs[0].set_ylim(mae.min() - .025, mae.max() + .02)
    h = [Line2D([], [], ls='', marker='o', mfc=STY['scratch']['c'], mec='white', ms=8, label='Trained from scratch'),
         Line2D([], [], ls='', marker='o', mfc=STY['pretrained']['c'], mec='white', ms=7, label='ImageNet-pretrained, fine-tuned'),
         Line2D([], [], ls='', marker='D', mfc=STY['baseline']['c'], mec='white', ms=6, label='Baselines without fine-tuning')]
    fig.legend(handles=h, loc='outside upper center', ncol=3, frameon=False, fontsize=8.5)
    if title: fig.suptitle(title, x=0.01, ha='left', fontsize=9.5, color='#333')
    for e in ('png', 'pdf', 'svg'): fig.savefig(OUT / f'{stem}.{e}', dpi=300)
    plt.close(fig)


draw('ensemble', 'fig_efficiency_ensemble', 'Test SSC MAE (°Brix)')
draw('single', 'fig_efficiency_single_model', 'Test SSC MAE (°Brix), single fold model', None)
print('training-mean test SSC MAE', round(TRAIN_MEAN, 3))
