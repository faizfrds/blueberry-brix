"""Architecture sweep + learning curve analysis on the 329-berry folds.
CV = out-of-fold predictions on the 263 dev berries (each from the fold model that did not train on it).
Test = mean of the 5 fold models on the 66 test berries.
Paired bootstrap (2000 berry resamples): dMAE = MAE(model) - MAE(small CNN); negative = model better.
Also paired dR2, per-fold paired differences and Brix-only stats."""
import os, json, sys, numpy as np, pandas as pd
P = '/mnt/project-files/blueberry-cv/manuscript/kfold_80_20_329'
RUNS = '/home/user/work/runs'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/user/work/out'
os.makedirs(OUT, exist_ok=True)
TR = ['brix', 'weight', 'height', 'width']
B = 2000; rng = np.random.default_rng(0)

def load_runs(fmt):
    V, T = [], []
    for k in range(5):
        d = fmt.format(k=k, k1=k + 1)
        if not os.path.exists(f'{d}/pred_test.csv'): return None
        V.append(pd.read_csv(f'{d}/pred_val.csv')); T.append(pd.read_csv(f'{d}/pred_test.csv').set_index('berry').sort_index())
    oof = pd.concat(V).sort_values('berry').set_index('berry'); assert oof.index.is_unique and len(oof) == 263
    te = T[0].copy(); cols = [c for c in te.columns if not c.endswith('_true')]; te[cols] = sum(t[cols] for t in T) / 5
    return dict(cv=oof, test=te, folds=[v.set_index('berry') for v in V], tfolds=T)

MODELS = {'Small CNN (scratch)': (f'{P}/models/scnn_fold{{k1}}', 'smallcnn')}
for a, lab in [('vgg16_bn', 'VGG16-BN'), ('resnet18', 'ResNet-18'), ('efficientnet_b0', 'EfficientNet-B0'), ('googlenet', 'GoogLeNet'), ('alexnet', 'AlexNet')]:
    MODELS[f'{lab} (ImageNet, fine-tuned)'] = (f'{RUNS}/{a}_f{{k}}', a)
# VGG16-BN on these folds comes from the manuscript thread; accept its fold dirs if present
for cand in [f'{P}/models/vgg_fold{{k1}}', f'{P}/models/vgg16bn_fold{{k1}}']:
    if os.path.exists(cand.format(k1=1) + '/pred_test.csv'): MODELS['VGG16-BN (ImageNet, fine-tuned)'] = (cand, 'vgg16_bn')
D = {}; PARAMS = {}
for lab, (fmt, a) in MODELS.items():
    r = load_runs(fmt)
    if r is None: print('missing', lab); continue
    D[lab] = r
    pj = fmt.format(k=0, k1=1) + '/params.json'
    PARAMS[lab] = json.load(open(pj))['params'] if os.path.exists(pj) else None
PARAMS['Small CNN (scratch)'] = 1471141  # SmallCNN(width=1): 5 double-conv blocks + 5-output head
if 'VGG16-BN (ImageNet, fine-tuned)' in PARAMS and not PARAMS['VGG16-BN (ImageNet, fine-tuned)']: PARAMS['VGG16-BN (ImageNet, fine-tuned)'] = 14725701  # vgg16_bn features + 5-output head
REF = 'Small CNN (scratch)'

def met(p, t):
    e = p - t; return 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), np.abs(e).mean(), np.sqrt((e ** 2).mean())

rows, cmp = [], []
for s in ['cv', 'test']:
    idx = D[REF][s].index
    for tr in TR:
        t = D[REF][s].loc[idx, tr + '_true'].values.astype(float); ok = ~np.isnan(t); ii = idx[ok]; t = t[ok]; n = len(t)
        bs = [rng.integers(0, n, n) for _ in range(B)]
        Pp = {k: d[s].loc[ii, tr].values for k, d in D.items()}
        for k, p in Pp.items():
            r2, mae, rmse = met(p, t); boot = np.array([met(p[b], t[b]) for b in bs]); lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            rows.append(dict(set=s, trait=tr, model=k, n=n, R2=r2, R2_lo=lo[0], R2_hi=hi[0], MAE=mae, MAE_lo=lo[1], MAE_hi=hi[1], RMSE=rmse))
            if k != REF:
                d = np.abs(p - t) - np.abs(Pp[REF] - t); db = np.array([d[b].mean() for b in bs])
                r2b = np.array([met(p[b], t[b])[0] - met(Pp[REF][b], t[b])[0] for b in bs])
                cmp.append(dict(set=s, trait=tr, model=k, n=n, dMAE=d.mean(), dMAE_lo=np.percentile(db, 2.5), dMAE_hi=np.percentile(db, 97.5),
                                P_model_better=(db < 0).mean(), dR2=r2 - met(Pp[REF], t)[0], dR2_lo=np.percentile(r2b, 2.5), dR2_hi=np.percentile(r2b, 97.5)))
M = pd.DataFrame(rows); C = pd.DataFrame(cmp)
M.to_csv(f'{OUT}/arch_metrics.csv', index=False); C.to_csv(f'{OUT}/arch_paired_vs_smallcnn.csv', index=False)

# per-fold Brix MAE / R2 (CV fold = held-out fold; test = single fold model on 66)
pf = []
for k, d in D.items():
    for f in range(5):
        for s, x in [('cv_fold', d['folds'][f]), ('test_single', d['tfolds'][f])]:
            x = x.dropna(subset=['brix_true']); r2, mae, _ = met(x.brix.values, x.brix_true.values)
            pf.append(dict(model=k, fold=f + 1, set=s, R2=r2, MAE=mae))
PF = pd.DataFrame(pf); PF.to_csv(f'{OUT}/arch_per_fold_brix.csv', index=False)
W = PF[PF.set == 'cv_fold'].pivot(index='fold', columns='model', values='MAE')
wins = {k: int((W[k] < W[REF]).sum()) for k in W.columns if k != REF}

# learning curve
lc = []
for f in [0.25, 0.5, 0.75, 1.0]:
    fmt = f'{P}/models/scnn_fold{{k1}}' if f == 1.0 else f'{RUNS}/lc_scnn_{f}_f{{k}}'
    r = load_runs(fmt)
    if r is None: print('missing LC', f); continue
    ntr = []
    for k in range(5):
        sj = fmt.format(k=k, k1=k + 1) + '/split_used.json'
        ntr.append(len(json.load(open(sj))['train']) if os.path.exists(sj) else len(json.load(open(f'/home/user/work/fold{k}.json'))['train']))
    for s in ['cv', 'test']:
        x = r[s].dropna(subset=['brix_true']); t = x.brix_true.values; p = x.brix.values; n = len(t)
        bs = np.array([met(p[b], t[b])[:2] for b in [rng.integers(0, n, n) for _ in range(B)]])
        r2, mae, _ = met(p, t); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        fm = [met(v.dropna(subset=['brix_true']).brix.values, v.dropna(subset=['brix_true']).brix_true.values)[1] for v in (r['folds'] if s == 'cv' else r['tfolds'])]
        lc.append(dict(frac=f, n_train=float(np.mean(ntr)), set=s, R2=r2, R2_lo=lo[0], R2_hi=hi[0], MAE=mae, MAE_lo=lo[1], MAE_hi=hi[1], fold_MAE_mean=np.mean(fm), fold_MAE_sd=np.std(fm, ddof=1)))
    D[f'LC {f}'] = r
LC = pd.DataFrame(lc); LC.to_csv(f'{OUT}/learning_curve_brix.csv', index=False)
# paired dMAE between successive LC points (same berries)
lcp = []
fr = [f for f in [0.25, 0.5, 0.75, 1.0] if f'LC {f}' in D]
for s in ['cv', 'test']:
    for f0, f1 in zip(fr[:-1], fr[1:]):
        a0, a1 = D[f'LC {f0}'][s], D[f'LC {f1}'][s]; x = a0.join(a1[['brix']], rsuffix='_b').dropna(subset=['brix_true'])
        d = np.abs(x.brix_b - x.brix_true).values - np.abs(x.brix - x.brix_true).values; n = len(d)
        db = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
        lcp.append(dict(set=s, step=f'{int(f0*100)}%->{int(f1*100)}%', dMAE=d.mean(), lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5)))
LCP = pd.DataFrame(lcp); LCP.to_csv(f'{OUT}/learning_curve_paired_steps.csv', index=False)
json.dump(dict(params=PARAMS, cv_fold_wins_vs_smallcnn=wins), open(f'{OUT}/summary.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(M[M.trait == 'brix'].round(3).to_string()); print(C[C.trait == 'brix'].round(3).to_string()); print(W.round(3).to_string()); print(wins)
print(LC.round(3).to_string()); print(LCP.round(3).to_string()); print(PARAMS)
