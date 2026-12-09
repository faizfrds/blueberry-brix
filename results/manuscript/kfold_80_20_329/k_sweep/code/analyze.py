# Analyse the k-fold sweep: CV (out-of-fold) and held-out test metrics per k, and significance tests between k.
import json, os, sys, numpy as np, pandas as pd
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else '/home/user/kcv/runs'; OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/user/kcv/results'
os.makedirs(OUT, exist_ok=True)
lab = pd.read_csv('/home/user/kcv/data/labels_all.csv').set_index('berry')
TG = ['brix', 'weight', 'height', 'width']; WMASK = {18, 19, 28, 29}
T = lab[['brix', 'weight', 'height', 'sideA', 'sideB']].copy(); T['width'] = (T.sideA + T.sideB) / 2; T.loc[T.index.isin(WMASK), 'weight'] = np.nan
def met(p, trait):
    t = T.loc[p.index, trait].astype(float); ok = t.notna(); pp, tt = p[trait][ok], t[ok]
    return dict(mae=float((pp - tt).abs().mean()), r2=float(1 - ((pp - tt) ** 2).sum() / ((tt - tt.mean()) ** 2).sum()))
rows, oof_err, test_err, fold_rows = [], {}, {}, []
for k in range(2, 11):
    for s in range(10):
        d = f'{R}/k{k}_s{s}'
        if not os.path.isdir(d): continue
        if not all(os.path.exists(f'{d}/fold{f}/final.json') for f in range(k)): continue
        oof = pd.concat([pd.read_csv(f'{d}/fold{f}/pred_val.csv', index_col=0) for f in range(k)]).sort_index()
        tp = [pd.read_csv(f'{d}/fold{f}/pred_test.csv', index_col=0) for f in range(k)]
        ens = sum(tp) / k
        r = dict(k=k, seed=s, n_train=int(np.mean([json.load(open(f'{d}/fold{f}/final.json'))['n_train'] for f in range(k)])))
        for tr in TG:
            m = met(oof, tr); r[f'cv_{tr}_mae'], r[f'cv_{tr}_r2'] = m['mae'], m['r2']
            m = met(ens, tr); r[f'test_{tr}_mae'], r[f'test_{tr}_r2'] = m['mae'], m['r2']
        r['test_single_brix_mae'] = float(np.mean([met(p, 'brix')['mae'] for p in tp]))
        rows.append(r)
        oof_err[(k, s)] = (oof.brix - T.loc[oof.index, 'brix']).abs()
        test_err[(k, s)] = (ens.brix - T.loc[ens.index, 'brix']).abs()
        for f in range(k):
            v = pd.read_csv(f'{d}/fold{f}/pred_val.csv', index_col=0); fold_rows.append(dict(k=k, seed=s, fold=f, n_val=len(v), **{f'brix_{a}': b for a, b in met(v, 'brix').items()}))
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/per_k_seed.csv', index=False); pd.DataFrame(fold_rows).to_csv(f'{OUT}/per_fold.csv', index=False)
cols = [c for c in df.columns if c.startswith(('cv_', 'test_'))]
summ = df.groupby('k').agg(seeds=('seed', 'count'), n_train=('n_train', 'mean'), **{f'{c}_mean': (c, 'mean') for c in cols}, **{f'{c}_sd': (c, 'std') for c in cols})
summ.to_csv(f'{OUT}/summary_by_k.csv')
# berry-level significance: average abs error over the seeds available for every k
seeds = sorted(set.intersection(*[set(df[df.k == k].seed) for k in df.k.unique()]))
ks = sorted(df.k.unique()); res = dict(seeds_used=seeds, ks=[int(k) for k in ks])
rng = np.random.default_rng(0)
for name, E in [('cv', oof_err), ('test', test_err)]:
    M = pd.DataFrame({k: sum(E[(k, s)] for s in seeds) / len(seeds) for k in ks})  # berries x k
    fr = stats.friedmanchisquare(*[M[k].values for k in ks]) if len(ks) >= 3 else None
    mae = M.mean(); best = int(mae.idxmin())
    B = rng.integers(0, len(M), (5000, len(M)))
    pair = []
    for ref in sorted({best, 5}):
        for k in ks:
            if k == ref: continue
            dlt = (M[k] - M[ref]).values; bs = dlt[B].mean(1)
            w = stats.wilcoxon(M[k], M[ref]).pvalue
            pair.append(dict(ref=ref, k=int(k), dmae=float(dlt.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p_wilcoxon=float(w)))
    pr = pd.DataFrame(pair)
    for ref in pr.ref.unique():  # Holm within each reference
        idx = pr.index[pr.ref == ref]; p = pr.loc[idx, 'p_wilcoxon'].values; o = np.argsort(p); adj = np.empty_like(p); run = 0
        for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1, run)
        pr.loc[idx, 'p_holm'] = adj
    pr.to_csv(f'{OUT}/pairwise_{name}.csv', index=False)
    # trend with training-set size: Spearman of k vs per-berry mean error is weak; use Page-like slope via per-berry regression on log2(n_train)
    ntr = summ.loc[ks, 'n_train'].values; x = np.log2(ntr); sl = ((M.values - M.values.mean(1, keepdims=True)) @ (x - x.mean())) / ((x - x.mean()) ** 2).sum()
    bs = sl[B].mean(1)
    res[name] = dict(mae_by_k={int(k): round(float(v), 4) for k, v in mae.items()}, best_k=best,
                     friedman_chi2=float(fr.statistic) if fr else None, friedman_p=float(fr.pvalue) if fr else None,
                     slope_per_doubling_ntrain=float(sl.mean()), slope_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
# seed-level: repeated-measures across seeds (blocks) on CV Brix MAE
if len(seeds) >= 2:
    P = df[df.seed.isin(seeds)].pivot(index='seed', columns='k', values='cv_brix_mae')
    res['seed_level_friedman_p'] = float(stats.friedmanchisquare(*[P[k].values for k in ks]).pvalue) if len(seeds) >= 2 else None
fd = pd.DataFrame(fold_rows); f5 = fd[fd.k == 5]
res['single_80_20_split_brix_mae'] = dict(n=len(f5), mean=float(f5.brix_mae.mean()), sd=float(f5.brix_mae.std()), min=float(f5.brix_mae.min()), max=float(f5.brix_mae.max()),
                                          r2_sd=float(f5.brix_r2.std()), r2_min=float(f5.brix_r2.min()), r2_max=float(f5.brix_r2.max()))
json.dump(res, open(f'{OUT}/tests.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(summ[['seeds', 'n_train', 'cv_brix_mae_mean', 'cv_brix_mae_sd', 'cv_brix_r2_mean', 'test_brix_mae_mean', 'test_brix_r2_mean', 'cv_width_mae_mean', 'test_width_mae_mean']].round(3))
print(json.dumps(res, indent=1))
