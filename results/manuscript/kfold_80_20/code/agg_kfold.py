"""Aggregate 5-fold CV: out-of-fold predictions (each of the 224 dev berries predicted by the fold model that did not train on it,
checkpoint chosen on that same held-out fold) saved as *_val.csv; test predictions = mean of the 5 fold models -> *_test.csv.
Also per-fold metrics (mean +/- SD over folds)."""
import os,sys,json,numpy as np,pandas as pd
OUT='kf_preds'; os.makedirs(OUT,exist_ok=True)
SRC={'vgg':'runs/kfold/vgg_{k}/pred','smallcnn':'runs/kfold/scnn_{k}/pred','frozenvgg':'preds_kf/fold{k}/frozenvgg','rf':'preds_kf/fold{k}/rf','ridge':'preds_kf/fold{k}/ridge','mean':'preds_kf/fold{k}/mean'}
TR=['brix','weight','height','sideA','sideB','width']
def met(d,t):
    x=d[[t,t+'_true']].dropna(); e=x[t]-x[t+'_true']; return 1-(e**2).sum()/((x[t+'_true']-x[t+'_true'].mean())**2).sum(), e.abs().mean()
rows=[]
for m,p in SRC.items():
    if not all(os.path.exists(p.format(k=k)+'_val.csv') for k in range(5)): print('skip',m); continue
    V=[pd.read_csv(p.format(k=k)+'_val.csv') for k in range(5)]; T=[pd.read_csv(p.format(k=k)+'_test.csv').set_index('berry').sort_index() for k in range(5)]
    oof=pd.concat(V).sort_values('berry'); assert oof.berry.is_unique and len(oof)==224, m
    oof.to_csv(f'{OUT}/{m}_val.csv',index=False)
    te=T[0].copy(); te[TR]=sum(t[TR] for t in T)/5; te.reset_index().to_csv(f'{OUT}/{m}_test.csv',index=False)
    for k in range(5):
        for s,d in [('cv_fold',V[k]),('test_single',T[k])]:
            for t in TR: r2,mae=met(d,t); rows.append(dict(model=m,fold=k+1,set=s,trait=t,R2=r2,MAE=mae))
F=pd.DataFrame(rows); F.to_csv(f'{OUT}/per_fold_metrics.csv',index=False)
S=F.groupby(['model','set','trait']).agg(R2_mean=('R2','mean'),R2_sd=('R2','std'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std')).reset_index()
S.to_csv(f'{OUT}/per_fold_summary.csv',index=False); print(S[S.trait.isin(['brix','weight','height','width'])].round(3).to_string())
