"""Berry-level R2/MAE/RMSE with 95% bootstrap CIs (2000 berry resamples) for every model x split x trait,
plus paired bootstrap of the MAE difference (baseline - VGG16-BN)."""
import sys,json,numpy as np,pandas as pd
TR=['brix','weight','height','sideA','sideB','width']
MODELS=json.loads(sys.argv[1]); OUT=sys.argv[2]   # {"label": "path_prefix"} -> prefix_{split}.csv
rng=np.random.default_rng(0); B=2000
def m(p,t): e=p-t; return 1-(e**2).sum()/((t-t.mean())**2).sum(), np.abs(e).mean(), np.sqrt((e**2).mean())
rows=[]; cmp=[]
for s in ['val','test']:
    D={k:pd.read_csv(f'{v}_{s}.csv').set_index('berry') for k,v in MODELS.items()}
    ref=list(MODELS)[0]; idx=D[ref].index
    for tr in TR:
        t=D[ref].loc[idx,tr+'_true'].values; ok=~np.isnan(t); ii=idx[ok]; t=t[ok]; n=len(t)
        bs=[rng.integers(0,n,n) for _ in range(B)]
        P={k:d.loc[ii,tr].values for k,d in D.items()}
        for k,p in P.items():
            r2,mae,rmse=m(p,t); boot=np.array([m(p[b],t[b]) for b in bs])
            lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
            rows.append(dict(split=s,trait=tr,model=k,n=n,R2=r2,R2_lo=lo[0],R2_hi=hi[0],MAE=mae,MAE_lo=lo[1],MAE_hi=hi[1],RMSE=rmse,RMSE_lo=lo[2],RMSE_hi=hi[2]))
            if k!=ref:
                d=np.abs(p-t)-np.abs(P[ref]-t); db=np.array([d[b].mean() for b in bs])
                cmp.append(dict(split=s,trait=tr,model=k,dMAE=d.mean(),dMAE_lo=np.percentile(db,2.5),dMAE_hi=np.percentile(db,97.5),p_ref_better=(db>0).mean()))
pd.DataFrame(rows).to_csv(f'{OUT}_metrics.csv',index=False); pd.DataFrame(cmp).to_csv(f'{OUT}_paired.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string())
