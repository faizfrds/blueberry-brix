import pandas as pd,numpy as np
from sklearn.metrics import r2_score
C=['c0_base','c1_lr3e-3','c2_wbrix4','c3_reg']; T=['brix','weight','height','width']
P={c:pd.concat([pd.read_csv(f'runs/search/{c}_f{k}/pred_val.csv') for k in (0,1)]).set_index('berry') for c in C}
rng=np.random.default_rng(0)
for c in C:
    d=P[c]; r={}
    for t in T:
        m=~d[t+'_true'].isna(); r[t]=r2_score(d[t+'_true'][m],d[t][m])
    S=2*(1-r['brix'])+sum(1-r[t] for t in T[1:])
    mae=(d.brix-d.brix_true).abs()
    e0=(P['c0_base'].brix-P['c0_base'].brix_true).abs().loc[d.index]
    dm=mae-e0; bs=[dm.sample(len(dm),replace=True,random_state=i).mean() for i in range(2000)]
    print(f"{c:10s} n={len(d)} brixR2={r['brix']:.3f} brixMAE={mae.mean():.3f} dMAE_vs_c0={dm.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] w={r['weight']:.3f} h={r['height']:.3f} wd={r['width']:.3f} S={S:.3f}")
