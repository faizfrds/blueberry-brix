"""75/20/5 berry-level split, stratified by harvest batch and Brix: sort by (batch, Brix), cut into 14 blocks of 20
consecutive berries, and within each block randomly assign 15 train / 4 validation / 1 test (seed 0)."""
import json,numpy as np,pandas as pd
l=pd.read_csv('labels_all.csv').sort_values(['batch','brix','berry']).reset_index(drop=True)
rng=np.random.default_rng(0); sp={'train':[],'val':[],'test':[]}
for i in range(0,len(l),20):
    b=l.berry.values[i:i+20]; lab=np.array(['train']*15+['val']*4+['test']); rng.shuffle(lab)
    for x,k in zip(b,lab): sp[k].append(int(x))
sp={k:sorted(v) for k,v in sp.items()}; json.dump(sp,open('split_75_20_5.json','w'))
for k,v in sp.items(): d=l[l.berry.isin(v)]; print(k,len(v),d.brix.mean().round(2),d.brix.std().round(2),d.width.mean().round(2),dict(d.batch.value_counts()))
print('test',sp['test'])
