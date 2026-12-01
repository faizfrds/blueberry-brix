"""80/20 train/test split with 5-fold CV inside the training 80%.
Test = the same 56 berries as the original 70/10/20 split (retrain-280/split.json), so results stay comparable with the audited test set.
The 224 remaining berries (old train + val) are sorted by (batch, Brix), cut into blocks of 5 consecutive berries, and each block's berries are
randomly assigned to folds 0-4 (seed 0): folds are stratified by harvest batch and Brix. Writes kfold.json and fold{k}.json (train/val/test)."""
import json,numpy as np,pandas as pd
old=json.load(open('split.json')); test=sorted(old['test']); dev=sorted(old['train']+old['val'])
l=pd.read_csv('labels_all.csv').set_index('berry'); d=l.loc[dev].reset_index().sort_values(['batch','brix','berry']).reset_index(drop=True)
rng=np.random.default_rng(0); fold={}
for i in range(0,len(d),5):
    b=d.berry.values[i:i+5]; f=rng.permutation(5)[:len(b)]
    for x,k in zip(b,f): fold[int(x)]=int(k)
json.dump({'test':test,'folds':{k:sorted(b for b,f in fold.items() if f==k) for k in range(5)}},open('kfold.json','w'))
for k in range(5):
    va=sorted(b for b,f in fold.items() if f==k); tr=sorted(b for b,f in fold.items() if f!=k)
    json.dump({'train':tr,'val':va,'test':test},open(f'fold{k}.json','w'))
    x=l.loc[va]; print(k,len(tr),len(va),round(x.brix.mean(),2),round(x.brix.std(),2),round(x.width.mean(),2),dict(x.batch.value_counts()))
t=l.loc[test]; print('test',len(test),round(t.brix.mean(),2),round(t.brix.std(),2)); print('dev',len(dev))
