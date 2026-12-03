"""80/20 split with 5-fold CV for the 329-berry dataset (280 + new batch 251-300, minus 287).
Old 280 berries keep their previous assignment (same 56 test berries, same folds) so results stay comparable.
New batch: sorted by Brix, cut into blocks of 5; in each block 1 berry goes to test and the rest to development (seed 0).
New development berries are then sorted by Brix, cut into blocks of 5, and each block spread over folds 0-4 at random."""
import json,numpy as np,pandas as pd
old=json.load(open('kfold_280.json')); l=pd.read_csv('labels_all.csv').set_index('berry')
new=l[l.batch=='8_10_Brix_251'].sort_values(['brix']).index.values; rng=np.random.default_rng(0)
test_new=[];dev_new=[]
for i in range(0,len(new),5):
    b=list(new[i:i+5]); j=rng.integers(len(b)); test_new.append(int(b[j])); dev_new+= [int(x) for k,x in enumerate(b) if k!=j]
dev_new=sorted(dev_new,key=lambda b:l.loc[b,'brix']); folds={int(k):list(v) for k,v in old['folds'].items()}
for i in range(0,len(dev_new),5):
    b=dev_new[i:i+5]; f=rng.permutation(5)[:len(b)]
    for x,k in zip(b,f): folds[int(k)].append(int(x))
test=sorted(old['test']+test_new); folds={k:sorted(v) for k,v in folds.items()}
json.dump({'test':test,'folds':folds,'test_new':sorted(test_new)},open('kfold.json','w'))
allf=sum(folds.values(),[]); assert len(set(allf))==len(allf) and not set(allf)&set(test) and len(allf)+len(test)==len(l)
for k in range(5):
    va=folds[k]; tr=sorted(b for kk in range(5) if kk!=k for b in folds[kk])
    json.dump({'train':tr,'val':va,'test':test},open(f'fold{k}.json','w')); x=l.loc[va]; print(k,len(tr),len(va),round(x.brix.mean(),2),round(x.brix.std(),2))
t=l.loc[test]; print('test',len(test),round(t.brix.mean(),2),round(t.brix.std(),2),'new in test',sorted(test_new)); print('dev',len(allf))
