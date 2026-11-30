import json,glob,numpy as np,pandas as pd
W='/mnt/project-files/blueberry-cv'
df=pd.read_csv(f'{W}/dataset.csv'); bx=df.groupby('berry').brix.first()
def met(y,p):
    y,p=np.array(y),np.array(p); e=p-y
    return dict(n=len(y),R2=1-(e**2).sum()/((y-y.mean())**2).sum(),MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),r=np.corrcoef(y,p)[0,1])
rows=[]
for f in sorted(glob.glob(f'{W}/pretrained/runs/*vgg16_bn*/log.jsonl')):
    last=[json.loads(l) for l in open(f)][-1]; run=f.split('/')[-2]
    for s in ['test','val']:
        for b,v in last[s]['pred'].items(): rows.append(dict(run=run,set=s,berry=int(b),pred=v[3],true=bx[int(b)]))
P=pd.DataFrame(rows); P.to_csv('preds.csv',index=False)
for run,g in P.groupby('run'):
    for s,h in g.groupby('set'): print(run,s,{k:round(v,3) for k,v in met(h.true,h.pred).items()})
    print(run,'test+val',{k:round(v,3) for k,v in met(g.true,g.pred).items()})
for s,h in P.groupby('set'): print('POOLED',s,{k:round(v,3) for k,v in met(h.true,h.pred).items()})
print('POOLED all',{k:round(v,3) for k,v in met(P.true,P.pred).items()})
print('brix sd all berries',bx.std(), 'n berries', len(bx))
