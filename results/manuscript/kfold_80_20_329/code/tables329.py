import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M=pd.read_csv('final_metrics.csv'); P=pd.read_csv('final_paired.csv')
U={'brix':'°Brix','weight':'g','height':'mm','sideA':'mm','sideB':'mm','width':'mm'}
NM={'brix':'SSC','weight':'Fresh weight','height':'Height','sideA':'Side A diameter','sideB':'Side B diameter','width':'Width'}
SP={'test':'Test','val':'5-fold CV'}
fm=lambda x,d=2:(f'{x:.{d}f}' if round(x,d)!=0 else f'{0:.{d}f}').replace('-','−')
f=lambda v,lo,hi,d=2:f'{fm(v)} ({fm(lo)} to {fm(hi)})'
out=[]
# Table 1
v=M[M.model=='Small CNN (scratch, tuned)']; rows=[]
for s in ['test','val']:
    for t in U:
        r=v[(v.split==s)&(v.trait==t)].iloc[0]
        rows.append({'Set':SP[s],'Trait':f'{NM[t]} ({U[t]})','n':int(r.n),'R² (95% CI)':f(r.R2,r.R2_lo,r.R2_hi),'MAE (95% CI)':f(r.MAE,r.MAE_lo,r.MAE_hi),'RMSE (95% CI)':f(r.RMSE,r.RMSE_lo,r.RMSE_hi)})
T1=pd.DataFrame(rows); T1.to_csv('table1_smallcnn_performance.csv',index=False)
out+=['## Table 1. Small CNN trained from scratch (tuned), per-fruit performance','',T1.to_markdown(index=False),'',
'95% CIs from 2,000 bootstrap resamples of fruit. 329 fruit, 80/20 split with 5-fold cross-validation (kfold_329.json). Test: 66 fruit never used for training, model selection or hyperparameter search, predicted by the mean of the 5 fold models. 5-fold CV: out-of-fold predictions for the 263 development fruit; each fold model chose its checkpoint on its own held-out fold, and folds 1–2 were also used for the hyperparameter search, so CV metrics are slightly optimistic. Missing n: weights of 18, 19 (test) and 28, 29 (development) masked as suspected transpositions; 257 side B, 293 and 294 height masked as implausible.','']
# Table 2: baselines
order=list(dict.fromkeys(M.model))
rows=[]
for s in ['test','val']:
    for mdl in order:
        r={'Set':SP[s],'Model':mdl}
        for t in ['brix','weight','height','width']:
            x=M[(M.split==s)&(M.model==mdl)&(M.trait==t)].iloc[0]
            r[f'{NM[t]} R²']=fm(x.R2); r[f'{NM[t]} MAE']=fm(x.MAE); r[f'{NM[t]} RMSE']=fm(x.RMSE)
        rows.append(r)
T2=pd.DataFrame(rows); T2.to_csv('table2_baseline_comparison.csv',index=False)
M.round(4).to_csv('tableS1_all_models_all_traits_with_CI.csv',index=False)
out+=['## Table 2. Small CNN vs baseline models (same folds and test set)','',T2.to_markdown(index=False),'','Units: SSC °Brix, weight g, height and width mm. Full table with CIs for all six traits: tableS1_all_models_all_traits_with_CI.csv.','']
# Table 3: paired
Q=P[P.trait.isin(['brix','weight','height','width'])].copy()
Q['ΔMAE baseline − small CNN (95% CI)']=[f(a,b,c) for a,b,c in zip(Q.dMAE,Q.dMAE_lo,Q.dMAE_hi)]
Q['P(small CNN lower MAE)']=Q.p_ref_better.map(lambda x:f'{x:.3f}'); Q['Set']=Q.split.map(SP); Q['Trait']=Q.trait.map(NM)
T3=Q[['Set','Trait','model','ΔMAE baseline − small CNN (95% CI)','P(small CNN lower MAE)']].rename(columns={'model':'Baseline'})
T3.to_csv('table3_paired_bootstrap.csv',index=False)
out+=['## Table 3. Paired bootstrap: MAE difference (baseline − small CNN)','',T3.to_markdown(index=False),'','Positive ΔMAE = small CNN more accurate. A CI excluding 0 indicates a clear difference.','']
open('results_tables.md','w').write('# Results tables\n\n'+'\n'.join(out))
# Figure: test MAE per model per trait with CI (dot plot)
fig,ax=plt.subplots(1,4,figsize=(10,3.7),constrained_layout=True,sharey=True)
mods=order[::-1]
for i,t in enumerate(['brix','weight','height','width']):
    for s,c,dy in [('test','#257de0',-0.13),('val','#f47230',0.13)]:
        x=M[(M.split==s)&(M.trait==t)].set_index('model').loc[mods]
        y=np.arange(len(mods))+dy
        ax[i].errorbar(x.MAE,y,xerr=[x.MAE-x.MAE_lo,x.MAE_hi-x.MAE],fmt='o' if s=='test' else 's',ms=5,c=c,ecolor=c,elinewidth=1.2,capsize=0,label=SP[s])
    ax[i].set_title(NM[t],loc='left',fontsize=10,fontweight='bold'); ax[i].set_xlabel(f'MAE ({U[t]})'); ax[i].set_xlim(left=0)
    ax[i].spines[['top','right']].set_visible(False); ax[i].grid(axis='x',color='#e5e5e5',lw=.6); ax[i].set_axisbelow(True)
ax[0].set_yticks(range(len(mods))); ax[0].set_yticklabels(mods,fontsize=8); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=8,loc='outside upper right',ncol=2)
for e in ['png','pdf']: fig.savefig(f'fig/fig_baseline_comparison_mae.{e}',dpi=300)
print(open('results_tables.md').read())
