import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
R=sys.argv[1]; d=pd.read_csv(f'{R}/per_k_seed.csv'); s=d.groupby('k').agg(cv=('cv_brix_mae','mean'),te=('test_brix_mae','mean'),n=('n_train','mean')).reset_index()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(6,3.8))
for col,mcol,c,lab in [('cv','cv_brix_mae','#257de0','5-fold-style CV (out-of-fold, 263 berries)'),('te','test_brix_mae','#f47230','Held-out test, fold ensemble (66 berries)')]:
    ax.plot(s.k,s[col],color=c,lw=2,marker='o',ms=8,mec='white',mew=2,zorder=3)
    ax.scatter(d.k,d[mcol],color=c,s=14,alpha=.45,zorder=2,lw=0)
lab={'cv':'CV (263 dev berries)','te':'Test ensemble (66 berries)'}
ax.text(10.15,s.cv.iloc[-1]+0.004,lab['cv'],color='#333',va='center',fontsize=9); ax.text(10.15,s.te.iloc[-1]-0.004,lab['te'],color='#333',va='center',fontsize=9)
ax.set_xticks(s.k); ax.set_xticklabels([f'{k}\n({n:.0f})' for k,n in zip(s.k,s.n)])
ax.set_xlabel('k  (training berries per fold model)'); ax.set_ylabel('SSC MAE (°Brix)')
ax.grid(axis='y',color='#e6e6e6',lw=.8); ax.set_axisbelow(True); ax.set_xlim(1.6,12.6)
ax.set_title('Small CNN: SSC error vs number of CV folds (lines = mean of 2 splits, dots = each split)',fontsize=9,loc='left',color='#333')
fig.tight_layout(); fig.savefig(f'{R}/fig_k_sweep_brix_mae.png',dpi=200); fig.savefig(f'{R}/fig_k_sweep_brix_mae.pdf')
