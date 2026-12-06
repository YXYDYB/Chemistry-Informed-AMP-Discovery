"""Reproduce reported evaluation figures and verify metrics from public aggregates."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
KEY = ['model', 'protocol', 'split']
MIC = ['MIC50', 'MIC16', 'MIC8', 'MIC4']
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'mcc']
COLORS = ['#6CBAB4', '#3C9698', '#619FB9', '#386B85']
plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def calculate(tn, fp, fn, tp):
    n = tn + fp + fn + tp
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {'accuracy': (tp+tn)/n, 'precision': tp/(tp+fp) if tp+fp else 0,
            'recall': tp/(tp+fn), 'specificity': tn/(tn+fp),
            'f1': 2*tp/(2*tp+fp+fn), 'mcc': (tp*tn-fp*fn)/denominator if denominator else 0,
            'balanced_accuracy': (tp/(tp+fn)+tn/(tn+fp))/2}

def verify():
    m = pd.read_csv(ROOT/'results/metrics.csv')
    roc = pd.read_csv(ROOT/'results/roc_coordinates.csv')
    pr = pd.read_csv(ROOT/'results/pr_coordinates.csv')
    cm = pd.read_csv(ROOT/'results/confusion_counts.csv')
    assert not m.duplicated(KEY).any()
    for row in m.itertuples(index=False):
        key = tuple(getattr(row, k) for k in KEY)
        q = roc.set_index(KEY).sort_index().loc[key].sort_values('point')
        r = pr.set_index(KEY).sort_index().loc[key].sort_values('point')
        c = cm.set_index(KEY).loc[key]
        assert all(c[k] == getattr(row,k) for k in ('tn','fp','fn','tp'))
        assert row.n == row.tn+row.fp+row.fn+row.tp
        assert row.positive == row.tp+row.fn and row.negative == row.tn+row.fp
        assert np.all(np.diff(q.fpr)>=-1e-12) and np.all(np.diff(q.tpr)>=-1e-12)
        assert np.all(np.diff(r.recall)<=1e-12)
        for k,v in calculate(row.tn,row.fp,row.fn,row.tp).items():
            np.testing.assert_allclose(v, getattr(row,k), atol=1e-12)
        np.testing.assert_allclose(np.trapezoid(q.tpr,q.fpr),row.roc_auc,atol=1e-12)
        np.testing.assert_allclose(-np.sum(np.diff(r.recall)*r.precision.to_numpy()[:-1]),row.average_precision,atol=1e-12)
    print(f'Verified {len(m)} evaluation rows against confusion counts and curve coordinates.')
    return m,roc,pr

def save(fig,path):
    for ax in fig.axes:
        for coll in ax.collections:
            coll.set_rasterized(False)
    fig.savefig(path,bbox_inches='tight',pad_inches=.09,metadata={'Date':None});plt.close(fig)

def figures(out,m,roc,pr):
    out.mkdir(parents=True,exist_ok=True)
    cmap=LinearSegmentedColormap.from_list('paper',['#F0E0E7','#C7DCEB','#76AACA','#397B9F','#134A6C'])
    for split in ('val','test'):
        d=m[(m.protocol=='frozen_combined_holdout')&(m.split==split)].set_index('model').loc[MIC]
        a=d[METRICS].to_numpy().T;fig,ax=plt.subplots(figsize=(4.1,3.7),layout='constrained')
        im=ax.pcolormesh(np.arange(5),np.arange(6),a,cmap=cmap,vmin=.4,vmax=1,edgecolors='white',lw=1.2);ax.set_ylim(5,0);ax.set_aspect('equal');ax.set_xticks(np.arange(4)+.5,[f'Threshold={t[3:]}' for t in MIC],rotation=45,ha='right');ax.set_yticks(np.arange(5)+.5,['Accuracy','Precision','Recall','F1-score','MCC']);ax.tick_params(length=0)
        for i,j in np.ndindex(a.shape):ax.text(j+.5,i+.5,f'{a[i,j]:.2f}',ha='center',va='center',color='white' if a[i,j]>.77 else '#344659')
        for sp in ax.spines.values():sp.set_visible(False)
        cb=fig.colorbar(im,ax=ax,fraction=.05,pad=.04,label='Performance score');cb.solids.set_rasterized(False);save(fig,out/f'mic_{split}_heatmap.svg')
        for kind,table,x,y,score in [('roc',roc,'fpr','tpr','roc_auc'),('pr',pr,'recall','precision','average_precision')]:
            fig,ax=plt.subplots(figsize=(4.2,4),layout='constrained')
            for model,color,ls in zip(MIC,COLORS,['-','--','-.',':']):
                q=table[(table.model==model)&(table.protocol=='frozen_combined_holdout')&(table.split==split)].sort_values('point');ax.plot(q[x],q[y],color=color,ls=ls,lw=1.4,label=f'{model} ({d.loc[model,score]:.3f})')
            if kind=='roc':ax.plot([0,1],[0,1],ls='--',c='#BCC9D2',lw=.8)
            ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate' if kind=='roc' else 'Recall',ylabel='True positive rate' if kind=='roc' else 'Precision');ax.legend(frameon=False,loc='lower right');ax.set_aspect('equal');save(fig,out/f'mic_{split}_{kind}.svg')
        fig,axs=plt.subplots(2,2,figsize=(6.4,6),layout='constrained')
        for model,ax in zip(MIC,axs.flat):
            r=d.loc[model];c=np.array([[r.tn,r.fp],[r.fn,r.tp]],int);q=c/c.sum(axis=1,keepdims=True);im=ax.pcolormesh(np.arange(3),np.arange(3),q,vmin=0,vmax=1,cmap='Blues',edgecolors='white',lw=1.4);ax.set_ylim(2,0);ax.set_aspect('equal');ax.set_xticks([.5,1.5],['Negative','Positive']);ax.set_yticks([.5,1.5],['Negative','Positive']);ax.set_title(model);ax.tick_params(length=0)
            for i,j in np.ndindex(c.shape):ax.text(j+.5,i+.5,f'{c[i,j]}\n({q[i,j]:.1%})',ha='center',va='center',color='white' if q[i,j]>.65 else '#344659')
        fig.supxlabel('Predicted label');fig.supylabel('True label');save(fig,out/f'mic_{split}_confusion.svg')
    for protocol in ['fixed_architecture_nested_oof','nested_selection_oof','historical_test_archive']:
        fig,ax=plt.subplots(figsize=(4.2,4),layout='constrained');d=m[m.protocol==protocol]
        for name,color,label in [('general_toxicity','#E79884','General toxicity'),('hemolysis','#A88CCB','Hemolysis')]:
            q=roc[(roc.model==name)&(roc.protocol==protocol)].sort_values('point');a=d[d.model==name].roc_auc.iloc[0];ax.plot(q.fpr,q.tpr,c=color,lw=1.4,label=f'{label} (AUC = {a:.3f})')
        ax.plot([0,1],[0,1],ls='--',c='#BCC9D2',lw=.8);ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title=protocol.replace('_',' '));ax.set_aspect('equal');ax.legend(frameon=False,loc='lower right');save(fig,out/f'toxicity_{protocol}_roc.svg')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT/'generated_figures');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args();m,roc,pr=verify()
    if not args.verify_only:figures(args.out,m,roc,pr);print('Vector figures saved.')
