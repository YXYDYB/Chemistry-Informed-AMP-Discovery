"""Local-only refitting of the archived MIC architecture on authorized input splits.

The public release does not supply the original sequence tables or checkpoints.
This adapter preserves the final training rules, not the exploratory search.
It is not a substitute for reproducing the original archived weights.
"""
from pathlib import Path
import argparse,json,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from network import PeptideTransformer,tokens

CONFIG=json.loads(Path(__file__).with_name('mic_config.json').read_text())
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    d=pd.read_csv(path, dtype={'sequence':str})
    if not d.sequence.is_unique or not d.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]{5,19}').fillna(False).all() or set(d.label)!={0,1}:
        raise ValueError('Expected unique canonical sequences with both binary labels.')
    return d

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def predict(model,frame,device):
    model.eval();out=[]
    with torch.inference_mode():
        for x in tokens(frame.sequence.tolist()).split(64):out.extend(model(x.to(device)).sigmoid().cpu().tolist())
    return np.asarray(out)

def fit(train,validation,task,seed,device):
    spec=CONFIG['models'][str(task)];seed_all(seed)
    m=PeptideTransformer(**CONFIG['architecture']).to(device)
    y=train.label.to_numpy();x=tokens(train.sequence.tolist())
    dl=DataLoader(TensorDataset(x,torch.tensor(y,dtype=torch.float32)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.Adam(m.parameters(),lr=0.0001);criterion=nn.BCEWithLogitsLoss()
    fixed=spec['training_mode']=='fixed_epochs';epochs=spec['epochs_by_seed'][str(seed)] if fixed else CONFIG['max_epochs'];best=(-1.,-float('inf'));state=None;stale=0;best_epoch=epochs
    for e in range(1,epochs+1):
        m.train()
        for xb,yb in dl:
            opt.zero_grad(set_to_none=True);loss=criterion(m(xb.to(device)),yb.to(device));loss.backward();opt.step()
        if not fixed:
            p=predict(m,validation,device);yy=validation.label.to_numpy();q=np.clip(p,1e-7,1-1e-7);key=(float(np.mean((p>=.5)==yy)),float(np.mean(yy*np.log(q)+(1-yy)*np.log1p(-q))))
            if key>best:best=key;best_epoch=e;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};stale=0
            else:stale+=1
            if stale>=CONFIG['early_stopping_patience']:break
    if not fixed:m.load_state_dict(state)
    return m,best_epoch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True,help='Authorized local directory with MIC50/MIC16/MIC8/MIC4 subdirectories.');p.add_argument('--out',type=Path,required=True,help='New output directory outside the public repository.');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=a.out.resolve();data=a.data.resolve()
    if ROOT==out or ROOT in out.parents or ROOT==data or ROOT in data.parents:raise ValueError('Keep sequence data and checkpoints outside the public repository.')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    # Check exact overlaps across all tasks before any training.
    # Prepared evaluation partitions use the archived combined binary labels.
    # Test data are read only for count and membership checks.
    tr={};va={};held=set();test=set();val=set()
    counts=pd.read_csv(ROOT/'results/mic_dataset_counts.csv').set_index(['model','split'])
    for t in (50,16,8,4):
        path=data/f'MIC{t}';spec=CONFIG['models'][str(t)]
        frames={sp:read(path/f'{sp}.csv') for sp in ('train','val','test')}
        for sp,frame in frames.items():
            c=counts.loc[(f'MIC{t}',sp)]
            if len(frame)!=int(c.n) or int(frame.label.sum())!=int(c.positive):
                raise ValueError(f'MIC{t} {sp}: counts differ from the archived evaluation.')
        tr[t]=frames['train'];va[t]=frames['val']
        if spec['training_mode']=='validation_checkpoint':
            selection=read(path/'checkpoint_val.csv')
            combined=frames['val'].set_index('sequence').label
            if not selection.sequence.isin(combined.index).all() or not np.array_equal(combined.loc[selection.sequence].to_numpy(),selection.label.to_numpy()):
                raise ValueError('Checkpoint-selection records must be a label-consistent subset of validation records.')
            va[t]=selection
        for sp in ('val','test'):
            seq=set(frames[sp].sequence);held.update(seq);(val if sp=='val' else test).update(seq)
        if len(tr[t])!=spec['training_n'] or int(tr[t].label.sum())!=spec['positive_n']:
            raise ValueError('Training counts differ from the archived configuration.')
    if val&test or any(set(d.sequence)&held for d in tr.values()):raise ValueError('Exact-sequence partition overlap.')
    # Original excluded-candidate list is intentionally not distributed.
    reserved=set(pd.read_csv(data/'reserved_sequences.csv',usecols=['sequence']).sequence)
    if any(set(d.sequence)&reserved for d in tr.values()):raise ValueError('Excluded sequence found in training.')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);device=torch.device(a.device);report=[]
    for t in (50,16,8,4):
        for s in CONFIG['seeds']:
            model,e=fit(tr[t],va[t],t,s,device);dest=out/f'MIC{t}';dest.mkdir(exist_ok=True);torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},dest/f'seed_{s}.pt');report.append({'task':t,'seed':s,'epoch':e});print(f'MIC{t}: seed {s}, selected epoch {e}',flush=True)
    (out/'refit_report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
