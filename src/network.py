import math
import torch
from torch import nn
AA='ACDEFGHIKLMNPQRSTVWY'
VOCAB=['PAD','BOS','EOS','UNK']+list(AA)
def tokens(seqs):
    ix={a:i+4 for i,a in enumerate(AA)};out=torch.zeros((len(seqs),21),dtype=torch.long)
    for i,s in enumerate(seqs):
        if not 5<=len(s)<20 or not set(s)<=set(AA):raise ValueError('Invalid sequence: '+s)
        z=[1]+[ix[a] for a in s]+[2];out[i,:len(z)]=torch.tensor(z)
    return out
class PeptideTransformer(nn.Module):
    def __init__(self,d_model=128,ff=1024,heads=8,blocks=4,dropout=.1,pool='mean'):
        super().__init__();self.pool=pool;self.embed=nn.Embedding(24,d_model,padding_idx=0);self.drop=nn.Dropout(dropout)
        pos=torch.arange(21).float().unsqueeze(1);scale=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000)/d_model));pe=torch.zeros(21,d_model);pe[:,0::2]=torch.sin(pos*scale);pe[:,1::2]=torch.cos(pos*scale);self.register_buffer('pe',pe)
        block=nn.TransformerEncoderLayer(d_model,heads,ff,dropout,batch_first=True,activation='relu');self.encoder=nn.TransformerEncoder(block,blocks,enable_nested_tensor=False);self.head=nn.Sequential(nn.Linear(d_model,256),nn.ReLU(),nn.Dropout(dropout),nn.Linear(256,1))
    def forward(self,x):
        mask=x.eq(0);h=self.encoder(self.drop(self.embed(x)*math.sqrt(self.embed.embedding_dim)+self.pe[:x.shape[1]]),src_key_padding_mask=mask)
        if self.pool=='bos':z=h[:,0]
        else:
            m=x.ge(4).unsqueeze(-1);z=(h*m).sum(1)/m.sum(1).clamp_min(1)
        return self.head(z).squeeze(-1)
