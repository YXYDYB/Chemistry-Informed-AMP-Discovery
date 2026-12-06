"""Architecture smoke test with artificial token tensors, not study sequences."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from network import PeptideTransformer

torch.set_num_threads(1)
model=PeptideTransformer().eval()
x=torch.zeros((2,21),dtype=torch.long)
x[:,0]=1;x[:,1:6]=torch.tensor([4,5,6,7,8]);x[:,6]=2
with torch.inference_mode():
    y=model(x)
assert y.shape==(2,) and torch.isfinite(y).all()
print('Architecture smoke test passed.')
