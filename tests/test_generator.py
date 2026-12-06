"""CPU checks on synthetic token tensors, not historical peptide data."""
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'generator'))
from model import PeptideLSTM, token_nll, sample, sequence_logp, PAD, BOS, EOS
from train import agent_step

def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    m = PeptideLSTM(embedding_dim=8, hidden_dim=16)
    x = torch.tensor([[BOS, 4, 5, EOS, PAD], [BOS, 7, 8, 9, EOS]])
    loss, n = token_nll(m, x)
    assert n.item() == 7 and torch.isfinite(loss) and math.exp(loss.item() / n.item()) > 1
    loss.backward()
    actions = sample(m, 8, 12)
    assert actions.shape[0] == 8 and actions.shape[1] <= 14
    assert torch.isfinite(sequence_logp(m, actions)).all()
    prior = PeptideLSTM(embedding_dim=8, hidden_dim=16)
    prior.load_state_dict(m.state_dict()); prior.requires_grad_(False)
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-4)
    value, rate, decoded = agent_step(prior, m, optimizer, 8, 12, 1.0, 60.0,
                                     {'min_length': 9, 'max_length': 12, 'cysteine_count': 1, 'lysine_count': 0})
    assert math.isfinite(value) and 0 <= rate <= 1 and len(decoded) == 8
    print('Generator CPU smoke tests passed. No historical performance was reproduced.')

if __name__ == '__main__':
    main()
