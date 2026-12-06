"""Single-layer autoregressive LSTM reconstructed from the documented method."""
import torch
from torch import nn
from torch.nn import functional as F

AA = 'ACDEFGHIKLMNPQRSTVWY'
VOCAB = ('PAD', 'BOS', 'EOS', 'UNK') + tuple(AA)
PAD, BOS, EOS, UNK = range(4)
INDEX = {a: i for i, a in enumerate(VOCAB)}

class PeptideLSTM(nn.Module):
    def __init__(self, embedding_dim=128, hidden_dim=512, num_layers=1, vocab_size=24):
        super().__init__()
        if vocab_size != len(VOCAB) or num_layers != 1:
            raise ValueError('Expected the documented 24-token single-layer architecture.')
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens, state=None):
        h, state = self.lstm(self.embedding(tokens), state)
        return self.output(h), state


def encode(sequences):
    if not sequences or any(not s or not set(s) <= set(AA) for s in sequences):
        raise ValueError('Expected nonempty canonical amino acid strings.')
    z = torch.full((len(sequences), max(map(len, sequences)) + 2), PAD, dtype=torch.long)
    for i, seq in enumerate(sequences):
        row = [BOS] + [INDEX[a] for a in seq] + [EOS]
        z[i, :len(row)] = torch.tensor(row)
    return z


def token_nll(model, tokens):
    """Unmasked-vocabulary teacher-forced NLL; exclude padding, include EOS."""
    logits, _ = model(tokens[:, :-1])
    target = tokens[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), target.reshape(-1),
                           ignore_index=PAD, reduction='sum')
    return loss, target.ne(PAD).sum()


def sampling_logits(logits, temperature):
    """Suppress structural tokens that cannot occur in an emitted peptide."""
    if temperature <= 0:
        raise ValueError('Temperature must be positive.')
    out = logits / temperature
    mask = torch.zeros(len(VOCAB), dtype=torch.bool, device=out.device)
    mask[[PAD, BOS, UNK]] = True
    return out.masked_fill(mask, float('-inf'))


@torch.no_grad()
def sample(model, batch_size, max_residues, temperature=1.0):
    """Sample through EOS or a finite cap; never silently append a forced EOS."""
    device = next(model.parameters()).device
    x = torch.full((batch_size, 1), BOS, device=device, dtype=torch.long)
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    state = None
    rows = [x]
    for _ in range(max_residues + 1):
        logits, state = model(x, state)
        p = sampling_logits(logits[:, -1], temperature).softmax(-1)
        nxt = torch.multinomial(p, 1).squeeze(1)
        nxt = torch.where(active, nxt, PAD)
        active = active & nxt.ne(EOS)
        x = nxt[:, None]
        rows.append(x)
        if not active.any():
            break
    return torch.cat(rows, dim=1)


def sequence_logp(model, tokens, temperature=1.0):
    """Sum action log probabilities under the same masked sampling policy."""
    logits, _ = model(tokens[:, :-1])
    target = tokens[:, 1:]
    valid = target.ne(PAD)
    # Substitute an allowed token at padded positions before gathering logp.
    safe_target = target.masked_fill(~valid, EOS)
    logp = sampling_logits(logits, temperature).log_softmax(-1)
    chosen = logp.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    return chosen.masked_fill(~valid, 0.0).sum(1)


def decode(tokens):
    """Return sequence and EOS-completion status, preserving failed draws."""
    result = []
    for row in tokens.detach().cpu().tolist():
        seq = []
        completed = False
        for k in row[1:]:
            if k == EOS:
                completed = True
                break
            if k == PAD:
                break
            if k < 4:
                raise ValueError('Unexpected structural token.')
            seq.append(VOCAB[k])
        result.append((''.join(seq), completed))
    return result
