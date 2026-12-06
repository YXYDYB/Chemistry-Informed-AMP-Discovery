"""Local-only reconstruction of the documented Prior and Agent training method."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import AA, PeptideLSTM, encode, token_nll, sample, sequence_logp, decode

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(__file__).with_name('config.json')


def external(path):
    path = Path(path).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Private input and output paths must be outside the repository.')
    return path


def read_sequences(path, cap):
    with external(path).open(newline='', encoding='utf-8-sig') as f:
        rows = [r['sequence'].strip().upper() for r in csv.DictReader(f)]
    if not rows or any(not s or not set(s) <= set(AA) or len(s) > cap for s in rows):
        raise ValueError('Invalid sequence or sequence exceeds the configured cap.')
    if len(rows) != len(set(rows)):
        raise ValueError('Input must contain unique sequences; curate before training.')
    return rows


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_nll(model, sequences, batch_size, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for b in encode(sequences).split(batch_size):
            loss, n = token_nll(model, b.to(device))
            total += loss.item()
            count += n.item()
    nll = total / count
    return {'nll': nll, 'ppl': math.exp(nll), 'tokens': count}


def composition(seq, design):
    return seq.count('C') == design['cysteine_count'] and seq.count('K') == design['lysine_count']


def qualified(seq, design):
    return composition(seq, design) and design['min_length'] <= len(seq) <= design['max_length']


def agent_step(prior, agent, optimizer, batch_size, cap, temperature, sigma, design):
    agent.eval()
    actions = sample(agent, batch_size, cap, temperature)
    decoded = decode(actions)
    reward = torch.tensor([float(done and qualified(s, design)) for s, done in decoded],
                          dtype=torch.float32, device=actions.device)
    with torch.no_grad():
        augmented = sequence_logp(prior, actions, temperature) + sigma * reward
    current = sequence_logp(agent, actions, temperature)
    loss = (augmented - current).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach()), float(reward.mean()), decoded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, help='Private CSV with sequence column.')
    p.add_argument('--validation', help='Optional separate private validation CSV.')
    p.add_argument('--test', help='Optional separate private test CSV; evaluated after training.')
    p.add_argument('--out', required=True, help='New output directory outside the repository.')
    p.add_argument('--config', type=Path, default=DEFAULT)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    run = c['reconstruction_defaults']; design = c['design']
    pr = c['prior']; ag = c['agent']; cap = int(run['max_residues'])
    if cap < design['max_length'] or any(int(v) < 1 for v in (pr['epochs'], pr['batch_size'], ag['rounds'], ag['batch_size'])):
        raise ValueError('Invalid run settings.')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable.')
    device = torch.device(a.device)
    train = read_sequences(a.train, cap)
    val = read_sequences(a.validation, cap) if a.validation else []
    test = read_sequences(a.test, cap) if a.test else []
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError('Exact sequence overlap across input partitions.')
    out = external(a.out); out.mkdir(parents=True, exist_ok=False)
    seed_everything(run['seed']); torch.set_num_threads(4)
    prior = PeptideLSTM(**c['architecture']).to(device)
    optimizer = torch.optim.Adam(prior.parameters(), lr=pr['learning_rate'])
    loader = DataLoader(TensorDataset(encode(train)), batch_size=pr['batch_size'],
                        shuffle=True, generator=torch.Generator().manual_seed(run['seed']))
    hist = []
    for epoch in range(1, pr['epochs'] + 1):
        prior.train(); total = 0.0; count = 0
        for (batch,) in loader:
            loss, n = token_nll(prior, batch.to(device))
            optimizer.zero_grad(set_to_none=True); (loss / n).backward(); optimizer.step()
            total += loss.detach().item(); count += n.item()
        row = {'epoch': epoch, 'train_nll': total / count, 'train_ppl': math.exp(total / count)}
        if val:
            v = evaluate_nll(prior, val, pr['batch_size'], device)
            row.update(val_nll=v['nll'], val_ppl=v['ppl'])
        hist.append(row)
    write_csv(out / 'prior_history.csv', hist, list(hist[0]))
    final_prior = {'train': evaluate_nll(prior, train, pr['batch_size'], device)}
    if val: final_prior['validation'] = evaluate_nll(prior, val, pr['batch_size'], device)
    if test: final_prior['test'] = evaluate_nll(prior, test, pr['batch_size'], device)
    prior.eval(); prior.requires_grad_(False)
    agent = copy.deepcopy(prior); agent.requires_grad_(True)
    optimizer = torch.optim.Adam(agent.parameters(), lr=ag['learning_rate'])
    pool = set(); ah = []; completed = 0
    for i in range(1, ag['rounds'] + 1):
        loss, rate, decoded = agent_step(prior, agent, optimizer, ag['batch_size'], cap,
                                         run['temperature'], ag['sigma'], design)
        valid = [s for s, done in decoded if done and s]
        completed += len(valid); pool.update(valid)
        ah.append({'round': i, 'loss': loss, 'full_design_rate_all_draws': rate,
                   'completed_nonempty_draws': len(valid), 'cumulative_unique': len(pool)})
    write_csv(out / 'agent_history.csv', ah, list(ah[0]))
    train_set = set(train)
    rows = [{'sequence': s, 'novel_vs_prior': int(s not in train_set),
             'composition_qualified': int(composition(s, design)),
             'full_design_qualified': int(qualified(s, design))} for s in sorted(pool)]
    write_csv(out / 'private_generated_pool.csv', rows,
              ['sequence', 'novel_vs_prior', 'composition_qualified', 'full_design_qualified'])
    n = len(rows)
    report = {'status': 'new_reconstruction_run_not_historical', 'config': c,
              'prior_training_n': len(train), 'prior_evaluation': final_prior,
              'optimization_draws': ag['rounds'] * ag['batch_size'], 'completed_nonempty_draws': completed,
              'unique_completed_sequences': n}
    for k in ('novel_vs_prior', 'composition_qualified', 'full_design_qualified'):
        report[k + '_fraction_unique'] = sum(r[k] for r in rows) / n if n else None
    for name, model in [('prior', prior), ('agent', agent)]:
        torch.save({'architecture': c['architecture'], 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}}, out / (name + '.pt'))
    (out / 'generation_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Finished local reconstruction run. Outputs are private and must not be committed.')

if __name__ == '__main__':
    main()
