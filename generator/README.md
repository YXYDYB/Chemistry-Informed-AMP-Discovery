# Reconstructed chemistry-constrained LSTM generator

## Scope and provenance

This implementation is a new, source-only reconstruction of the method described in Supporting Information, Section 1.5 (Chemistry-Constrained Peptide Generation). It is not a recovered historical training script and is not verified against the original checkpoint tensors or generated library. The latest Supporting Information explicitly describes reward-guided Prior/Agent augmented likelihood optimization; earlier exploratory non-RL and ensemble versions are not represented by this implementation. No antibacterial or toxicity classifier is used in the generator reward.

| Setting | Documented value |
| --- | --- |
| LSTM layers | 1 |
| Embedding dimension | 128 |
| Hidden dimension | 512 |
| Vocabulary size | 24 |
| Prior corpus size | 958 (historical report; not distributed) |
| Prior training epochs | 100 |
| Nominal Prior batch size | 256 |
| Prior optimizer / learning rate | Adam / 0.0001 |
| Agent optimization rounds | 500 |
| Samples per Agent round | 256 |
| Agent optimizer / learning rate | Adam / 0.0001 |
| Reward scaling coefficient | 60 |
| Binary reward | 9-12 residues, one cysteine, no lysine |

The historical documentation reports 65,530 unique generated sequences following generation and duplicate removal. This number is a manuscript-reported reference, not an output reproduced by this code. The exact original seed, token mapping, dropout, sampling temperature, stopping rule, sampling/export protocol and training corpus ordering are unavailable. The defaults in `config.json` (seed 42, temperature 1.0, cap 19, dropout 0, PAD/BOS/EOS/UNK token order and cumulative EOS-completed pool during Agent optimization) are explicit reconstruction choices, not claimed historical settings. The model uses no dropout. `max_residues` is a sampling/training safety cap, not an additional chemistry reward term. A draw without EOS after the cap is unqualified and excluded from the nonempty completed pool. No forced Cys insertion, K suppression, or fixed-length sampling is used. The binary reward implements the chemistry constraints.

## Local execution

Private datasets, checkpoints, histories and generated sequences must remain outside the repository. Use a CSV with a header `sequence` and one unique canonical amino acid sequence per row. The actual 958-sequence corpus is not included. The optional validation and test CSVs must be separate and exactly sequence-disjoint; this check does not establish family disjointness. The fixed training protocol does not use test metrics for model selection. If all available sequences form the Prior training corpus, omit the validation/test flags and do not describe training perplexity as a held-out result.

```bash
python -m pip install -r generator/requirements.txt
python -B tests/test_generator.py
python -B generator/train.py --train /path/to/authorized_prior.csv --out /path/to/new_private_run --device cuda
```

For a CPU run, use `--device cpu`. An optional external JSON configuration may be passed through `--config`. Changing the documented parameters creates a different reconstruction experiment. The original corpus, historical model weights and candidate identities are not required for the public classifier evaluation workflow (`python reproduce.py --verify-only`).

## Objectives and outputs

The Prior minimizes token-level negative log likelihood. PAD targets are ignored, EOS targets are included, and PPL is exp(NLL), with NLL normalized by the number of non-PAD targets. The Agent starts from the Prior, which remains frozen. Sampled actions are drawn from a categorical distribution over amino acids and EOS; PAD, BOS and UNK are masked. Prior and Agent sequence log probabilities are evaluated under this same sampling policy. The target is `log P_prior(A) + sigma * reward(A)`, and the squared difference from `log P_agent(A)` is minimized over each sampled batch. This implementation detail is explicit because the historical masking rule is not available.

The script writes local Prior and Agent checkpoints, Prior and Agent training histories, a private deduplicated pool and a new-run summary. The per-round design qualification rate uses all sampled draws as denominator, including unsuccessful draws. Pool-level novelty, composition qualification and full-design qualification are fractions of the nonempty EOS-completed unique pool. Novelty means exact absence from the Prior corpus, not novelty against all known peptide databases. Composition qualification requires one cysteine and no lysine; full qualification also requires length 9-12. The pool is not an antimicrobial-activity prediction result. Do not present these reconstruction metrics as the original study's performance, or commit any of these private outputs. Exact original generation metrics cannot be independently reproduced without the historical run records and authorized corpus.

The included CPU smoke test uses synthetic token tensors and verifies numerical consistency, sampling and the Agent update; it is not a biological or performance validation.
