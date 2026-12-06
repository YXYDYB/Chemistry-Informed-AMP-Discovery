# AMP model evaluation: public reproducibility companion (v2.2)

This sequence-free release accompanies a study of chemistry-informed peptide discovery. It contains the archived final MIC classifier architecture, final hyperparameters, aggregate model evaluation data, figure-reproduction code, source code for the archived toxicity classifiers, and a separately labeled reconstruction of the documented LSTM generator. All files are in English. No new model fitting or performance optimization was performed to obtain the reported classifier results. The generator implementation was smoke-tested separately, not used to recompute those results.

## Quick start

Use Python 3.12 in a clean environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-only
python reproduce.py
```

The first command installs only the figure/evaluation dependencies. The second recomputes confusion-derived metrics, ROC AUC and average precision from the aggregate tables. The third also writes editable SVG figures to `generated_figures/` (ignored by Git). This workflow requires no peptide sequences or checkpoints.

## Final MIC classifiers

Four independently trained Transformer binary classifier ensembles use MIC thresholds of 50, 16, 8 and 4 micromolar, respectively. Positive labels correspond to MIC values at or below the task threshold. Negative denotes the assigned binary class and does not establish experimentally verified inactivity for every record. Public statistics report only the aggregate binary classes; detailed dataset provenance and construction records are outside the scope of this code release. The evaluation counts duplicate shared positive records once per task and split.

| Model | Training n | Validation n | Test n | Probability cutoff | Test accuracy | Test ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIC50 | 2162 | 192 | 185 | 0.500 | 0.8595 | 0.9310 |
| MIC16 | 942 | 182 | 178 | 0.500 | 0.8202 | 0.8848 |
| MIC8 | 1462 | 161 | 162 | 0.375 | 0.7593 | 0.8370 |
| MIC4 | 941 | 143 | 147 | 0.500 | 0.8639 | 0.8350 |

The cutoffs are those in the final executed frozen evaluation, not an earlier draft or an intended alternative cutoff. The architecture uses 128-dimensional embeddings, a 1024-dimensional feed-forward layer, 8 attention heads, 4 encoder blocks, dropout 0.1, mean pooling over amino acid tokens, and a 256-unit MLP head. Each classifier averages the probabilities from five independently seeded fits. `src/mic_config.json` records the archived final choices and epoch counts. MIC50 and MIC8 use fixed training epochs; MIC16 and MIC4 use validation checkpoint selection. No regression model is required by the final classifier evaluation.

The frozen test is an internal retrospective holdout, not an external prospective or blind validation cohort. The combined evaluation is a post-test reporting aggregation of already frozen predictions. The final four configurations were assembled after development comparisons; the aggregate report does not imply a preregistered joint model selection protocol. Exact sequence overlaps were checked across all task partitions. This does not establish family-disjoint evaluation or absence of all types of information leakage.

## Toxicity endpoints

The archived final structures are Extra Trees classifiers. Hemolysis uses S085 plus compact descriptors (2129 features); general toxicity uses S018 (3834 features). The general toxicity labels describe toxic versus non-toxic peptides, not a cell-line-specific cytotoxicity assay or CC50. The archived five-fold outer OOF comparisons and historical test archive are separate evaluation protocols. They must not be mixed or relabeled as independent external test results.

| Evaluation protocol | General toxicity AUC | Hemolysis AUC |
| --- | ---: | ---: |
| Fixed architecture nested OOF | 0.935 | 0.912 |
| Complete nested selection OOF | 0.929 | 0.912 |
| Historical test archive | 0.945 | 0.927 |

Metrics are recomputed from the saved score columns. Minor differences in the last digits from earlier summary tables can arise from score serialization and tied ranks. No published summary score is substituted for a recomputed value. Match the manuscript panels to the correct protocol. See `toxicity_source/README.md` for scope and dependencies.

## Dataset sources and construction

See [Dataset sources and construction](docs/DATASET_CONSTRUCTION.md) for the documented preprocessing steps, biological MIC thresholds, initial partitioning, sequence overlap checks, final aggregate dataset statistics, and the distinction between assigned labels and experimentally confirmed inactivity. The document also summarizes the LSTM prior corpus and toxicity datasets. It does not release original records or exact assembly parameters.

## Public data dictionary

- `results/metrics.csv`: aggregate evaluation metrics, one row per model/protocol/split.
- `results/confusion_counts.csv`: TN, FP, FN and TP at the archived decision cutoff.
- `results/roc_coordinates.csv` and `results/pr_coordinates.csv`: ordered aggregate curve coordinates; no sample identifiers, sequences, or score thresholds.
- `results/mic_dataset_counts.csv`: aggregate counts by task, split, and binary class. Counts across tasks are not counts of distinct peptides.
- `results/mic_exact_overlap_audit.csv`: exact-sequence intersection sizes within and across tasks.
- `results/mic_joint_holdout_counts.csv`: cumulative intersection on the common held-out cohort, not the generated peptide library.

The released aggregate curves support reproducing the evaluation figures, not recovering the original per-sequence predictions or independently retraining the original checkpoints. The full historical source records and exact data partitions remain in the controlled research archive. No synthetic or invented observations are included.

## Optional local MIC refit

`src/network.py` is the archived architecture. `src/train_mic.py` is a release adapter for the two final training rules, not the full hyperparameter search. If authorized exact input partitions are available, keep them outside the repository. The adapter expects `MIC50`, `MIC16`, `MIC8`, and `MIC4` subdirectories with `train.csv`, `val.csv`, and `test.csv`, each with unique `sequence` and `label` columns; tasks using validation checkpoint selection additionally require `checkpoint_val.csv`, the original checkpoint-selection subset of `val.csv`. The combined evaluation tables must preserve the archived labels and deduplication; do not substitute the combined validation set for the original checkpoint-selection subset. `reserved_sequences.csv` at the data root contains the excluded sequences. The actual ordering of the frozen training rows must be retained. It checks aggregate sample counts, checkpoint-subset consistency and exact overlap, trains locally, and writes weights outside the repository. The adapter accepts already prepared partitions; it does not reproduce dataset assembly. It does not evaluate or optimize on test scores. The original training environment recorded PyTorch 2.11.0+cu128; the architecture smoke test used CPU PyTorch 2.10.0. Exact retraining is not guaranteed across environments.

```bash
python -m pip install -r requirements-mic.txt
python tests/test_network.py
python src/train_mic.py --data /path/to/authorized_data --out /path/to/new_local_refit --device cpu
```

## LSTM generator: reconstructed implementation

`generator/` contains a runnable source-only implementation reconstructed from the current Supporting Information, Section 1.5. It includes a single-layer LSTM, Prior maximum-likelihood training, reward-guided Agent optimization, local sequence sampling, and NLL/PPL and qualification evaluation. See `generator/README.md` and `generator/config.json` for documented parameters and explicitly identified reconstruction choices.

```bash
python -m pip install -r generator/requirements.txt
python -B tests/test_generator.py
python -B generator/train.py --train /path/to/authorized_prior.csv --out /path/to/new_private_run --device cuda
```

The historical original generator script, exact seed and sampling/export settings, corpus, checkpoints and run-level evaluation data are not included. The Supporting Information reports 65,530 unique sequences; this is not claimed to have been reproduced by the new implementation. This release does not fabricate generator metrics or guarantee recovery of the original library. The original peptide selection and MD production calculations remain outside the reproducibility scope. The historical MIC and toxicity aggregate results are unchanged from the first public release.

## Release boundary and reuse

This is a performance-reproduction release, not a full open-data or pretrained-model release. It intentionally excludes private peptide sequences, individual prediction scores, row identifiers, assay records, descriptor matrices, exclusion lists, full training datasets, model checkpoints, candidate rankings, and private archive hashes. Aggregation reduces disclosure risk but is not a formal privacy guarantee. The code and aggregate results require author/institution approval before public release. The manuscript and Supporting Information must accurately document the origin and limitations of all labels; omission of detailed provenance here does not justify omission or misrepresentation in the scientific methods. The complete provenance and preparation records should be retained for authorized scientific review. Third-party source and data redistribution rights must be checked separately. No license has been assigned on behalf of the authors. Add the approved license and manuscript citation before publication. Do not claim that all source data or trained models are publicly available.
