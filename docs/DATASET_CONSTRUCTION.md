# Dataset sources and construction

This document summarizes the dataset preparation protocol described in the study Supporting Information (Sections 1.4 and 1.5) and the aggregate counts in the archived final classifier evaluation. It is a methods description, not an executable dataset assembly recipe or a release of sequence-level records.

## Antibacterial activity datasets

Experimentally characterized antimicrobial peptide records and MIC measurements against *Escherichia coli* ATCC 25922 were collected from publicly available peptide databases and experimental datasets. This description applies to the experimentally characterized records, not necessarily to every record used for binary classification. The complete source inventory, versions and exact assembly records are not included in this release.

The documented preparation procedure was:

1. Standardize reported MIC values to micromolar (µM).
2. Retain sequences of 5–19 residues and exclude sequences containing noncanonical amino acid residues.
3. Consolidate duplicate records according to sequence identity and terminal modifications.
4. Define four binary tasks using MIC thresholds of 50, 16, 8 and 4 µM. For experimentally characterized records, positive labels correspond to MIC at or below the respective threshold. Negative denotes an assigned binary class; it does not establish experimentally confirmed inactivity for every record.
5. Initially partition experimentally characterized sequences into training, validation and test sets at an approximate 8:1:1 ratio, followed by task-specific sample selection. This initial ratio is not a claim that the final task-specific counts follow the same ratio.
6. Incorporate sequence-family grouping at 80% normalized edit similarity in internal model selection for MIC50 and MIC8. This is not a claim of family-disjoint evaluation for all tasks.
7. Check exact sequence overlap between training and evaluation partitions. The released overlap counts do not rule out all forms of sequence-related information leakage.

## Final MIC dataset statistics

The counts below are copied from `results/mic_dataset_counts.csv`. Only combined binary class counts are provided; no source-specific counts, sampling ratios, per-record labels or partition memberships are included. Counts across tasks are not counts of distinct peptides.

| Task | Split | Positive | Negative | Total |
| --- | --- | ---: | ---: | ---: |
| MIC50 | Training | 635 | 1527 | 2162 |
| MIC16 | Training | 490 | 452 | 942 |
| MIC8 | Training | 349 | 1113 | 1462 |
| MIC4 | Training | 205 | 736 | 941 |
| MIC50 | Validation | 80 | 112 | 192 |
| MIC16 | Validation | 63 | 119 | 182 |
| MIC8 | Validation | 44 | 117 | 161 |
| MIC4 | Validation | 26 | 117 | 143 |
| MIC50 | Test | 76 | 109 | 185 |
| MIC16 | Test | 59 | 119 | 178 |
| MIC8 | Test | 43 | 119 | 162 |
| MIC4 | Test | 26 | 121 | 147 |

The local MIC refit adapter accepts prepared partitions, not raw source records. MIC16 and MIC4 also require the original validation checkpoint-selection subset. See the root README for the input contract. The biological MIC thresholds and probability decision cutoffs are different quantities; the executed probability cutoffs are recorded in `src/mic_config.json`.

## LSTM prior corpus and design constraints

The Supporting Information reports a prior corpus of 958 peptide sequences. The exact corpus membership and complete original source inventory are not included. The historical generation design specifies a length of 9–12 residues, exactly one cysteine and no lysine. These are generation design criteria, not a claim that every prior training record satisfies them. The historical count of 65,530 unique generated sequences is documented in the generator README. The released implementation is a reconstruction, not recovered original training code, and these historical results were not regenerated for this release.

## Hemolysis and general toxicity datasets

The two endpoints were curated independently. The general toxicity dataset was derived from ToxinPred 3.0; the complete hemolysis source inventory is not included. Following preprocessing and redundancy reduction, the final training sets contained 4,414 hemolysis records and 7,641 general toxicity records. The archived evaluation uses five outer and five inner folds, normalized Levenshtein similarity of 0.80 for sequence grouping and same-label redundancy removal at 0.90 within training folds. See `toxicity_source/README.md` and `toxicity_source/model_specs.json` for the archived protocol. General toxicity labels are not equivalent to cell-line-specific cytotoxicity measurements.

## Access and reproducibility limitations

This release supplies aggregate dataset statistics, model configurations, method source code and evaluation reproduction scripts. It does not supply the original sequence-level datasets, individual assay records, exact source-specific assembly parameters, partition membership lists, generated candidate sequences or trained checkpoints. The original data assembly and end-to-end numerical retraining cannot be independently reproduced from these files alone.

The manuscript and Supporting Information must accurately document the actual data sources, label definitions and limitations, including the provenance of assigned negative labels. The absence of detailed provenance in this public code package must not be interpreted as evidence that all labels are experimentally established. Complete preparation records should be retained for authorized scientific review. Any further sharing of third-party or restricted data is subject to applicable permissions and journal requirements.
