"""Train the two binary endpoints, then join their scores to linear MIC candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import AA, add_esm_options, descriptors, embeddings, load_esm
from screen_multiobjective import non_dominated, positive_values, sequence_table

ROOT = Path(__file__).resolve().parent
ENDPOINT_FILES = {"hemolysis": "Hemolysis_Sequence_Only.csv",
                  "general_toxicity": "General_Toxicity_Binary.csv"}
ENCODE = {aa: i for i, aa in enumerate(AA)}


class SequenceIndex:
    """Exact batched edit similarity for short peptides."""
    def __init__(self, sequences):
        self.lengths = np.array([len(seq) for seq in sequences])
        if self.lengths.min() < 1 or self.lengths.max() > 63:
            raise ValueError("Indexed sequences must have 1–63 residues")
        self.masks = np.zeros((len(sequences), len(AA)), dtype=np.uint64)
        for row, seq in enumerate(sequences):
            for i, aa in enumerate(seq):
                self.masks[row, ENCODE[aa]] |= np.uint64(1 << i)

    def similarity(self, sequence, indices):
        masks = self.masks[indices]
        lengths = self.lengths[indices]
        high_bit = np.left_shift(np.uint64(1), (lengths - 1).astype(np.uint64))
        positive = high_bit * np.uint64(2) - np.uint64(1)
        negative = np.zeros_like(positive)
        distance = lengths.copy()
        for aa in sequence:
            equal = masks[:, ENCODE[aa]]
            vertical = equal | negative
            horizontal = (((equal & positive) + positive) ^ positive) | equal
            plus = negative | ~(horizontal | positive)
            minus = positive & horizontal
            distance += ((plus & high_bit) != 0).astype(int) - ((minus & high_bit) != 0).astype(int)
            plus = (plus << np.uint64(1)) | np.uint64(1)
            minus <<= np.uint64(1)
            positive = minus | ~(vertical | plus)
            negative = plus & vertical
        return 1 - distance / np.maximum(lengths, len(sequence))


def sequence_groups(sequences, threshold):
    index = SequenceIndex(sequences)
    parent = list(range(len(sequences)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, seq in enumerate(sequences):
        lengths = index.lengths[:i]
        # The edit similarity cannot exceed shorter length divided by longer length.
        eligible = np.flatnonzero(np.minimum(lengths, len(seq)) + 1e-12 >= threshold * np.maximum(lengths, len(seq)))
        if len(eligible):
            similar = eligible[index.similarity(seq, eligible) + 1e-12 >= threshold]
            for j in similar:
                parent[root(int(j))] = root(i)
    return np.array([root(i) for i in range(len(sequences))])


def feature_matrix(sequences, esm, batch_size):
    x = descriptors(sequences)
    return np.hstack((x, embeddings(sequences, esm, batch_size))) if esm is not None else x


def feature_views(sequences, requested, esm, batch_size):
    compact = descriptors(sequences)
    result = {}
    if "aac" in requested:
        result["aac"] = compact[:, 1:21]
    if "physchem" in requested:
        result["physchem"] = np.column_stack((compact[:, 0], compact[:, 21:]))
    if "compact" in requested:
        result["compact"] = compact
    if "compact_terminal" in requested:
        terminal = np.zeros((len(sequences), 6 * len(AA)), dtype=np.float32)
        for row, sequence in enumerate(sequences):
            for site, aa in enumerate(sequence[:3]):
                terminal[row, site * len(AA) + ENCODE[aa]] = 1
            for site, aa in enumerate(reversed(sequence[-3:]), 3):
                terminal[row, site * len(AA) + ENCODE[aa]] = 1
        result["compact_terminal"] = np.hstack((compact, terminal))
    if "compact_dpc" in requested:
        pairs = np.zeros((len(sequences), len(AA) ** 2), dtype=np.float32)
        for row, sequence in enumerate(sequences):
            codes = [len(AA) * ENCODE[a] + ENCODE[b] for a, b in zip(sequence, sequence[1:])]
            if codes:
                pairs[row] = np.bincount(codes, minlength=len(AA) ** 2) / len(codes)
        result["compact_dpc"] = np.hstack((compact, pairs))
    if requested & {"esm", "compact_esm"}:
        if esm is None:
            raise ValueError("Selected feature view requires ESM")
        enc = embeddings(sequences, esm, batch_size)
        if "esm" in requested:
            result["esm"] = enc
        if "compact_esm" in requested:
            result["compact_esm"] = np.hstack((compact, enc))
    return result


def read_endpoint(path, minimum, maximum, excluded):
    data = sequence_table(path, {"sequence", "label"})
    if not data.sequence.is_unique or not data.label.isin([0, 1]).all():
        raise ValueError(f"{path}: expected one row per sequence and labels 0/1")
    mask = data.sequence.str.len().between(minimum, maximum) & ~data.sequence.isin(excluded)
    return data[mask].reset_index(drop=True)


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=1))


def metric_row(y, scores):
    row = {"n": len(y), "label_0": int((y == 0).sum()), "label_1": int((y == 1).sum()),
           "brier": float(brier_score_loss(y, scores)) if len(y) else None,
           "roc_auc": None, "average_precision": None, "mcc_at_0_5": None, "balanced_accuracy_at_0_5": None}
    if np.unique(y).size == 2:
        pred = scores >= 0.5
        row.update(roc_auc=roc_auc_score(y, scores), average_precision=average_precision_score(y, scores),
                   mcc_at_0_5=matthews_corrcoef(y, pred),
                   balanced_accuracy_at_0_5=balanced_accuracy_score(y, pred))
    return row


def train(args):
    holdout = pd.read_csv(ROOT / "data/historical_linear.csv", usecols=["sequence"])
    datasets = {key: read_endpoint(args.data / filename, args.min_length, args.max_length, set(holdout.sequence))
                for key, filename in ENDPOINT_FILES.items()}
    union = sorted({s for table in datasets.values() for s in table.sequence})
    if not union or any(table.label.nunique() != 2 for table in datasets.values()):
        raise ValueError("Each selected endpoint needs both classes")
    groups = sequence_groups(union, args.similarity)
    # Assign groups once across both tasks. A peptide family cannot enter a different fold in the other task.
    flags = [set(table.loc[table.label.eq(label), "sequence"]) for table in datasets.values() for label in (0, 1)]
    pattern = np.array([sum((1 << i) for i, members in enumerate(flags) if seq in members) for seq in union])
    # Pool rare presence/label patterns for stratification while keeping their groups intact.
    values, counts = np.unique(pattern, return_counts=True)
    pattern[np.isin(pattern, values[counts < args.folds])] = 0
    if len(set(groups)) < args.folds:
        raise ValueError("Too few sequence groups for the requested folds")
    folds = np.empty(len(union), dtype=int)
    split = StratifiedGroupKFold(args.folds, shuffle=True, random_state=42)
    for k, (_, test) in enumerate(split.split(union, pattern, groups), 1):
        folds[test] = k
    feature_index = {seq: i for i, seq in enumerate(union)}
    esm = load_esm(args.esm, args.device) if args.esm else None
    features = feature_matrix(union, esm, args.batch_size)
    metrics = []
    artifacts = {}
    held_out = {}
    for endpoint, data in datasets.items():
        idx = np.array([feature_index[s] for s in data.sequence])
        x, y = features[idx], data.label.to_numpy()
        task_folds = folds[idx]
        oof = np.full(len(data), np.nan)
        for fold in range(1, args.folds + 1):
            test = task_folds == fold
            if not test.any() or len(np.unique(y[~test])) < 2:
                raise ValueError(f"{endpoint} fold {fold} is empty or lacks training classes")
            oof[test] = classifier().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
        hold = data[["sequence", "label"]].assign(group=groups[idx], fold=task_folds, score=oof)
        held_out[endpoint] = hold
        short = data.sequence.str.len().isin([11, 12]).to_numpy()
        three = data.sequence.str.count("C").eq(3).to_numpy()
        for name, subset in [("all", np.ones(len(y), bool)), ("11_12_aa", short),
                              ("11_12_aa_3cys", short & three)]:
            metrics.append({"endpoint": endpoint, "subset": name, **metric_row(y[subset], oof[subset])})
        artifacts[endpoint] = {"estimator": classifier().fit(x, y), "sequences": data.sequence.tolist()}
    args.output.mkdir(parents=True, exist_ok=True)
    for endpoint, data in held_out.items():
        data.to_csv(args.output / f"{endpoint}_oof.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)
    pd.DataFrame({"sequence": union, "group": groups, "fold": folds}).to_csv(args.output / "sequence_folds.csv", index=False)
    metadata = {"esm": args.esm, "sklearn_version": sklearn.__version__, "min_length": args.min_length,
                "max_length": args.max_length, "similarity": args.similarity, "folds": args.folds,
                "data_sha256": {key: hashlib.sha256((args.data / filename).read_bytes()).hexdigest()
                                for key, filename in ENDPOINT_FILES.items()},
                "label_1": {"hemolysis": "uploaded ACTIVITY=1", "general_toxicity": "ToxinPred 3.0 train_pos.csv"}}
    joblib.dump({"metadata": metadata, "endpoints": artifacts}, args.output / "binary_models.joblib")
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def score(args):
    # Model files are trusted outputs of this project's train subcommand.
    bundle = joblib.load(args.models)
    meta = bundle["metadata"]
    if meta["sklearn_version"] != sklearn.__version__:
        raise ValueError("Retrain the binary models with the current scikit-learn version")
    data = sequence_table(args.candidates, {"sequence", args.mic_column})
    data[args.mic_column] = positive_values(data[args.mic_column], args.mic_column)
    if "passes_similarity_cutoff" in data:
        flag = data.passes_similarity_cutoff.astype(str).str.lower()
        if not flag.isin({"true", "false"}).all():
            raise ValueError("passes_similarity_cutoff must contain True or False")
        eligible = flag.eq("true").to_numpy()
    else:
        eligible = np.ones(len(data), dtype=bool)
    if args.max_mic is not None:
        eligible &= data[args.mic_column].le(args.max_mic).to_numpy()
    sequences = sorted(set(data.sequence))
    index = {seq: i for i, seq in enumerate(sequences)}
    rows = [index[s] for s in data.sequence]
    esm = load_esm(args.esm or meta["esm"], args.device) if meta["esm"] else None
    if args.esm and not meta["esm"]:
        raise ValueError("Descriptor models must be scored with descriptors only")
    selected = {model.get("feature_set", "compact_esm" if meta["esm"] else "compact")
                for model in bundle["endpoints"].values()}
    family_models = [model for model in bundle["endpoints"].values() if "families" in model]
    if family_models:
        from peptide_families import SCHEMA, TABLE_DIR, TABLES, build_blocks, combine

        table_hashes = {name: hashlib.sha256((TABLE_DIR / name).read_bytes()).hexdigest() for name in TABLES}
        if meta.get("descriptor_schema") != SCHEMA or meta.get("descriptor_tables_sha256") != table_hashes:
            raise ValueError("Descriptor schema or tables differ from training")
        families = {family for model in family_models for family in model["families"]}
        blocks = build_blocks(sequences, families, meta["max_length"])
        features = {model["feature_set"]: combine(blocks, model["families"]) for model in family_models}
        selected -= features.keys()
    else:
        features = {}
    if selected:
        features.update(feature_views(sequences, selected, esm, args.batch_size))
    objectives = [np.log2(data[args.mic_column].to_numpy())]
    score_columns = []
    for endpoint, model in bundle["endpoints"].items():
        column = f"{endpoint}_class1_score"
        score_columns.append(column)
        view = model.get("feature_set", "compact_esm" if meta["esm"] else "compact")
        values = model["estimator"].predict_proba(features[view])[:, 1]
        similarity = SequenceIndex(model["sequences"])
        reference = np.arange(len(model["sequences"]))
        nearest = np.array([similarity.similarity(seq, reference).max() for seq in sequences])
        data[column] = values[rows]
        data[f"{endpoint}_nearest_similarity"] = nearest[rows]
        data[f"{endpoint}_training_sequence_match"] = data.sequence.isin(model["sequences"])
        objectives.append(data[column].to_numpy())
        maximum = getattr(args, f"max_{endpoint}", None)
        if maximum is not None:
            eligible &= data[column].le(maximum).to_numpy()
        if getattr(args, "use_model_thresholds", False):
            if "decision_threshold" not in model:
                raise ValueError(f"{endpoint}: this bundle has no saved decision threshold")
            data[f"{endpoint}_predicted_class"] = (data[column] >= model["decision_threshold"]).astype(int)
            eligible &= data[f"{endpoint}_predicted_class"].eq(0).to_numpy()
    data["within_binary_training_length_range"] = data.sequence.str.len().between(meta["min_length"], meta["max_length"])
    data["passes_prediction_filters"] = eligible
    front = np.zeros(len(data), dtype=bool)
    if eligible.any():
        front[eligible] = non_dominated(np.column_stack(objectives)[eligible])
    data["pareto_front"] = front
    # Equal-weight percentile ranks are a deterministic tie-break within the Pareto status.
    data["joint_percentile_rank"] = np.nan
    if eligible.any():
        data.loc[eligible, "joint_percentile_rank"] = data.loc[
            eligible, [args.mic_column, *score_columns]].rank(pct=True, method="average").mean(axis=1)
    data = data.sort_values(["passes_prediction_filters", "pareto_front", "joint_percentile_rank",
                             args.mic_column, "sequence"], ascending=[False, False, True, True, True])
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output / "joint_candidates.csv", index=False)
    meta = {"mic_column": args.mic_column, "max_mic_um": args.max_mic, "max_hemolysis": args.max_hemolysis,
            "max_general_toxicity": getattr(args, "max_general_toxicity", None),
            "max_cytotoxicity": getattr(args, "max_cytotoxicity", None),
            "use_model_thresholds": getattr(args, "use_model_thresholds", False), "n_candidates": len(data),
            "n_passing": int(eligible.sum()), "n_pareto": int(front.sum()),
            "model_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest()}
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, default=ROOT / "data")
    fit.add_argument("--min-length", type=int, default=5)
    fit.add_argument("--max-length", type=int, default=35)
    fit.add_argument("--similarity", type=float, default=0.8)
    fit.add_argument("--folds", type=int, default=5)
    predict = sub.add_parser("score")
    predict.add_argument("--models", type=Path, required=True)
    predict.add_argument("--candidates", type=Path, required=True)
    predict.add_argument("--mic-column", default="descriptor_hgb_predicted_mic_um")
    predict.add_argument("--max-mic", type=float)
    predict.add_argument("--max-hemolysis", type=float)
    predict.add_argument("--max-general-toxicity", type=float)
    predict.add_argument("--max-cytotoxicity", type=float)
    predict.add_argument("--use-model-thresholds", action="store_true")
    for command in (fit, predict):
        command.add_argument("--output", type=Path, required=True)
        add_esm_options(command)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.command == "train":
        if not (1 <= args.min_length <= args.max_length <= 63 and 0 < args.similarity <= 1 and args.folds >= 2):
            parser.error("Require 1–63 aa, similarity in (0,1] and at least two folds")
    else:
        if args.max_mic is not None and not (np.isfinite(args.max_mic) and args.max_mic > 0):
            parser.error("MIC cutoff must be finite and positive")
        for value in (args.max_hemolysis, args.max_general_toxicity, args.max_cytotoxicity):
            if value is not None and not 0 <= value <= 1:
                parser.error("Binary score cutoffs must be in [0,1]")
    try:
        (train if args.command == "train" else score)(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))
