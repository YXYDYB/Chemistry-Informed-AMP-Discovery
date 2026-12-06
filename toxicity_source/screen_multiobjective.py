"""Combine linear MIC with assay-specific HC50 and CC50 predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from benchmark import (AA, add_esm_options, descriptors, embeddings, group_sequences, load_esm,
                       pair_distances)

OPERATORS = {"=": 0, ">": 1, ">=": 1, "<": -1, "<=": -1}
ENDPOINTS = ("hc50", "cc50")


def sequence_table(path, required):
    frame = pd.read_csv(path, keep_default_na=False)
    absent = sorted(set(required) - set(frame.columns))
    if absent:
        raise ValueError(f"{path}: missing columns {', '.join(absent)}")
    if frame.empty or not frame.sequence.astype(str).str.fullmatch(f"[{AA}]+").all():
        raise ValueError(f"{path}: expected nonempty uppercase canonical peptide sequences")
    return frame


def positive_values(series, name):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{name}: all concentrations must be finite positive numbers in µM")
    return values


def assay_table(path, endpoint):
    frame = sequence_table(path, {"sequence", "assay_context", "operator", f"{endpoint}_um"})
    contexts = frame.assay_context.astype(str).str.strip().unique()
    if len(contexts) != 1 or not contexts[0]:
        raise ValueError(f"{path}: use exactly one documented assay context per file")
    if not frame.sequence.is_unique:
        raise ValueError(f"{path}: consolidate same-assay replicates to one record per sequence")
    operators = frame.operator.astype(str).str.strip().replace({"≥": ">=", "≤": "<="})
    if not operators.isin(OPERATORS).all():
        raise ValueError(f"{path}: operator must be =, >, >=, < or <=")
    values = positive_values(frame[f"{endpoint}_um"], f"{path}:{endpoint}_um")
    return frame.sequence.tolist(), contexts[0], np.log2(values), operators.map(OPERATORS).to_numpy()


def bound_residual(prediction, labels, operators):
    error = prediction - labels
    error[operators == 1] = np.minimum(error[operators == 1], 0)
    error[operators == -1] = np.maximum(error[operators == -1], 0)
    return error


def fit_predict(train_features, labels, operators, test_features):
    exact = labels[operators == 0]
    if len(exact) < 2:
        raise ValueError("Each training fold needs at least two exact concentration measurements")
    scaler = StandardScaler()
    x = scaler.fit_transform(train_features)
    penalty = 0.5

    def objective(params):
        weights, intercept = params[:-1], params[-1]
        error = bound_residual(x @ weights + intercept, labels, operators)
        loss = 0.5 * (np.mean(error**2) + penalty * np.dot(weights, weights))
        gradient = np.r_[x.T @ error / len(error) + penalty * weights, error.mean()]
        return loss, gradient

    initial = np.r_[np.zeros(x.shape[1]), np.median(exact)]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Endpoint fit failed: {result.message}")
    return scaler.transform(test_features) @ result.x[:-1] + result.x[-1]


def assess_endpoint(x, y, op, sequences, threshold):
    lengths = np.array([len(sequence) for sequence in sequences])
    groups = group_sequences(pair_distances(sequences), lengths, threshold)
    if len(set(groups)) < 5:
        raise ValueError("At least five sequence groups are required for fivefold evaluation")
    held_out = np.empty(len(sequences))
    fold_id = np.empty(len(sequences), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(5).split(x, groups=groups), 1):
        held_out[test] = fit_predict(x[train], y[train], op[train], x[test])
        fold_id[test] = fold
    output = pd.DataFrame({"sequence": sequences, "group": groups, "fold": fold_id,
                           "label_or_bound_log2_um": y, "bound_type": op, "predicted_log2_um": held_out})
    target = np.isin(lengths, [11, 12]) & np.array([s.count("C") == 3 for s in sequences])
    summary = {}
    for name, mask in [("all", np.ones(len(y), dtype=bool)), ("11_12_aa_3_cys", target)]:
        exact, bound = mask & (op == 0), mask & (op != 0)
        rho = None
        if np.unique(held_out[exact]).size > 1 and np.unique(y[exact]).size > 1:
            rho = float(spearmanr(y[exact], held_out[exact]).statistic)
        summary[name] = {
            "n_exact": int(exact.sum()), "n_censored": int(bound.sum()),
            "mae_exact_log2": float(np.abs(held_out[exact] - y[exact]).mean()) if exact.any() else None,
            "spearman_exact": rho,
            "censoring_bound_satisfaction_fraction": float(np.mean(
                bound_residual(held_out[bound], y[bound], op[bound]) == 0)) if bound.any() else None,
        }
    return output, summary


def non_dominated(objectives):
    """Mark the first Pareto front with all objectives expressed as minimization."""
    return np.array([not np.any(np.all(objectives <= row, axis=1) &
                                np.any(objectives < row, axis=1)) for row in objectives], dtype=bool)


def screen(args):
    data = sequence_table(args.candidates, {"sequence", args.mic_column})
    mic = positive_values(data[args.mic_column], args.mic_column)
    data[args.mic_column] = mic
    eligible = np.ones(len(data), dtype=bool)
    if "passes_similarity_cutoff" in data:
        values = data.passes_similarity_cutoff.astype(str).str.lower()
        if not values.isin({"true", "false"}).all():
            raise ValueError("passes_similarity_cutoff must contain only True or False")
        eligible &= values.eq("true").to_numpy()
    if args.max_mic is not None:
        eligible &= mic <= args.max_mic

    tables = {endpoint: getattr(args, f"{endpoint}_data") for endpoint in ENDPOINTS}
    assays = {endpoint: assay_table(path, endpoint) for endpoint, path in tables.items() if path is not None}
    sequences = sorted(set(data.sequence).union(*(table[0] for table in assays.values())))
    seq_index = {sequence: i for i, sequence in enumerate(sequences)}
    candidate_index = [seq_index[sequence] for sequence in data.sequence]
    features = descriptors(sequences)
    if args.esm:
        encoded = embeddings(sequences, load_esm(args.esm, args.device), args.batch_size)
        features = np.hstack((features, encoded))

    summaries, predictions = {}, {}
    objectives = [np.log2(mic)]
    for endpoint, (assay_sequences, context, y, op) in assays.items():
        train_features = features[[seq_index[s] for s in assay_sequences]]
        held_out, cv = assess_endpoint(train_features, y, op, assay_sequences, args.similarity)
        predicted = fit_predict(train_features, y, op, features[candidate_index])
        predicted_um = np.exp2(predicted)
        if not np.isfinite(predicted_um).all() or (predicted_um <= 0).any():
            raise RuntimeError(f"{endpoint}: predictions fell outside the numeric concentration range")
        data[f"{endpoint}_training_sequence_match"] = data.sequence.isin(assay_sequences)
        data[f"{endpoint}_predicted_um"] = predicted_um
        data[f"{endpoint}_over_mic_predicted"] = predicted_um / mic
        objectives.append(-predicted)
        minimum = getattr(args, f"min_{endpoint}")
        if minimum is not None:
            eligible &= predicted_um >= minimum
        predictions[endpoint] = held_out
        summaries[endpoint] = {"assay_context": context, "observations": len(y),
                               "input_sha256": hashlib.sha256(tables[endpoint].read_bytes()).hexdigest(),
                               "grouped_cv": cv}

    data["passes_prediction_filters"] = eligible
    front = np.zeros(len(data), dtype=bool)
    if eligible.any():
        front[eligible] = non_dominated(np.column_stack(objectives)[eligible])
    data["pareto_front"] = front
    data = data.sort_values(["passes_prediction_filters", "pareto_front", args.mic_column, "sequence"],
                            ascending=[False, False, True, True])
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output / "multiobjective_candidates.csv", index=False)
    for endpoint, held_out in predictions.items():
        held_out.to_csv(args.output / f"{endpoint}_grouped_predictions.csv", index=False)
    metadata = {"scope": "linear peptides", "features": "descriptors + frozen ESM" if args.esm else "descriptors",
                "esm": args.esm, "mic_column": args.mic_column, "group_similarity_threshold": args.similarity,
                "max_mic_um": args.max_mic, "min_hc50_um": args.min_hc50, "min_cc50_um": args.min_cc50,
                "endpoints": summaries, "unscored_endpoints": [e for e in ENDPOINTS if e not in assays],
                "n_candidate_rows": len(data), "n_pareto_rows": int(front.sum())}
    (args.output / "multiobjective_run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="candidate_scores.csv from design.py")
    parser.add_argument("--mic-column", default="descriptor_hgb_predicted_mic_um")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-mic", type=float, help="Optional predicted MIC ceiling in µM")
    for endpoint in ENDPOINTS:
        parser.add_argument(f"--{endpoint}-data", type=Path, help="Curated single-assay endpoint data in µM")
        parser.add_argument(f"--min-{endpoint}", type=float, help="Optional predicted endpoint floor in µM")
    parser.add_argument("--similarity", type=float, default=0.8)
    add_esm_options(parser)
    args = parser.parse_args()
    if not any(getattr(args, f"{e}_data") for e in ENDPOINTS):
        parser.error("Provide --hc50-data, --cc50-data or both")
    if not 0 < args.similarity <= 1 or args.batch_size < 1:
        parser.error("Require 0 < similarity <= 1 and positive batch size")
    for endpoint in ENDPOINTS:
        if getattr(args, f"min_{endpoint}") is not None and getattr(args, f"{endpoint}_data") is None:
            parser.error(f"--min-{endpoint} requires --{endpoint}-data")
    for threshold in (args.max_mic, args.min_hc50, args.min_cc50):
        if threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
            parser.error("Concentration filters must be finite and positive")
    try:
        screen(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
