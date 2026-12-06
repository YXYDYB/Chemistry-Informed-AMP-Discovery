"""Nested grouped feature, classifier, and training-redundancy search."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import add_esm_options, load_esm
from binary_toxicity import (ENDPOINT_FILES, ROOT, SequenceIndex, feature_views, metric_row,
                             read_endpoint, sequence_groups)


def shared_folds(datasets, union, groups, count, seed=42):
    flags = [set(d.loc[d.label.eq(label), "sequence"]) for d in datasets.values() for label in (0, 1)]
    patterns = np.array([sum(1 << j for j, s in enumerate(flags) if seq in s) for seq in union])
    keys, numbers = np.unique(patterns, return_counts=True)
    patterns[np.isin(patterns, keys[numbers < count])] = 0
    result = np.zeros(len(union), dtype=int)
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(union, patterns, groups), 1):
        result[test] = i
    return result


def redundancy_edges(sequences, y, levels):
    """Find direct neighbors within each label, with matching validated by edit similarity."""
    cutoff = min(levels)
    neighbors = [dict() for _ in sequences]
    if cutoff == 1:
        return neighbors
    index = SequenceIndex(sequences)
    for i, seq in enumerate(sequences):
        lengths = index.lengths[:i]
        possible = np.flatnonzero((y[:i] == y[i]) & (
            np.minimum(lengths, len(seq)) + 1e-12 >= cutoff * np.maximum(lengths, len(seq))))
        if not len(possible):
            continue
        for j, value in zip(possible, index.similarity(seq, possible)):
            if value + 1e-12 >= cutoff:
                neighbors[i][int(j)] = value
                neighbors[j][i] = value
    return neighbors


def representatives(indices, order, neighbors, level):
    if level == 1:
        return indices
    allowed = set(map(int, indices))
    kept = set()
    for i in order:
        if i in allowed and not any(j in kept and s + 1e-12 >= level for j, s in neighbors[i].items()):
            kept.add(i)
    return np.array(sorted(kept), dtype=int)


def trial_space(profile, esm):
    if profile == "wide90":
        features = ["aac", "physchem", "compact", "compact_dpc", "compact_terminal"]
        models = [
            ("logistic", {"C": 0.3}), ("logistic", {"C": 3.0}),
            ("extra_trees", {"n_estimators": 64, "min_samples_leaf": 2, "max_features": "sqrt"}),
            ("extra_trees", {"n_estimators": 96, "min_samples_leaf": 1, "max_features": "sqrt"}),
            ("random_forest", {"n_estimators": 64, "min_samples_leaf": 2, "max_features": "sqrt"}),
            ("hist_gradient_boosting", {"learning_rate": 0.08, "max_leaf_nodes": 15, "max_iter": 70}),
        ]
        if esm:
            features += ["esm", "compact_esm"]
        return [(view, name, params) for view in features for name, params in models]
    features = ["compact", "compact_dpc"]
    models = [("logistic", {"C": 0.3}), ("logistic", {"C": 3.0}),
              ("extra_trees", {"n_estimators": 48, "min_samples_leaf": 2, "max_features": "sqrt"})]
    if profile == "standard":
        features.insert(0, "aac")
        models += [("extra_trees", {"n_estimators": 160, "min_samples_leaf": 1, "max_features": "sqrt"}),
                   ("extra_trees", {"n_estimators": 160, "min_samples_leaf": 3, "max_features": 0.35}),
                   ("hist_gradient_boosting", {"learning_rate": 0.06, "max_leaf_nodes": 15}),
                   ("hist_gradient_boosting", {"learning_rate": 0.08, "max_leaf_nodes": 31})]
    if esm:
        features += ["esm", "compact_esm"]
    output = [(view, name, params) for view in features for name, params in models]
    if esm and profile == "standard":
        for view in ("esm", "compact_esm"):
            for size in (64, 128):
                for rate in (0.0003, 0.001):
                    output.append((view, "mlp", {"hidden_layer_sizes": (size,), "learning_rate_init": rate,
                                                 "alpha": 0.001, "max_iter": 80, "batch_size": 128}))
    return output


def estimator(name, params, jobs):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**params, max_iter=1500))
    if name == "extra_trees":
        return ExtraTreesClassifier(**params, n_jobs=jobs, random_state=42)
    if name == "random_forest":
        return RandomForestClassifier(**params, n_jobs=jobs, random_state=42)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**({"max_iter": 150} | params), early_stopping=False, random_state=42)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(**params, early_stopping=False, random_state=42))
    raise ValueError(name)


def choose(indices, y, groups, x, levels, order, neighbors, trials, args, context):
    splitter = StratifiedGroupKFold(args.inner_folds, shuffle=True, random_state=15)
    folds = [(indices[tr], indices[va]) for tr, va in splitter.split(indices, y[indices], groups[indices])]
    if any(np.unique(y[tr]).size != 2 or np.unique(y[va]).size != 2 for tr, va in folds):
        raise ValueError(f"{context}: inner fold missing one class")
    rows, best = [], {}
    for level in levels:
        curated = [(representatives(tr, order, neighbors, level), va) for tr, va in folds]
        counts = [len(tr) for tr, _ in curated]
        for view, name, params in trials:
            features = x[view]
            ap = []
            for tr, va in curated:
                model = estimator(name, params, args.jobs).fit(features[tr], y[tr])
                ap.append(average_precision_score(y[va], model.predict_proba(features[va])[:, 1]))
            entry = {**context, "redundancy_threshold": level, "feature_set": view, "algorithm": name,
                     "parameters": json.dumps(params, sort_keys=True), "inner_mean_ap": float(np.mean(ap)),
                     "inner_sd_ap": float(np.std(ap)), "inner_mean_n_train": float(np.mean(counts))}
            rows.append(entry)
            previous = best.get(level)
            if previous is None or entry["inner_mean_ap"] > previous[0]["inner_mean_ap"]:
                best[level] = (entry, params)
    return best, rows


def train(args):
    exclude = set(pd.read_csv(ROOT / "data/historical_linear.csv").sequence)
    datasets = {k: read_endpoint(args.data / f, args.min_length, args.max_length, exclude)
                for k, f in ENDPOINT_FILES.items()}
    if any(d.label.nunique() != 2 for d in datasets.values()):
        raise ValueError("Each endpoint needs both classes")
    union = sorted({s for d in datasets.values() for s in d.sequence})
    positions = {s: i for i, s in enumerate(union)}
    if args.group_map:
        group_map = pd.read_csv(args.group_map)
        prior = json.loads(args.group_map.with_name("run.json").read_text(encoding="utf-8"))
        if (prior["similarity"] != args.group_similarity or not group_map.sequence.is_unique or
                set(group_map.sequence) != set(union)):
            raise ValueError("Existing binary group map must match sequences and evaluation threshold")
        all_groups = group_map.set_index("sequence").loc[union, "group"].to_numpy()
    else:
        print(f"Grouping {len(union)} sequences at {args.group_similarity:.2f}", flush=True)
        all_groups = sequence_groups(union, args.group_similarity)
    if np.unique(all_groups).size < args.outer_folds:
        raise ValueError("Not enough outer sequence groups")
    all_folds = shared_folds(datasets, union, all_groups, args.outer_folds)
    levels = sorted(set(args.redundancy or ([0.90] if args.profile == "wide90" else [0.90, 0.95, 1.0])))
    trials = trial_space(args.profile, args.esm)
    esm = load_esm(args.esm, args.device) if args.esm else None
    all_x = feature_views(union, {view for view, _, _ in trials}, esm, args.batch_size)
    trial_rows, selected, pred, summary, bundle = [], [], [], [], {}
    combination_folds = []
    args.output.mkdir(parents=True, exist_ok=True)

    for endpoint, data in datasets.items():
        seq = data.sequence.tolist()
        idx = np.array([positions[s] for s in seq])
        y, groups, folds = data.label.to_numpy(), all_groups[idx], all_folds[idx]
        x = {view: f[idx] for view, f in all_x.items()}
        order = sorted(range(len(y)), key=lambda i: (-len(seq[i]), seq[i]))
        neighbors = redundancy_edges(seq, y, levels)
        # One prediction per untouched outer sequence and redundancy condition.
        for fold in range(1, args.outer_folds + 1):
            print(f"{endpoint} outer fold {fold}/{args.outer_folds}", flush=True)
            train_ids, test_ids = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            if np.unique(y[test_ids]).size != 2:
                raise ValueError(f"{endpoint}: outer test fold {fold} needs both classes")
            best, inner = choose(train_ids, y, groups, x, levels, order, neighbors, trials, args,
                                 {"endpoint": endpoint, "outer_fold": fold})
            trial_rows.extend(inner)
            preferred = max(levels, key=lambda level: best[level][0]["inner_mean_ap"])
            fold_predictions = {}
            for level, (trial, params) in best.items():
                kept = representatives(train_ids, order, neighbors, level)
                view, name = trial["feature_set"], trial["algorithm"]
                model = estimator(name, params, args.jobs).fit(x[view][kept], y[kept])
                score = model.predict_proba(x[view][test_ids])[:, 1]
                fold_predictions[(level, view, name, trial["parameters"])] = score
                selected.append({**trial, "outer_n_train": len(kept), "outer_selected": level == preferred,
                                 **{f"outer_{k}": v for k, v in metric_row(y[test_ids], score).items()}})
                pred.extend({"endpoint": endpoint, "sequence": seq[i], "group": groups[i], "outer_fold": fold,
                             "redundancy_threshold": level, "outer_selected": level == preferred,
                             "label": y[i], "score": p} for i, p in zip(test_ids, score))
            if args.profile == "wide90":
                frame = pd.DataFrame(inner)
                combination_keys = ["redundancy_threshold", "feature_set", "algorithm"]
                winners = frame.loc[frame.groupby(combination_keys, sort=False).inner_mean_ap.idxmax()]
                for trial in winners.to_dict("records"):
                    level, view, name, parameters = (trial[k] for k in [*combination_keys, "parameters"])
                    key = (level, view, name, parameters)
                    score = fold_predictions.get(key)
                    if score is None:
                        kept = representatives(train_ids, order, neighbors, level)
                        fitted = estimator(name, json.loads(parameters), args.jobs).fit(x[view][kept], y[kept])
                        score = fitted.predict_proba(x[view][test_ids])[:, 1]
                    combination_folds.append({**trial, **metric_row(y[test_ids], score)})

        print(f"{endpoint} final search on all training groups", flush=True)
        all_ids = np.arange(len(y))
        best, inner = choose(all_ids, y, groups, x, levels, order, neighbors, trials, args,
                             {"endpoint": endpoint, "outer_fold": "final_fit"})
        trial_rows.extend(inner)
        level = max(levels, key=lambda t: best[t][0]["inner_mean_ap"])
        choice, params = best[level]
        kept = representatives(all_ids, order, neighbors, level)
        view, name = choice["feature_set"], choice["algorithm"]
        model = estimator(name, params, args.jobs).fit(x[view][kept], y[kept])
        bundle[endpoint] = {"estimator": model, "feature_set": view, "sequences": [seq[i] for i in kept]}
        selected.append({**choice, "outer_n_train": len(kept), "outer_selected": True})
        for t in levels:
            reps = representatives(all_ids, order, neighbors, t)
            summary.append({"endpoint": endpoint, "threshold": t, "n_before": len(y), "n_after": len(reps),
                            "class0_after": int((y[reps] == 0).sum()), "class1_after": int((y[reps] == 1).sum())})

    predictions = pd.DataFrame(pred)
    metrics = []
    for endpoint, part in predictions.groupby("endpoint"):
        comparisons = [(str(t), part[part.redundancy_threshold == t]) for t in levels]
        comparisons.append(("inner_selected", part[part.outer_selected]))
        for label, table in comparisons:
            length = table.sequence.str.len()
            for subset, use in [("all", table), ("11_12_aa", table[length.isin([11, 12])]),
                                ("11_12_aa_3cys", table[length.isin([11, 12]) & table.sequence.str.count("C").eq(3)])]:
                row = metric_row(use.label.to_numpy(), use.score.to_numpy())
                row.update(endpoint=endpoint, strategy=label, subset=subset)
                metrics.append(row)
    for name, values in [("inner_trials", trial_rows), ("selected_models", selected),
                         ("outer_predictions", predictions), ("metrics", metrics), ("redundancy_counts", summary)]:
        pd.DataFrame(values).to_csv(args.output / f"{name}.csv", index=False)
    if combination_folds:
        combinations = pd.DataFrame(combination_folds)
        combinations.to_csv(args.output / "combination_outer_folds.csv", index=False)
        comparison = combinations.groupby(
            ["endpoint", "redundancy_threshold", "feature_set", "algorithm"], as_index=False
        ).agg(outer_folds=("outer_fold", "size"), mean_ap=("average_precision", "mean"),
              sd_ap=("average_precision", "std"), mean_auc=("roc_auc", "mean"),
              mean_mcc=("mcc_at_0_5", "mean"))
        comparison.sort_values(["endpoint", "mean_ap"], ascending=[True, False]).to_csv(
            args.output / "combination_summary.csv", index=False)
    pd.DataFrame({"sequence": union, "group": all_groups, "outer_fold": all_folds}).to_csv(
        args.output / "outer_folds.csv", index=False)
    metadata = {"esm": args.esm, "sklearn_version": sklearn.__version__, "min_length": args.min_length,
                "max_length": args.max_length, "group_similarity": args.group_similarity,
                "redundancy_thresholds": levels, "outer_folds": args.outer_folds, "inner_folds": args.inner_folds,
                "profile": args.profile, "selection_metric": "average_precision",
                "data_sha256": {k: hashlib.sha256((args.data / f).read_bytes()).hexdigest()
                                for k, f in ENDPOINT_FILES.items()}}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    joblib.dump({"metadata": metadata, "endpoints": bundle}, args.output / "binary_models.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["quick", "standard", "wide90"], default="quick")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--group-similarity", type=float, default=0.80)
    parser.add_argument("--group-map", type=Path, help="Optional sequence_folds.csv from binary_toxicity.py train")
    parser.add_argument("--redundancy", action="append", type=float, help="Repeat for each level; 1 keeps all unique")
    parser.add_argument("--min-length", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=35)
    parser.add_argument("--jobs", type=int, default=2)
    add_esm_options(parser)
    args = parser.parse_args()
    if args.profile == "wide90" and any(v != 0.90 for v in (args.redundancy or [0.90])):
        parser.error("wide90 fixes training redundancy at 0.90")
    levels = args.redundancy or ([0.90] if args.profile == "wide90" else [0.90, 0.95, 1])
    if not (1 <= args.min_length <= args.max_length <= 63 and 0 < args.group_similarity <= 1
            and min(args.outer_folds, args.inner_folds) >= 2 and args.batch_size >= 1
            and args.jobs != 0 and all(args.group_similarity <= v <= 1 for v in levels)):
        parser.error("Invalid length, fold, batch, thread, or redundancy threshold")
    try:
        train(args)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
