"""Refine hemolysis and general toxicity models with grouped nested CV."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef
from threadpoolctl import threadpool_limits

from binary_toxicity import ENDPOINT_FILES, ROOT, feature_views, metric_row, read_endpoint
from peptide_families import SCHEMA, TABLE_DIR, TABLES, build_blocks, combine, dimensions, feature_slices
from tune_binary import estimator
from tune_families import (GROUP_SIMILARITY, MAX_LENGTH, MIN_LENGTH, REDUNDANCY, SEED,
                           endpoint_splits, feature_subsets, file_sha, group_table, run_lock,
                           write_atomic, write_csv, write_json)

ET = "extra_trees"
HGB = "hist_gradient_boosting"
BASELINE = "wide90_fixed"
SHORT_LENGTHS = (11, 12)

PAIRS = {
    "hemolysis": [("compact", ET), ("compact_terminal", ET), ("S055", HGB), ("S085", ET)],
    "general_toxicity": [("compact_terminal", ET), ("S018", HGB), ("S092", HGB), ("S018", ET)],
}
BASELINE_PARAMETERS = {
    "hemolysis": {"n_estimators": 96, "min_samples_leaf": 1, "max_features": "sqrt"},
    "general_toxicity": {"n_estimators": 64, "min_samples_leaf": 2, "max_features": "sqrt"},
}


def grids(smoke):
    if smoke:
        return {
            ET: [{"n_estimators": n, "min_samples_leaf": 2, "max_features": "sqrt"} for n in (4, 8)],
            HGB: [{"learning_rate": 0.08, "max_iter": n, "max_leaf_nodes": 15,
                   "min_samples_leaf": 10} for n in (4, 8)],
        }
    return {
        ET: [dict(n_estimators=n, min_samples_leaf=leaf, max_features=features)
             for n, leaf, features in product((64, 96, 256), (1, 2), ("sqrt", 0.3))],
        HGB: [dict(learning_rate=rate, max_iter=steps, max_leaf_nodes=nodes, min_samples_leaf=leaf)
              for (rate, steps), nodes, leaf in product(((0.04, 140), (0.08, 70), (0.08, 140)),
                                                        (15, 31), (10, 20))],
    }


def pair_name(view, algorithm):
    return f"{view}__{algorithm}"


def load_datasets(args):
    excluded = set(pd.read_csv(ROOT / "data/historical_linear.csv").sequence)
    datasets = {key: read_endpoint(args.data / filename, MIN_LENGTH, MAX_LENGTH, excluded)
                for key, filename in ENDPOINT_FILES.items()}
    if args.smoke:
        datasets = {key: pd.concat([part.sample(min(len(part), 45), random_state=SEED)
                                    for _, part in data.groupby("label")]).sort_index().reset_index(drop=True)
                    for key, data in datasets.items()}
    for key, data in datasets.items():
        if data.label.nunique() != 2:
            raise ValueError(f"{key}: both labels are required")
    return datasets


def manifest(args, folds, families, grid):
    pair_count = sum(len(pairs) for pairs in PAIRS.values())
    trials = sum(len(grid[algorithm]) for pairs in PAIRS.values() for _, algorithm in pairs)
    n_endpoints = len(PAIRS)
    return {
        "profile": "smoke" if args.smoke else "refined_5x5",
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "esm": None,
        "min_length": MIN_LENGTH,
        "max_length": MAX_LENGTH,
        "group_similarity": GROUP_SIMILARITY,
        "training_redundancy": REDUNDANCY,
        "outer_folds": folds,
        "inner_folds": folds,
        "outer_seed": args.outer_seed,
        "inner_seed": 15,
        "pair_ap_tolerance": args.ap_tolerance,
        "feature_families": {key: list(value) for key, value in families.items()},
        "pairs": {key: [pair_name(*pair) for pair in pairs] for key, pairs in PAIRS.items()},
        "grid": grid,
        "fixed_baselines": BASELINE_PARAMETERS,
        "descriptor_schema": SCHEMA,
        "descriptor_tables_sha256": {name: file_sha(TABLE_DIR / name) for name in TABLES},
        "data_sha256": {key: file_sha(args.data / name) for key, name in ENDPOINT_FILES.items()},
        "historical_exclusions_sha256": file_sha(ROOT / "data/historical_linear.csv"),
        "code_sha256": {path.name: file_sha(path) for path in sorted(ROOT.glob("*.py"))},
        "positive_label_source": {"hemolysis": "hemolysis_raw.csv ACTIVITY=1",
                                  "general_toxicity": "ToxinPred 3.0 train_pos.csv"},
        "fit_plan": {
            "outer_inner_search": folds * folds * trials,
            "outer_pair_refits": folds * pair_count,
            "outer_fixed_baselines": folds * n_endpoints,
            "final_inner_search": folds * trials,
            "final_refits": n_endpoints,
        },
    }


def prepare(args, metadata, datasets, folds, families):
    config_path = args.output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Inputs or search settings changed. Use a new output directory.")
        check_groups(args.output)
    elif (args.output / "checkpoints").exists():
        raise ValueError("Checkpoints exist without matching run.json. Use a new output directory.")
    groups = group_table(datasets, folds, args.output, seed=args.outer_seed)
    sizes = dimensions(MAX_LENGTH)
    compact_columns = feature_views(["ACDEA"], {"compact", "compact_terminal"}, None, 1)
    rows = []
    for endpoint, pairs in PAIRS.items():
        for view, algorithm in pairs:
            family_set = families.get(view, ())
            columns = (sum(sizes[key] - skip for key, skip in feature_slices(family_set))
                       if family_set else compact_columns[view].shape[1])
            rows.append({"endpoint": endpoint, "pair": pair_name(view, algorithm), "feature_set": view,
                         "algorithm": algorithm, "families": "+".join(family_set),
                         "feature_columns": columns, "parameter_sets": len(metadata["grid"][algorithm])})
    write_csv(args.output / "feature_manifest.csv", pd.DataFrame(rows))
    counts = []
    for endpoint, data in datasets.items():
        indexed = data.merge(groups, on="sequence", validate="one_to_one")
        for stage, part in [("all", indexed), *indexed.groupby("outer_fold")]:
            if part.label.nunique() != 2:
                raise ValueError(f"{endpoint} outer fold {stage}: both classes are required")
            for subset, mask in subset_masks(part.sequence).items():
                labels = part.loc[mask, "label"]
                counts.append({"endpoint": endpoint, "outer_fold": stage, "subset": subset,
                               "n": len(labels), "label_0": int(labels.eq(0).sum()),
                               "label_1": int(labels.eq(1).sum())})
    write_csv(args.output / "dataset_summary.csv", pd.DataFrame(counts))
    write_json(args.output / "groups_sha256.json", {"sha256": file_sha(args.output / "outer_folds.csv")})
    write_json(config_path, metadata)
    print(f"Prepared {len(groups):,} unique sequences across endpoints. Planned fits: "
          f"{sum(metadata['fit_plan'].values()):,}.", flush=True)


def check_groups(output):
    digest = json.loads((output / "groups_sha256.json").read_text(encoding="utf-8"))["sha256"]
    if file_sha(output / "outer_folds.csv") != digest:
        raise ValueError("Prepared outer_folds.csv changed. Use a new output directory.")


def subset_masks(sequences):
    short = sequences.str.len().isin(SHORT_LENGTHS).to_numpy()
    return {"all": np.ones(len(sequences), dtype=bool), "11_12_aa": short,
            "11_12_aa_3cys": short & sequences.str.count("C").eq(3).to_numpy()}


def make_features(sequences, pairs, families):
    views = {view for view, _ in pairs}
    descriptor_views = {view: families[view] for view in views if view in families}
    requested = {family for subset in descriptor_views.values() for family in subset}
    blocks = build_blocks(sequences, requested, MAX_LENGTH)
    features = feature_views(sequences, views - descriptor_views.keys(), None, 1)
    features.update({view: combine(blocks, subset) for view, subset in descriptor_views.items()})
    return features


def compute_trial(x, y, short, inner, algorithm, params, jobs):
    ap = []
    scores = np.full(len(y), np.nan)
    for train, validation in inner:
        model = estimator(algorithm, params, jobs).fit(x[train], y[train])
        score = model.predict_proba(x[validation])[:, 1]
        scores[validation] = score
        ap.append(float(average_precision_score(y[validation], score)))
    short_eval = short & np.isfinite(scores)
    short_y = y[short_eval]
    short_ap = (float(average_precision_score(short_y, scores[short_eval]))
                if np.unique(short_y).size == 2 else None)
    return {"parameters": params, "inner_mean_ap": float(np.mean(ap)),
            "inner_sd_ap": float(np.std(ap, ddof=1)), "inner_ap_by_fold": ap,
            "inner_short_ap": short_ap, "inner_short_n": len(short_y),
            "inner_short_positives": int(short_y.sum())}, scores


def short_ap_key(row):
    value = row["inner_short_ap"]
    return value if value is not None else -1.0


def evaluate_pair(path, view, algorithm, grid, x, y, short, kept, test, inner, jobs):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    trials, best, best_scores = [], None, None
    for params in grid:
        trial, scores = compute_trial(x, y, short, inner, algorithm, params, jobs)
        trial.update(feature_set=view, algorithm=algorithm, pair=pair_name(view, algorithm),
                     feature_columns=x.shape[1])
        trials.append(trial)
        rank = (trial["inner_mean_ap"], short_ap_key(trial))
        if best is None or rank > (best["inner_mean_ap"], short_ap_key(best)):
            best, best_scores = trial, scores
    positive_scores = best_scores[(y == 1) & np.isfinite(best_scores)]
    result = {"trials": trials, "best": best, "inner_positive_scores": positive_scores.tolist()}
    if test is not None:
        model = estimator(algorithm, best["parameters"], jobs).fit(x[kept], y[kept])
        result["test_scores"] = model.predict_proba(x[test])[:, 1].tolist()
    write_json(path, result)
    return result


def choose_pair(results, tolerance):
    best_ap = max(item["best"]["inner_mean_ap"] for item in results)
    close = [item for item in results if item["best"]["inner_mean_ap"] >= best_ap - tolerance]
    return max(close, key=lambda item: (short_ap_key(item["best"]), item["best"]["inner_mean_ap"],
                                        -item["best"]["feature_columns"]))


def decision_threshold(item, minimum_recall):
    if minimum_recall is None:
        return 0.5
    positives = np.sort(item["inner_positive_scores"])[::-1]
    position = math.ceil(minimum_recall * len(positives)) - 1
    return float(positives[position])


def csv_trial(row):
    return {key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
            for key, value in row.items()}


def threshold_metrics(y, pred):
    positive = y == 1
    tp, fp = int((pred & positive).sum()), int((pred & ~positive).sum())
    fn, tn = int((~pred & positive).sum()), int((~pred & ~positive).sum())
    has_both = tp + fn > 0 and tn + fp > 0
    return {
        "acc": (tp + tn) / len(y) if len(y) else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "mcc": float(matthews_corrcoef(y, pred)) if has_both else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if has_both else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def metrics(y, scores, thresholds):
    out = metric_row(y, scores)
    out.update({f"{key}_at_0_5": value for key, value in threshold_metrics(y, scores >= 0.5).items()})
    out.update({f"{key}_at_decision_threshold": value
                for key, value in threshold_metrics(y, scores >= thresholds).items()})
    return out


def predictions(endpoint, fold, name, entry, part, indexed, scores, threshold):
    scores = np.asarray(scores)
    return pd.DataFrame({"endpoint": endpoint, "outer_fold": fold, "comparison": name,
                         "feature_set": entry["feature_set"], "algorithm": entry["algorithm"],
                         "sequence": part.sequence.to_numpy(), "group": indexed.group.to_numpy(),
                         "label": part.label.to_numpy(dtype=int), "score": scores,
                         "decision_threshold": threshold, "prediction_at_0_5": (scores >= 0.5).astype(int),
                         "prediction_at_decision_threshold": (scores >= threshold).astype(int)})


def run_endpoint(args, endpoint, data, groups, families, grid, folds):
    pairs = PAIRS[endpoint]
    sequences = data.sequence.tolist()
    y = data.label.to_numpy(dtype=int)
    short = subset_masks(data.sequence)["11_12_aa"]
    indexed = groups.set_index("sequence").loc[sequences]
    features = make_features(sequences, pairs, families)
    selected, trials, predicted, bundle = [], [], [], None
    stages = ["final_fit"] if args.stage == "fit" else range(1, folds + 1)
    for fold, kept, test, inner in endpoint_splits(endpoint, sequences, y, indexed.group.to_numpy(),
                                                   indexed.outer_fold.to_numpy(), folds, stages=stages):
        directory = args.output / "checkpoints" / endpoint / str(fold)
        directory.mkdir(parents=True, exist_ok=True)
        results = []
        for view, algorithm in pairs:
            name = pair_name(view, algorithm)
            path = directory / f"{name}.json"
            resumed = path.exists()
            result = evaluate_pair(path, view, algorithm, grid[algorithm], features[view], y, short,
                                   kept, test, inner, args.jobs)
            results.append(result)
            trials.extend({"endpoint": endpoint, "outer_fold": fold, **csv_trial(row)}
                          for row in result["trials"])
            status = "reused" if resumed else "done"
            print(f"{endpoint} stage {fold}: {name} {status}; "
                  f"inner AP={result['best']['inner_mean_ap']:.5f}", flush=True)
        winner = choose_pair(results, args.ap_tolerance)
        best = winner["best"]
        threshold = decision_threshold(winner, args.min_recall)
        row = {"endpoint": endpoint, "outer_fold": fold, **csv_trial(best),
               "decision_threshold": threshold, "n_train_after_redundancy": len(kept),
               "train_label_1": int(y[kept].sum()), "train_label_0": int((y[kept] == 0).sum())}
        if test is None:
            view = best["feature_set"]
            model = estimator(best["algorithm"], best["parameters"], args.jobs).fit(features[view][kept], y[kept])
            bundle = {"estimator": model, "feature_set": view, "decision_threshold": threshold,
                      "sequences": [sequences[index] for index in kept]}
            if view in families:
                bundle["families"] = families[view]
        else:
            part, test_indexed = data.iloc[test], indexed.iloc[test]
            row.update({f"outer_{key}": value for key, value in
                        metrics(y[test], np.asarray(winner["test_scores"]), threshold).items()})
            predicted.append(predictions(endpoint, fold, "inner_selected", best, part, test_indexed,
                                         winner["test_scores"], threshold))
            for item in results:
                entry = item["best"]
                predicted.append(predictions(endpoint, fold, entry["pair"], entry, part, test_indexed,
                                             item["test_scores"], decision_threshold(item, args.min_recall)))
            path = directory / f"{BASELINE}.json"
            if path.exists():
                baseline_scores = json.loads(path.read_text(encoding="utf-8"))
            else:
                baseline_x = features["compact_terminal"]
                model = estimator(ET, BASELINE_PARAMETERS[endpoint], args.jobs).fit(baseline_x[kept], y[kept])
                baseline_scores = model.predict_proba(baseline_x[test])[:, 1].tolist()
                write_json(path, baseline_scores)
            predicted.append(predictions(endpoint, fold, BASELINE,
                                         {"feature_set": "compact_terminal", "algorithm": ET},
                                         part, test_indexed, baseline_scores, 0.5))
        selected.append(row)
    return selected, trials, predicted, bundle


def metrics_rows(frame, keys):
    for group_keys, part in frame.groupby(keys, sort=True):
        group = dict(zip(keys, group_keys, strict=True))
        for subset, mask in subset_masks(part.sequence).items():
            sub = part.loc[mask]
            yield {**group, "subset": subset, **metrics(sub.label.to_numpy(), sub.score.to_numpy(),
                                                        sub.decision_threshold.to_numpy())}


def write_evaluation(output, results, min_recall):
    selected, trials, predicted, _ = zip(*results, strict=True)
    frame = pd.concat([part for parts in predicted for part in parts], ignore_index=True)
    if frame.duplicated(["endpoint", "comparison", "sequence"]).any():
        raise RuntimeError("Duplicate outer test predictions")
    fold_metrics = pd.DataFrame(metrics_rows(frame, ["endpoint", "comparison", "outer_fold"]))
    pooled = pd.DataFrame(metrics_rows(frame, ["endpoint", "comparison"]))
    join_keys = ["endpoint", "outer_fold", "subset"]
    baseline = fold_metrics.loc[fold_metrics.comparison.eq(BASELINE), [*join_keys, "average_precision"]]
    baseline = baseline.rename(columns={"average_precision": "baseline_ap"})
    fold_metrics = fold_metrics.merge(baseline, on=join_keys, validate="many_to_one")
    fold_metrics["ap_delta_vs_wide90_fixed"] = fold_metrics.average_precision - fold_metrics.baseline_ap
    comparison = fold_metrics.groupby(["endpoint", "comparison", "subset"], as_index=False).agg(
        folds_with_ap=("average_precision", "count"), mean_ap=("average_precision", "mean"),
        sd_ap=("average_precision", "std"), mean_ap_delta=("ap_delta_vs_wide90_fixed", "mean"),
        mean_acc_at_0_5=("acc_at_0_5", "mean"))
    comparison = comparison.sort_values(["endpoint", "subset", "mean_ap"],
                                        ascending=[True, True, False])
    (output / "evaluation_complete.json").unlink(missing_ok=True)
    write_csv(output / "selected_models.csv", pd.DataFrame([row for part in selected for row in part]))
    write_csv(output / "inner_trials.csv", pd.DataFrame([row for part in trials for row in part]))
    write_csv(output / "outer_predictions.csv", frame)
    write_csv(output / "combination_outer_folds.csv", fold_metrics)
    write_csv(output / "combination_summary.csv", comparison)
    write_csv(output / "metrics.csv", pooled)
    write_json(output / "evaluation_complete.json", {"minimum_recall": min_recall})


def write_final(output, results, metadata, min_recall):
    selected, trials, _, models = zip(*results, strict=True)
    write_csv(output / "final_models.csv", pd.DataFrame([row for part in selected for row in part]))
    write_csv(output / "final_inner_trials.csv", pd.DataFrame([row for part in trials for row in part]))
    bundle = {"metadata": {**metadata, "minimum_recall": min_recall},
              "endpoints": dict(zip(PAIRS, models, strict=True))}
    write_atomic(output / "binary_models.joblib", lambda path: joblib.dump(bundle, path, compress=3))


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    folds = 2 if args.smoke else 5
    full_subsets = feature_subsets(False)
    families = {view: full_subsets[view] for pairs in PAIRS.values() for view, _ in pairs
                if view in full_subsets}
    grid = grids(args.smoke)
    with run_lock(args.output):
        metadata = manifest(args, folds, families, grid)
        datasets = load_datasets(args)
        if args.stage == "prepare":
            prepare(args, metadata, datasets, folds, families)
            return
        config = args.output / "run.json"
        if not config.exists():
            raise ValueError("Run the prepare stage first, with the same output directory.")
        if json.loads(config.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Inputs or search settings changed. Use a new output directory.")
        check_groups(args.output)
        groups = group_table(datasets, folds, args.output, seed=args.outer_seed)
        if args.stage == "fit":
            marker = args.output / "evaluation_complete.json"
            if not marker.exists():
                raise ValueError("Complete evaluate before final fitting.")
            if json.loads(marker.read_text(encoding="utf-8"))["minimum_recall"] != args.min_recall:
                raise ValueError("Use the same --min-recall as the evaluate stage.")
        with threadpool_limits(limits=args.jobs, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            results = [run_endpoint(args, key, data, groups, families, grid, folds)
                       for key, data in datasets.items()]
        if args.stage == "evaluate":
            write_evaluation(args.output, results, args.min_recall)
        else:
            write_final(args.output, results, metadata, args.min_recall)
        print(f"{args.stage} complete: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "evaluate", "fit"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--outer-seed", type=int, default=SEED)
    parser.add_argument("--ap-tolerance", type=float, default=0.002,
                        help="Maximum inner mean AP gap to consider a tie between feature/algorithm pairs")
    parser.add_argument("--min-recall", type=float,
                        help="Optional minimum inner OOF positive recall for choosing a decision threshold")
    parser.add_argument("--smoke", action="store_true", help="Small two-fold test with reduced grids")
    args = parser.parse_args()
    if args.jobs < 1 or not 0 <= args.ap_tolerance <= 1:
        parser.error("Require --jobs >= 1 and --ap-tolerance in [0, 1].")
    if not 0 <= args.outer_seed < 2 ** 32:
        parser.error("--outer-seed must be between 0 and 2**32 - 1.")
    if args.min_recall is not None and not 0 < args.min_recall <= 1:
        parser.error("--min-recall must be in (0, 1].")
    if args.output is None:
        args.output = ROOT / "results" / ("refined_smoke" if args.smoke else "refined_5x5")
    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
