"""Search 100 descriptor subsets and four classifiers for two binary endpoints."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from binary_toxicity import ENDPOINT_FILES, ROOT, metric_row, read_endpoint, sequence_groups
from peptide_families import FAMILIES, SCHEMA, TABLE_DIR, TABLES, build_blocks, combine, dimensions, feature_slices
from tune_binary import estimator, redundancy_edges, representatives, shared_folds

GROUP_SIMILARITY = 0.80
REDUNDANCY = 0.90
MIN_LENGTH, MAX_LENGTH = 5, 35
SEED = 42
ALGORITHMS = {
    "logistic": {"C": 0.3},
    "extra_trees": {"n_estimators": 64, "min_samples_leaf": 2, "max_features": "sqrt"},
    "random_forest": {"n_estimators": 64, "min_samples_leaf": 2, "max_features": "sqrt"},
    "hist_gradient_boosting": {"learning_rate": 0.08, "max_leaf_nodes": 15, "max_iter": 70},
}


def feature_subsets(smoke):
    rng = random.Random(SEED)
    singles = [(family,) for family in FAMILIES]
    subsets = [*singles, FAMILIES]
    for size, count in zip(range(2, 7), (17, 17, 16, 16, 16)):
        sampled = set()
        while len(sampled) < count:
            indices = tuple(sorted(rng.sample(range(len(FAMILIES)), size)))
            if indices not in sampled:
                sampled.add(indices)
                subsets.append(tuple(FAMILIES[i] for i in indices))
    manifest = {f"S{i:03d}": subset for i, subset in enumerate(subsets, 1)}
    if smoke:
        return {key: manifest[key] for key in ("S001", "S018", "S019")}
    if len(set(manifest.values())) != 100:
        raise RuntimeError("The search requires 100 unique feature subsets")
    return manifest


def write_atomic(path, writer):
    temporary = path.with_name(path.name + ".tmp")
    writer(temporary)
    temporary.replace(path)


def write_json(path, value):
    write_atomic(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    write_atomic(path, lambda p: frame.to_csv(p, index=False))


@contextmanager
def run_lock(directory):
    """Release the OS lock automatically after interrupt or process exit."""
    with (directory / "run.lock").open("a+b") as file:
        if file.tell() == 0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Output is locked by another process: {directory}") from error
        yield


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_plan(subsets, algorithms, fold_count):
    combinations = len(subsets) * len(algorithms)
    return {
        "outer_inner_search": fold_count * fold_count * combinations,
        "outer_combination_evaluation": fold_count * combinations,
        "final_inner_search": fold_count * combinations,
        "final_refit": 1,
    }


def make_metadata(args, subsets, algorithms, fold_count, plan):
    files = (ROOT / name for name in (
        "tune_families.py", "peptide_families.py", "binary_toxicity.py", "tune_binary.py",
        "benchmark.py", "screen_multiobjective.py",
    ))
    return {
        "profile": "17families_smoke" if args.smoke else "17families_5x5",
        "esm": None,
        "descriptor_schema": SCHEMA,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "min_length": MIN_LENGTH,
        "max_length": MAX_LENGTH,
        "group_similarity": GROUP_SIMILARITY,
        "redundancy_threshold": REDUNDANCY,
        "outer_folds": fold_count,
        "inner_folds": fold_count,
        "outer_seed": SEED,
        "inner_seed": 15,
        "selection_metric": "mean_inner_average_precision",
        "fit_plan_per_endpoint": plan,
        "expected_fits": len(ENDPOINT_FILES) * sum(plan.values()),
        "subsets": {key: list(families) for key, families in subsets.items()},
        "algorithms": algorithms,
        "data_sha256": {key: file_sha(args.data / filename) for key, filename in ENDPOINT_FILES.items()},
        "holdout_sha256": file_sha(ROOT / "data/historical_linear.csv"),
        "descriptor_tables_sha256": {name: file_sha(TABLE_DIR / name) for name in TABLES},
        "code_sha256": {path.name: file_sha(path) for path in files},
    }


def load_data(args):
    excluded = set(pd.read_csv(ROOT / "data/historical_linear.csv").sequence)
    datasets = {key: read_endpoint(args.data / filename, MIN_LENGTH, MAX_LENGTH, excluded)
                for key, filename in ENDPOINT_FILES.items()}
    if any(data.label.nunique() != 2 for data in datasets.values()):
        raise ValueError("Each endpoint must have both classes after filtering")
    if args.smoke:
        # Exercise the actual input files with a small deterministic sample.
        datasets = {key: pd.concat([part.sample(min(len(part), 45), random_state=SEED)
                                    for _, part in data.groupby("label")]).sort_index().reset_index(drop=True)
                    for key, data in datasets.items()}
    return datasets


def group_table(datasets, fold_count, directory, seed=SEED):
    union = sorted({sequence for data in datasets.values() for sequence in data.sequence})
    path = directory / "outer_folds.csv"
    if path.exists():
        table = pd.read_csv(path)
        if (table.sequence.tolist() != union or table.group.isna().any() or
                not table.outer_fold.isin(range(1, fold_count + 1)).all() or
                table.groupby("group").outer_fold.nunique().max() != 1):
            raise ValueError("Saved group table is inconsistent with this search")
        return table
    print(f"Grouping {len(union):,} sequences at {GROUP_SIMILARITY:.2f}", flush=True)
    groups = sequence_groups(union, GROUP_SIMILARITY)
    table = pd.DataFrame({"sequence": union, "group": groups,
                          "outer_fold": shared_folds(datasets, union, groups, fold_count, seed=seed)})
    write_csv(path, table)
    return table


def check_classes(y, ids, description):
    if np.unique(y[ids]).size != 2:
        raise ValueError(f"{description} must contain both classes after grouping/redundancy filtering")


def endpoint_splits(endpoint, sequences, y, groups, outer_folds, fold_count, stages=None):
    order = sorted(range(len(sequences)), key=lambda i: (-len(sequences[i]), sequences[i]))
    neighbors = redundancy_edges(sequences, y, [REDUNDANCY])
    splitter = StratifiedGroupKFold(fold_count, shuffle=True, random_state=15)
    if stages is None:
        stages = [*range(1, fold_count + 1), "final_fit"]
    for fold in stages:
        if fold == "final_fit":
            pool, test = np.arange(len(y)), None
        else:
            pool, test = np.flatnonzero(outer_folds != fold), np.flatnonzero(outer_folds == fold)
            check_classes(y, test, f"{endpoint}, outer test fold {fold}")
        context = f"{endpoint}, stage {fold}"
        kept = representatives(pool, order, neighbors, REDUNDANCY)
        check_classes(y, kept, f"{context}, refit")
        inner = []
        for i, (train, validation) in enumerate(splitter.split(pool, y[pool], groups[pool]), 1):
            train = representatives(pool[train], order, neighbors, REDUNDANCY)
            validation = pool[validation]
            check_classes(y, train, f"{context}, inner training fold {i}")
            check_classes(y, validation, f"{context}, inner validation fold {i}")
            inner.append((train, validation))
        yield fold, kept, test, inner


def evaluate_subset(endpoint, fold, view, x, y, kept, test, inner, algorithms, jobs):
    rows = []
    best_scores, best_ap = None, -1.0
    for name, params in algorithms.items():
        ap = []
        for train, validation in inner:
            model = estimator(name, params, jobs).fit(x[train], y[train])
            score = model.predict_proba(x[validation])[:, 1]
            ap.append(float(average_precision_score(y[validation], score)))
        entry = {
            "endpoint": endpoint, "outer_fold": fold, "feature_set": view,
            "algorithm": name, "parameters": json.dumps(params, sort_keys=True),
            "feature_columns": x.shape[1], "redundancy_threshold": REDUNDANCY,
            "inner_mean_ap": float(np.mean(ap)), "inner_sd_ap": float(np.std(ap, ddof=1)),
            "inner_mean_n_train": float(np.mean([len(train) for train, _ in inner])),
            "inner_ap_by_fold": json.dumps(ap),
        }
        row = {"trial": entry}
        if test is not None:
            model = estimator(name, params, jobs).fit(x[kept], y[kept])
            score = model.predict_proba(x[test])[:, 1]
            row["outer"] = {"outer_n_train": len(kept), **metric_row(y[test], score)}
            if entry["inner_mean_ap"] > best_ap:
                best_ap, best_scores = entry["inner_mean_ap"], score.tolist()
        rows.append(row)
    return {"rows": rows, "winner_scores": best_scores}


def evaluate_stage(endpoint, fold, blocks, y, ids, kept, test, inner, subsets, algorithms, args, progress):
    directory = args.output / "checkpoints" / endpoint / str(fold)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{view}.json" for view in subsets]
    if all(path.exists() for path in paths):
        print(f"{endpoint} stage {fold}: all {len(subsets)} subsets already saved", flush=True)
    stage_rows = []
    winner, best_scores = None, None
    for i, ((view, families), path) in enumerate(zip(subsets.items(), paths), 1):
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            x = combine(blocks, families, ids)
            result = evaluate_subset(endpoint, fold, view, x, y, kept, test, inner, algorithms, args.jobs)
            write_json(path, result)
            del x
        count = len(algorithms) * (len(inner) + int(test is not None))
        progress["done"] += count
        rows = result["rows"]
        stage_rows.extend(rows)
        best = max(rows, key=lambda row: row["trial"]["inner_mean_ap"])
        if winner is None or best["trial"]["inner_mean_ap"] > winner["trial"]["inner_mean_ap"]:
            winner, best_scores = best, result["winner_scores"]
        if i == 1 or i % 5 == 0 or i == len(subsets):
            elapsed = (monotonic() - progress["start"]) / 60
            print(f"{endpoint} stage {fold}: {i}/{len(subsets)} subsets, "
                  f"{progress['done']:,}/{progress['expected']:,} fits accounted for, {elapsed:.1f} min",
                  flush=True)
    return stage_rows, winner, best_scores


def train_endpoint(endpoint, data, groups, blocks, subsets, algorithms, fold_count, args, progress):
    sequences = data.sequence.tolist()
    y = data.label.to_numpy(dtype=int)
    indexed = groups.set_index("sequence").loc[sequences]
    ids = indexed["row"].to_numpy()
    group_ids, folds = indexed.group.to_numpy(), indexed.outer_fold.to_numpy()
    inner_rows, selected, outer_rows, predictions = [], [], [], []
    splits = list(endpoint_splits(endpoint, sequences, y, group_ids, folds, fold_count))
    for fold, kept, test, inner in splits:
        rows, winner, scores = evaluate_stage(endpoint, fold, blocks, y, ids, kept, test, inner,
                                              subsets, algorithms, args, progress)
        inner_rows.extend(row["trial"] for row in rows)
        choice = winner["trial"]
        if test is not None:
            outer_rows.extend({**row["trial"], **row["outer"]} for row in rows)
            selected.append({**choice, **{f"outer_{k}": v for k, v in winner["outer"].items()
                                           if k != "outer_n_train"}, "outer_n_train": len(kept)})
            predictions.extend({
                "endpoint": endpoint, "sequence": sequences[i], "group": group_ids[i],
                "outer_fold": fold, "feature_set": choice["feature_set"], "algorithm": choice["algorithm"],
                "label": y[i], "score": score,
            } for i, score in zip(test, scores, strict=True))
            continue
        selected.append({**choice, "outer_n_train": len(kept)})
        model_path = args.output / "checkpoints" / endpoint / "final_model.joblib"
        if model_path.exists():
            model = joblib.load(model_path)
        else:
            families = subsets[choice["feature_set"]]
            x = combine(blocks, families, ids[kept])
            name = choice["algorithm"]
            fitted = estimator(name, algorithms[name], args.jobs).fit(x, y[kept])
            model = {"estimator": fitted, "feature_set": choice["feature_set"], "families": families,
                     "sequences": [sequences[i] for i in kept]}
            write_atomic(model_path, lambda path: joblib.dump(model, path))
        progress["done"] += 1
        print(f"{endpoint} final model: {choice['feature_set']} / {choice['algorithm']}", flush=True)
        counts = {"endpoint": endpoint, "threshold": REDUNDANCY, "n_before": len(y),
                  "n_after": len(kept), "class0_after": int((y[kept] == 0).sum()),
                  "class1_after": int((y[kept] == 1).sum())}
    return inner_rows, selected, outer_rows, predictions, counts, model


def write_results(directory, results, metadata):
    inner, selected, outer, predictions, counts, models = zip(*results, strict=True)
    frames = {
        "inner_trials": pd.DataFrame([row for endpoint in inner for row in endpoint]),
        "selected_models": pd.DataFrame([row for endpoint in selected for row in endpoint]),
        "combination_outer_folds": pd.DataFrame([row for endpoint in outer for row in endpoint]),
        "outer_predictions": pd.DataFrame([row for endpoint in predictions for row in endpoint]),
        "redundancy_counts": pd.DataFrame(counts),
    }
    comparison = frames["combination_outer_folds"].groupby(
        ["endpoint", "feature_set", "algorithm"], as_index=False
    ).agg(outer_folds=("outer_fold", "size"), mean_ap=("average_precision", "mean"),
          sd_ap=("average_precision", "std"), mean_auc=("roc_auc", "mean"), mean_mcc=("mcc_at_0_5", "mean"))
    frames["combination_summary"] = comparison.sort_values(
        ["endpoint", "mean_ap", "feature_set", "algorithm"], ascending=[True, False, True, True])
    metrics = []
    for endpoint, part in frames["outer_predictions"].groupby("endpoint"):
        short = part[part.sequence.str.len().isin([11, 12])]
        for subset, frame in [("all", part), ("11_12_aa", short),
                              ("11_12_aa_3cys", short[short.sequence.str.count("C").eq(3)])]:
            metrics.append({"endpoint": endpoint, "subset": subset,
                            **metric_row(frame.label.to_numpy(), frame.score.to_numpy())})
    frames["metrics"] = pd.DataFrame(metrics)
    for name, frame in frames.items():
        write_csv(directory / f"{name}.csv", frame)
    bundle = {"metadata": metadata, "endpoints": dict(zip(ENDPOINT_FILES, models, strict=True))}
    write_atomic(directory / "binary_models.joblib", lambda path: joblib.dump(bundle, path))


def run(args):
    subsets = feature_subsets(args.smoke)
    algorithms = ALGORITHMS
    fold_count = 2 if args.smoke else 5
    if args.smoke:
        algorithms = {name: params | ({"n_estimators": 4} if "n_estimators" in params else
                                      {"max_iter": 5} if name == "hist_gradient_boosting" else {})
                      for name, params in algorithms.items()}
    plan = fit_plan(subsets, algorithms, fold_count)
    total = sum(plan.values()) * len(ENDPOINT_FILES)
    print(f"{len(subsets)} subsets × {len(algorithms)} algorithms; {fold_count} outer × {fold_count} inner folds")
    print(f"Fits per endpoint: {plan}; total for {len(ENDPOINT_FILES)} endpoints: {total:,}", flush=True)
    metadata = make_metadata(args, subsets, algorithms, fold_count, plan)
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output):
        config = args.output / "run.json"
        if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Search configuration changed. Use the original inputs or a new output directory.")
        if not config.exists() and any((args.output / name).exists() for name in
                                       ("checkpoints", "outer_folds.csv", "binary_models.joblib")):
            raise ValueError("Existing outputs are missing this search's run.json. Use a new output directory.")
        write_json(config, metadata)
        sizes = dimensions(MAX_LENGTH)
        write_csv(args.output / "feature_subsets.csv", pd.DataFrame([
            {"feature_set": key, "families": "+".join(families), "n_families": len(families),
             "feature_columns": sum(sizes[name] - skip for name, skip in feature_slices(families))}
            for key, families in subsets.items()
        ]))
        if args.dry_run:
            return
        completed = args.output / "completed.json"
        if completed.exists() and (args.output / "binary_models.joblib").exists():
            print(f"Already complete: {args.output}", flush=True)
            return
        datasets = load_data(args)
        groups = group_table(datasets, fold_count, args.output)
        groups["row"] = np.arange(len(groups))
        print(f"Building descriptors for {len(groups):,} sequences", flush=True)
        blocks = build_blocks(groups.sequence.tolist(), FAMILIES, MAX_LENGTH)
        progress = {"done": 0, "expected": total, "start": monotonic()}
        with threadpool_limits(limits=args.jobs, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            results = [train_endpoint(key, data, groups, blocks, subsets, algorithms, fold_count, args, progress)
                       for key, data in datasets.items()]
        if progress["done"] != total:
            raise RuntimeError(f"Accounted for {progress['done']} fits, expected {total}")
        write_results(args.output, results, metadata)
        write_json(completed, {"fit_count": progress["done"], "endpoints": list(ENDPOINT_FILES)})
        print(f"Completed {total:,} configured fits. Results: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=4, help="CPU threads for tree ensembles and OpenMP")
    parser.add_argument("--dry-run", action="store_true", help="Write the configuration and subset manifest only")
    parser.add_argument("--smoke", action="store_true", help="Short compatibility run on a sample of each endpoint")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive number")
    if args.output is None:
        name = "tuning_17families_smoke" if args.smoke else "tuning_17families_5x5"
        args.output = ROOT / "results" / name
    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
